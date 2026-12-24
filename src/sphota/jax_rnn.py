"""Batched recurrent DKP vs backprop through time, in JAX, under the wall-clock protocol.

`batch` independent streams read the training text in parallel (each starts at its own offset and
keeps its own recurrent state). A tanh RNN, h_t = tanh(E[c_{t-1}] W^T + h_{t-1} U^T + b),
logits_t = h_t V^T + c, is trained one `chunk` of tokens at a time; the whole chunk (a lax.scan
over time, batched over streams) plus the Adam step is one jit-compiled function.

  bptt  jax.grad of the chunk's mean cross-entropy, back through time (cut every --trunc steps)
  dkp   no backprop: each step the output error g reaches the recurrent layer through a learned
        feedback matrix Psi (delta = (g Psi^T) * tanh'), and W, U, b take the local gradients
        delta x^T, delta h_{t-1}^T, delta, summed over the chunk. Psi learns by the Kolen-Pollack
        rule Psi -= fl * h^T g. With --trace > 0, an eligibility trace carries each step's
        recurrent input forward: e_t = h_{t-1} + trace * e_{t-1} (diagonal approximation), so an
        error at step t also credits U through the states that led to it.

Psi rule (--psi-rule mirror): Psi gets exactly V's Adam update, transposed; with --wd (decay on V and
Psi) and a small --psi-init the random part of Psi fades, which fixes DKP's collapse at large width.

Memory (--memory): a hippocampus-like episodic store, shared by all streams. After each chunk every
hidden state is projected to a --mem-dim unit key and written, with the character that followed and
its text position, into one bucket per hash table (random-projection sign bits, i.e. pattern
separation), replacing a random slot. A read gathers the candidates in the query's buckets, ignores
entries within --mem-margin characters of the query's own position (so training reads look like
held-out reads), and votes softmax(similarity / temp). A 4-weight logistic gate mixes the vote with
the network's prediction; the gate trains online on the mixture's log-loss, reading every
--gate-every chunks. The network never learns from the memory. At evaluation the memory is read-only.

The clock counts training only (compilation is done before it starts). Every `eval_every` seconds
it scores accuracy and bits/char on the same held-out tail as sphota.wallclock, one stream, after a
2000-character warm-up.

    .venv/bin/python -m sphota.jax_rnn --arm dkp --batch 64 --width 512 --seconds 1200
"""

import argparse
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from sphota.main import char_stream, load_text


def adam_init(params):
    z = jax.tree.map(jnp.zeros_like, params)
    return (z, z, jnp.zeros((), jnp.int32))


def adam_step(params, grads, state, lr, b1=0.9, b2=0.999, eps=1e-8):
    m, v, t = state
    t = t + 1
    m = jax.tree.map(lambda m_, g: b1 * m_ + (1 - b1) * g, m, grads)
    v = jax.tree.map(lambda v_, g: b2 * v_ + (1 - b2) * g * g, v, grads)
    mh = 1 - b1 ** t
    vh = 1 - b2 ** t
    params = jax.tree.map(lambda p, m_, v_: p - lr * (m_ / mh) / (jnp.sqrt(v_ / vh) + eps), params, m, v)
    return params, (m, v, t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["bptt", "dkp"], required=True)
    ap.add_argument("--seconds", type=float, default=1200)
    ap.add_argument("--eval-every", type=float, default=240)
    ap.add_argument("--eval-n", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--trunc", type=int, default=0, help="bptt: cut the gradient every this many steps (0 = chunk)")
    ap.add_argument("--trace", type=float, default=0.0,
                    help="dkp: decay of the presynaptic eligibility traces for W, U and b (0 = off; e-prop uses 1 - leak)")
    ap.add_argument("--ahead", type=str, default="",
                    help="extra heads predicting the character this many steps ahead, e.g. 2,4,8 (1 = the main target)")
    ap.add_argument("--ahead-weight", type=float, default=0.5, help="loss / feedback weight of each ahead head")
    ap.add_argument("--window", type=int, default=1, help="input = embeddings of the last this many characters")
    ap.add_argument("--leak", type=float, default=1.0,
                    help="leaky units: h_t = (1 - leak) h_{t-1} + leak tanh(a_t) (1 = plain tanh RNN)")
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--fl", type=float, default=1e-3, help="dkp: Psi learning rate (per summed chunk)")
    ap.add_argument("--psi-init", type=float, default=0.05)
    ap.add_argument("--feedback", choices=["psi", "exact"], default="psi",
                    help="dkp: learned Psi, or the output weights transposed (weight transport, for diagnosis)")
    ap.add_argument("--psi-rule", choices=["kp", "mirror"], default="kp",
                    help="dkp: kp = plain-SGD Kolen-Pollack step on Psi; mirror = Psi gets exactly V's (Adam) update, transposed")
    ap.add_argument("--wd", type=float, default=0.0, help="dkp: decoupled weight decay on V and Psi (rate lr*wd per chunk)")
    ap.add_argument("--memory", action="store_true", help="hippocampus-like episodic memory (LSH store of hidden states)")
    ap.add_argument("--mem-tables", type=int, default=2)
    ap.add_argument("--mem-bits", type=int, default=12, help="hash bits per table (2^bits buckets)")
    ap.add_argument("--mem-slots", type=int, default=16, help="entries per bucket (random replacement)")
    ap.add_argument("--mem-dim", type=int, default=64, help="key size: random projection of the hidden state")
    ap.add_argument("--mem-temp", type=float, default=0.05)
    ap.add_argument("--mem-margin", type=int, default=64,
                    help="ignore stored entries within this many characters of the query's text position")
    ap.add_argument("--gate-every", type=int, default=8, help="read memory (to train the gate) every this many chunks")
    ap.add_argument("--gate-lr", type=float, default=0.05)
    ap.add_argument("--bench", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    stream, vocab, _ = char_stream(load_text())
    data = jnp.asarray(stream.astype(np.int32))
    held = len(stream) - args.eval_n
    train_end = held - 32
    B, T, H, E = args.batch, args.chunk, args.width, args.embed_dim
    WIN = args.window
    AH = jnp.asarray([int(a) for a in args.ahead.split(",") if a] or [0], jnp.int32)
    K = len([a for a in args.ahead.split(",") if a])
    BETA = args.ahead_weight
    rng = np.random.default_rng(args.seed)
    emb = jnp.asarray((rng.normal(size=(vocab, E)) / np.sqrt(E)).astype(np.float32))
    k = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    params = {
        "W": jax.random.normal(k[0], (H, WIN * E)) / math.sqrt(WIN * E),
        "U": jax.random.normal(k[1], (H, H)) * (0.9 / math.sqrt(H)),
        "b": jnp.zeros(H),
        "V": jax.random.normal(k[2], (vocab, H)) / math.sqrt(H),
        "c": jnp.zeros(vocab),
        "Va": jax.random.normal(jax.random.fold_in(k[2], 1), (K, vocab, H)) / math.sqrt(H),
        "ca": jnp.zeros((K, vocab)),
    }
    psi = {"m": jax.random.normal(k[3], (H, vocab)) * args.psi_init,
           "a": jax.random.normal(jax.random.fold_in(k[3], 1), (K, H, vocab)) * args.psi_init}
    opt = adam_init(params)
    starts = jnp.asarray((np.arange(B) * (train_end - T - 2) // B + 1).astype(np.int32))

    LK = args.leak

    def embed(x_idx):                                    # (..., WIN) char indices -> (..., WIN * E)
        return emb[x_idx].reshape(*x_idx.shape[:-1], WIN * E)

    def cell(p, h, x_idx):
        return (1 - LK) * h + LK * jnp.tanh(embed(x_idx) @ p["W"].T + h @ p["U"].T + p["b"])

    def chunk_tokens(pos):
        idx = (pos[None, :] + jnp.arange(T)[:, None]) % (train_end - 1)
        idx = jnp.maximum(idx, 1)
        prev = jnp.maximum(idx[..., None] - jnp.arange(WIN, 0, -1), 0)
        return data[prev], data[idx]                      # inputs (last WIN chars, (T, B, WIN)), targets (T, B)

    def ahead_tokens(pos):                               # targets k steps ahead, (T, K, B)
        idx = (pos[None, :] + jnp.arange(T)[:, None]) % (train_end - 1)
        idx = jnp.maximum(idx, 1)
        fut = (idx[:, None, :] + AH[:K, None] - 1) % (train_end - 1)
        return data[jnp.maximum(fut, 1)]

    def ahead_err(p, hn, ya):
        """Ahead heads' errors (K, B, vocab) and summed log-loss, from hidden states hn (B, H)."""
        logits = (hn @ p["Va"].reshape(K * vocab, H).T).reshape(-1, K, vocab) + p["ca"]   # (B, K, vocab)
        lp = jax.nn.log_softmax(logits)
        oh = jax.nn.one_hot(ya.T, vocab)
        return jnp.exp(lp) - oh, -(lp * oh).sum(-1).mean(0).sum()      # errors (B, K, vocab)

    def bptt_loss(p, h, pos):
        xs, ys = chunk_tokens(pos)
        yas = ahead_tokens(pos)

        def step(carry, inp):
            h, t = carry
            x, y, ya = inp
            if args.trunc:
                h = jnp.where(t % args.trunc == 0, jax.lax.stop_gradient(h), h)
            h = cell(p, h, x)
            lp = jax.nn.log_softmax(h @ p["V"].T + p["c"])
            loss = -jnp.take_along_axis(lp, y[:, None], 1).mean()
            if K:
                loss = loss + BETA * ahead_err(p, h, ya)[1]
            return (h, t + 1), (loss, h)

        (h, _), (losses, hs) = jax.lax.scan(step, (h, 0), (xs, ys, yas))
        return losses.mean(), (h, hs)

    @jax.jit
    def train_bptt(p, opt, h, pos, lr):
        (_, (h, hs)), g = jax.value_and_grad(bptt_loss, has_aux=True)(p, jax.lax.stop_gradient(h), pos)
        p, opt = adam_step(p, g, opt, lr)
        return p, opt, h, pos + T, jax.lax.stop_gradient(hs)

    @jax.jit
    def train_dkp(p, opt, psi, h, elig, pos, lr, fl):
        xs, ys = chunk_tokens(pos)
        yas = ahead_tokens(pos)

        def step(carry, inp):
            h, elig, acc, dpsi = carry
            x, y, ya = inp
            xe = embed(x)
            r = jnp.tanh(xe @ p["W"].T + h @ p["U"].T + p["b"])
            hn = (1 - LK) * h + LK * r
            g = jax.nn.softmax(hn @ p["V"].T + p["c"]) - jax.nn.one_hot(y, vocab)
            fb = p["V"] if args.feedback == "exact" else psi["m"].T   # (vocab, H)
            top = g @ fb
            ga = jnp.zeros((B, K, vocab))
            if K:                                           # ahead heads: own error, own feedback matrix
                ga = ahead_err(p, hn, ya)[0]
                fba = p["Va"] if args.feedback == "exact" else psi["a"].transpose(0, 2, 1)   # (K, vocab, H)
                top = top + BETA * ga.reshape(B, K * vocab) @ fba.reshape(K * vocab, H)
            delta = top * LK * (1 - r * r)                 # (B, H)
            tr = args.trace                                 # presynaptic traces (e-prop style)
            elig = {"h": h + tr * elig["h"], "x": xe + tr * elig["x"], "b": 1.0 + tr * elig["b"]}
            acc = {
                "W": acc["W"] + delta.T @ elig["x"],
                "U": acc["U"] + delta.T @ elig["h"],
                "b": acc["b"] + (delta * elig["b"]).sum(0),
                "V": acc["V"] + g.T @ hn,
                "c": acc["c"] + g.sum(0),
                "Va": acc["Va"] + (ga.reshape(B, K * vocab).T @ hn).reshape(K, vocab, H),
                "ca": acc["ca"] + ga.sum(0),
            }
            dpsi = {"m": dpsi["m"] + hn.T @ g, "a": dpsi["a"] + (hn.T @ ga.reshape(B, K * vocab)).reshape(H, K, vocab).transpose(1, 0, 2)}
            return (hn, elig, acc, dpsi), hn

        acc0 = jax.tree.map(jnp.zeros_like, p)
        (h, elig, acc, dpsi), hs = jax.lax.scan(step, (h, elig, acc0, jax.tree.map(jnp.zeros_like, psi)), (xs, ys, yas))
        grads = jax.tree.map(lambda a: a / (T * B), acc)
        v_old = p["V"]
        p, opt = adam_step(p, grads, opt, lr)
        psi_a = psi["a"] - fl * dpsi["a"] / B
        if args.psi_rule == "mirror":
            psi_m = psi["m"] + (p["V"] - v_old).T
        else:
            psi_m = psi["m"] - fl * dpsi["m"] / B
        if args.wd:
            keep = 1 - lr * args.wd
            p = {**p, "V": p["V"] * keep}
            psi_m = psi_m * keep
        psi = {"m": psi_m, "a": psi_a}
        return p, opt, psi, h, elig, pos + T, hs

    # ---- hippocampus-like memory: random-projection hashing (pattern separation) into buckets ----
    L, NB, S = args.mem_tables, 2 ** args.mem_bits, args.mem_slots
    D = args.mem_dim
    proj = jax.random.normal(jax.random.PRNGKey(args.seed + 7), (L, args.mem_bits, D))
    kproj = jax.random.normal(jax.random.PRNGKey(args.seed + 8), (H, D))
    pow2 = 2 ** jnp.arange(args.mem_bits)
    if args.memory:
        mem = {"k": jnp.zeros((L * NB, S * D), jnp.bfloat16), "v": jnp.zeros((L * NB, S), jnp.int32),
               "pos": jnp.full((L * NB, S), -10 ** 8, jnp.int32), "n": jnp.zeros((), jnp.int32)}
    else:
        mem = None
    gate = jnp.zeros(4)

    def buckets(q):                                      # q (N, D) -> flat row index into the tables, (L, N)
        return ((jnp.einsum("lbd,nd->lnb", proj, q) > 0) * pow2).sum(-1) + jnp.arange(L)[:, None] * NB

    def keys_of(hs):                                     # hidden states (N, H) -> unit keys (N, D)
        k = hs @ kproj
        return k / (jnp.linalg.norm(k, axis=1, keepdims=True) + 1e-6)

    def mem_read(mem, q, qpos):
        """q (N, D) unit keys, qpos (N,) text positions -> p_mem (N, vocab), best similarity, any-valid."""
        bk = buckets(q).reshape(-1)
        n = q.shape[0]
        k = jnp.take(mem["k"], bk, axis=0).reshape(L, n, S, D).astype(jnp.float32)
        sims = jnp.einsum("lnsd,nd->nls", k, q).reshape(n, L * S)
        vals = jnp.take(mem["v"], bk, axis=0).reshape(L, n, S).transpose(1, 0, 2).reshape(n, L * S)
        ep = jnp.take(mem["pos"], bk, axis=0).reshape(L, n, S).transpose(1, 0, 2).reshape(n, L * S)
        ok = jnp.abs(ep - qpos[:, None]) > args.mem_margin
        z = jnp.where(ok, sims / args.mem_temp, -jnp.inf)
        anyok = ok.any(1)
        w = jax.nn.softmax(jnp.where(anyok[:, None], z, 0.0), axis=1) * ok
        pm = jnp.zeros((n, vocab)).at[jnp.arange(n)[:, None], vals].add(w)
        best = jnp.where(anyok, jnp.max(jnp.where(ok, sims, -1.0), 1), 0.0)
        return pm, best, anyok

    def mix(gate, pn, pm, best, anyok):
        f = jnp.stack([jnp.ones_like(best), pn.max(1), pm.max(1), best], 1)
        lam = jax.nn.sigmoid(f @ gate) * anyok
        return (1 - lam)[:, None] * pn + lam[:, None] * pm, lam, f

    def text_pos(pos):                                    # target positions of a chunk, (T, B)
        return jnp.maximum((pos[None, :] + jnp.arange(T)[:, None]) % (train_end - 1), 1)

    def mem_step(mem, gate, p_old, hs, pos_old, read=True):
        """Optionally read for every token of the chunk and train the gate; then write the chunk's states."""
        N = T * B
        q = keys_of(hs.reshape(N, H))
        qp = text_pos(pos_old).reshape(N)
        y = data[qp]
        lam = jnp.zeros(1)
        if read:
            gate, lam = gate_train(mem, gate, p_old, hs, q, qp, y)
        bk = buckets(q)                                   # write: same bucket in every table, random slot
        return mem_write(mem, q, qp, y, bk), gate, lam.mean()

    def gate_train(mem, gate, p_old, hs, q, qp, y):
        N = T * B
        pn = jax.nn.softmax(hs.reshape(N, H) @ p_old["V"].T + p_old["c"])
        pm, best, anyok = mem_read(mem, q, qp)
        p, lam, f = mix(gate, pn, pm, best, anyok)
        py = jnp.take_along_axis(p, y[:, None], 1)[:, 0] + 1e-9
        dz = -(pm[jnp.arange(N), y] - pn[jnp.arange(N), y]) / py * lam * (1 - lam)
        return gate - args.gate_lr * (dz[:, None] * f).mean(0), lam

    def mem_write(mem, q, qp, y, bk):
        N = T * B
        slot = jax.random.randint(jax.random.fold_in(jax.random.PRNGKey(args.seed + 11), mem["n"]), (N,), 0, S)
        qk = jnp.tile(q.astype(jnp.bfloat16), (L, 1)).reshape(L, N, D)
        cols = slot[:, None] * D + jnp.arange(D)            # (N, D) columns of the chosen slot
        mem = {"k": mem["k"].at[bk[:, :, None], cols[None]].set(qk),
               "v": mem["v"].at[bk, slot[None]].set(y[None]),
               "pos": mem["pos"].at[bk, slot[None]].set(qp[None]),
               "n": mem["n"] + 1}
        return mem

    mem_step_j = jax.jit(mem_step, donate_argnums=(0,), static_argnames=("read",))

    @jax.jit
    def evaluate(p, mem, gate):
        """Weights frozen and memory read-only, so no held-out character is ever stored."""
        idx = jnp.arange(held - 2000, len(stream))

        def step(h, i):
            h = cell(p, h, data[i - WIN + jnp.arange(WIN)][None])[0]
            return h, h

        _, hs = jax.lax.scan(step, jnp.zeros(H), idx)
        hs, idx = hs[2000:], idx[2000:]
        y = data[idx]
        pn = jax.nn.softmax(hs @ p["V"].T + p["c"])
        net = ((pn.argmax(1) == y).mean(), -jnp.log(pn[jnp.arange(len(y)), y] + 1e-9).mean() / math.log(2))
        if mem is None:
            return net, net, 0.0
        q = keys_of(hs)
        nblk = 10
        blk = len(y) // nblk

        def read_block(b):
            sl = lambda a: jax.lax.dynamic_slice_in_dim(a, b * blk, blk)
            pm, best, anyok = mem_read(mem, sl(q), sl(idx))
            pp, lam, _ = mix(gate, sl(pn), pm, best, anyok)
            yy = sl(y)
            return (pp.argmax(1) == yy).sum(), -jnp.log(pp[jnp.arange(blk), yy] + 1e-9).sum(), lam.sum()

        hit, nll, lam = jax.lax.map(read_block, jnp.arange(nblk))
        n = nblk * blk
        return net, (hit.sum() / n, nll.sum() / n / math.log(2)), lam.sum() / n

    h = jnp.zeros((B, H))
    elig = {"h": jnp.zeros((B, H)), "x": jnp.zeros((B, WIN * E)), "b": jnp.zeros((B, 1))}
    pos = starts

    lam_last, n_chunks = 0.0, 0

    def run_chunk(lr_scale):
        nonlocal params, opt, psi, h, elig, pos, mem, gate, lam_last, n_chunks
        lr = jnp.float32(args.lr * lr_scale)
        p_old, pos_old = params, pos
        if args.arm == "bptt":
            params, opt, h, pos, hs = train_bptt(params, opt, h, pos, lr)
        else:
            params, opt, psi, h, elig, pos, hs = train_dkp(params, opt, psi, h, elig, pos, lr,
                                                           jnp.float32(args.fl * lr_scale))
        if mem is not None:
            n_chunks += 1
            mem, gate, lam_last = mem_step_j(mem, gate, p_old, hs, pos_old, read=n_chunks % args.gate_every == 0)

    # compile both functions before the clock starts (on throwaway copies of the state)
    saved = (params, opt, psi, h, elig, pos, gate)
    mem_saved = jax.tree.map(jnp.copy, mem) if mem is not None else None
    run_chunk(1.0)
    jax.block_until_ready(h)
    jax.block_until_ready(evaluate(params, mem, gate))
    params, opt, psi, h, elig, pos, gate = saved
    mem = mem_saved

    if args.bench:
        def tmf(label, f):
            r = f(); jax.block_until_ready(r); t0 = time.perf_counter()
            for _ in range(30):
                r = f()
            jax.block_until_ready(r); print(f"[bench] {label}: {(time.perf_counter() - t0) / 30 * 1e3:.2f} ms", flush=True)
        lr0 = jnp.float32(args.lr)
        out = train_dkp(params, opt, psi, h, elig, pos, lr0, lr0)
        tmf("train_dkp", lambda: train_dkp(params, opt, psi, h, elig, pos, lr0, lr0)[0]["V"])
        if mem is not None:
            hs = out[-1]
            nj = jax.jit(mem_step)
            tmf("mem_step (no donation)", lambda: nj(mem, gate, params, hs, pos)[1])
            qq = keys_of(hs.reshape(-1, H)); qp = text_pos(pos).reshape(-1)
            m2 = jax.tree.map(jnp.copy, mem)
            def dn():
                nonlocal m2
                m2, g2, _ = mem_step_j(m2, gate, params, hs, pos)
                return g2
            tmf("mem_step (donated)", dn)
        return
    n_params = sum(int(np.prod(v.shape)) for v in params.values())
    print(f"[jax_rnn] {args.arm} batch {B} width {H} chunk {T} trunc {args.trunc} window {WIN} ahead {args.ahead or '-'} x{BETA} trace {args.trace} leak {args.leak} lr {args.lr} fb {args.feedback} fl {args.fl} psi-rule {args.psi_rule} wd {args.wd} psi-init {args.psi_init} "
          f"params {n_params} seconds {args.seconds}"
          + (f" memory {L}x{NB}x{S} dim {D} temp {args.mem_temp}" if args.memory else ""), flush=True)
    train_time, tokens, next_eval = 0.0, 0, args.eval_every
    while train_time < args.seconds:
        t0 = time.perf_counter()
        for _ in range(20):
            frac = min(train_time / args.seconds, 1.0)
            run_chunk(0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            tokens += B * T
        jax.block_until_ready(h)
        train_time += time.perf_counter() - t0
        if train_time >= next_eval or train_time >= args.seconds:
            (nacc, nbpc), (acc, bpc), lam = evaluate(params, mem, gate)
            extra = (f" | net alone {float(nacc):.2%} {float(nbpc):.3f}, mem weight {float(lam):.2f}"
                     if mem is not None else "")
            print(f"  t={train_time:6.0f}s tokens={tokens:9d} ({tokens / train_time:7.0f} tok/s) "
                  f"held-out acc {float(acc):.2%} bpc {float(bpc):.3f}{extra}", flush=True)
            next_eval += args.eval_every


if __name__ == "__main__":
    main()
