"""Recurrent core + hippocampus-like working-memory buffer, trained without backprop (DKP), in JAX.

Why: a recurrent state must learn *what to keep*, which needs credit through time (the part local
rules can't deliver). Attention never has to: it keeps the recent past uncompressed and only learns
how to *read* it, and the credit for a read is one hop, at the moment of reading. This model gives
the recurrent core a buffer of its last N steps and a content-addressed read over it.

Per step t (input char c_{t-1}, target c_t), per stream:
    h_t   = tanh(W e(c_{t-1}) + U h_{t-1} + b)                      recurrent core (gist)
    buffer holds, for the last N steps j < t:  (h_j, c_j)           state, and the char that followed
    k_j   = Wk h_j,   v_j = Wv [h_j ; e(c_j)],   q_t = Wq h_t        NH heads of size DK
    a_tj  = softmax_j(q_t . k_j / sqrt(DK) + age_bias[age(j)])       over valid entries
    o_t   = sum_j a_tj v_j
    logits = Vh h_t + Vo o_t + c
then (h_t, c_t) is written into the buffer.

Learning (--arm dkp): no backprop. g = softmax - onehot.
    Vh, Vo, c   local: g h^T, g o^T, g
    core        delta_h = (g Fh) * (1 - h^2), Fh = Psi_h^T (mirror of Vh; --feedback exact uses Vh)
                W, U, b take delta_h x^T, delta_h h_{t-1}^T, delta_h   (h_{t-1} is a constant)
    read        delta_o = g Fo, Fo = Psi_o^T (mirror of Vo). The read's own exact local gradients,
                computable at time t from the buffer, with stored states h_j treated as data:
                  dWv = delta_o (sum_j a_j [h_j; e(c_j)])^T
                  du_j = a_j (delta_o . v_j - delta_o . o)              (score errors)
                  dWq = (sum_j du_j k_j / sqrt(DK)) h_t^T,  dWk = (q / sqrt(DK)) (sum_j du_j h_j)^T
                  d age_bias[age(j)] = du_j
    The core gets no credit through the query or through future reads (that would need weight
    transport or credit through time). Psi_h, Psi_o start at 0 and get their forward partner's
    exact Adam update, transposed, with weight decay --wd on both (the rule that fixed width).
--arm bptt: the same model and forward pass, trained by jax.grad back through the chunk.

The buffer's keys and values are cached, recomputed from the stored states at every chunk start
(weights change only between chunks, so the cache is exact). `--check` verifies, before training,
that the DKP updates with exact feedback equal jax.grad of the matching one-step loss.

    .venv/bin/python -m sphota.hippo --arm dkp --check
    .venv/bin/python -m sphota.hippo --arm dkp --seconds 1500
"""

import argparse
import functools
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from sphota.main import data_stream


def adam_init(params):
    z = jax.tree.map(jnp.zeros_like, params)
    return (z, z, jnp.zeros((), jnp.int32))


def adam_step(params, grads, state, lr, b1=0.9, b2=0.999, eps=1e-8):
    m, v, t = state
    t = t + 1
    m = jax.tree.map(lambda m_, g: b1 * m_ + (1 - b1) * g, m, grads)
    v = jax.tree.map(lambda v_, g: b2 * v_ + (1 - b2) * g * g, v, grads)
    mh, vh = 1 - b1 ** t, 1 - b2 ** t
    params = jax.tree.map(lambda p, m_, v_: p - lr * (m_ / mh) / (jnp.sqrt(v_ / vh) + eps), params, m, v)
    return params, (m, v, t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["dkp", "bptt"], required=True)
    ap.add_argument("--seconds", type=float, default=1500)
    ap.add_argument("--eval-every", type=float, default=0, help="0 = evaluate only at the end")
    ap.add_argument("--tokens", type=int, default=0, help="stop after this many tokens instead (clock ignored)")
    ap.add_argument("--eval-n", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--buffer", type=int, default=64, help="working-memory length N (steps)")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=32)
    ap.add_argument("--no-read", action="store_true", help="ablation: drop the buffer read (plain RNN)")
    ap.add_argument("--layers", type=int, default=1,
                    help="stacked recurrent layers; layer l reads layer l-1 at the same step, every layer feeds "
                         "the output, the buffer read uses the top layer")
    ap.add_argument("--inter-fb", choices=["exact", "kp"], default="kp",
                    help="dkp: feedback from layer l to l-1 (exact = W_l^T; kp = own random matrix that gets "
                         "W_l's update, transposed, with decay on both, so it converges to W_l^T)")
    ap.add_argument("--query-credit", choices=["none", "exact", "mirror"], default="none",
                    help="dkp: also send the read's error to the core through the query weights "
                         "(exact = Wq^T; mirror = a feedback matrix that gets Wq's update, transposed)")
    ap.add_argument("--zero-init", type=str, default="",
                    help="start these at zero: V (Vh, Vo) and/or q (Wq). With the mirror rule, a feedback matrix "
                         "whose partner starts at zero stays exactly equal to it (transposed)")
    ap.add_argument("--cut", type=str, default="",
                    help="bptt diagnosis: comma list of credit paths to cut: rec (h_{t-1}), query (h_t -> q), "
                         "store (h_t -> later keys/values). rec,query,store = exactly the DKP credit")
    ap.add_argument("--trunc", type=int, default=0,
                    help="bptt: cut credit through h_{t-1} every this many steps (0 = never within a chunk; "
                         "1 = no credit through time, like DKP)")
    ap.add_argument("--echo", type=int, default=0,
                    help="dkp: send each layer's error back this many steps through time, through learned "
                         "feedback (KP copies of U; between layers and to the output as in DKP). 1 = plain DKP. "
                         "Needs --no-read")
    ap.add_argument("--hippo", type=int, default=0,
                    help="hippocampal memory: store every step (top-layer state + the byte that followed) in a "
                         "per-stream store of this many entries; read the top --recall by a fixed random index. "
                         "Keeps writing during evaluation. Needs --echo and --no-read")
    ap.add_argument("--recall", type=int, default=32, help="entries retrieved per step from the hippocampal store")
    ap.add_argument("--topk-groups", type=int, default=0, help="fast approximate retrieval: split the store into this "
                    "many groups, keep each group's best entry, then the top --recall of those (0 = exact top-k)")
    ap.add_argument("--index-dim", type=int, default=64, help="size of the fixed random retrieval index")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1.0, help="dkp: decoupled weight decay on Vh, Vo and the Psis")
    ap.add_argument("--wd-out", type=float, default=-1,
                    help="dkp: decay on the output pairs (Vh, Vo, Wq and their Psis); -1 = same as --wd. "
                         "--wd then applies to the between-layer pairs (W_l and its KP feedback)")
    ap.add_argument("--wd-u", type=float, default=-1, help="dkp --echo: decay on the U pairs; -1 = same as --wd")
    ap.add_argument("--feedback", choices=["psi", "exact"], default="psi")
    ap.add_argument("--check", action="store_true", help="verify DKP (exact feedback) against jax.grad, then exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", choices=["shakespeare", "enwik8"], default="shakespeare")
    args = ap.parse_args()

    stream, vocab = data_stream(args.data)
    data = jnp.asarray(stream.astype(np.int32))
    held = len(stream) - args.eval_n
    train_end = held - 32
    B, T, H, E = args.batch, args.chunk, args.width, args.embed_dim
    N, NH, DK = args.buffer, args.heads, args.head_dim
    A = NH * DK
    READ = not args.no_read
    SQ = 1.0 / math.sqrt(DK)
    QC = args.query_credit != "none"
    CUT = tuple(c for c in args.cut.split(",") if c)
    L = args.layers
    pn = lambda name, l: name if l == 0 else f"{name}{l}"      # layer-l parameter name

    rng = np.random.default_rng(args.seed)
    emb = jnp.asarray((rng.normal(size=(vocab, E)) / np.sqrt(E)).astype(np.float32))
    k = jax.random.split(jax.random.PRNGKey(args.seed), 8)
    params = {
        "W": jax.random.normal(k[0], (H, E)) / math.sqrt(E),
        "U": jax.random.normal(k[1], (H, H)) * (0.9 / math.sqrt(H)),
        "b": jnp.zeros(H),
        "Wq": jax.random.normal(k[2], (A, H)) / math.sqrt(H),
        "Wk": jax.random.normal(k[3], (A, H)) / math.sqrt(H),
        "Wv": jax.random.normal(k[4], (A, H + E)) / math.sqrt(H + E),
        "age": jnp.zeros((NH, N)),
        "Vh": jax.random.normal(k[5], (vocab, H)) / math.sqrt(H),
        "Vo": jax.random.normal(k[6], (vocab, A)) / math.sqrt(A),
        "c": jnp.zeros(vocab),
    }
    ZI = tuple(z for z in args.zero_init.split(",") if z)
    if "V" in ZI:
        params = {**params, "Vh": jnp.zeros_like(params["Vh"]), "Vo": jnp.zeros_like(params["Vo"])}
    if "q" in ZI:
        params = {**params, "Wq": jnp.zeros_like(params["Wq"])}
    kl = jax.random.split(jax.random.PRNGKey(args.seed + 1000), 4 * L)
    for l in range(1, L):
        params[pn("W", l)] = jax.random.normal(kl[4 * l], (H, H)) / math.sqrt(H)
        params[pn("U", l)] = jax.random.normal(kl[4 * l + 1], (H, H)) * (0.9 / math.sqrt(H))
        params[pn("b", l)] = jnp.zeros(H)
        params[pn("Vh", l)] = (jnp.zeros((vocab, H)) if "V" in ZI
                               else jax.random.normal(kl[4 * l + 2], (vocab, H)) / math.sqrt(H))
    psi = {"h": jnp.zeros((H, vocab)), "o": jnp.zeros((A, vocab)), "q": jnp.zeros((H, A))}
    assert not (args.echo and READ), "--echo needs --no-read"
    S, KR, D = args.hippo, args.recall, args.index_dim
    G = args.topk_groups
    assert not G or (S % G == 0 and G >= KR), "--topk-groups must divide --hippo and be >= --recall"
    HIP = S > 0
    assert not HIP or S % args.chunk == 0, "--hippo must be a multiple of --chunk"
    assert not HIP or args.echo, "--hippo needs --echo"
    R_idx = jax.random.normal(jax.random.PRNGKey(args.seed + 3000), (D, H)) / math.sqrt(H)   # fixed, never learned
    ku = jax.random.split(jax.random.PRNGKey(args.seed + 2000), L)
    for l in range(L if args.echo else 0):                # KP feedback for each recurrent matrix
        psi[f"u{l}"] = (jnp.zeros((H, H)) if "U" in ZI else jax.random.normal(ku[l], (H, H)) * (0.9 / math.sqrt(H)))
    if "U" in ZI:                                         # with a zero start, U's mirror feedback equals U^T exactly
        params = {**params, **{pn("U", l): jnp.zeros((H, H)) for l in range(L)}}
    for l in range(1, L):
        psi[pn("h", l)] = jnp.zeros((H, vocab))
        psi[f"w{l}"] = jax.random.normal(kl[4 * l + 3], (H, H)) / math.sqrt(H)   # independent of W_l
    opt = adam_init(params)
    starts = jnp.asarray((np.arange(B) * (train_end - T - 2) // B + 1).astype(np.int32))

    # ---- buffer: a ring of N slots per stream; ptr = next slot to write, n = entries written ----
    def empty_mem(nb):
        return {"Hm": jnp.zeros((nb, S, H), jnp.bfloat16), "Cm": jnp.zeros((nb, S), jnp.int32),
                "Rm": jnp.zeros((nb, S, D), jnp.bfloat16), "mp": jnp.zeros((), jnp.int32), "mn": jnp.zeros((), jnp.int32)}

    def empty_work(nb):                                   # working buffer: this chunk's steps, readable at once
        return {"Hc": jnp.zeros((nb, T, H)), "Cc": jnp.zeros((nb, T), jnp.int32)}

    def index(h):                                         # fixed random retrieval code, unit length
        r = h @ R_idx.T
        return r / (jnp.linalg.norm(r, axis=-1, keepdims=True) + 1e-6)

    def mem_read(p, M, Wb, t, h, hq, lin_q, lin_o):
        """Retrieve the top-KR stored entries by index similarity, add the working buffer's steps before t
        (this chunk), then a learned soft read over all of them. Stored states are data (no credit into the
        past). lin_q / lin_o apply Wq / Vo (with feedback)."""
        nb = h.shape[0]
        valid = jnp.arange(S) < M["mn"]
        qi = index(jax.lax.stop_gradient(h)).astype(jnp.bfloat16)
        sim = jnp.where(valid, jnp.einsum("bd,bsd->bs", qi, M["Rm"], preferred_element_type=jnp.float32), -1e30)
        if G:                                             # group max (a cheap reduction), then top-k of G values
            sg = sim.reshape(nb, G, S // G)
            best = jnp.argmax(sg, -1)                                                   # (nb, G)
            _, gi = jax.lax.top_k(jnp.max(sg, -1), KR)
            ix = gi * (S // G) + jnp.take_along_axis(best, gi, 1)                       # (nb, KR)
        else:
            _, ix = jax.lax.top_k(sim, KR)                                              # (nb, KR)
        Hr = jnp.concatenate([jnp.take_along_axis(M["Hm"], ix[..., None], 1).astype(jnp.float32), Wb["Hc"]], 1)
        Cr = jnp.concatenate([jnp.take_along_axis(M["Cm"], ix, 1), Wb["Cc"]], 1)
        ok = jnp.concatenate([jnp.broadcast_to(valid[ix], (nb, KR)), jnp.broadcast_to(jnp.arange(T) < t, (nb, T))], 1)
        # same as projecting every candidate (k_j = Wk h_j, v_j = Wv [h_j; e(c_j)]), reordered so the weights
        # touch the query and the averaged states once per head instead of every candidate
        q = lin_q(hq).reshape(nb, NH, DK)
        qk = jnp.einsum("bhd,hdf->bhf", q, p["Wk"].reshape(NH, DK, H))                 # Wk^T q per head
        u = jnp.einsum("bhf,bkf->bhk", qk, Hr) * SQ
        u = jnp.where(ok[:, None, :], u, -1e30)
        a = jax.nn.softmax(u, -1) * ok[:, None, :]
        sbar = jnp.einsum("bhk,bkf->bhf", a, jnp.concatenate([Hr, emb[Cr]], -1))        # attention-averaged states
        o = jnp.einsum("bhf,hdf->bhd", sbar, p["Wv"].reshape(NH, DK, H + E)).reshape(nb, A)
        return lin_o(o)

    def work_write(Wb, t, h, y):
        return {"Hc": Wb["Hc"].at[:, t].set(jax.lax.stop_gradient(h)), "Cc": Wb["Cc"].at[:, t].set(y)}

    def mem_flush(M, Wb):                                 # once per chunk: the working buffer joins the store
        i = M["mp"]
        Hc = jax.lax.stop_gradient(Wb["Hc"])
        up = jax.lax.dynamic_update_slice_in_dim
        return {"Hm": up(M["Hm"], Hc.astype(jnp.bfloat16), i, 1), "Cm": up(M["Cm"], Wb["Cc"], i, 1),
                "Rm": up(M["Rm"], index(Hc).astype(jnp.bfloat16), i, 1), "mp": (i + T) % S, "mn": jnp.minimum(M["mn"] + T, S)}

    def empty_state(nb):
        return {**({"M": empty_mem(nb)} if HIP else {}), "h": tuple(jnp.zeros((nb, H)) for _ in range(L)), "Hb": jnp.zeros((nb, N, H)), "Cb": jnp.zeros((nb, N), jnp.int32),
                "Kb": jnp.zeros((nb, N, NH, DK)), "Vb": jnp.zeros((nb, N, NH, DK)),
                "ptr": jnp.zeros((), jnp.int32), "n": jnp.zeros((), jnp.int32)}

    def keys_vals(p, Hb, Cb):                            # (nb, N, H), (nb, N) -> K, V (nb, N, NH, DK)
        nb = Hb.shape[0]
        K = (Hb @ p["Wk"].T).reshape(nb, N, NH, DK)
        S = jnp.concatenate([Hb, emb[Cb]], -1)
        V = (S @ p["Wv"].T).reshape(nb, N, NH, DK)
        return K, V

    def ages_valid(st):
        age = (st["ptr"] - 1 - jnp.arange(N)) % N         # 0 = most recent
        return age, age < st["n"]

    def read(p, st, q):
        """q (nb, NH, DK) -> attention weights a (nb, NH, N) and read o (nb, NH, DK)."""
        age, valid = ages_valid(st)
        u = jnp.einsum("bhd,bnhd->bhn", q, st["Kb"]) * SQ + p["age"][:, age]
        u = jnp.where(valid, u, -1e30)
        a = jax.nn.softmax(u, -1) * valid
        return a, jnp.einsum("bhn,bnhd->bhd", a, st["Vb"])

    def write(p, st, h, y, carry):
        """Store h (with the char that followed) in the buffer; carry (all layers) is the next recurrent state."""
        nb = h.shape[0]
        i = st["ptr"]
        kk = (h @ p["Wk"].T).reshape(nb, NH, DK)
        vv = (jnp.concatenate([h, emb[y]], -1) @ p["Wv"].T).reshape(nb, NH, DK)
        return {**st, "h": carry,
                "Hb": st["Hb"].at[:, i].set(h), "Cb": st["Cb"].at[:, i].set(y),
                "Kb": st["Kb"].at[:, i].set(kk), "Vb": st["Vb"].at[:, i].set(vv),
                "ptr": (i + 1) % N, "n": jnp.minimum(st["n"] + 1, N)}

    def refresh(p, st):                                 # recompute the cache with the current weights
        K, V = keys_vals(p, st["Hb"], st["Cb"])
        return {**st, "Kb": K, "Vb": V}

    def chunk_tokens(pos):
        idx = jnp.maximum((pos[None, :] + jnp.arange(T)[:, None]) % (train_end - 1), 1)
        return data[idx - 1], data[idx]                   # (T, B) each

    def core(p, xe, hprev, cut_rec=False):
        """All layers, one step. cut_rec: no credit through h_{t-1} (what DKP gives)."""
        hs, inp = [], xe
        for l in range(L):
            hp = jax.lax.stop_gradient(hprev[l]) if cut_rec else hprev[l]
            inp = jnp.tanh(inp @ p[pn("W", l)].T + hp @ p[pn("U", l)].T + p[pn("b", l)])
            hs.append(inp)
        return tuple(hs)

    def readout(p, hs):
        return sum(hs[l] @ p[pn("Vh", l)].T for l in range(L)) + p["c"]

    # ---- forward pass shared by bptt and the gradient check ----
    def forward_chunk(p, st, xs, ys, surrogate, cut=()):
        """Mean cross-entropy over the chunk. surrogate=True cuts exactly the paths DKP gives no credit
        to: the recurrent input h_{t-1}, the query's dependence on h_t, and the stored states."""
        sg = jax.lax.stop_gradient
        st = refresh(p, st)

        def step(st, inp):
            x, y, t = inp
            cut_t = surrogate or "rec" in cut
            if args.trunc:
                cut_t = jnp.logical_or(cut_t, t % args.trunc == 0)
            hprev = jax.tree.map(lambda a_, b_: jnp.where(cut_t, a_, b_),
                                 jax.tree.map(sg, st["h"]), st["h"]) if args.trunc else st["h"]
            hs = core(p, emb[x], hprev, False if args.trunc else cut_t)       # surrogate: DKP's credit
            h = hs[-1]
            logits = readout(p, hs)
            if READ:
                hq = sg(h) if (surrogate and not QC) or "query" in cut else h
                a, o = read(p, st, (hq @ p["Wq"].T).reshape(-1, NH, DK))
                logits = logits + o.reshape(-1, A) @ p["Vo"].T
            lp = jax.nn.log_softmax(logits)
            st = write(p, st, sg(h) if surrogate or "store" in cut else h, y, carry=hs)
            return st, -jnp.take_along_axis(lp, y[:, None], 1).mean()

        st, losses = jax.lax.scan(step, st, (xs, ys, jnp.arange(T)))
        return losses.mean(), st

    @jax.jit
    def train_bptt(p, opt, st, pos, lr):
        st = jax.tree.map(jax.lax.stop_gradient, st)
        xs, ys = chunk_tokens(pos)
        (_, st), g = jax.value_and_grad(forward_chunk, has_aux=True)(p, st, xs, ys, False, CUT)
        p, opt = adam_step(p, g, opt, lr)
        return p, opt, jax.tree.map(jax.lax.stop_gradient, st), pos + T

    # ---- DKP: explicit local updates ----
    def dkp_grads(p, psi, st, xs, ys, exact, qc="none", inter_exact=False):
        st = refresh(p, st)
        Fh = [p[pn("Vh", l)] if exact else psi[pn("h", l)].T for l in range(L)]   # (vocab, H) each
        Fw = [None] + [p[pn("W", l)] if inter_exact else psi[f"w{l}"].T for l in range(1, L)]  # (H, H)
        Fo = p["Vo"] if exact else psi["o"].T             # (vocab, A)

        def step(carry, inp):
            st, acc = carry
            x, y = inp
            nb = x.shape[0]
            xe = emb[x]
            hs = core(p, xe, st["h"])
            h = hs[-1]
            logits = readout(p, hs)
            if READ:
                q = (h @ p["Wq"].T).reshape(nb, NH, DK)
                a, o3 = read(p, st, q)
                o = o3.reshape(nb, A)
                logits = logits + o @ p["Vo"].T
            g = (jax.nn.softmax(logits) - jax.nn.one_hot(y, vocab)) / nb
            tops = [g @ Fh[l] for l in range(L)]
            top = tops[-1]
            new = {"c": g.sum(0), **{pn("Vh", l): g.T @ hs[l] for l in range(L)}}
            if READ:
                do = (g @ Fo).reshape(nb, NH, DK)                         # error at the read
                du = a * (jnp.einsum("bhd,bnhd->bhn", do, st["Vb"]) - (do * o3).sum(-1, keepdims=True))
                dq = jnp.einsum("bhn,bnhd->bhd", du, st["Kb"]) * SQ
                new["Wq"] = dq.reshape(nb, A).T @ h
                # one pass over the stored states for both weightings (attention a, score errors du)
                both = jnp.einsum("bmn,bnf->bmf", jnp.concatenate([a, du], 1), st["Hb"])
                abar = jnp.concatenate([both[:, :NH], jnp.einsum("bhn,bne->bhe", a, emb[st["Cb"]])], -1)
                hbar = both[:, NH:]
                new["Wv"] = jnp.einsum("bhd,bhf->hdf", do, abar).reshape(A, H + E)
                new["Wk"] = jnp.einsum("bhd,bhf->hdf", q * SQ, hbar).reshape(A, H)
                age, _ = ages_valid(st)
                new["age"] = jnp.zeros((NH, N)).at[:, age].add(du.sum(0))
                new["Vo"] = g.T @ o
                if qc != "none":                                          # read error -> core, same step
                    Fq = p["Wq"] if qc == "exact" else psi["q"].T         # (A, H)
                    top = top + dq.reshape(nb, A) @ Fq
            tops[-1] = top
            for l in reversed(range(L)):                                  # top-down, same step
                dh = tops[l] * (1 - hs[l] * hs[l])
                new.update({pn("W", l): dh.T @ (xe if l == 0 else hs[l - 1]),
                            pn("U", l): dh.T @ st["h"][l], pn("b", l): dh.sum(0)})
                if l > 0:
                    tops[l - 1] = tops[l - 1] + dh @ Fw[l]
            acc = jax.tree.map(lambda a_, n_: a_ + n_, acc, {**{kk: jnp.zeros_like(vv) for kk, vv in p.items()}, **new})
            return (write(p, st, h, y, hs), acc), None

        acc0 = jax.tree.map(jnp.zeros_like, p)
        (st, acc), _ = jax.lax.scan(step, (st, acc0), (xs, ys))
        return jax.tree.map(lambda a_: a_ / T, acc), st

    # ---- echo: DKP plus K steps of credit through time, every backward path through learned feedback ----
    @jax.custom_vjp
    def fb_lin_vjp(x, Wm, F):                                 # y = x W^T; the error goes back to x through F, not W
        return x @ Wm.T

    def fb_fwd(x, Wm, F):
        return x @ Wm.T, (x, F)

    def fb_bwd(res, dy):
        x, F = res
        return dy @ F, dy.T @ x, jnp.zeros_like(F)

    fb_lin_vjp.defvjp(fb_fwd, fb_bwd)

    def echo_loss(p, psi, st, xs, ys, K, exact_out, inter_exact, plain=False):
        sg = jax.lax.stop_gradient
        fb_lin = (lambda x_, W_, F_: x_ @ W_.T) if plain else fb_lin_vjp   # plain: ordinary autograd (for --check)
        Fh = [p[pn("Vh", l)] if exact_out else psi[pn("h", l)].T for l in range(L)]
        Fw = [None] + [p[pn("W", l)] if inter_exact else psi[f"w{l}"].T for l in range(1, L)]
        Fu = [p[pn("U", l)] if inter_exact else psi[f"u{l}"].T for l in range(L)]
        Fh, Fw, Fu = sg(Fh), sg(Fw), sg(Fu)

        Fq = sg(p["Wq"] if exact_out else psi["q"].T)
        Fo = sg(p["Vo"] if exact_out else psi["o"].T)

        M = st.get("M")

        def step(carry, inp):
            hprev, Wb = carry
            x, y, t = inp
            cut = t % K == 0                              # credit reaches back at most K steps
            hprev = jax.tree.map(lambda a_: jnp.where(cut, sg(a_), a_), hprev)
            hs, inp_ = [], emb[x]
            for l in range(L):
                pre = (inp_ @ p["W"].T if l == 0 else fb_lin(inp_, p[pn("W", l)], Fw[l]))
                inp_ = jnp.tanh(pre + fb_lin(hprev[l], p[pn("U", l)], Fu[l]) + p[pn("b", l)])
                hs.append(inp_)
            logits = sum(fb_lin(hs[l], p[pn("Vh", l)], Fh[l]) for l in range(L)) + p["c"]
            if HIP:
                h = hs[-1]
                hq = h if args.query_credit != "none" else sg(h)
                logits = logits + mem_read(p, M, Wb, t, h, hq, lambda z: fb_lin(z, p["Wq"], Fq),
                                           lambda z: fb_lin(z, p["Vo"], Fo))
                Wb = work_write(Wb, t, h, y)
            lp = jax.nn.log_softmax(logits)
            return (tuple(hs), Wb), -jnp.take_along_axis(lp, y[:, None], 1).mean()

        Wb0 = empty_work(xs.shape[1]) if HIP else None
        (hs, Wb), losses = jax.lax.scan(step, (st["h"], Wb0), (xs, ys, jnp.arange(T)))
        return losses.mean(), (hs, Wb)

    def echo_grads(p, psi, st, xs, ys, K, exact_out=False, inter_exact=False):
        (_, (hs, Wb)), g = jax.value_and_grad(echo_loss, has_aux=True)(p, psi, st, xs, ys, K, exact_out, inter_exact)
        new = {**st, "h": jax.tree.map(jax.lax.stop_gradient, hs)}
        if HIP:
            new["M"] = mem_flush(st["M"], Wb)
        return g, new

    @functools.partial(jax.jit, donate_argnums=(3,))      # update the store in place
    def train_dkp(p, opt, psi, st, pos, lr):
        xs, ys = chunk_tokens(pos)
        if args.echo:
            grads, st = echo_grads(p, psi, st, xs, ys, args.echo, args.feedback == "exact", args.inter_fb == "exact")
        else:
            grads, st = dkp_grads(p, psi, st, xs, ys, args.feedback == "exact", args.query_credit,
                                  args.inter_fb == "exact")
        old = p
        p, opt = adam_step(p, grads, opt, lr)
        partner = {"o": "Vo", "q": "Wq", **{pn("h", l): pn("Vh", l) for l in range(L)},
                   **{f"w{l}": pn("W", l) for l in range(1, L)},
                   **{f"u{l}": pn("U", l) for l in range(L if args.echo else 0)}}
        psi = {kk: psi[kk] + (p[v] - old[v]).T for kk, v in partner.items()}
        # decay each mirror pair (forward weight and its feedback) together; output pairs use --wd-out
        wd_out = args.wd if args.wd_out < 0 else args.wd_out
        wd_u = args.wd if args.wd_u < 0 else args.wd_u
        for kk, v in partner.items():
            rate = args.wd if kk[0] == "w" else (wd_u if kk[0] == "u" else wd_out)
            if rate and (kk != "q" or args.query_credit == "mirror"):
                keep = 1 - lr * rate
                p = {**p, v: p[v] * keep}
                psi = {**psi, kk: psi[kk] * keep}
        return p, opt, psi, st, pos + T

    # ---- evaluation: one stream, weights frozen, buffer keeps working (it is part of the model) ----
    @jax.jit
    def evaluate(p):
        idx = jnp.arange(held - 2000, len(stream))

        def step(st, i):
            x, y = data[i - 1][None], data[i][None]
            hs = core(p, emb[x], st["h"])
            h = hs[-1]
            logits = readout(p, hs)
            if READ:
                _, o = read(p, st, (h @ p["Wq"].T).reshape(1, NH, DK))
                logits = logits + o.reshape(1, A) @ p["Vo"].T
            if HIP:                                       # the store keeps writing: it remembers this document
                tt = (i - idx[0]) % T
                logits = logits + mem_read(p, st["M"], st["Wb"], tt, h, h, lambda z: z @ p["Wq"].T,
                                           lambda z: z @ p["Vo"].T)
            lp = jax.nn.log_softmax(logits)[0]
            st2 = write(p, st, h, y, hs)
            if HIP:
                Wb = work_write(st["Wb"], tt, h, y)
                M = jax.lax.cond(tt == T - 1, mem_flush, lambda M_, W_: M_, st["M"], Wb)
                st2 = {**st2, "M": M, "Wb": jax.lax.cond(tt == T - 1, lambda: empty_work(1), lambda: Wb)}
            return st2, (jnp.argmax(lp) == y[0], -lp[y[0]])

        st0 = empty_state(1)
        if HIP:
            st0 = {**st0, "Wb": empty_work(1)}
        _, (hit, nll) = jax.lax.scan(step, st0, idx)
        return hit[2000:].mean(), nll[2000:].mean() / math.log(2)

    st = empty_state(B)
    pos = starts

    if args.check and HIP:
        # memory path: DKP with exact feedback must equal plain autograd of the same forward (stored states = data)
        p_chk = {**params, **{pn("Vh", l): jax.random.normal(k[7], params[pn("Vh", l)].shape) * 0.1 for l in range(L)},
                 "Vo": jax.random.normal(k[6], params["Vo"].shape) * 0.1}
        s_chk = st
        for _ in range(3):                                # warm the store past --recall entries
            xs, ys = chunk_tokens(pos)
            _, s_chk = jax.jit(lambda p_, s_: echo_grads(p_, psi, s_, xs, ys, args.echo, True, True))(p_chk, s_chk)
            pos = pos + T
        print(f"[check] store holds {int(s_chk['M']['mn'])} entries per stream")
        xs, ys = chunk_tokens(pos)
        ref = jax.grad(lambda p_: echo_loss(p_, psi, s_chk, xs, ys, args.echo, True, True, plain=True)[0])(p_chk)
        mine, _ = jax.jit(lambda p_: echo_grads(p_, psi, s_chk, xs, ys, args.echo, True, True))(p_chk)
        ok = True
        for name in params:
            r, m = np.asarray(ref[name]).ravel(), np.asarray(mine[name]).ravel()
            rel = np.linalg.norm(r - m) / (np.linalg.norm(r) + 1e-30)
            ok &= rel < 1e-4 or np.linalg.norm(r) == 0
            print(f"[check hippo] {name:5s} |grad| {np.linalg.norm(r):.3e}  rel err {rel:.2e}")
        print("[check] PASS" if ok else "[check] FAIL")
        return

    if args.check and args.echo:
        # echo with K=1 must equal plain DKP, using the same (random, non-exact) feedback matrices
        xs, ys = chunk_tokens(pos)
        rp = jax.random.split(jax.random.PRNGKey(7), len(psi))
        psi_r = {kk: jax.random.normal(r_, v.shape) * 0.1 for (kk, v), r_ in zip(psi.items(), rp)}
        p_chk = {**params, **{pn("Vh", l): jax.random.normal(rp[l], params[pn("Vh", l)].shape) * 0.1 for l in range(L)}}
        ref, _ = jax.jit(lambda p_: dkp_grads(p_, psi_r, st, xs, ys, False, "none", False))(p_chk)
        mine, _ = jax.jit(lambda p_: echo_grads(p_, psi_r, st, xs, ys, 1))(p_chk)
        ok = True
        for name in params:
            r, m = np.asarray(ref[name]).ravel(), np.asarray(mine[name]).ravel()
            rel = np.linalg.norm(r - m) / (np.linalg.norm(r) + 1e-30)
            ok &= rel < 1e-4 or np.linalg.norm(r) == 0
            print(f"[check echo=1 vs dkp] {name:5s} |grad| {np.linalg.norm(r):.3e}  rel err {rel:.2e}")
        # and echo with exact feedback and K=T must equal full BPTT
        ref2 = jax.grad(lambda p_: forward_chunk(p_, st, xs, ys, False)[0])(p_chk)
        mine2, _ = jax.jit(lambda p_: echo_grads(p_, psi_r, st, xs, ys, T, True, True))(p_chk)
        for name in ["W", "U", "U1", "Vh"] if L > 1 else ["W", "U", "Vh"]:
            r, m = np.asarray(ref2[name]).ravel(), np.asarray(mine2[name]).ravel()
            rel = np.linalg.norm(r - m) / (np.linalg.norm(r) + 1e-30)
            ok &= rel < 1e-4
            print(f"[check echo=T exact vs bptt] {name:5s} rel err {rel:.2e}")
        print("[check] PASS" if ok else "[check] FAIL")
        return

    if args.check:
        # warm the buffer for a few chunks so every slot is valid and the age bias matters, then compare
        p_chk = {**params, "age": jax.random.normal(k[7], (NH, N)) * 0.3}
        s_chk = st
        for _ in range(3):
            xs, ys = chunk_tokens(pos)
            _, s_chk = jax.jit(lambda p_, s_, x_, y_: forward_chunk(p_, s_, x_, y_, True))(p_chk, s_chk, xs, ys)
            pos = pos + T
        xs, ys = chunk_tokens(pos)
        ref = jax.grad(lambda p_: forward_chunk(p_, s_chk, xs, ys, True)[0])(p_chk)
        mine, _ = jax.jit(lambda p_, s_: dkp_grads(p_, psi, s_, xs, ys, True, "exact" if QC else "none", True))(p_chk, s_chk)
        ok = True
        for name in params:
            r, m = np.asarray(ref[name]).ravel(), np.asarray(mine[name]).ravel()
            rel = np.linalg.norm(r - m) / (np.linalg.norm(r) + 1e-30)
            cos = float(r @ m / (np.linalg.norm(r) * np.linalg.norm(m) + 1e-30))
            ok &= rel < 1e-4
            print(f"[check] {name:5s} |grad| {np.linalg.norm(r):.3e}  rel err {rel:.2e}  cos {cos:+.6f}")
        print("[check] PASS" if ok else "[check] FAIL")
        return

    def run_chunk(lr_scale):
        nonlocal params, opt, psi, st, pos
        lr = jnp.float32(args.lr * lr_scale)
        if args.arm == "bptt":
            params, opt, st, pos = train_bptt(params, opt, st, pos, lr)
        else:
            params, opt, psi, st, pos = train_dkp(params, opt, psi, st, pos, lr)

    saved = (params, opt, psi, jax.tree.map(jnp.copy, st), pos)   # compile before the clock starts (st is donated)
    run_chunk(1.0)
    jax.block_until_ready(st["h"])
    jax.block_until_ready(evaluate(params))
    params, opt, psi, st, pos = saved

    n_params = sum(int(np.prod(v.shape)) for v in params.values())
    print(f"[hippo] {args.arm} layers {L} ifb {args.inter_fb} width {H} buffer {N if READ else 0} heads {NH}x{DK} batch {B} chunk {T} "
          f"trunc {args.trunc} echo {args.echo} hippo {S}x{KR} groups {args.topk_groups} zero {args.zero_init or '-'} cut {args.cut or '-'} qc {args.query_credit} lr {args.lr} wd {args.wd} wdo {args.wd_out} fb {args.feedback} params {n_params} seconds {args.seconds}", flush=True)
    every = args.eval_every or args.seconds
    train_time, tokens, next_eval = 0.0, 0, every
    budget = (lambda: tokens / args.tokens) if args.tokens else (lambda: train_time / args.seconds)
    if args.tokens:
        every = 10 ** 9
    while budget() < 1.0:
        t0 = time.perf_counter()
        for _ in range(10):
            frac = min(budget(), 1.0)
            run_chunk(0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            tokens += B * T
        jax.block_until_ready(st["h"])
        train_time += time.perf_counter() - t0
        if train_time >= next_eval or budget() >= 1.0:
            acc, bpc = evaluate(params)
            print(f"  t={train_time:6.0f}s tokens={tokens:9d} ({tokens / train_time:7.0f} tok/s) "
                  f"held-out acc {float(acc):.2%} bpc {float(bpc):.3f}", flush=True)
            next_eval += every


if __name__ == "__main__":
    main()
