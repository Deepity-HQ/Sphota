"""Recurrent DKP vs backprop-through-time, plus a hippocampus-like memory. Torch, wall-clock protocol.

A tanh RNN reads one character at a time (fixed random embedding of the last `window` characters):
    h_t = tanh(W x_t + U h_{t-1} + b),   logits_t = V h_t + c
Arms (Adam on every weight at --lr):
  tbptt  backprop through time, truncated: the state runs on, and every `chunk` tokens the loss of the
         chunk is backpropagated through the chunk (standard online RNN training)
  dkp    no backprop through time or layers (local updates summed over each `chunk`, one optimizer
         step per chunk, the same schedule as tbptt): every token, the output error g_t = softmax - target reaches
         the recurrent layer through a learned feedback matrix Psi (delta_t = (Psi g_t) * tanh'), and
         W, U, b update from purely local quantities: delta_t x_t^T, delta_t h_{t-1}^T. U is updated
         like a layer whose input is the previous state (the temporal neighbour), so there is no
         unrolling. Psi learns by the Kolen-Pollack rule Psi -= fl * h_t g_t^T.
Memory (--memory, any arm): a hippocampus-like episodic store. After each character it stores the
pair (key = normalised h before the character, value = the character), one shot, no training. To
predict, it retrieves the `knn` stored keys most similar to the current state and turns their values
into a distribution (softmax of similarity / temp), mixed with the network's by an online gate.

    .venv/bin/python -m sphota.recurrent --arm dkp --seconds 1200
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from sphota.main import char_stream, load_text


class Memory:
    """Fixed-capacity ring buffer of (key, next char); exact top-k retrieval by dot product."""

    def __init__(self, cap, dim, vocab, knn, temp):
        self.K = torch.zeros(cap, dim)
        self.V = torch.zeros(cap, dtype=torch.long)
        self.cap, self.n, self.ptr, self.vocab, self.knn, self.temp = cap, 0, 0, vocab, knn, temp

    def write(self, key, val):
        self.K[self.ptr] = key
        self.V[self.ptr] = val
        self.ptr = (self.ptr + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def read(self, key):
        if self.n < self.knn:
            return None
        sims = self.K[: self.n] @ key
        top, idx = sims.topk(self.knn)
        w = torch.softmax(top / self.temp, 0)
        return torch.zeros(self.vocab).index_add_(0, self.V[: self.n][idx], w)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["tbptt", "dkp"], required=True)
    ap.add_argument("--seconds", type=float, default=1200)
    ap.add_argument("--eval-every", type=float, default=240)
    ap.add_argument("--eval-n", type=int, default=20000)
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=32, help="tokens per optimizer step (and tbptt window)")
    ap.add_argument("--trunc", type=int, default=0,
                    help="tbptt: cut the gradient through time every this many steps (0 = the whole chunk)")
    ap.add_argument("--feedback", choices=["psi", "exact"], default="psi",
                    help="dkp: learned Psi, or the output weights transposed (weight transport, for diagnosis)")
    ap.add_argument("--tokens", type=int, default=0,
                    help="stop after this many tokens and evaluate at each quarter (overrides --seconds)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fl", type=float, default=1e-3)
    ap.add_argument("--psi-init", type=float, default=0.05)
    ap.add_argument("--memory", type=int, default=0, help="episodic memory capacity (0 = off)")
    ap.add_argument("--knn", type=int, default=32)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    stream, vocab, _ = char_stream(load_text())
    rng = np.random.default_rng(args.seed)
    emb = torch.from_numpy((rng.normal(size=(vocab, args.embed_dim)) / np.sqrt(args.embed_dim)).astype(np.float32))
    data = torch.from_numpy(stream.astype(np.int64))
    w, H = args.window, args.width
    held = len(stream) - args.eval_n                      # same held-out tail as wallclock
    train_end = held - 32
    in_dim = w * args.embed_dim

    W = (torch.randn(H, in_dim) / math.sqrt(in_dim)).requires_grad_()
    U = (torch.randn(H, H) * (0.9 / math.sqrt(H))).requires_grad_()
    b = torch.zeros(H, requires_grad=True)
    Vo = (torch.randn(vocab, H) / math.sqrt(H)).requires_grad_()
    c = torch.zeros(vocab, requires_grad=True)
    params = [W, U, b, Vo, c]
    opt = torch.optim.Adam(params, lr=args.lr)
    psi = torch.randn(H, vocab) * args.psi_init
    mem = Memory(args.memory, H, vocab, args.knn, args.temp) if args.memory else None
    gate = torch.zeros(3)                                  # online logistic gate: [bias, net conf, mem conf]

    def x_at(i):
        return emb[data[i - w: i]].reshape(-1)

    def mix(p_net, key):
        """Returns (final distribution, memory distribution or None, gate features)."""
        if mem is None:
            return p_net, None, None
        p_mem = mem.read(key)
        if p_mem is None:
            return p_net, None, None
        f = torch.tensor([1.0, float(p_net.max()), float(p_mem.max())])
        lam = torch.sigmoid(gate @ f)
        return (1 - lam) * p_net + lam * p_mem + 1e-9, p_mem, (f, lam)

    def gate_update(p_net, p_mem, gf, tgt):
        nonlocal gate
        f, lam = gf
        p = (1 - lam) * p_net[tgt] + lam * p_mem[tgt] + 1e-9
        # gradient of -log p wrt the gate logit
        gate -= 0.01 * (-(p_mem[tgt] - p_net[tgt]) * lam * (1 - lam) / p) * f

    def evaluate(h0):
        """Weights frozen and the memory read-only, so no held-out character is ever stored."""
        hits, nll = 0, 0.0
        h = h0.clone()
        with torch.no_grad():
            for i in range(held - 2000, len(stream)):     # 2000 warm-up chars, then score the tail
                h = torch.tanh(W @ x_at(i) + U @ h + b)
                p_net = torch.softmax(Vo @ h + c, 0)
                p, p_mem, gf = mix(p_net, F.normalize(h, dim=0))
                tgt = int(data[i])
                if i >= held:
                    hits += int(p.argmax() == tgt)
                    nll += -math.log(float(p[tgt]))
        return hits / args.eval_n, nll / args.eval_n / math.log(2)

    tag = (f"{args.arm} width {H} window {w} lr {args.lr} trunc {args.trunc} feedback {args.feedback} "
           f"tokens {args.tokens}") + (f" memory {args.memory}" if mem else "")
    print(f"[recurrent] {tag} seconds={args.seconds}", flush=True)
    h = torch.zeros(H)
    i, tokens, train_time = w, 0, 0.0
    next_eval = args.eval_every
    q = args.tokens // 4
    next_tok = q
    while (train_time < args.seconds) if not args.tokens else (tokens < args.tokens):
        t0 = time.perf_counter()
        frac = min(tokens / args.tokens if args.tokens else train_time / args.seconds, 1.0)
        sched = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac))
        for g_ in opt.param_groups:
            g_["lr"] = args.lr * sched
        if args.arm == "tbptt":
            h = h.detach()
            loss = 0.0
            for s_ in range(args.chunk):
                if args.trunc and s_ % args.trunc == 0:
                    h = h.detach()
                h = torch.tanh(W @ x_at(i) + U @ h + b)
                logits = Vo @ h + c
                tgt = int(data[i])
                loss = loss + F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt]))
                if mem is not None:
                    with torch.no_grad():
                        key = F.normalize(h.detach(), dim=0)
                        p_net = torch.softmax(logits.detach(), 0)
                        _, p_mem, gf = mix(p_net, key)
                        if p_mem is not None:
                            gate_update(p_net, p_mem, gf, tgt)
                        mem.write(key, tgt)
                i = i + 1 if i + 1 < train_end else w
            opt.zero_grad()
            (loss / args.chunk).backward()
            opt.step()
            tokens += args.chunk
        else:
            with torch.no_grad():
                acc_g = [torch.zeros_like(p_) for p_ in params]
                for _ in range(args.chunk):
                    x = x_at(i)
                    h_prev = h
                    pre = W @ x + U @ h_prev + b
                    h = torch.tanh(pre)
                    logits = Vo @ h + c
                    tgt = int(data[i])
                    p_net = torch.softmax(logits, 0)
                    g = p_net.clone()
                    g[tgt] -= 1.0
                    fb = Vo.T if args.feedback == "exact" else psi
                    delta = (fb @ g) * (1 - h * h)
                    for buf, gr in zip(acc_g, (torch.outer(delta, x), torch.outer(delta, h_prev), delta,
                                               torch.outer(g, h), g)):
                        buf += gr
                    psi -= args.fl * sched * torch.outer(h, g)
                    if mem is not None:
                        key = F.normalize(h, dim=0)
                        _, p_mem, gf = mix(p_net, key)
                        if p_mem is not None:
                            gate_update(p_net, p_mem, gf, tgt)
                        mem.write(key, tgt)
                    i = i + 1 if i + 1 < train_end else w
                for p_, buf in zip(params, acc_g):           # one optimizer step per chunk, like tbptt
                    p_.grad = buf / args.chunk
                opt.step()
            tokens += args.chunk
        train_time += time.perf_counter() - t0
        due = (tokens >= next_tok) if args.tokens else (train_time >= next_eval or train_time >= args.seconds)
        if due:
            next_tok += q
            acc, bpc = evaluate(torch.zeros(H))
            gl = f" gate {torch.sigmoid(gate @ torch.tensor([1.0, 0.5, 0.5])):.2f}" if mem else ""
            print(f"  t={train_time:6.0f}s tokens={tokens:8d} ({tokens / train_time:5.0f} tok/s) "
                  f"held-out acc {acc:.2%} bpc {bpc:.3f}{gl}", flush=True)
            next_eval += args.eval_every


if __name__ == "__main__":
    main()
