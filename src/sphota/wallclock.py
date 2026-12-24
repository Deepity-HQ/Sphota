"""Wall-clock-matched comparison: Deepity DKP vs PyTorch backprop with the same training time.

One method and depth per process, one CPU thread, batch size 1, online on Tiny Shakespeare
characters (fixed random embeddings of the last `window` characters in, next character out; the
same task as align_probe). The clock counts training only. Every `eval_every` seconds of training
it pauses and scores accuracy and bits/char on held-out text the model never trains on.

    uv run python -m sphota.wallclock --method bp --depth 4 --seconds 1200
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from sphota.align_probe import TorchNet
from sphota.main import char_stream, load_text


def build_dkp(in_dim, args, vocab):
    import deepity as pd
    from deepity.layer import Linear, TanH

    layers = [Linear(in_dim, args.width), TanH()]
    for _ in range(args.depth - 1):
        layers += [Linear(args.width, args.width), TanH()]
    layers.append(Linear(args.width, vocab))
    net = pd.FullPCN(*layers, batch_size=1, device="cpu")
    net.configure(learning_rate=args.lr, inference_rate=args.ir, feedback_rate=args.fl, lmbda=0.0,
                  optimizer="ADAMW", psi_optimizer=args.psi_opt, use_cross_entropy=True,
                  use_residual_connections=True, seed=args.seed,
                  **({"shared_feedback": True} if args.method == "shared" else {}),
                  **({"feedback_through_optimizer": True} if args.fto else {}))
    net.randomize_weights(args.seed, f"normal(0,{args.init_std})" if args.init_std > 0 else "normal")
    return net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["bp", "kp", "shared"], required=True,
                    help="bp = torch Adam backprop; kp = Deepity per-layer DKP; shared = Deepity shared feedback")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=1200)
    ap.add_argument("--eval-every", type=float, default=240)
    ap.add_argument("--eval-n", type=int, default=20000)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fl", type=float, default=1e-2, help="Deepity feedback rate")
    ap.add_argument("--psi-opt", choices=["SGD", "ADAMW"], default="SGD")
    ap.add_argument("--init-std", type=float, default=0.01, help="Deepity init sd (0 = its default)")
    ap.add_argument("--schedule", choices=["const", "cosine"], default="const",
                    help="cosine: learning and feedback rates fall from their start values to "
                         "--min-frac of them over the time budget")
    ap.add_argument("--min-frac", type=float, default=0.05)
    ap.add_argument("--ir", type=float, default=0.1, help="Deepity inference rate")
    ap.add_argument("--fto", action="store_true", help="Deepity feedback_through_optimizer")
    ap.add_argument("--steps", type=int, default=1, help="Deepity settling steps when training")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)

    stream, vocab, _ = char_stream(load_text())
    rng = np.random.default_rng(args.seed)
    emb = (rng.normal(size=(vocab, args.embed_dim)) / np.sqrt(args.embed_dim)).astype(np.float32)
    held = len(stream) - args.eval_n - args.window                 # held-out tail, never trained on
    train_end = held
    in_dim = args.window * args.embed_dim
    w = args.window

    def x_at(i):
        return emb[stream[i - w: i]].reshape(1, -1)

    ex = np.stack([x_at(i)[0] for i in range(held + w, held + w + args.eval_n)])
    ey = stream[held + w: held + w + args.eval_n].astype(np.int64)

    if args.method == "bp":
        torch.manual_seed(args.seed)
        net = TorchNet(in_dim, args.width, args.depth, vocab, residual=True)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)

        def step(x, tgt):
            opt.zero_grad()
            F.cross_entropy(net(torch.from_numpy(x)), torch.tensor([tgt])).backward()
            opt.step()

        def set_rate(f):
            for g in opt.param_groups:
                g["lr"] = args.lr * f

        def logits_all():
            with torch.no_grad():
                return net(torch.from_numpy(ex)).numpy()
    else:
        net = build_dkp(in_dim, args, vocab)
        y = np.zeros((1, vocab), dtype=np.float32)

        def step(x, tgt):
            y[:] = 0.0
            y[0, tgt] = 1.0
            net.train_step(x, y, inference_steps=args.steps)

        def set_rate(f):
            net.set_learning_rate(args.lr * f)
            net.set_feedback_rate(args.fl * f)

        def logits_all():
            return np.stack([net.predict(ex[j: j + 1], inference_steps=0).reshape(-1)
                             for j in range(len(ex))])

    def evaluate():
        lg = logits_all().astype(np.float64)
        lg -= lg.max(1, keepdims=True)
        logp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
        acc = float((lg.argmax(1) == ey).mean())
        bpc = float(-logp[np.arange(len(ey)), ey].mean() / math.log(2))
        return acc, bpc

    tag = f"{args.method} depth {args.depth} {args.schedule} lr {args.lr}" + (f" fl {args.fl}" if args.method != "bp" else "")
    print(f"[Wallclock] {tag} threads={os.environ.get('OMP_NUM_THREADS')} seconds={args.seconds}", flush=True)
    train_time, tokens, i = 0.0, 0, w
    next_eval = args.eval_every
    while train_time < args.seconds:
        if args.schedule == "cosine":
            c = 0.5 * (1 + math.cos(math.pi * min(train_time / args.seconds, 1.0)))
            set_rate(args.min_frac + (1 - args.min_frac) * c)
        t0 = time.perf_counter()
        for _ in range(500):                                       # time in chunks to keep overhead low
            step(x_at(i), int(stream[i]))
            i = i + 1 if i + 1 < train_end else w
        train_time += time.perf_counter() - t0
        tokens += 500
        if train_time >= next_eval or train_time >= args.seconds:
            acc, bpc = evaluate()
            print(f"  t={train_time:6.0f}s tokens={tokens:8d} ({tokens / train_time:5.0f} tok/s) "
                  f"held-out acc {acc:.2%} bpc {bpc:.3f}", flush=True)
            next_eval += args.eval_every


if __name__ == "__main__":
    main()
