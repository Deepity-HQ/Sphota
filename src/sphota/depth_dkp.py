"""Does DKP match backprop at depth once every layer uses Adam? A torch-only test.

Residual tanh nets (z_{k+1} = tanh(W_k z_k + b_k) + z_k on middle layers, linear output), online,
batch size 1, on the align_probe task. Arms, all with Adam on every W and b at --lr:

  bp       autograd
  perlayer DKP: hidden layer k gets delta_k = (Psi_k g) * tanh'(pre_k), with its own Psi_k trained by the
           direct Kolen-Pollack rule Psi_k -= fl * z_k g^T (g = softmax - target)
  shared   as perlayer, but every hidden layer reads the top hidden layer's Psi (Deepity's shared_feedback)

No weight transport: Psi starts random and only ever sees local activity and the output error.

    .venv/bin/python -m sphota.depth_dkp --depth 4 --arm shared
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sphota.main import char_stream, load_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--arm", choices=["bp", "perlayer", "shared"], required=True)
    ap.add_argument("--tokens", type=int, default=300000)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--fl", type=float, default=1e-3, help="Psi learning rate (SGD)")
    ap.add_argument("--psi-init", type=float, default=0.05)
    ap.add_argument("--eval-n", type=int, default=20000)
    ap.add_argument("--report-every", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    stream, vocab, _ = char_stream(load_text())
    rng = np.random.default_rng(args.seed)
    emb = (rng.normal(size=(vocab, args.embed_dim)) / np.sqrt(args.embed_dim)).astype(np.float32)
    w = args.window
    held = len(stream) - args.eval_n - w
    x_at = lambda i: torch.from_numpy(emb[stream[i - w: i]].reshape(-1))
    ex = torch.stack([x_at(i) for i in range(held + w, held + w + args.eval_n)])
    ey = torch.from_numpy(stream[held + w: held + w + args.eval_n].astype(np.int64))

    dims = [w * args.embed_dim] + [args.width] * args.depth
    hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
    out = nn.Linear(args.width, vocab)
    params = list(hidden.parameters()) + list(out.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    n_psi = 1 if args.arm == "shared" else args.depth
    psis = [torch.randn(args.width, vocab) * args.psi_init for _ in range(n_psi)]

    def forward(x, keep=False):
        h, pres, zs = x, [], []
        for k, lin in enumerate(hidden):
            pre = lin(h)
            h = torch.tanh(pre) + (h if k > 0 else 0.0)
            pres.append(pre)
            zs.append(h)
        return out(h), pres, zs

    def evaluate():
        with torch.no_grad():
            lg = forward(ex)[0].double()
        logp = torch.log_softmax(lg, 1)
        return float((lg.argmax(1) == ey).float().mean()), float(-logp[torch.arange(len(ey)), ey].mean() / math.log(2))

    print(f"[depth_dkp] arm={args.arm} depth={args.depth} lr={args.lr} fl={args.fl} tokens={args.tokens}", flush=True)
    t0 = time.time()
    line = []
    for k in range(args.tokens):
        i = w + k
        x, tgt = x_at(i), int(stream[i])
        opt.zero_grad()
        if args.arm == "bp":
            logits, _, _ = forward(x)
            F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt])).backward()
        else:
            with torch.no_grad():
                logits, pres, zs = forward(x)
                g = torch.softmax(logits, 0)
                g[tgt] -= 1.0
                top = zs[-1]
                out.weight.grad = torch.outer(g, top)
                out.bias.grad = g.clone()
                inp = x
                for j, lin in enumerate(hidden):
                    psi = psis[0] if args.arm == "shared" else psis[j]
                    delta = (psi @ g) * (1 - torch.tanh(pres[j]) ** 2)
                    lin.weight.grad = torch.outer(delta, inp)
                    lin.bias.grad = delta
                    inp = zs[j]
                if args.arm == "shared":
                    psis[0] -= args.fl * torch.outer(top, g)
                else:
                    for j in range(args.depth):
                        psis[j] -= args.fl * torch.outer(zs[j], g)
        opt.step()
        if (k + 1) % args.report_every == 0:
            acc, bpc = evaluate()
            line.append(f"{(k + 1) // 1000}k {acc:.2%}/{bpc:.3f}")
            print(f"  {line[-1]}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"RESULT {args.arm} depth {args.depth} lr {args.lr}: " + "  ".join(line))


if __name__ == "__main__":
    main()
