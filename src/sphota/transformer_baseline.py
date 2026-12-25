"""Tiny character-level transformer baseline on the Sphota task, under the wall-clock protocol.

Trained the way transformers normally are (random minibatches of contexts, all positions at once,
AdamW, cosine decay), for a fixed training time on one thread. Every `eval_every` seconds the clock
pauses and it is scored on the same held-out tail as sphota.wallclock: accuracy and bits/char of
each held-out character given up to `ctx` preceding characters.

    .venv/bin/python -m sphota.transformer_baseline --seconds 1200
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sphota.main import data_stream


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab, d, heads, layers, ctx):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)
        self.register_buffer("mask", torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), 1))

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x, self.mask[:T, :T])
        return self.head(self.ln(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=1200)
    ap.add_argument("--eval-every", type=float, default=240)
    ap.add_argument("--eval-n", type=int, default=20000)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tokens", type=int, default=0, help="stop after this many tokens instead (clock ignored)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", choices=["shakespeare", "enwik8"], default="shakespeare")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    torch.manual_seed(args.seed)

    stream, vocab = data_stream(args.data)
    data = torch.from_numpy(stream.astype(np.int64)).to(dev)
    held = len(stream) - args.eval_n                      # same held-out tail as wallclock (window 32)
    train_end = held - 32
    model = TinyGPT(vocab, args.d, args.heads, args.layers, args.ctx).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_params = sum(p.numel() for p in model.parameters())

    def evaluate():
        model.eval()
        C, half = args.ctx, args.ctx // 2
        hits, nll, n = 0, 0.0, 0
        with torch.no_grad():
            # windows of ctx ending in the held-out tail; score each held-out char once, with >= half context
            for end in range(held + half, len(stream) + half, half):
                end = min(end, len(stream))
                start = max(end - C - 1, 0)
                seg = data[start:end]
                lg = model(seg[:-1].unsqueeze(0))[0]
                tgt = seg[1:]
                pos = torch.arange(start + 1, end, device=dev)
                keep = (pos >= max(held, end - half)) if end - half > held else (pos >= held)
                logp = torch.log_softmax(lg[keep].double(), 1)
                t = tgt[keep]
                hits += int((logp.argmax(1) == t).sum())
                nll += float(-logp[torch.arange(len(t), device=t.device), t].sum())
                n += len(t)
                if end == len(stream):
                    break
        model.train()
        return hits / n, nll / n / math.log(2), n

    print(f"[transformer] layers={args.layers} d={args.d} heads={args.heads} ctx={args.ctx} batch={args.batch} "
          f"params={n_params} seconds={args.seconds} device={dev}", flush=True)
    train_time, tokens, steps = 0.0, 0, 0
    next_eval = args.eval_every if not args.tokens else float("inf")
    budget = (lambda: tokens / args.tokens) if args.tokens else (lambda: train_time / args.seconds)
    while budget() < 1.0:
        t0 = time.perf_counter()
        for _ in range(10):
            frac = min(budget(), 1.0)
            for g in opt.param_groups:
                g["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            ix = torch.randint(0, train_end - args.ctx - 1, (args.batch,), device=dev)
            win = ix[:, None] + torch.arange(args.ctx + 1, device=dev)
            seq = data[win]
            x, y = seq[:, :-1], seq[:, 1:]
            loss = F.cross_entropy(model(x).reshape(-1, vocab), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
            tokens += args.batch * args.ctx
        sync()
        train_time += time.perf_counter() - t0
        if train_time >= next_eval or budget() >= 1.0:
            acc, bpc, n = evaluate()
            print(f"  t={train_time:6.0f}s steps={steps:6d} tokens={tokens:9d} held-out acc {acc:.2%} bpc {bpc:.3f} "
                  f"(n={n})", flush=True)
            next_eval += args.eval_every


if __name__ == "__main__":
    main()
