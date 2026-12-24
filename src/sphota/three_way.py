"""Where does 1-layer DKP lose to backprop? Deepity vs torch re-implementations from the same init.

All arms start from Deepity's own initial weights (W, b, Psi copied into torch) and train online,
batch size 1, on the align_probe task (fixed random embeddings of the last `window` characters in,
next character out). Arms:

  bp      torch autograd, Adam on every layer
  mimic   torch copy of what Deepity's code does (as read from FullPCLayerT.cpp): the output layer
          takes Adam at --lr; the hidden W takes a plain SGD step at the feedback rate fl along
          (Psi g) * tanh'; the hidden bias is untouched; Psi takes SGD at fl along -h g^T (Kolen-Pollack)
  dkpadam same Psi feedback signal, but every layer (hidden W and b too) uses Adam at --lr
  deepity Deepity FullPCN (ADAMW output, SGD Psi), 1 settling step, cross-entropy

First checks one step: Deepity's weight change vs mimic's from the same state. Then trains every arm
for --tokens and scores held-out accuracy and bits/char.

    .venv/bin/python -m sphota.three_way
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from sphota.main import char_stream, load_text


def build_deepity(in_dim, args, vocab):
    import deepity as pd
    from deepity.layer import Linear, TanH

    net = pd.FullPCN(Linear(in_dim, args.width), TanH(), Linear(args.width, vocab),
                     batch_size=1, device="cpu")
    net.configure(learning_rate=args.lr, inference_rate=args.ir, feedback_rate=args.fl, lmbda=0.0,
                  optimizer="ADAMW", psi_optimizer="SGD", use_cross_entropy=True, seed=args.seed,
                  **({"feedback_through_optimizer": True} if args.fto else {}))
    net.randomize_weights(args.seed, "normal")
    return net


class Arm:
    """1-hidden-layer tanh net in torch, initialised from Deepity's weights."""

    def __init__(self, net, rule, args):
        L = net.layers
        t = lambda a: torch.tensor(np.array(a), dtype=torch.float32)
        self.W0, self.b0 = t(L[0].weights).requires_grad_(), t(L[0].biases).requires_grad_()
        self.W1, self.b1 = t(L[1].weights).requires_grad_(), t(L[1].biases).requires_grad_()
        self.psi = t(L[1].psi)                                    # (width, vocab)
        self.rule, self.fl = rule, args.fl
        if rule == "mimic":
            self.opt = torch.optim.Adam([self.W1, self.b1], lr=args.lr)
        else:
            self.opt = torch.optim.Adam([self.W0, self.b0, self.W1, self.b1], lr=args.lr)

    def logits(self, x):
        with torch.no_grad():
            return torch.tanh(x @ self.W0.T + self.b0) @ self.W1.T + self.b1

    def step(self, x, tgt):
        pre = self.W0 @ x + self.b0
        h = torch.tanh(pre)
        out = self.W1 @ h + self.b1
        loss = F.cross_entropy(out.unsqueeze(0), torch.tensor([tgt]))
        self.opt.zero_grad()
        if self.rule == "bp":
            loss.backward()
            self.opt.step()
            return
        g = (torch.softmax(out.detach(), 0) - F.one_hot(torch.tensor(tgt), out.numel())).float()
        hd = h.detach()
        delta = (self.psi @ g) * (1 - hd ** 2)                     # Psi feedback to the hidden layer
        # output layer: its true gradient (local to it)
        self.W1.grad = torch.outer(g, hd)
        self.b1.grad = g.clone()
        if self.rule == "mimic":
            self.opt.step()
            with torch.no_grad():
                self.W0 -= self.fl * torch.outer(delta, x)
        else:
            self.W0.grad = torch.outer(delta, x)
            self.b0.grad = delta
            self.opt.step()
        self.psi -= self.fl * torch.outer(hd, g)                  # Kolen-Pollack: mirrors W1's update


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=300000)
    ap.add_argument("--arms", default="bp,mimic,dkpadam,deepity")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate")
    ap.add_argument("--fl", type=float, default=1e-3, help="Deepity feedback rate")
    ap.add_argument("--ir", type=float, default=0.1, help="Deepity inference rate")
    ap.add_argument("--fto", action="store_true", help="Deepity feedback_through_optimizer")
    ap.add_argument("--steps", type=int, default=1, help="Deepity settling steps when training")
    ap.add_argument("--eval-n", type=int, default=20000)
    ap.add_argument("--report-every", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)

    stream, vocab, _ = char_stream(load_text())
    rng = np.random.default_rng(args.seed)
    emb = (rng.normal(size=(vocab, args.embed_dim)) / np.sqrt(args.embed_dim)).astype(np.float32)
    w = args.window
    in_dim = w * args.embed_dim
    held = len(stream) - args.eval_n - w
    x_at = lambda i: emb[stream[i - w: i]].reshape(-1)
    ex = np.stack([x_at(i) for i in range(held + w, held + w + args.eval_n)])
    ey = stream[held + w: held + w + args.eval_n].astype(np.int64)

    # ---- one-step check: does mimic reproduce Deepity's update?
    net = build_deepity(in_dim, args, vocab)
    arm = Arm(net, "mimic", args)
    x, tgt = x_at(w), int(stream[w])
    y = np.zeros((1, vocab), dtype=np.float32)
    y[0, tgt] = 1
    before = [np.array(l.weights).copy() for l in net.layers[:2]] + [np.array(net.layers[0].biases).copy(),
                                                                       np.array(net.layers[1].psi).copy()]
    net.train_step(x[None], y, inference_steps=1)
    after = [np.array(l.weights) for l in net.layers[:2]] + [np.array(net.layers[0].biases),
                                                             np.array(net.layers[1].psi)]
    a_before = [arm.W0.detach().clone(), arm.W1.detach().clone(), arm.b0.detach().clone(), arm.psi.clone()]
    arm.step(torch.from_numpy(x), tgt)
    a_after = [arm.W0.detach(), arm.W1.detach(), arm.b0.detach(), arm.psi]
    print("[one-step check] Deepity change vs mimic change (cos, |deepity|/|mimic|):")
    for name, b, a, tb, ta in zip(["W_hidden", "W_out", "b_hidden", "Psi"], before, after, a_before, a_after):
        d1, d2 = (a - b).ravel(), (ta - tb).numpy().ravel()
        n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
        c = float(d1 @ d2 / (n1 * n2)) if n1 > 0 and n2 > 0 else float("nan")
        print(f"  {name:9s} cos {c:+.4f}  norms {n1:.3e} / {n2:.3e}")

    # ---- training
    def evaluate(logit_fn):
        lg = logit_fn().astype(np.float64)
        lg -= lg.max(1, keepdims=True)
        logp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
        return float((lg.argmax(1) == ey).mean()), float(-logp[np.arange(len(ey)), ey].mean() / math.log(2))

    print(f"[train] window={w} width={args.width} lr={args.lr} fl={args.fl} tokens={args.tokens}", flush=True)
    for name in args.arms.split(","):
        net = build_deepity(in_dim, args, vocab)
        t0 = time.time()
        if name == "deepity":
            step = lambda x, tgt: (y.fill(0), y.__setitem__((0, tgt), 1), net.train_step(x[None], y, inference_steps=args.steps))
            logit_fn = lambda: np.stack([net.predict(ex[j: j + 1], inference_steps=0).reshape(-1) for j in range(len(ex))])
        else:
            arm = Arm(net, name, args)
            step = lambda x, tgt: arm.step(torch.from_numpy(x), tgt)
            logit_fn = lambda: arm.logits(torch.from_numpy(ex)).numpy()
        line = []
        for k in range(args.tokens):
            i = w + k
            step(x_at(i), int(stream[i]))
            if (k + 1) % args.report_every == 0:
                acc, bpc = evaluate(logit_fn)
                line.append(f"{(k + 1) // 1000}k {acc:.2%}/{bpc:.3f}")
        print(f"  {name:8s} " + "  ".join(line) + f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
