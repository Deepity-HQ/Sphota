"""Why does deep DKP fall behind backprop? A small, local probe.

Trains a DKP network online on Tiny Shakespeare characters (fixed random embeddings of the last
`window` characters in, next character out, batch size 1, one pass) and, every `check_every` tokens,
compares what each hidden layer is taught with what backprop would teach it:

  signal cos   cos(Psi_k e, dL/dz_k): the error DKP delivers to hidden layer k (its feedback weights
               Psi_k times the output error e = softmax(out) - target) vs the true backprop error
               at that layer's output
  update cos   cos(dW_k, -dL/dW_k): the weight change Deepity actually applied in train_step vs the
               true negative gradient of the cross-entropy loss

Both use the network's weights just before the step, rebuilt in torch with Deepity's forward pass
(z_{k+1} = tanh(W_k z_k + b_k), linear output, plus z_k on residual layers), which is checked
against pcn.predict() at the start. A torch backprop network of the same shape trains alongside for
the accuracy reference.

    uv run python -m sphota.align_probe --depths 1,2,4,8
"""

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sphota.main import char_stream, load_text


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a.ravel() @ b.ravel() / (na * nb)) if na > 0 and nb > 0 else float("nan")


def build_dkp(in_dim: int, width: int, depth: int, vocab: int, args):
    import deepity as pd
    from deepity.layer import Linear, TanH

    layers = [Linear(in_dim, width), TanH()]
    for _ in range(depth - 1):
        layers += [Linear(width, width), TanH()]
    layers.append(Linear(width, vocab))
    common = dict(learning_rate=args.lr, inference_rate=0.1, feedback_rate=args.fl, lmbda=0.0,
                  optimizer=args.dkp_opt, psi_optimizer=args.dkp_psi_opt, use_cross_entropy=True)
    if args.residual:
        if args.psi_rule != "kp":
            raise SystemExit("--psi-rule dfp is a DKPPCN option; it has no residual connections")
        net = pd.FullPCN(*layers, batch_size=1, device="cpu")
        net.configure(**common, use_residual_connections=True, seed=args.seed,
                      **({"shared_feedback": True} if args.shared_feedback else {}))
    else:
        net = pd.DKPPCN(*layers, batch_size=1, device="cpu")
        extra = {"psi_rule": args.psi_rule} if args.psi_rule != "kp" else {}
        if args.orth_rate > 0:
            extra.update(orth_rate=args.orth_rate, orth_every=args.orth_every)
        net.configure(**common, **extra)
    # init_std 0 = each layer's own default init (Deepity's fan-scaled normal) instead of a tiny one
    net.randomize_weights(args.seed, f"normal(0,{args.init_std})" if args.init_std > 0 else "normal")
    if args.orth_init > 0:
        net.orthogonalize_weights(args.seed, args.orth_init)   # also puts a DFP Psi back on the chain
    elif args.psi_rule != "kp":
        net.set_psi_rule(args.psi_rule)          # put Psi on the chain for the re-drawn weights
    return net


class TorchNet(nn.Module):
    """Same shape as the DKP net: tanh hidden layers, linear output, optional residual middles."""

    def __init__(self, in_dim: int, width: int, depth: int, vocab: int, residual: bool):
        super().__init__()
        dims = [in_dim] + [width] * depth
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(width, vocab)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for k, lin in enumerate(self.hidden):
            new = torch.tanh(lin(h))
            h = new + h if self.residual and k > 0 else new
        return self.out(h)


def psi_of(net, k: int, n_hidden: int, args) -> np.ndarray:
    """The feedback matrix hidden layer k (0-based) actually uses."""
    return np.array(net.layers[(n_hidden if args.shared_feedback else k + 1)].psi)


def deepity_forward(net, x: np.ndarray):
    """Rebuild the DKP net's forward pass in torch from its current weights.
    Returns (logits, hidden states z_1..z_L with grads retained, weight tensors W_0..W_L)."""
    lay = net.layers[:-1]                                   # the last layer is the output state (no W)
    Ws = [torch.tensor(np.array(l.weights), requires_grad=True) for l in lay]
    bs = [torch.tensor(np.array(l.biases)) for l in lay]
    res = [bool(getattr(l, "residual", False)) for l in lay]
    z = torch.tensor(x[0])
    zs = []
    for k, (W, b) in enumerate(zip(Ws, bs)):
        pre = W @ z + b
        if k == len(Ws) - 1:
            z = pre
        else:
            z = torch.tanh(pre) + (z if res[k] else 0.0)
            z.retain_grad()
            zs.append(z)
    return z, zs, Ws


def run(depth: int, stream: np.ndarray, emb: np.ndarray, args) -> dict:
    vocab, edim = emb.shape
    in_dim = args.window * edim
    net = build_dkp(in_dim, args.width, depth, vocab, args)
    torch.manual_seed(args.seed)
    bp = TorchNet(in_dim, args.width, depth, vocab, args.residual)
    opt = torch.optim.Adam(bp.parameters(), lr=args.bp_lr)
    y = np.zeros((1, vocab), dtype=np.float32)

    # sanity check: the torch rebuild must match Deepity's own prediction
    x0 = emb[stream[: args.window]].reshape(1, -1).astype(np.float32)
    ref = net.predict(x0, inference_steps=0).reshape(-1)
    mine, _, _ = deepity_forward(net, x0)
    assert np.allclose(mine.detach().numpy(), ref, atol=1e-4), "torch rebuild does not match deepity"

    hit_dkp = hit_bp = 0
    win_dkp, win_bp = [], []
    rows = []
    t0 = time.time()
    for i in range(args.window, args.window + args.tokens):
        x = emb[stream[i - args.window: i]].reshape(1, -1).astype(np.float32)
        tgt = int(stream[i])

        # backprop reference
        logits_bp = bp(torch.from_numpy(x))
        hit_bp += int(logits_bp.argmax().item() == tgt)
        opt.zero_grad()
        F.cross_entropy(logits_bp, torch.tensor([tgt])).backward()
        opt.step()

        # DKP: predict, (sometimes) measure alignment, train
        step = i - args.window
        check = step >= args.check_every and step % args.check_every < args.checks_avg
        if check:
            logits, zs, Ws = deepity_forward(net, x)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt]))
            loss.backward()
            e = (torch.softmax(logits.detach(), 0).numpy() - (np.arange(vocab) == tgt)).astype(np.float32)
            before = [W.detach().numpy().copy() for W in Ws]
            pred = int(logits.argmax().item())
        else:
            pred = int(np.argmax(net.predict(x, inference_steps=0)))
        hit_dkp += int(pred == tgt)
        y[:] = 0.0
        y[0, tgt] = 1.0
        net.train_step(x, y, inference_steps=1)

        if check:
            after = [np.array(l.weights) for l in net.layers[:-1]]
            upd = [cos(a - b, -W.grad.numpy()) for a, b, W in zip(after, before, Ws)]
            # hidden layer k (1..L) is net.layers[k]; its Psi maps the output error to its state
            sig = [cos(psi_of(net, k, len(zs), args) @ e, zs[k].grad.numpy()) for k in range(len(zs))]
            rows.append((step // args.check_every * args.check_every, sig, upd))

        if (i - args.window + 1) % args.check_every == 0:
            win_dkp.append(hit_dkp)
            win_bp.append(hit_bp)
    secs = time.time() - t0

    # Oracle: the best any fixed feedback matrix could do at the end of training. Freeze the net, collect
    # (output error e, true error dL/dz_k) on the next oracle_n tokens, fit Psi*_k by least squares on
    # two thirds and score cosine on the held-out third, next to the learned Psi_k on the same tokens.
    E, D = [], []
    start = args.window + args.tokens
    for i in range(start, start + args.oracle_n):
        x = emb[stream[i - args.window: i]].reshape(1, -1).astype(np.float32)
        tgt = int(stream[i])
        logits, zs, _ = deepity_forward(net, x)
        F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt])).backward()
        E.append(torch.softmax(logits.detach(), 0).numpy() - (np.arange(vocab) == tgt))
        D.append([z.grad.numpy().copy() for z in zs])
    E = np.array(E)
    cut = 2 * len(E) // 3
    oracle = []
    w_out_t = np.array(net.layers[-2].weights).T                            # (width, vocab)
    for k in range(len(D[0])):
        Dk = np.array([d[k] for d in D])
        P, *_ = np.linalg.lstsq(E[:cut], Dk[:cut], rcond=None)          # Dk ~ E @ P, P = Psi*^T
        psi = psi_of(net, k, len(D[0]), args)
        fit = np.mean([cos(e @ P, d) for e, d in zip(E[cut:], Dk[cut:])])
        learned = np.mean([cos(psi @ e, d) for e, d in zip(E[cut:], Dk[cut:])])
        shared = np.mean([cos(w_out_t @ e, d) for e, d in zip(E[cut:], Dk[cut:])]) \
            if Dk.shape[1] == w_out_t.shape[0] else float("nan")
        oracle.append((learned, fit, shared))
    # average the consecutive measurements of each check
    by = {}
    for t, sig, upd in rows:
        by.setdefault(t, []).append((sig, upd))
    rows = [(t, np.nanmean([s for s, _ in v], axis=0), np.nanmean([u for _, u in v], axis=0))
            for t, v in sorted(by.items())]
    return dict(depth=depth, rows=rows, acc_dkp=hit_dkp / args.tokens, acc_bp=hit_bp / args.tokens,
                last_dkp=(win_dkp[-1] - (win_dkp[-3] if len(win_dkp) > 2 else 0)) /
                         (min(2, len(win_dkp)) * args.check_every),
                last_bp=(win_bp[-1] - (win_bp[-3] if len(win_bp) > 2 else 0)) /
                        (min(2, len(win_bp)) * args.check_every),
                secs=secs, oracle=oracle)


def run_rule(depth: int, stream: np.ndarray, emb: np.ndarray, rule: str, args) -> float:
    """Online SGD with a chosen error signal, same shape/init/lr as the DKP net. Returns accuracy.
    bp: exact backprop. shared: direct feedback where every hidden layer receives W_out^T e (exact
    for the last hidden layer; for lower ones it skips the Jacobian of the layers in between)."""
    vocab, edim = emb.shape
    g = torch.Generator().manual_seed(args.seed)
    dims = [args.window * edim] + [args.width] * depth
    Ws = [torch.randn(b, a, generator=g) * args.init_std for a, b in zip(dims[:-1], dims[1:])]
    bs = [torch.zeros(b) for b in dims[1:]]
    Wo, bo = torch.randn(vocab, args.width, generator=g) * args.init_std, torch.zeros(vocab)
    params = Ws + bs + [Wo, bo]
    for p in params:
        p.requires_grad_(True)
    hits = 0
    lr = args.rule_lr or args.lr
    opt = torch.optim.Adam(params, lr=lr) if args.rule_opt == "adam" else torch.optim.SGD(params, lr=lr)
    for i in range(args.window, args.window + args.tokens):
        x = torch.from_numpy(emb[stream[i - args.window: i]].reshape(-1))
        tgt = int(stream[i])
        zs, pres, z = [x], [], x
        for k, (W, b) in enumerate(zip(Ws, bs)):
            pre = W @ z + b
            z = torch.tanh(pre) + (z if args.residual and k > 0 else 0.0)
            pres.append(pre)
            zs.append(z)
        logits = Wo @ z + bo
        hits += int(logits.argmax().item() == tgt)
        if rule == "bp":
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([tgt]))
            grads = torch.autograd.grad(loss, params)
        else:
            with torch.no_grad():
                e = torch.softmax(logits, 0)
                e[tgt] -= 1.0
                delta = Wo.T @ e                                  # one shared feedback signal
                locs = [delta * (1.0 - torch.tanh(pres[k]) ** 2) for k in range(depth)]
                grads = ([torch.outer(locs[k], zs[k]) for k in range(depth)] + locs +
                         [torch.outer(e, zs[-1]), e])
        for p, gr in zip(params, grads):
            p.grad = gr.detach()
        opt.step()
    return hits / args.tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depths", default="1,2,4,8")
    ap.add_argument("--tokens", type=int, default=60000)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3, help="DKP forward-weight learning rate (SGD)")
    ap.add_argument("--fl", type=float, default=1e-3, help="DKP feedback-weight learning rate (SGD)")
    ap.add_argument("--bp-lr", type=float, default=1e-4, help="backprop reference learning rate (Adam)")
    ap.add_argument("--init-std", type=float, default=0.01)
    ap.add_argument("--residual", action="store_true", help="FullPCN with residual middle layers")
    ap.add_argument("--check-every", type=int, default=5000)
    ap.add_argument("--checks-avg", type=int, default=20,
                    help="alignment is averaged over this many consecutive tokens at each check")
    ap.add_argument("--oracle-n", type=int, default=6000,
                    help="tokens used at the end to fit and score the best fixed feedback matrix")
    ap.add_argument("--rules", default="",
                    help="also train torch nets with these update rules (SGD, same lr/init): "
                         "bp (exact backprop), shared (every hidden layer gets W_out^T e)")
    ap.add_argument("--rule-lr", type=float, default=0.0, help="SGD lr for --rules (default: --lr)")
    ap.add_argument("--rule-opt", choices=["sgd", "adam"], default="sgd", help="optimizer for --rules")
    ap.add_argument("--dkp-opt", choices=["SGD", "ADAMW"], default="SGD", help="Deepity optimizer for W")
    ap.add_argument("--dkp-psi-opt", choices=["SGD", "ADAMW"], default="SGD", help="Deepity optimizer for Psi")
    ap.add_argument("--psi-rule", choices=["kp", "dfp"], default="kp",
                    help="DKPPCN feedback learning: Kolen-Pollack, or direct feedback propagation (DFP)")
    ap.add_argument("--orth-init", type=float, default=0.0, help="orthogonal init with this gain (0 = off)")
    ap.add_argument("--orth-rate", type=float, default=0.0, help="orthogonality-loss step size (0 = off)")
    ap.add_argument("--orth-every", type=int, default=10)
    ap.add_argument("--shared-feedback", action="store_true",
                    help="FullPCN (needs --residual): every hidden layer uses the top hidden layer's Psi")
    ap.add_argument("--skip-dkp", action="store_true", help="only run the --rules nets")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    stream, vocab, _ = char_stream(load_text())
    rng = np.random.default_rng(args.seed)
    emb = (rng.normal(size=(vocab, args.embed_dim)) / np.sqrt(args.embed_dim)).astype(np.float32)

    print(f"[Probe] window={args.window} embed={args.embed_dim} width={args.width} lr={args.lr} fl={args.fl} "
          f"dkp_opt={args.dkp_opt}/{args.dkp_psi_opt} psi_rule={args.psi_rule} orth_init={args.orth_init} orth_rate={args.orth_rate} shared={args.shared_feedback} "
          f"bp_lr={args.bp_lr} residual={args.residual} tokens={args.tokens}")
    rules = [r for r in args.rules.split(",") if r]
    for depth in [int(d) for d in args.depths.split(",")]:
        for rule in rules:
            print(f"=== depth {depth}: torch {args.rule_opt} rule '{rule}' lr {args.rule_lr or args.lr} accuracy "
                  f"{run_rule(depth, stream, emb, rule, args):.2%}", flush=True)
        if args.skip_dkp:
            continue
        r = run(depth, stream, emb, args)
        print(f"\n=== depth {depth}: accuracy DKP {r['acc_dkp']:.2%} vs backprop {r['acc_bp']:.2%} "
              f"(last {2 * args.check_every} tokens: {r['last_dkp']:.2%} vs {r['last_bp']:.2%}) | {r['secs']:.0f}s")
        print("  token    signal cos per hidden layer (input side first)  |  update cos per weight matrix (W_0 .. W_out)")
        for i, sig, upd in r["rows"]:
            print(f"  {i:>6}   " + " ".join(f"{s:+.2f}" for s in sig).ljust(46) +
                  " |  " + " ".join(f"{u:+.2f}" for u in upd))
        print("  end: learned Psi cos  " + " ".join(f"{l:+.2f}" for l, _, _ in r["oracle"]))
        print("       best fixed Psi   " + " ".join(f"{o:+.2f}" for _, o, _ in r["oracle"]))
        print("       W_out^T for all  " + " ".join(f"{w:+.2f}" for _, _, w in r["oracle"]))


if __name__ == "__main__":
    main()
