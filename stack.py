"""Where the stack lives: each entry of the exact stack, read from the current token or from an earlier one.

  python stack.py runs/NAME [--save deck/data/stack_NAME.npz]

At position t inside a bracket at depth D, Bayes keeps one belief per level: the active bracket's (level 0) and,
for each enclosing bracket l levels up, that bracket's belief as it stood when its child on the path opened.
That entry was last the top of the stack at p_l, the position just before that child's open token, and has not
changed since. So the whole stack at t is (belief at t, belief at p_1, ..., belief at p_D).

This prints, for l = 0..4 levels up, the R^2 of reading b_l(t):
  at t     a probe fitted for that level from the residual at t (last block)
  at p_l   the ONE belief probe (residual -> own bracket's belief, fitted on all positions) applied at p_l
and, for comparison, the R^2 of the constant (mean) predictor, which is 0 by definition.
With --save it also writes one example sequence for the deck's stack figure.
"""
import json, sys
import numpy as np
import torch
from process import make
from model import trace, load
import algorithm

run = sys.argv[1]
save = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else None
args = json.load(open(run + ".json"))["args"]
proc = make(args.get("process", "mess3"), p_open=args["p_open"], p_close=args["p_close"], max_depth=args["max_depth"])
model = load(run, args, proc)
N, T = 1024, args["T"]
toks, _ = proc.sample(N, T, np.random.default_rng(2026))
ref = algorithm.run(proc, toks)
own, depth, bel = ref["own"], ref["depth"], ref["belief"]
X = np.concatenate([trace(model, torch.from_numpy(ref["read"][a:a + 128]), want_attn=False)[1][-1].double().numpy()
                    for a in range(0, N, 128)])
NTR = int(0.75 * N)
train = np.zeros((N, T), dtype=bool)
train[:NTR] = True
LV = 5

# p[l][b, t] = position where level l's entry was last on top (p[0] = t); -1 if there is no such level
p = [np.broadcast_to(np.arange(T), (N, T)).copy()]
for l in range(1, LV):
    prev = p[-1]
    o = np.where(prev >= 0, np.take_along_axis(own, np.maximum(prev, 0), 1), 0)
    p.append(np.where((prev >= 0) & (o >= 1), o - 1, -1))
for l in range(LV):                                          # sanity: depth drops by one per level
    m = p[l] >= 0
    assert (np.take_along_axis(depth, np.maximum(p[l], 0), 1)[m] == (depth - l)[m]).all()


def fit(Xs, Y, lam=1e-4):
    mx, my = Xs.mean(0), Y.mean(0)
    W = np.linalg.solve((Xs - mx).T @ (Xs - mx) + lam * len(Xs) * np.eye(Xs.shape[1]), (Xs - mx).T @ (Y - my))
    return lambda Z: (Z - mx) @ W + my


def r2(Y, P):
    return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


shared = fit(X[train], bel[train])                           # one map, all positions: residual -> own belief
print(f"{run}: {args.get('process', 'mess3')}, {args['layers']} layers, d = {args['d']}; {N} sequences of {T}")
print(f"shared belief probe, held out, all positions: R^2 {r2(bel[~train], shared(X[~train])):.3f}\n")
print(f"{'levels up':>10s} {'positions':>10s} {'read at t':>10s} {'read at p_l':>12s}")
rows = []
for l in range(LV):
    m = p[l] >= 0
    pl = np.maximum(p[l], 0)
    target = np.take_along_axis(bel, pl[..., None], 1)        # b_l(t)
    Xp = np.take_along_axis(X, pl[..., None], 1)
    a = r2(target[m & ~train], fit(X[m & train], target[m & train])(X[m & ~train]))
    b = r2(target[m & ~train], shared(Xp[m & ~train]))
    rows.append((l, int((m & ~train).sum()), a, b))
    print(f"{l:>10d} {rows[-1][1]:>10d} {a:>10.3f} {b:>12.3f}")

if save:
    # an example: the held-out sequence whose first 40 positions reach depth >= 3 with the most closes
    W = 40
    score = [(depth[b, :W].max() >= 3) * 10 + min((np.diff(depth[b, :W]) < 0).sum(), 4) - abs(int(np.argmax(depth[b] >= 1)) - 3)
             for b in range(NTR, N)]
    b = NTR + int(np.argmax(score))
    np.savez(save, text=proc.show(ref["read"][b]), depth=depth[b], own=own[b], exact=bel[b], read=shared(X[b]),
             p=np.stack([q[b] for q in p]), rows=np.array(rows, dtype=float),
             cloud_exact=bel[~train][::3], cloud_read=shared(X[~train][::3]))
    print("saved", save, "sequence", b)
