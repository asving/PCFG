"""Attention of a network's best own-bracket reader on one held-out sequence, beside the algorithm's gather.

  python deck/compute_attn.py runs/NAME deck/data/attn_NAME.npz

The reader is the (block, head) with the largest share of attention on own-bracket content tokens at positions that
have just read a close and have own tokens behind the closed child. Also saves that share for every head.
"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
from process import make
from model import trace, load
import algorithm

run, out = sys.argv[1], sys.argv[2]
args = json.load(open(run + ".json"))["args"]
proc = make(args.get("process", "mess3"), p_open=args["p_open"], p_close=args["p_close"], max_depth=args["max_depth"])
model = load(run, args, proc)
N, T, L, H = 512, args["T"], args["layers"], args["heads"]
toks, _ = proc.sample(N, T, np.random.default_rng(2026))
ref = algorithm.run(proc, toks)
own, depth, index, read = ref["own"], ref["depth"], ref["index"], ref["read"]
cont = proc.is_content(read)
J = np.arange(T)
gather = (own[:, :, None] == own[:, None, :]) & cont[:, None, :] & (J[None, None, :] <= J[None, :, None])
hard = proc.is_close(read) & (depth >= 1) & (index >= 3)
share = np.zeros((L, H))
even = 0.0
for a in range(0, N, 128):
    sl = slice(a, a + 128)
    _, _, attn = trace(model, torch.from_numpy(read[sl]))
    g, h = gather[sl], hard[sl]
    even += ((g / np.maximum((J[None, None, :] <= J[None, :, None]).sum(-1, keepdims=True), 1)).sum(-1))[h].sum()
    for l in range(L):
        A = attn[l].numpy()
        share[l] += np.stack([(A[:, k] * g).sum(-1)[h].sum() for k in range(H)])
share /= hard.sum()
even /= hard.sum()
l, k = np.unravel_index(np.argmax(share), share.shape)


def score(b):
    d, r = depth[b, :56], read[b, :56]
    first = int(np.argmax(proc.is_open(r))) if proc.is_open(r).any() else 56
    returns = int(((np.diff(d) < 0) & (d[1:] >= 1)).sum())
    return min(returns, 4) + (d.max() >= 3) - 0.5 * max(first - 5, 0) - 0.3 * max(int((np.diff(d) != 0).sum()) - 12, 0)


b = max(range(N // 2, N), key=score)
_, _, attn = trace(model, torch.from_numpy(read[b:b + 1]))
np.savez(out, text=proc.show(read[b]), head=attn[l][0, k].numpy(), gather=gather[b], depth=depth[b],
         share=share, even=even, block=l + 1, hd=k)
print(f"{run}: reader block {l + 1} head {k}, {share[l, k]:.2f} on own content after a close (even spread {even:.2f})")
print("share by block and head:\n" + "\n".join(" ".join(f"{v:.2f}" for v in row) for row in share))
