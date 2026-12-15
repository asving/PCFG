"""Data for the deck's figures that need a trained network. Run from PCFG/:

  ../group-belief/.venv/bin/python deck/compute.py

Writes deck/data/*.npz. Each part takes seconds on the laptop.
  example.npz   one sequence, hidden-open and typed-open networks: exact and read beliefs (example.py's logic)
  scatter.npz   state belief per type, exact and read after block 3 (figures.py's probe)
  attn.npz      for one held-out sequence: the algorithm's gather mask and block 4 head 1's attention
  angle.npz     mean residual per depth (cap lifted), projected on the trained depths' leading plane
"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
from process import make
from model import trace, load
import algorithm

os.makedirs("deck/data", exist_ok=True)
HID, OPN = "runs/night_d128_L4_T128_s1", "runs/mess3+open_night_d128_L4_T128_s0"


def setup(run, **kw):
    args = json.load(open(run + ".json"))["args"]
    proc = make(args.get("process", "mess3"), p_open=args["p_open"], p_close=args["p_close"],
                max_depth=kw.get("max_depth", args["max_depth"]))
    return args, proc, load(run, args, proc)


def ridge(X, Y, lam=1e-4):
    mx, my = X.mean(0), Y.mean(0)
    W = np.linalg.solve((X - mx).T @ (X - mx) + lam * len(X) * np.eye(X.shape[1]), (X - mx).T @ (Y - my))
    return lambda Z: (Z - mx) @ W + my


def resid_all(model, read, layer):
    return np.concatenate([trace(model, torch.from_numpy(read[a:a + 128]), want_attn=False)[1][layer].double().numpy()
                           for a in range(0, len(read), 128)])


# ---- example sequence (same selection rule as example.py, seed 4242) -----------------------------
(ah, ph, mh), (ao, po, mo) = setup(HID), setup(OPN)
T, K, S, W = ah["T"], ph.K, ph.S, 60
cand, _ = po.sample(6000, T, np.random.default_rng(4242))
st = algorithm.run(po, cand)
xin, depth, index = st["read"], st["depth"], st["index"]
content, opens, closes = po.is_content(xin), po.is_open(xin), po.is_close(xin)
best, pick = -1e9, 0
for b in range(len(cand)):
    nested = returns = differ = 0
    typ_of = {int(p): int(xin[b, p] - po.OPEN0) for p in np.flatnonzero(opens[b, :W])}
    for i in range(2, W - 4):
        if opens[b, i] and depth[b, i - 1] >= 1 and index[b, i - 1] >= 3 and content[b, i + 1:i + 4].all():
            nested += 1
            differ += typ_of[i] != typ_of[int(st["own"][b, i - 1])]
        if closes[b, i] and depth[b, i] >= 1 and index[b, i] >= 3 and content[b, i + 1:i + 3].all():
            returns += 1
    n_struct = int((opens[b, :W] | closes[b, :W]).sum())
    first_open = int(np.argmax(opens[b, :W])) if opens[b, :W].any() else W
    score = 3 * min(nested, 3) + 2 * min(returns, 3) + 2 * min(differ, 3) + 2 * (len(set(typ_of.values())) == K) \
        + (depth[b, :W].max() >= 3) - 0.5 * max(n_struct - 14, 0) - 0.5 * max(first_open - 7, 0)
    if score > best:
        best, pick = score, b
tok_o = cand[pick:pick + 1]
tok_h = np.where(po.is_open(tok_o), ph.OPEN0, np.where(po.is_close(tok_o), tok_o - po.CLOSE0 + ph.CLOSE0, tok_o))


def follow(args, proc, model, toks):
    N = 768
    fit = algorithm.run(proc, proc.sample(N, T, np.random.default_rng(2026))[0])
    X = resid_all(model, fit["read"], -1).reshape(N * T, -1)
    rs, rw = ridge(X, fit["state"].reshape(N * T, -1)), ridge(X, fit["w"].reshape(N * T, -1))
    ex = algorithm.run(proc, toks)
    R = trace(model, torch.from_numpy(ex["read"]), want_attn=False)[1][-1][0].double().numpy()
    return dict(depth=ex["depth"][0], own=ex["own"][0], w=ex["w"][0], state=ex["state"][0],
                w_read=rw(R).clip(0, 1), state_read=rs(R).reshape(T, K, S).clip(0, 1))


eh, eo = follow(ah, ph, mh, tok_h), follow(ao, po, mo, tok_o)
typed = algorithm.read_tokens(po, tok_o)[0] - po.OPEN0
np.savez("deck/data/example.npz", text_h=ph.show(algorithm.run(ph, tok_h)["read"][0]),
         text_o=po.show(algorithm.run(po, tok_o)["read"][0]), typed=typed,
         **{f"h_{k}": v for k, v in eh.items()}, **{f"o_{k}": v for k, v in eo.items()})
print("example", ph.show(algorithm.run(ph, tok_h)["read"][0])[:W])

# ---- scatter: state belief per type, exact and read after block 3 ------------------------------
N = 768
toks, _ = ph.sample(N, T, np.random.default_rng(2026))
ref = algorithm.run(ph, toks)
NTR = int(0.75 * N)
out = {}
for layer in (3, 4):
    X = resid_all(mh, ref["read"], layer)
    sel = ref["index"] >= 1
    f = ridge(X[:NTR][sel[:NTR]], ref["state"][:NTR][sel[:NTR]].reshape(-1, K * S))
    m = sel[NTR:]
    out[f"read{layer}"] = f(X[NTR:][m]).reshape(-1, K, S)
out["exact"] = ref["state"][NTR:][sel[NTR:]]
np.savez("deck/data/scatter.npz", **out)
print("scatter", out["exact"].shape)

# ---- attention of block 4 head 1 on one held-out sequence, and the algorithm's gather ------------
def attn_score(b):                                           # nesting and returns early, a short root prefix
    d, r = ref["depth"][b, :56], ref["read"][b, :56]
    first = int(np.argmax(ph.is_open(r))) if ph.is_open(r).any() else 56
    returns = int(((np.diff(d) < 0) & (d[1:] >= 1)).sum())
    return min(returns, 4) + (d.max() >= 3) - 0.5 * max(first - 5, 0) - 0.3 * max(int((np.diff(d) != 0).sum()) - 12, 0)
b = max(range(NTR, N), key=attn_score)
_, _, attn = trace(mh, torch.from_numpy(ref["read"][b:b + 1]))
own, cont = ref["own"][b], ph.is_content(ref["read"][b])
J = np.arange(T)
gather = (own[:, None] == own[None, :]) & cont[None, :] & (J[None, :] <= J[:, None])
np.savez("deck/data/attn.npz", text=ph.show(ref["read"][b]), head=attn[3][0, 1].numpy(), gather=gather,
         depth=ref["depth"][b])
print("attn seq", b)

# ---- depth as an angle -------------------------------------------------------------------------
res = {}
for run in ("runs/night_d128_L4_T128_s1", "runs/deprot_d128_L4_T128_s1"):
    args, deep, model = setup(run, max_depth=24)
    CAP = args["max_depth"]
    tk = deep.sample(40000, T, np.random.default_rng(35))[0]
    peak = np.cumsum(deep.is_open(tk).astype(int) - deep.is_close(tk).astype(int), 1).max(1)
    tk = tk[peak > CAP][:1500]
    r = algorithm.run(deep, tk)
    X = resid_all(model, r["read"], 3)
    late = np.arange(T) >= 64
    mu = np.stack([X[(r["depth"] == dd) & late[None]].mean(0) for dd in range(CAP + 5)])
    c = mu[:CAP + 1].mean(0)
    vt = np.linalg.svd(mu[:CAP + 1] - c, full_matrices=False)[2][:2]
    res[os.path.basename(run).split("_")[0]] = (mu - c) @ vt.T
np.savez("deck/data/angle.npz", **res)
print("angle", {k: v.shape for k, v in res.items()})
