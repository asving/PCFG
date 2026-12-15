"""Movies of the stack of beliefs, exact and read from the network, one frame per token.

  python deck/movie.py            (from PCFG/; writes deck/movie_typed/, deck/movie_hidden/ and a GIF of each)

typed:  the mess3+open network. One simplex per open bracket (its type's Mess3 fractal in the background).
        A new simplex is pushed at an open; it is popped at the close. Ring = exact belief, dot = linear readout
        of the last block. For a suspended bracket the dot is the readout at the token where that bracket was
        last on top (marked under the token strip), so only the top dot can move.
hidden: the mess3 network on the same sequence with '#' for every open. Each bracket holds a state belief
        under every type: one column of three simplices per bracket; the bar under a column is the type posterior.
"""
import json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import matplotlib.colors
from matplotlib.patches import Polygon, Circle, Rectangle
sys.path.insert(0, os.getcwd())
from process import make
from model import trace, load
import algorithm

HID, OPN = "runs/night_d128_L4_T128_s1", "runs/mess3+open_night_d128_L4_T128_s0"
TYPE_COL = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED = "#0b0b0b", "#898781"
SQ = np.sqrt(3) / 2
CORNERS = np.array([[0, 0], [1, 0], [0.5, SQ]])
bary = lambda p: np.asarray(p) @ CORNERS
A, B = 1, 47                                                   # positions shown


def setup(run):
    args = json.load(open(run + ".json"))["args"]
    proc = make(args.get("process", "mess3"), p_open=args["p_open"], p_close=args["p_close"], max_depth=args["max_depth"])
    return args, proc, load(run, args, proc)


(ah, ph, mh), (ao, po, mo) = setup(HID), setup(OPN)
T, K, S = ah["T"], ph.K, ph.S

# ---- the sequence: example.py's choice (seed 4242); its root type is the sampler's first draw ----------
NC = 6000
cand, _ = po.sample(NC, T, np.random.default_rng(4242))
root_types = np.random.default_rng(4242).integers(0, K, NC)
st = algorithm.run(po, cand)
xin, depth, index = st["read"], st["depth"], st["index"]
content, opens, closes = po.is_content(xin), po.is_open(xin), po.is_close(xin)
best, pick, W = -1e9, 0, 60
for b in range(NC):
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
root_k = int(root_types[pick])


def follow(args, proc, model, toks):
    N = 768
    fit = algorithm.run(proc, proc.sample(N, T, np.random.default_rng(2026))[0])
    X = np.concatenate([trace(model, torch.from_numpy(fit["read"][a:a + 128]), want_attn=False)[1][-1].double().numpy()
                        for a in range(0, N, 128)]).reshape(N * T, -1)

    def probe(Y):
        Y = Y.reshape(N * T, -1)
        mx, my = X.mean(0), Y.mean(0)
        Wt = np.linalg.solve((X - mx).T @ (X - mx) + 1e-4 * len(X) * np.eye(X.shape[1]), (X - mx).T @ (Y - my))
        return lambda Z: (Z - mx) @ Wt + my
    rs, rw = probe(fit["state"]), probe(fit["w"])
    ex = algorithm.run(proc, toks)
    R = trace(model, torch.from_numpy(ex["read"]), want_attn=False)[1][-1][0].double().numpy()
    return dict(text=proc.show(ex["read"][0]), depth=ex["depth"][0], own=ex["own"][0], w=ex["w"][0], state=ex["state"][0],
                w_read=rw(R).clip(0, 1), state_read=rs(R).reshape(T, K, S))


Eo, Eh = follow(ao, po, mo, tok_o), follow(ah, ph, mh, tok_h)
typed = algorithm.read_tokens(po, tok_o)[0] - po.OPEN0
own = Eo["own"]
btype = lambda o: root_k if o == 0 else int(typed[o])          # type of the bracket opened at o (0 = root)


def stack_at(t):
    """[(open position, token where its entry was last on top)] from the root up to the top at t."""
    levels, q = [], t
    while True:
        o = int(own[q])
        levels.append((o, q))
        if o == 0:
            break
        q = o - 1
    return levels[::-1]


# ---- fractal backgrounds: long runs of each type's exact filter ----------------------------------------
os.makedirs("deck/movie_bg", exist_ok=True)
rng = np.random.default_rng(1)
BG = []
for k in range(K):
    path = f"deck/movie_bg/type{k}_v4.png"
    if not os.path.exists(path):
        n, L = 6000, 600
        e = np.tile(po.eta0[k], (n, 1))
        pts = []
        for t in range(L):
            probs = np.clip(np.einsum("bs,bxs->bx", e, po.emit[np.full(n, k)]), 0, None)
            probs /= probs.sum(-1, keepdims=True)
            x = (rng.random(n)[:, None] > probs.cumsum(-1)).sum(-1).clip(0, po.C - 1)
            e = np.einsum("bs,bsr->br", e, po.T[k, x])
            e /= e.sum(-1, keepdims=True)
            if t >= 20:
                pts.append(e.copy())
        pts = np.concatenate(pts)
        xy = bary(pts)
        H, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=(int(900 * SQ), 900), range=((0, SQ), (0, 1)))
        a_ = np.log1p(H)
        a_ = np.clip(a_ / np.quantile(a_[a_ > 0], 0.9), 0, 1) ** 0.6     # density on a log scale, so sparse types show
        r_ = 1 if (H > 0).sum() > 20000 else 5                              # an attractor of few points: draw them as dots
        g = a_.copy()
        for dy in range(-r_, r_ + 1):
            for dx in range(-r_, r_ + 1):
                if dx * dx + dy * dy <= r_ * r_:
                    g = np.maximum(g, np.roll(np.roll(a_, dy, 0), dx, 1))
        a_ = g
        print("type", k, "occupied bins", int((H > 0).sum()))
        rgba = np.zeros(H.shape + (4,))
        rgba[..., :3] = matplotlib.colors.to_rgb(TYPE_COL[k])
        rgba[..., 3] = 0.9 * a_
        plt.imsave(path, rgba[::-1])
    BG.append(plt.imread(path))


def simplex(ax, cx, cy, size, k, alpha=1.0, edge="#9a998f", lw=0.8):
    ax.imshow(BG[k], extent=(cx, cx + size, cy, cy + size * SQ), alpha=alpha, zorder=1, interpolation="antialiased")
    ax.add_patch(Polygon(CORNERS * size + [cx, cy], closed=True, fill=False, ec=edge, lw=lw, zorder=2, alpha=max(alpha, 0.5)))


def put(ax, cx, cy, size, p, ring, col, alpha=1.0):
    p = np.clip(p, 0, None)
    p = p / max(p.sum(), 1e-9)
    xy = bary(p) * size + [cx, cy]
    if ring:
        ax.add_patch(Circle(xy, 0.05 * size, fill=False, ec=INK, lw=1.8, zorder=5, alpha=alpha))
    else:
        ax.add_patch(Circle(xy, 0.032 * size, ec="white", lw=0.6, color=col, zorder=4, alpha=alpha))


def token_strip(ax, E, t, lv, y0, x0, x1):
    n = B - A
    dx = (x1 - x0) / n
    held = {q: o for o, q in lv}
    for j, i in enumerate(range(A, B)):
        ch = E["text"][i]
        bold = ch in "#([{)]}"
        x = x0 + (j + 0.5) * dx
        o = int(own[i])
        c = TYPE_COL[btype(o)] if (ch in "([{" or ch in ")]}") and False else INK
        ax.text(x, y0, ch, ha="center", va="center", fontsize=22, family="monospace",
                fontweight="bold" if bold else "normal", color=c if i <= t else "#c9c8c0", zorder=6)
        if i in held:
            k = btype(held[i])
            ax.add_patch(Rectangle((x - 0.42 * dx, y0 - 0.33), 0.84 * dx, 0.14, color=TYPE_COL[k], zorder=6,
                                   alpha=1.0 if i == t else 0.75))
    xt = x0 + (t - A + 0.5) * dx
    ax.add_patch(Rectangle((xt - 0.5 * dx, y0 - 0.26), dx, 0.52, fill=False, ec=INK, lw=1.2, zorder=7))


def frame_typed(t, path, ghost=None):
    lv = stack_at(t)
    fig = plt.figure(figsize=(13.33, 4.4), dpi=130)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.33), ax.set_ylim(0, 4.4), ax.axis("off")
    token_strip(ax, Eo, t, lv, 4.0, 0.4, 12.93)
    size, gap = 2.95, 0.22
    for d, (o, q) in enumerate(lv):
        k = btype(o)
        cx, cy = 0.25 + d * (size + gap), 0.45
        top = d == len(lv) - 1
        simplex(ax, cx, cy, size, k, alpha=1.0 if top else 0.6, edge=TYPE_COL[k] if top else "#b9b8b0", lw=2.2 if top else 0.8)
        lab = "root" if o == 0 else f"depth {d}"
        ax.text(cx + size / 2, cy - 0.25, lab, ha="center", fontsize=18, color=INK if top else MUTED)
        put(ax, cx, cy, size, Eo["state_read"][q, k], False, TYPE_COL[k], 1.0 if top else 0.6)
        put(ax, cx, cy, size, Eo["state"][q, k], True, INK, 1.0 if top else 0.6)
    if ghost is not None:                                      # a popped bracket, fading out
        d = len(lv)
        cx = 0.5 + d * (size + gap)
        ax.add_patch(Polygon(CORNERS * size + [cx, 0.55], closed=True, fill=False, ec="#c9c8c0", lw=1.0, ls="--"))
    fig.savefig(path)
    plt.close(fig)


def frame_hidden(t, path):
    lv = stack_at(t)
    fig = plt.figure(figsize=(13.33, 6.6), dpi=130)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.33), ax.set_ylim(0, 6.6), ax.axis("off")
    token_strip(ax, Eh, t, lv, 6.2, 0.4, 12.93)
    size, gap = 1.7, 1.25
    for d, (o, q) in enumerate(lv):
        top = d == len(lv) - 1
        cx = 0.6 + d * (size + gap)
        w_ex, w_rd = Eh["w"][q], Eh["w_read"][q]
        for k in range(K):
            cy = 4.05 - k * 1.78
            simplex(ax, cx, cy, size, k, alpha=1.0 if top else 0.55, edge=TYPE_COL[k] if top else "#b9b8b0", lw=1.6 if top else 0.6)
            put(ax, cx, cy, size, Eh["state_read"][q, k], False, TYPE_COL[k], 1.0 if top else 0.6)
            put(ax, cx, cy, size, Eh["state"][q, k], True, INK, 1.0 if top else 0.6)
            # type posterior: a bar beside each simplex, exact outline, network fill
            bx = cx + size + 0.1
            ax.add_patch(Rectangle((bx, cy), 0.18, size * SQ * np.clip(w_rd[k], 0, 1), color=TYPE_COL[k], alpha=0.85 if top else 0.4))
            ax.add_patch(Rectangle((bx, cy), 0.18, size * SQ * w_ex[k], fill=False, ec=INK, lw=1.0, alpha=1 if top else 0.6))
        ax.text(cx + size / 2, 0.22, "root" if o == 0 else f"depth {d}", ha="center", fontsize=18, color=INK if top else MUTED)
    fig.savefig(path)
    plt.close(fig)


for name, fn in [("typed", frame_typed), ("hidden", frame_hidden)]:
    out = f"deck/movie_{name}"
    os.makedirs(out, exist_ok=True)
    f = 0
    for t in range(A, B):
        fn(t, f"{out}/f-{f}.png")
        f += 1
    print(name, f, "frames")
    from PIL import Image
    ims = [Image.open(f"{out}/f-{i}.png").convert("P", palette=Image.ADAPTIVE) for i in range(f)]
    ims[0].save(f"deck/movie_{name}.gif", save_all=True, append_images=ims[1:], duration=600, loop=0)
print("root type", root_k, "text", Eo["text"][A:B])
