"""The deck's figures. Run from PCFG/ after deck/compute.py:

  ../group-belief/.venv/bin/python deck/figs.py

Numbers that are not in deck/data/ are copied from runs/*.txt (the file is named beside each).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlesize": 10.5})
TYPE_COL = ["#2a78d6", "#eb6834", "#1baf7a"]
ROOT, INK, MUTED, GRID = "#55544f", "#0b0b0b", "#898781", "#d8d7d0"
OUT = "deck/figures"
os.makedirs(OUT, exist_ok=True)
SQ = np.sqrt(3) / 2
CORNERS = np.array([[0, 0], [1, 0], [0.5, SQ]])


def bary(p):
    return np.asarray(p) @ CORNERS


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------
# 1. one sequence, position by position: ring = exact, dot = network (linear readout, last block)
# ---------------------------------------------------------------------------------------------------
E = np.load("deck/data/example.npz")
typed = E["typed"]


def strip(ax, pre, text, a, b, n):
    own, w, st, wr, sr = (E[f"{pre}_{k}"] for k in ("own", "w", "state", "w_read", "state_read"))
    depth = E[f"{pre}_depth"]
    ax.set_xlim(-1.6, n), ax.set_ylim(-4.25, 1.7), ax.axis("off")
    rows = ["type", "state | )", "state | ]", "state | }"]
    for r, lab in enumerate(rows):
        ax.text(-0.25, -r - 0.62, lab, ha="right", va="center", fontsize=10, color=INK)
    col = lambda i: ROOT if own[i] == 0 else TYPE_COL[typed[own[i]]]
    # bracket bars: one per bracket touching the window, stacked by depth
    for o in sorted(set(own[a:b]) | {i for i in range(a, b) if text[i] in "#([{"}):
        if o == 0:
            continue
        span = [i for i in range(a, b) if own[i] == o or (i > o and depth[i] > depth[o] and all(depth[o:i + 1] >= depth[o]))]
        span = [i for i in range(max(a, o), b) if all(depth[o:i + 1] >= depth[o])]
        if not span:
            continue
        lo, hi = span[0], span[-1] + 1
        hi = min(b, hi + (1 if hi < len(text) and text[hi] in ")]}" else 0))
        y = 0.95 + 0.13 * depth[o]
        ax.plot([lo - a + 0.08, hi - a - 0.08], [y, y], color=TYPE_COL[typed[o]], lw=2.6, solid_capstyle="butt")
    for j, i in enumerate(range(a, b)):
        t = text[i]
        ax.text(j + 0.5, 0.45, t, ha="center", va="center", fontsize=10,
                fontweight="bold" if t in "#()[]{}" else "normal", color=INK)
        if t in "#([{)]}":
            ax.plot([j + 0.02, j + 0.02], [-4.15, 0.2], color=GRID, lw=0.6)
        for r in range(4):
            ox, oy, s = j + 0.1, -r - 1.0, 0.8
            ax.add_patch(Polygon(CORNERS * s + [ox, oy + 0.05], closed=True, fill=False, ec="#b9b8b0", lw=0.6))
            ex, rd = (w[i], wr[i]) if r == 0 else (st[i, r - 1], sr[i, r - 1])
            pe, pr = bary(ex) * s + [ox, oy + 0.05], bary(rd / max(rd.sum(), 1e-9)) * s + [ox, oy + 0.05]
            ax.add_patch(Circle(pr, 0.075, color=col(i), zorder=3))
            ax.add_patch(Circle(pe, 0.13, fill=False, ec=INK, lw=0.9, zorder=4))
    ax.set_aspect("equal")


for pre, name in [("h", "example_hidden"), ("o", "example_open")]:
    fig, axs = plt.subplots(2, 1, figsize=(8.0, 7.0))
    for ax, (a, b) in zip(axs, [(11, 24), (24, 37)]):
        strip(ax, pre, str(E[f"text_{pre}"]), a, b, 13)
    fig.subplots_adjust(hspace=0.02)
    save(fig, name)

# ---------------------------------------------------------------------------------------------------
# 2. state belief under each type: exact and read from the residual after block 3 (held-out positions)
# ---------------------------------------------------------------------------------------------------
Sd = np.load("deck/data/scatter.npz")
rng = np.random.default_rng(0)
idx = rng.choice(len(Sd["exact"]), 9000, replace=False)
RGB = np.array([[0.16, 0.47, 0.84], [0.92, 0.41, 0.2], [0.11, 0.69, 0.48]])
fig, axs = plt.subplots(2, 3, figsize=(5.6, 3.8))
names = ["type )  sticky", "type ]  noisy", "type }  anti-persistent"]
for k in range(3):
    c = (Sd["exact"][idx, k] @ RGB).clip(0, 1)
    for r, (key, lab) in enumerate([("exact", "exact"), ("read3", "read, block 3")]):
        ax = axs[r, k]
        xy = bary(Sd[key][idx, k])
        ax.scatter(xy[:, 0], xy[:, 1], s=0.6, c=c, alpha=0.5, lw=0, rasterized=True)
        ax.add_patch(Polygon(CORNERS, closed=True, fill=False, ec="#9a998f", lw=0.7))
        ax.set_xlim(-0.25, 1.25), ax.set_ylim(-0.25, 1.1), ax.set_aspect("equal"), ax.axis("off")
        if r == 0:
            ax.set_title(names[k], fontsize=10)
        if k == 0:
            ax.text(-0.3, 0.45, lab, ha="right", va="center", fontsize=9.5)
save(fig, "scatter")

# ---------------------------------------------------------------------------------------------------
# 3. around an open and a close: probability of the type the parent favoured (figures/data.json)
# ---------------------------------------------------------------------------------------------------
D = json.load(open("figures/data.json"))
fig, axs = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
for ax, key, tt, x0 in [(axs[0], "open_from_root", "open, from the root", -4), (axs[1], "open_inside", "open, inside a bracket", -4),
                        (axs[2], "close", "close", -3)]:
    d = D[key]
    xs = np.arange(x0, x0 + len(d["exact"]))
    ax.axvspan(-0.4, 0.4, color="#efeee9")
    ax.plot(xs, d["exact"], color=INK, lw=1.6, label="exact")
    ax.plot(xs, d["readout"], "o", color=TYPE_COL[0], ms=4.5, label="network, linear readout")
    imp = np.array([np.nan if v is None else v for v in d["implied"]], dtype=float)
    ax.plot(xs + 0.15, imp, "o", color=TYPE_COL[1], ms=4.5, label="network, from its close-token probabilities")
    ax.set_title(tt)
    ax.set_xticks(xs)
    ax.set_xticklabels(["#" if v == 0 and x0 == -4 else ("close" if v == 0 else f"{v:+d}") for v in xs], fontsize=8)
    ax.set_ylim(0.2, 0.9)
    ax.axhline(1 / 3, color=GRID, lw=0.8, ls=":")
axs[0].set_ylabel("P(type the parent\nfavoured before)")
axs[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.18), ncol=3, frameon=False, fontsize=8.5)
save(fig, "events")

# ---------------------------------------------------------------------------------------------------
# 4. what the algorithm gathers, and what block 4 head 1 attends to
# ---------------------------------------------------------------------------------------------------
Ad = np.load("deck/data/attn.npz")
n = 56
txt = str(Ad["text"])[:n]
fig, axs = plt.subplots(1, 2, figsize=(10.4, 5.0))
for ax, M, tt, cm in [(axs[0], Ad["gather"][:n, :n].astype(float), "algorithm: own bracket's content tokens", "Blues"),
                      (axs[1], Ad["head"][:n, :n] ** 0.5, "network: block 4, head 1", "Blues")]:
    M = np.where(np.tril(np.ones((n, n))) > 0, M, np.nan)
    ax.imshow(M, cmap=cm, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(n)), ax.set_yticks(range(n))
    ax.set_xticklabels(list(txt), fontsize=5.5, fontfamily="monospace")
    ax.set_yticklabels(list(txt), fontsize=5.5, fontfamily="monospace")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(tt)
    ax.set_xlabel("token at the attended position", fontsize=8.5)
axs[0].set_ylabel("token read at the reading position", fontsize=8.5)
save(fig, "attn")

# ---------------------------------------------------------------------------------------------------
# 5. probes by block (pilot network; README "Pilot", table 2)
# ---------------------------------------------------------------------------------------------------
pr = {"1 depth": [0.11, 0.95, 0.99, 0.99, 0.98], "2 tag": [0.15, 0.19, 0.57, 0.84, 0.82],
      "3 index": [0.13, 0.41, 0.67, 0.86, 0.86], "5 evidence": [0.00, 0.00, 0.72, 0.88, 0.89],
      "6 type": [0.00, 0.03, 0.25, 0.35, 0.82], "7 belief": [0.31, 0.33, 0.48, 0.55, 0.84],
      "parent's belief": [0.00, 0.03, 0.04, 0.12, 0.10]}
fig, ax = plt.subplots(figsize=(3.6, 2.7))
cols = ["#2a78d6", "#eb6834", "#1baf7a", "#9b59b6", "#c49a00", "#0b0b0b", "#b0afa8"]
for (k, v), c in zip(pr.items(), cols):
    ax.plot(range(5), v, "o-", color=c, ms=4, lw=1.4, ls="--" if k.startswith("parent") else "-", label=k)
ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.set_xticks(range(5)), ax.set_xticklabels(["emb", "blk 1", "blk 2", "blk 3", "blk 4"])
ax.set_ylabel("probe $R^2$ (held out)"), ax.set_ylim(-0.03, 1.03)
save(fig, "probes")

# ---------------------------------------------------------------------------------------------------
# 6. depth beyond training (runs/*.depth.txt, THE NETWORK row; within-class excess, mnat/token)
# ---------------------------------------------------------------------------------------------------
dep = {"plain": [0.6, 0.8, 0.8, 0.9, 1.0, 1.5, 1.7, 2.1, 8.3, 18.1, 32.6, 38.9, 45.8, 45.7, 43.0, 46.0],
       "depth in the input": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.3, 4.7, 15.9, 37.2, 48.0, 55.6, 56.2, 51.2, 57.3],
       "bracket tag in the input": [0.2, 0.3, 0.3, 0.4, 0.4, 0.5, 0.5, 0.6, 0.8, 0.9, 1.2, 1.3, 1.8, 1.7, 2.6, 2.2],
       "depth-relative attention": [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.3, 0.3, 0.7, 0.6, 0.6, 0.5, 0.7, 0.5, 0.6, 0.7]}
noinf = [72.1, 63.3, 64.0, 63.4, 65.3, 65.2, 67.6, 68.2, 68.6, 60.5, 60.5, 59.8, 62.9, 60.2, 53.1, 55.0]


def depth_axes(ax, keys):
    ax.axvspan(8.5, 15.5, color="#f3efe6")
    ax.text(12, 120, "never shown", ha="center", fontsize=8.5, color=MUTED)
    ax.plot(range(16), noinf, color=GRID, lw=1.2, ls=":")
    ax.text(0.2, 80, "no inference", fontsize=8, color=MUTED)
    for k, c in zip(dep, ["#0b0b0b", "#c49a00", "#1baf7a", "#2a78d6"]):
        if k in keys:
            ax.plot(range(16), dep[k], "o-", color=c, ms=3.5, lw=1.4, label=k)
    ax.set_yscale("log"), ax.set_ylim(0.1, 200), ax.set_xlim(-0.5, 15.5)
    ax.set_xlabel("nesting depth of the predicting position"), ax.set_ylabel("excess loss, mnat/token")
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(0.0, 0.62))


fig, ax = plt.subplots(figsize=(5.2, 3.2))
depth_axes(ax, ["plain"])
save(fig, "depth_ood")
fig, ax = plt.subplots(figsize=(5.2, 3.2))
depth_axes(ax, list(dep))
save(fig, "depth_fix")

# ---------------------------------------------------------------------------------------------------
# 7. depth is an angle: depth means in their leading plane (block 3), and the reader heads' attention
# ---------------------------------------------------------------------------------------------------
Ag = np.load("deck/data/angle.npz")
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axs[0]
xy = Ag["night"]
ax.plot(xy[:9, 0], xy[:9, 1], "-", color=GRID, lw=1)
for dd in range(13):
    c = INK if dd <= 8 else "#d23c3c"
    ax.plot(*xy[dd], "o", color=c, ms=5)
    if dd <= 8:
        ax.annotate(str(dd), xy[dd], textcoords="offset points", xytext=(6, 4), fontsize=9, color=c)
ax.annotate("9–12", xy[12], textcoords="offset points", xytext=(-8, -14), fontsize=9, color="#d23c3c")
ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
ax.set_title("mean residual by depth, block 3")
ax = axs[1]
att = {"plain": [0.89, 0.89, 0.88, 0.87, 0.73, 0.59, 0.44, 0.36, 0.29],
       "depth-relative attention": [0.88, 0.88, 0.88, 0.88, 0.85, 0.85, 0.86, 0.85, 0.85]}
ax.axvspan(8.5, 12.5, color="#f3efe6")
for (k, v), c in zip(att.items(), ["#0b0b0b", "#2a78d6"]):
    ax.plot(range(4, 13), v, "o-", color=c, ms=4, lw=1.4, label=k)
ax.set_ylim(0, 1), ax.set_xlabel("depth of the reading position"), ax.set_ylabel("reader heads: attention on own bracket")
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
save(fig, "angle")

# ---------------------------------------------------------------------------------------------------
# 8. coupled brackets: loss by nesting depth, one kind of open against two (runs/vpa_*.validate.txt)
# ---------------------------------------------------------------------------------------------------
net = {"vpa_shift": {2: [6.1, 3.4, 5.6, 8.2, 8.4, 9.0, 8.5, 6.7], 3: [3.8, 1.8, 2.0, 2.8, 3.3, 3.2, 3.8, 4.0],
                     4: [1.9, 1.2, 1.5, 1.9, 2.0, 2.1, 2.0, 2.2], 6: [1.2, 0.8, 0.8, 1.1, 1.1, 1.1, 1.1, 1.3]},
       "vpa_s3": {2: [9.9, 7.4, 12.7, 27.2, 33.2, 32.5, 32.7, 31.1], 3: [9.5, 5.7, 6.8, 13.0, 19.8, 23.9, 24.0, 22.3],
                  4: [5.2, 3.5, 4.9, 6.2, 9.1, 14.3, 17.0, 14.8], 6: [4.2, 2.5, 3.0, 3.5, 4.5, 5.8, 8.4, 9.1]}}
obs = {"vpa_shift": {"2 reads down": [0, 0, 0, 14.8, 13.9, 13.0, 14.0, 13.4], "4 reads down": [0, 0, 0, 0, 0, 6.1, 6.1, 6.0]},
       "vpa_s3": {"2 reads down": [0, 0, 0, 15.6, 14.3, 13.2, 13.1, 12.9], "4 reads down": [0, 0, 0, 0, 0, 6.8, 5.8, 5.4]}}
LC = {2: "#c9c8c0", 3: "#8f8e86", 4: "#4d4c47", 6: "#0b0b0b"}
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True)
for ax, key, tt in [(axs[0], "vpa_shift", "one kind of open (coupling = shift)"),
                    (axs[1], "vpa_s3", "two kinds of open (generate $S_3$)")]:
    for (lab, v), ls in zip(obs[key].items(), ["--", ":"]):
        ax.plot(range(8), v, ls, color="#d23c3c", lw=1.3, label="observer: " + lab)
    for L, v in net[key].items():
        ax.plot(range(8), v, "o-", color=LC[L], ms=3.5, lw=1.6, label=f"{L} layers")
    ax.set_title(tt), ax.set_xlabel("nesting depth"), ax.set_xticks(range(8))
axs[0].set_ylabel("excess loss, mnat/token")
axs[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
save(fig, "vpa_depth")
fig, ax = plt.subplots(figsize=(4.6, 3.3))
for (lab, v), ls in zip(obs["vpa_shift"].items(), ["--", ":"]):
    ax.plot(range(8), v, ls, color="#d23c3c", lw=1.3, label="observer: " + lab)
for L, v in net["vpa_shift"].items():
    ax.plot(range(8), v, "o-", color=LC[L], ms=3.5, lw=1.6, label=f"{L} layers")
ax.set_xlabel("nesting depth"), ax.set_xticks(range(8)), ax.set_ylabel("excess loss, mnat/token"), ax.set_ylim(-1, 34)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
save(fig, "vpa_shift")

# ladder: loss at depth >= 5 against layers, with the read-limited observers (README layer sweeps)
fig, ax = plt.subplots(figsize=(5.4, 3.3))
for r, v in [(0, 39.0), (1, 24.6), (2, 16.0), (3, 10.4)]:
    ax.hlines(v, 1.6, 6.4, color="#d23c3c", lw=0.9, ls="--")
    ax.text(6.5, v, f"{r} read{'s' if r != 1 else ''} down", va="center", fontsize=8.5, color="#d23c3c")
Ls = [2, 3, 4, 6]
ax.plot(Ls, [37.1, 26.5, 18.2, 9.3], "o-", color=INK, lw=1.6, label="two kinds of open ($S_3$)")
ax.plot([2, 4], [38.5, 26.8], "s--", color=MUTED, lw=1.2, label="two kinds, commuting ($C_3$)")
ax.plot(Ls, [8.8, 4.3, 2.7, 1.5], "o-", color="#2a78d6", lw=1.6, label="one kind (shift)")
ax.set_xticks(Ls), ax.set_xlim(1.6, 7.6), ax.set_ylim(0, 42)
ax.set_xlabel("layers"), ax.set_ylabel("excess loss at depth $\\geq 5$, mnat/token")
ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
save(fig, "ladder")
print("wrote", sorted(os.listdir(OUT)))


# ---------------------------------------------------------------------------------------------------
# 9. the simplest process: the exact stack at every position, and which token holds each entry
#    (deck/data/stack_single.npz, from `python stack.py runs/mess3_single_single_d128_L4_T128_s0 --save ...`)
# ---------------------------------------------------------------------------------------------------
if os.path.exists("deck/data/stack_single.npz"):
    Z = np.load("deck/data/stack_single.npz")
    text, dep, own_, ex, rd, P = str(Z["text"]), Z["depth"], Z["own"], Z["exact"], Z["read"], Z["p"]
    a, b = 0, 34
    PAL = ["#55544f", "#2a78d6", "#eb6834", "#1baf7a", "#9b59b6", "#c49a00"]
    opens = sorted(set(int(o) for o in own_[a:b]))
    bcol = {o: PAL[i % len(PAL)] for i, o in enumerate(opens)}
    held = {}                                                 # p position -> colour of the bracket held there
    for t in range(a, b):
        for l in range(1, P.shape[0]):
            q = int(P[l, t])
            if q >= 0:
                held[q] = bcol[int(own_[q])]
    D = int(dep[a:b].max())

    def stack_row(ax, a, b):
        s = 0.78
        for j, t in enumerate(range(a, b)):
            ax.text(j + 0.5, D + 1.15, text[t], ha="center", va="center", fontsize=11,
                    fontweight="bold" if text[t] in "#)" else "normal")
            for l in range(1, P.shape[0]):
                q = int(P[l, t])
                if q >= 0:
                    ax.plot([j, j + 1], [dep[t] - l + 0.45] * 2, color=bcol[int(own_[q])], lw=2.6, alpha=0.55,
                            solid_capstyle="butt")
            ox, oy = j + 0.11, dep[t] + 0.08
            ec, lw = (held[t], 2.2) if t in held else ("#b9b8b0", 0.6)
            ax.add_patch(Polygon(CORNERS * s + [ox, oy], closed=True, fill=False, ec=ec, lw=lw))
            r_ = np.clip(rd[t], 0, 1)
            ax.add_patch(Circle(bary(r_ / max(r_.sum(), 1e-9)) * s + [ox, oy], 0.07, color=bcol[int(own_[t])], zorder=3))
            ax.add_patch(Circle(bary(ex[t]) * s + [ox, oy], 0.12, fill=False, ec=INK, lw=0.9, zorder=4))
        for d in range(D + 1):
            ax.text(-0.2, d + 0.4, f"depth {d}", ha="right", va="center", fontsize=10, color=MUTED)
        ax.set_xlim(-1.9, 17), ax.set_ylim(-0.1, D + 1.45), ax.set_aspect("equal"), ax.axis("off")

    fig, axs = plt.subplots(2, 1, figsize=(9.5, 2 * (0.75 * (D + 1) + 0.9)))
    stack_row(axs[0], 0, 17)
    stack_row(axs[1], 17, 34)
    fig.subplots_adjust(hspace=0.05)
    save(fig, "stack_single")

if os.path.exists("deck/data/attn_single.npz"):
    Ad = np.load("deck/data/attn_single.npz")
    n = 56
    txt = str(Ad["text"])[:n]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 5.0))
    for ax, M, tt in [(axs[0], Ad["gather"][:n, :n].astype(float), "algorithm: own bracket's content tokens"),
                      (axs[1], Ad["head"][:n, :n] ** 0.5, f"network: block {int(Ad['block'])}, head {int(Ad['hd'])}")]:
        M = np.where(np.tril(np.ones((n, n))) > 0, M, np.nan)
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks(range(n)), ax.set_yticks(range(n))
        ax.set_xticklabels(list(txt), fontsize=5.5, fontfamily="monospace")
        ax.set_yticklabels(list(txt), fontsize=5.5, fontfamily="monospace")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(tt)
        ax.set_xlabel("token at the attended position", fontsize=8.5)
    axs[0].set_ylabel("token read at the reading position", fontsize=8.5)
    save(fig, "attn_single")
print("wrote", sorted(os.listdir(OUT)))

if os.path.exists("deck/data/stack_single.npz"):                 # the belief simplex in the residual (context slide)
    Z = np.load("deck/data/stack_single.npz")
    ce, cr = Z["cloud_exact"], Z["cloud_read"]
    idx = np.random.default_rng(0).choice(len(ce), min(9000, len(ce)), replace=False)
    c = (ce[idx] @ RGB).clip(0, 1)
    fig, axs = plt.subplots(1, 2, figsize=(4.4, 2.1))
    for ax, Y, tt in [(axs[0], ce[idx], "exact"), (axs[1], cr[idx], "linear readout")]:
        xy = bary(Y)
        ax.scatter(xy[:, 0], xy[:, 1], s=0.6, c=c, alpha=0.5, lw=0, rasterized=True)
        ax.add_patch(Polygon(CORNERS, closed=True, fill=False, ec="#9a998f", lw=0.7))
        ax.set_xlim(-0.2, 1.2), ax.set_ylim(-0.2, 1.05), ax.set_aspect("equal"), ax.axis("off"), ax.set_title(tt, fontsize=9)
    save(fig, "simplex_single")
