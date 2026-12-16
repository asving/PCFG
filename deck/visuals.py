"""High-resolution belief fractals (exact against the network's linear readout) and the draft-3 figures.

  python deck/visuals.py            (from PCFG/)

fractal_<name>.pdf : for each Mess3 type, the exact state belief (top) and the last block's linear readout (bottom),
                     on held-out sequences; the ridge probe is fitted on other sequences. Density on a log scale.
arcs_single.pdf    : the one-type network's best own-bracket reader (block 4, head 3), as arcs over one sequence.
stack_r2.pdf, layers.pdf, shortcuts.pdf : plots of numbers recorded in README.md (provenance there).
"""
import json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import matplotlib.colors
sys.path.insert(0, os.getcwd())
from process import make
from model import trace, load
import algorithm

TYPE_COL = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e7e6e0"
SQ = np.sqrt(3) / 2
CORNERS = np.array([[0, 0], [1, 0], [0.5, SQ]])
OUT = "deck/figures"
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"/tmp/{name}.png", bbox_inches="tight", dpi=110)
    plt.close(fig)


def density(p, col, n=700):
    p = np.clip(p, 0, None)
    p = p / np.maximum(p.sum(-1, keepdims=True), 1e-9)
    xy = p @ CORNERS
    H, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=(int(n * SQ), n), range=((0, SQ), (0, 1)))
    a = np.log1p(H)
    a = np.clip(a / np.quantile(a[a > 0], 0.95), 0, 1) ** 0.6
    if (H > 0).sum() < 3000:                       # an attractor of few points: draw them as dots
        g = a.copy()
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                if dx * dx + dy * dy <= 9:
                    g = np.maximum(g, np.roll(np.roll(a, dy, 0), dx, 1))
        a = g
    rgba = np.zeros(H.shape + (4,))
    rgba[..., :3] = matplotlib.colors.to_rgb(col)
    rgba[..., 3] = a
    return rgba[::-1]


def colour(p):
    """RGB from the exact belief: each corner its own colour, so a point keeps its colour in the readout."""
    p = np.clip(p, 0, None)
    p = p / np.maximum(p.sum(-1, keepdims=True), 1e-9)
    C = np.array([matplotlib.colors.to_rgb(c) for c in ["#d6336c", "#2a78d6", "#e0a100"]])
    return np.clip(p ** 1.5 / (p ** 1.5).sum(-1, keepdims=True) @ C, 0, 1)


def scat(ax, p, c, label=None, sz=0.3):
    p = np.clip(p, 0, None)
    p = p / np.maximum(p.sum(-1, keepdims=True), 1e-9)
    xy = p @ CORNERS
    o = np.random.default_rng(0).permutation(len(xy))
    ax.scatter(xy[o, 0], xy[o, 1], s=sz, c=c[o], lw=0, alpha=0.7, rasterized=True)
    ax.add_patch(plt.Polygon(CORNERS, closed=True, fill=False, ec="#b9b8b0", lw=0.8))
    ax.set_xlim(-0.03, 1.03), ax.set_ylim(-0.03, SQ + 0.03), ax.set_aspect("equal"), ax.axis("off")
    if label:
        ax.set_title(label, fontsize=16, color=INK)


def tri(ax, img, label=None):
    ax.imshow(img, extent=(0, 1, 0, SQ), interpolation="antialiased")
    ax.add_patch(plt.Polygon(CORNERS, closed=True, fill=False, ec="#b9b8b0", lw=0.8))
    ax.set_xlim(-0.03, 1.03), ax.set_ylim(-0.03, SQ + 0.03), ax.set_aspect("equal"), ax.axis("off")
    if label:
        ax.set_title(label, fontsize=16, color=INK)


def network(run):
    args = json.load(open(run + ".json"))["args"]
    proc = make(args.get("process", "mess3"), p_open=args["p_open"], p_close=args["p_close"], max_depth=args["max_depth"])
    return args, proc, load(run, args, proc)


def readout(run, n_fit=768, n_show=1024):
    args, proc, model = network(run)
    T = args["T"]

    def feats(n, seed):
        st = algorithm.run(proc, proc.sample(n, T, np.random.default_rng(seed))[0])
        X = np.concatenate([trace(model, torch.from_numpy(st["read"][a:a + 128]), want_attn=False)[1][-1].double().numpy()
                            for a in range(0, n, 128)])
        return st, X.reshape(n * T, -1)
    fit, X = feats(n_fit, 2026)
    show, Z = feats(n_show, 7)
    Y = fit["state"].reshape(n_fit * T, -1)
    mx, my = X.mean(0), Y.mean(0)
    W = np.linalg.solve((X - mx).T @ (X - mx) + 1e-4 * len(X) * np.eye(X.shape[1]), (X - mx).T @ (Y - my))
    K, S = proc.K, proc.S
    return proc, show["state"].reshape(-1, K, S), ((Z - mx) @ W + my).reshape(-1, K, S), show["w"].reshape(-1, K), show["index"].reshape(-1)


def fractals():
    rows = [("single", "runs/mess3_single_single_d128_L4_T128_s0", ["one type"]),
            ("typed", "runs/mess3+open_night_d128_L4_T128_s0", ["type )", "type ]", "type }"]),
            ("hidden", "runs/night_d128_L4_T128_s1", ["type )", "type ]", "type }"])]
    for name, run, labels in rows:
        proc, ex, rd, w, idx = readout(run)
        K = len(labels)
        fig, axs = plt.subplots(2, K, figsize=(3.3 * K, 6.0), squeeze=False)
        for k in range(K):
            m = (w[:, k] > 0.9) & (idx >= 1)       # brackets fairly sure to be type k, after their first token
            c = colour(ex[m, k])
            scat(axs[0, k], ex[m, k], c, labels[k] if K > 1 else None, sz=1.2)
            scat(axs[1, k], rd[m, k], c)
        axs[0, 0].text(-0.08, SQ / 2, "exact", rotation=90, ha="right", va="center", fontsize=16, color=MUTED,
                       transform=axs[0, 0].transData)
        axs[1, 0].text(-0.08, SQ / 2, "network", rotation=90, ha="right", va="center", fontsize=16, color=MUTED,
                       transform=axs[1, 0].transData)
        fig.subplots_adjust(wspace=0.05, hspace=0.08)
        save(fig, f"fractal_{name}")
        print(name, "points", len(ex))


def arcs():
    d = np.load("deck/data/attn_single.npz", allow_pickle=True)
    text, A, G = str(d["text"]), d["head"], d["gather"]
    T = len(text)
    own, opened, closed_at, st = np.zeros(T, int), {}, {}, [0]
    for j in range(T):
        if text[j] == "#":
            st.append(j)
        own[j] = st[-1]                       # a close belongs to the bracket it closes
        if text[j] == ")" and len(st) > 1:
            closed_at[st.pop()] = j
            own[j] = st[-1]                   # ... but reads for its parent: draw it with the parent
    def score(q):                             # a close with a long child and parent tokens before it
        child = max(o for o, c in closed_at.items() if c == q)
        before = int(G[q, :child].sum())
        return min(before, 5) + min(q - child, 10) / 2
    cands = [q for q in range(8, T - 4) if text[q] == ")" and own[q] > 0 and q - 30 >= -10]
    q = max(cands, key=score)
    child = max(o for o, c in closed_at.items() if c == q)
    a, b = max(0, own[q] - 3), min(T, q + 6)
    Q = q
    fig, axs = plt.subplots(2, 1, figsize=(13, 5.6))
    for ax, q in zip(axs, [Q - 1, Q]):
        for j in range(a, b):
            ax.text(j, 0, text[j], ha="center", va="center", family="monospace", fontsize=14,
                    fontweight="bold" if text[j] in "#)" else "normal", color=INK if j <= q else "#c9c8c0")
        rd = own[q] if q == Q else child            # the bracket whose thread this query reads
        end = closed_at.get(rd, b)
        ax.plot([rd - 0.4, min(end, b - 0.6) + 0.4], [-0.6, -0.6], color=TYPE_COL[1], lw=4, solid_capstyle="butt")
        if q == Q:
            ax.plot([child - 0.4, Q + 0.4], [-0.95, -0.95], color="#b9b8b0", lw=4, solid_capstyle="butt")
            ax.text(child + (Q - child) / 2, -1.35, "child, just closed", ha="center", fontsize=11, color=MUTED)
        w = A[q]
        for j in range(a, q):
            if w[j] > 0.01:
                xs = np.linspace(j, q, 80)
                h = 0.3 + 0.09 * (q - j)
                ys = 0.35 + h * np.sin(np.pi * (xs - j) / (q - j))
                ax.plot(xs, ys, color=TYPE_COL[1] if G[q, j] else MUTED, lw=0.5 + 9 * w[j], alpha=0.85, solid_capstyle="round")
        ax.add_patch(plt.Rectangle((q - 0.45, -0.35), 0.9, 0.7, fill=False, ec=INK, lw=1.5))
        print("query", q, "own share", round(float((w * G[q]).sum()), 3))
        ax.set_xlim(a - 0.8, b - 0.2), ax.set_ylim(-1.6, 0.6 + 0.09 * (Q - a) + 0.4), ax.set_aspect("equal"), ax.axis("off")
    fig.subplots_adjust(hspace=0.0)
    save(fig, "arcs_single")


def bars():
    # where the stack lives (runs/*.stack.txt; README "The simplest case, and where the stack lives")
    R = {"one type": ([0.99, 0.21, 0.06, 0.01, 0.00], [0.99] * 5),
         "typed opens": ([0.93, 0.22, 0.09, 0.06, 0.04], [0.93] * 5),
         "hidden types": ([0.89, 0.10, 0.01, -0.01, -0.02], [0.89, 0.89, 0.89, 0.89, 0.90])}
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    l = np.arange(5)
    for (name, (at_t, at_p)), c in zip(R.items(), ["#3b3a36", TYPE_COL[1], TYPE_COL[0]]):
        ax.plot(l, at_p, "-o", color=c, lw=2, ms=5)
        ax.plot(l, at_t, "--o", color=c, lw=1.5, ms=4, mfc="white")
        ax.text(4.12, at_p[-1] + {"one type": 0.05, "typed opens": 0.0, "hidden types": -0.06}[name], name, color=c, va="center", fontsize=12)
    ax.text(1.5, 0.74, "read at the token where it was last on top", fontsize=12, color=INK)
    ax.text(1.6, 0.2, "read at the current token", fontsize=12, color=MUTED)
    ax.set_xticks(l), ax.set_xlabel("stack entry: levels below the top"), ax.set_ylabel("$R^2$")
    ax.set_ylim(-0.08, 1.05), ax.set_xlim(-0.2, 5.2)
    save(fig, "stack_r2")

    # how many layers, one type (runs/mess3_single_*.validate.txt)
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    L = [1, 2, 3, 4]
    allp, close = [15.0, 0.7, 0.4, 0.3], [138.6, 3.3, 1.7, 1.0]
    x = np.arange(4)
    ax.bar(x - 0.19, allp, 0.36, color="#b9b8b0", label="all tokens")
    ax.bar(x + 0.19, close, 0.36, color=TYPE_COL[1], label="just after a close")
    ax.axhline(215.6, color=TYPE_COL[1], ls=":", lw=1.2)
    ax.text(3.6, 215.6 * 1.12, "forget the parent at a close", ha="right", fontsize=12, color=TYPE_COL[1])
    ax.set_yscale("log"), ax.set_ylim(0.2, 500)
    ax.set_xticks(x, [f"{n} layer{'s' if n > 1 else ''}" for n in L])
    ax.set_ylabel("excess loss, mnat/token"), ax.legend(frameon=False, fontsize=12, loc="upper right", bbox_to_anchor=(1, 0.88))
    save(fig, "layers")

    # hidden types: network against shortcuts (README "Hidden types")
    rows = [("network", 1.2, 0.1, 2.5), ("recency, not thread", 2.1, 0.0, 2.0), ("forget parent", 18.7, 0.0, 71.7),
            ("no type inference", 46.1, 4.7, 44.3), ("depth tag only", 46.2, 140.6, 41.5), ("no reset at open", 258.1, 499.0, 227.7)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(rows))[::-1]
    for (n, a_, nb, cl), yy in zip(rows, y):
        ax.scatter([max(a_, 0.05)], [yy], color=INK, s=40, zorder=3)
        ax.scatter([max(nb, 0.05)], [yy], color=TYPE_COL[0], s=40, marker="s", zorder=3)
        ax.scatter([max(cl, 0.05)], [yy], color=TYPE_COL[1], s=40, marker="D", zorder=3)
        ax.axhline(yy, color=GRID, lw=0.8, zorder=0)
    ax.set_yticks(y, [r[0] for r in rows]), ax.set_xscale("log"), ax.set_xlim(0.04, 900)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.scatter([], [], color=INK, s=30, label="all tokens")
    ax.scatter([], [], color=TYPE_COL[0], marker="s", s=30, label="new bracket")
    ax.scatter([], [], color=TYPE_COL[1], marker="D", s=30, label="just after a close")
    ax.legend(frameon=False, fontsize=12, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_xlabel("excess loss, mnat/token (0 drawn at 0.05)")
    save(fig, "shortcuts")


def more():
    """Plots of tables that draft 2 showed as numbers (values copied from draft 2's deck.tex; sources in README.md)."""
    # what is composed: share of the relabelling named correctly, depth >= 5, last block
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rows = [("own kind\n(last level)", 0.50, {2: 0.91, 4: 1.00}), ("last 2 levels", 0.26, {2: 0.64, 3: 0.80, 4: 0.92, 6: 0.99}),
            ("last 3 levels", 0.26, {2: 0.36, 3: 0.47, 4: 0.66, 6: 0.63}), ("whole path", 0.18, {2: 0.17, 4: 0.19}),
            ("its sign", 0.52, {2: 0.49, 4: 0.49})]
    shades = {2: "#c9c8c0", 3: "#9a998f", 4: "#5b5a54", 6: INK}
    for i, (n, ch, v) in enumerate(rows):
        ax.plot([i - 0.4, i + 0.4], [ch, ch], color=TYPE_COL[1], lw=2, ls=":")
        for L_, y in v.items():
            ax.scatter([i + {2: -0.24, 3: -0.08, 4: 0.08, 6: 0.24}[L_]], [y], color=shades[L_], s=45, zorder=3)
    for L_, c in shades.items():
        ax.scatter([], [], color=c, s=30, label=f"{L_} layers")
    ax.plot([], [], color=TYPE_COL[1], ls=":", label="chance")
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=12), ax.set_ylim(0, 1.05)
    ax.set_ylabel("named correctly"), ax.legend(frameon=False, fontsize=12, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "composed")

    # rebuilt, not carried: probes at positions inside a bracket
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    names = ["own\nstate", "own\ntype", "parent\nstate", "parent\ntype", "grand-\nparent"]
    fam = {"Mess3": [0.95, 0.96, 0.19, 0.05, 0.03], "clock": [0.93, 0.95, 0.25, 0.01, 0.00],
           "Tom Quantum": [0.88, 0.85, 0.12, 0.02, 0.00], "fern": [0.86, 0.82, 0.03, 0.05, 0.01]}
    for j, (f, v) in enumerate(fam.items()):
        ax.bar(np.arange(5) + (j - 1.5) * 0.2, v, 0.18, color=[INK, "#5b5a54", "#9a998f", "#c9c8c0"][j], label=f)
    ax.set_xticks(range(5), names, fontsize=12), ax.set_ylabel("$R^2$"), ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=12, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "rebuilt")

    # one subspace at every depth
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    d = np.arange(5)
    for f, sh, pd, c in [("Mess3", [0.946, 0.947, 0.946, 0.946, 0.944], [0.951, 0.950, 0.950, 0.950, 0.949], INK),
                         ("Tom Quantum", [0.796, 0.887, 0.893, 0.865, 0.874], [0.803, 0.891, 0.897, 0.869, 0.880], TYPE_COL[0])]:
        ax.plot(d, pd, "--", color=c, lw=1.5)
        ax.plot(d, sh, "-o", color=c, lw=2, ms=5, label=f)
    ax.plot([], [], "-", color=MUTED, label="one probe, all depths"), ax.plot([], [], "--", color=MUTED, label="a probe per depth")
    ax.set_xticks(d, ["0", "1", "2", "3", "≥4"]), ax.set_xlabel("depth"), ax.set_ylabel("$R^2$"), ax.set_ylim(0.7, 1.0)
    ax.legend(frameon=False, fontsize=12, loc="lower right")
    save(fig, "subspace")

    # width
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    w = [16, 32, 64, 128]
    for lab, v, c in [("depth 0", [6.8, 3.8, 1.8, 1.1], "#c9c8c0"), ("depth 3", [10.7, 5.8, 2.5, 1.3], "#9a998f"),
                      ("depth 6", [18.0, 8.2, 3.4, 1.7], INK)]:
        ax.plot(w, v, "-o", color=c, lw=2, ms=5, label=lab)
    ax.axhline(71.7, color=TYPE_COL[1], ls=":", lw=1.2)
    ax.text(16, 71.7 * 0.78, "forgets the parent (just after a close)", fontsize=12, color=TYPE_COL[1])
    ax.set_xscale("log", base=2), ax.set_yscale("log"), ax.set_xticks(w, [str(x) for x in w])
    ax.set_xlabel("residual width $d$  (full depth-8 stack: 81 numbers)"), ax.set_ylabel("excess loss, mnat/token")
    ax.legend(frameon=False, fontsize=12, loc="center right")
    save(fig, "width")

    # length
    fig, ax1 = plt.subplots(figsize=(5.6, 3.4))
    x = np.arange(4)
    ax1.bar(x, [0.21, 15.7, 35.4, 71.0], 0.55, color="#c9c8c0")
    ax1.set_ylabel("excess loss, mnat/token"), ax1.set_xticks(x, ["0–127\n(trained)", "128–255", "256–383", "384–511"])
    ax1.set_xlabel("position")
    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(x, [0.94, 0.73, 0.56, 0.33], "-o", color=TYPE_COL[1], lw=2, label="attention on own bracket")
    ax2.plot(x, [0.00, 0.20, 0.38, 0.63], "-o", color=TYPE_COL[0], lw=2, label="... on tokens ≥128 back")
    ax2.set_ylim(0, 1), ax2.set_ylabel("attention share"), ax2.legend(frameon=False, fontsize=12, loc="upper center")
    save(fig, "length")

    # coupling: observers that truncate the recursion (vpa_shift)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    down = [0, 1, 2, 3, 5]
    ax.plot(down, [45.3, 24.5, 15.4, 10.4, 3.5], "-o", color=TYPE_COL[0], lw=2, label="reads down, no up")
    ax.plot([0, 1, 2], [10.5, 3.2, 0.8], "-o", color=TYPE_COL[1], lw=2, label="all down, reads up")
    ax.set_xlabel("levels read"), ax.set_ylabel("excess loss at depth ≥ 5"), ax.legend(frameon=False, fontsize=12)
    save(fig, "observers")


def nonergodic(run="runs/night_d128_L4_T128_s1"):
    """Hidden types: the joint belief over (type, state), drawn as in Simplex's nonergodic-composition picture: a big
    triangle of type posteriors with each type's state fractal at its corner, scaled by that type's weight."""
    args, proc, model = network(run)
    T, K, S = args["T"], proc.K, proc.S

    def feats(n, seed):
        st = algorithm.run(proc, proc.sample(n, T, np.random.default_rng(seed))[0])
        X, P = [], []
        for a in range(0, n, 128):
            x = torch.from_numpy(st["read"][a:a + 128])
            X.append(trace(model, x, want_attn=False)[1][-1].double().numpy())
            with torch.no_grad():
                P.append(torch.softmax(model(x).double(), -1).numpy())
        return st, np.concatenate(X).reshape(n * T, -1), np.concatenate(P).reshape(n * T, -1)
    fit, X, _ = feats(768, 2026)
    show, Z, Pn = feats(1024, 7)
    J = fit["state"] * fit["w"][..., None]                   # joint belief over (type, state)
    Y = J.reshape(len(X), -1)
    mx, my = X.mean(0), Y.mean(0)
    W = np.linalg.solve((X - mx).T @ (X - mx) + 1e-4 * len(X) * np.eye(X.shape[1]), (X - mx).T @ (Y - my))
    ex = (show["state"] * show["w"][..., None]).reshape(-1, K, S)
    rd = np.clip(((Z - mx) @ W + my).reshape(-1, K, S), 0, None)
    big = np.array([[0, 0], [1, 0], [0.5, SQ]]) * 3.0
    small = 0.8

    def place(Jb):
        w = Jb.sum(-1)
        w = w / np.maximum(w.sum(-1, keepdims=True), 1e-9)
        eta = Jb / np.maximum(Jb.sum(-1, keepdims=True), 1e-9)
        off = (eta @ CORNERS - CORNERS.mean(0)) * small
        return (w[..., None] * (big[None] + off)).sum(1), w

    cols = np.array([matplotlib.colors.to_rgb(c) for c in TYPE_COL])
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1, 0.8]})
    keep = np.random.default_rng(0).permutation(len(ex))[:60000]
    for ax, Jb, title in [(axs[0], ex, "exact joint belief (type, state)")]:
        xy, w = place(Jb[keep])
        ax.scatter(xy[:, 0], xy[:, 1], s=0.3, c=np.clip(w @ cols, 0, 1), lw=0, alpha=0.6, rasterized=True)
        ax.add_patch(plt.Polygon(big, closed=True, fill=False, ec="#d9d8d0", lw=0.8, ls="--"))
        for k in range(K):
            ax.add_patch(plt.Polygon(big[k] + (CORNERS - CORNERS.mean(0)) * small, closed=True, fill=False,
                                     ec=TYPE_COL[k], lw=0.9, alpha=0.6))
        for k, lab in enumerate(["type )", "type ]", "type }"]):
            ax.text(*(big[k] + [[-0.1, -0.5], [0.1, -0.5], [0, 0.55]][k]), lab, ha="center", fontsize=13, color=TYPE_COL[k])
        ax.set_title(title, fontsize=14), ax.set_aspect("equal"), ax.axis("off")
        ax.set_xlim(-0.6, 3.6), ax.set_ylim(-0.7, 3 * SQ + 0.8)
    # the close token's probabilities: a read-out of the type posterior
    dep = show["depth"].reshape(-1)
    m = dep >= 1
    pc = Pn[:, proc.CLOSE0:proc.VOCAB]
    pc = pc / pc.sum(-1, keepdims=True)
    wx = show["w"].reshape(-1, K)
    sel = np.flatnonzero(m)[:20000]
    for k in range(K):
        axs[1].scatter(wx[sel, k], pc[sel, k], s=1, color=TYPE_COL[k], alpha=0.25, lw=0, rasterized=True)
    axs[1].plot([0, 1], [0, 1], color=MUTED, lw=0.8)
    axs[1].set_xlabel("exact P(bracket is type k)"), axs[1].set_ylabel("network: P(close $k$) / P(any close)")
    axs[1].set_aspect("equal"), axs[1].set_xlim(0, 1), axs[1].set_ylim(0, 1)
    r = np.corrcoef(wx[m].ravel(), pc[m].ravel())[0, 1]
    print("close-token share vs type posterior: corr", round(float(r), 4), "positions", int(m.sum()))
    fig.subplots_adjust(wspace=0.15)
    save(fig, "nonergodic")


def dieout():
    """Typed opens: the parent's Mess3 state read at the child's tokens (stack_split_types.py, README 16 December)."""
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    x = [0, 1, 2]
    ax.plot(x, [0.28, 0.07, 0.00], "-o", color=INK, lw=2, label="child of the same type")
    ax.plot(x, [0.39, 0.19, 0.09], "-o", color=TYPE_COL[1], lw=2, label="child of another type")
    ax.axhline(0.94, color=MUTED, ls="--", lw=1.2)
    ax.text(2, 0.89, "read at the parent's last token: 0.94", ha="right", va="top", fontsize=12, color=MUTED)
    ax.set_xticks(x, ["0–1", "2–4", "5+"]), ax.set_xlabel("child tokens read"), ax.set_ylabel("parent's state, $R^2$")
    ax.set_ylim(-0.03, 1.0), ax.legend(frameon=False, fontsize=12, loc="center right")
    save(fig, "dieout")


def events2():
    """Refresh and restore around an open and a close (hidden types; figures/data.json from the pilot analysis)."""
    import json
    D = json.load(open("figures/data.json"))
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, key, tt, x0, lab0 in [(axs[0], "open_inside", "a child opens", -4, "#"), (axs[1], "close", "the child closes", -3, "close")]:
        d = D[key]
        xs = np.arange(x0, x0 + len(d["exact"]))
        ax.axvspan(-0.45, 0.45, color="#efeee9")
        ax.axhline(1 / 3, color=MUTED, lw=0.8, ls=":")
        ax.plot(xs, d["exact"], color=INK, lw=2, label="exact")
        imp = np.array([np.nan if v is None else v for v in d["implied"]], dtype=float)
        ax.plot(xs, imp, "o", color=TYPE_COL[1], ms=6, label="network (its close-token probabilities)")
        ax.set_title(tt, fontsize=14)
        ax.set_xticks(xs, [lab0 if v == 0 else f"{v:+d}" for v in xs])
        ax.set_xlabel("tokens from the event")
        ax.set_ylim(0.2, 0.9)
    axs[0].text(-4, 0.35, "prior 1/3", fontsize=11, color=MUTED)
    axs[0].set_ylabel("P(active bracket is type $k^*$)")
    axs[0].legend(loc="lower center", bbox_to_anchor=(1.05, 1.12), ncol=2, frameon=False, fontsize=12)
    save(fig, "events2")


def shortcuts2():
    """Hidden types: the network against Bayes with one step removed (README 'Shortcuts'; all tokens)."""
    rows = [("the child continues the parent's belief\n(no reset at an open)", 258.1),
            ("brackets at one depth merged\n(depth tag only)", 46.2),
            ("the type is never inferred", 46.1),
            ("the parent is forgotten at a close", 18.7),
            ("recent tokens, not the bracket's own", 2.1),
            ("network (4 layers)", 1.2)]
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    y = np.arange(len(rows))[::-1]
    for (n, v), yy in zip(rows, y):
        net = n.startswith("network")
        ax.barh(yy, v, color=TYPE_COL[1] if net else "#c9c8c0", height=0.62)
        ax.text(v * 1.12, yy, f"{v:g}", va="center", fontsize=12, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=12)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xscale("log"), ax.set_xlim(0.8, 700)
    ax.set_xlabel("excess loss over Bayes, mnat/token")
    save(fig, "shortcuts2")



def prism(run="runs/mess3_two_two_d128_L4_T128_s0"):
    """K = 2 hidden types: the joint belief over (type, state) lives in a 5-simplex. The linear map sending vertex
    (type k, state s) to (corner s of a triangle, height k) shows it as a prism: type 0's fractal on the floor,
    type 1's on the roof, mixtures in between at height P(type 1). Exact and network (linear readout) side by side;
    then the type posterior along single brackets, exact against the network's close-token probabilities."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    args, proc, model = network(run)
    T, K, S = args["T"], proc.K, proc.S

    def feats(n, seed):
        st = algorithm.run(proc, proc.sample(n, T, np.random.default_rng(seed))[0])
        X, P = [], []
        for a in range(0, n, 128):
            x = torch.from_numpy(st["read"][a:a + 128])
            X.append(trace(model, x, want_attn=False)[1][-1].double().numpy())
            with torch.no_grad():
                P.append(torch.softmax(model(x).double(), -1).numpy())
        return st, np.concatenate(X).reshape(n * T, -1), np.concatenate(P).reshape(n, T, -1)
    fit, X, _ = feats(768, 2026)
    show, Z, Pn = feats(512, 7)
    Y = (fit["state"] * fit["w"][..., None]).reshape(len(X), -1)
    mx, my = X.mean(0), Y.mean(0)
    W = np.linalg.solve((X - mx).T @ (X - mx) + 1e-4 * len(X) * np.eye(X.shape[1]), (X - mx).T @ (Y - my))
    ex = (show["state"] * show["w"][..., None]).reshape(-1, K, S)
    rd = ((Z - mx) @ W + my).reshape(-1, K, S)
    print("joint readout R^2", round(r2_(ex.reshape(len(ex), -1), rd.reshape(len(rd), -1)), 3))
    idx = show["index"].reshape(-1)
    keep = np.flatnonzero(idx >= 1)
    keep = np.random.default_rng(0).permutation(keep)[:40000]

    def xyz(J):
        J = np.clip(J, 0, None)
        J = J / np.maximum(J.sum((-1, -2), keepdims=True), 1e-9)
        xy = J.sum(1) @ CORNERS                 # sum over type of weight * corner of its state
        return xy[:, 0], xy[:, 1], J[:, 1].sum(-1)
    c0, c1 = np.array(matplotlib.colors.to_rgb(TYPE_COL[0])), np.array(matplotlib.colors.to_rgb(TYPE_COL[1]))
    fig = plt.figure(figsize=(14, 5.2))
    for i, (J, title) in enumerate([(ex, "exact"), (rd, "network")]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        x, y, z = xyz(J[keep])
        col = np.clip((1 - z)[:, None] * c0 + z[:, None] * c1, 0, 1)
        ax.scatter(x, y, z, s=0.4, c=col, lw=0, alpha=0.5, depthshade=False, rasterized=True)
        for h in (0, 1):
            P_ = np.vstack([CORNERS, CORNERS[:1]])
            ax.plot(P_[:, 0], P_[:, 1], h, color="#9a998f", lw=0.8)
        for c in CORNERS:
            ax.plot([c[0], c[0]], [c[1], c[1]], [0, 1], color="#c9c8c0", lw=0.6)
        ax.view_init(elev=28, azim=-58)
        ax.set_axis_off(), ax.set_title(title, fontsize=15)
        ax.set_box_aspect((1, SQ, 0.95), zoom=1.25)
        if i == 0:
            ax.text(1.05, 0, 0, "type 1", color=TYPE_COL[0], fontsize=12)
            ax.text(1.05, 0, 1, "type 2", color=TYPE_COL[1], fontsize=12)
    # single brackets: type posterior, exact (line) against the network's close-token share (dots)
    ax = fig.add_subplot(1, 3, 3)
    pc = Pn[..., proc.CLOSE0:proc.VOCAB]
    pc = pc[..., 1] / pc.sum(-1)
    own, w, idx2 = show["own"], show["w"], show["index"]
    shown = 0
    for b in range(len(own)):
        for o in np.unique(own[b]):
            pos = np.flatnonzero((own[b] == o) & (idx2[b] >= 0))
            if o < 1 or len(pos) < 14 or shown >= 6:
                continue
            pos = pos[:20]
            col = TYPE_COL[1] if w[b, pos[-1], 1] > 0.5 else TYPE_COL[0]
            ax.plot(idx2[b, pos], w[b, pos, 1], "-", color=col, lw=1.6, alpha=0.8)
            ax.plot(idx2[b, pos], pc[b, pos], "o", color=col, ms=3.5, alpha=0.9)
            shown += 1
        if shown >= 6:
            break
    ax.plot([], [], "-", color=MUTED, label="exact P(type 2)"), ax.plot([], [], "o", color=MUTED, label="network: P(close 2) / P(any close)")
    ax.set_xlabel("tokens read in the bracket"), ax.set_ylabel("P(type 2)"), ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(wspace=0.05)
    save(fig, "prism")


def r2_(Y, P):
    return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())



def planes2(run="runs/mess3_two_two_d128_L4_T128_s0"):
    """K = 2 hidden types as two planes: every token holds a state belief under each type (one triangle per type),
    drawn with opacity = P(that type). Top: exact. Bottom: network (states by linear readout; opacity from the
    network's own close-token probabilities). Right: the type posterior along single brackets."""
    args, proc, model = network(run)
    T, K, S = args["T"], proc.K, proc.S

    def feats(n, seed):
        st = algorithm.run(proc, proc.sample(n, T, np.random.default_rng(seed))[0])
        X, P = [], []
        for a in range(0, n, 128):
            x = torch.from_numpy(st["read"][a:a + 128])
            X.append(trace(model, x, want_attn=False)[1][-1].double().numpy())
            with torch.no_grad():
                P.append(torch.softmax(model(x).double(), -1).numpy())
        return st, np.concatenate(X).reshape(n * T, -1), np.concatenate(P).reshape(n, T, -1)
    fit, X, _ = feats(768, 2026)
    show, Z, Pn = feats(768, 7)
    Y = fit["state"].reshape(len(X), -1)
    mx, my = X.mean(0), Y.mean(0)
    W = np.linalg.solve((X - mx).T @ (X - mx) + 1e-4 * len(X) * np.eye(X.shape[1]), (X - mx).T @ (Y - my))
    ex = show["state"].reshape(-1, K, S)
    rd = ((Z - mx) @ W + my).reshape(-1, K, S)
    pc = Pn[..., proc.CLOSE0:proc.VOCAB]
    w_net = (pc / pc.sum(-1, keepdims=True)).reshape(-1, K)
    w_ex = show["w"].reshape(-1, K)
    keep = np.flatnonzero(show["index"].reshape(-1) >= 1)
    keep = np.random.default_rng(0).permutation(keep)[:60000]
    fig = plt.figure(figsize=(14, 6.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.35], wspace=0.08, hspace=0.12)
    for r, (st, w, lab) in enumerate([(ex, w_ex, "exact"), (rd, w_net, "network")]):
        for k in range(K):
            ax = fig.add_subplot(gs[r, k])
            p = np.clip(st[keep, k], 0, None)
            p = p / np.maximum(p.sum(-1, keepdims=True), 1e-9)
            xy = p @ CORNERS
            rgba = np.zeros((len(keep), 4))
            rgba[:, :3] = matplotlib.colors.to_rgb(TYPE_COL[k])
            rgba[:, 3] = np.clip(w[keep, k], 0, 1) ** 1.5 * 0.7
            o = np.argsort(rgba[:, 3])
            ax.scatter(xy[o, 0], xy[o, 1], s=0.8, c=rgba[o], lw=0, rasterized=True)
            ax.add_patch(plt.Polygon(CORNERS, closed=True, fill=False, ec="#b9b8b0", lw=0.8))
            ax.set_xlim(-0.03, 1.03), ax.set_ylim(-0.03, SQ + 0.03), ax.set_aspect("equal"), ax.axis("off")
            if r == 0:
                ax.set_title(f"state, if type {k + 1}", fontsize=14, color=TYPE_COL[k])
            if k == 0:
                ax.text(-0.08, SQ / 2, lab, rotation=90, ha="right", va="center", fontsize=14, color=MUTED)
    ax = fig.add_subplot(gs[:, 2])
    own, wx, idx2 = show["own"], show["w"], show["index"]
    pcn = Pn[..., proc.CLOSE0:proc.VOCAB]
    pcn = pcn[..., 1] / pcn.sum(-1)
    shown = 0
    for b in range(len(own)):
        for o in np.unique(own[b]):
            pos = np.flatnonzero(own[b] == o)
            pos = pos[idx2[b, pos] >= 0][:20]
            if o < 1 or len(pos) < 14 or shown >= 6:
                continue
            col = TYPE_COL[1] if wx[b, pos[-1], 1] > 0.5 else TYPE_COL[0]
            ax.plot(idx2[b, pos], wx[b, pos, 1], "-", color=col, lw=1.8, alpha=0.8)
            ax.plot(idx2[b, pos], pcn[b, pos], "o", color=col, ms=4, alpha=0.9)
            shown += 1
        if shown >= 6:
            break
    ax.plot([], [], "-", color=MUTED, label="exact"), ax.plot([], [], "o", color=MUTED, label="network: P(close 2) / P(any close)")
    ax.set_xlabel("tokens read in the bracket"), ax.set_ylabel("P(type 2)"), ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=12, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.text(19, -0.18, "colour: the type the bracket turns out to be", ha="right", fontsize=11, color=MUTED, transform=ax.transData)
    save(fig, "planes2")


if __name__ == "__main__":
    what = sys.argv[1:] or ["fractals", "arcs", "bars", "more"]
    for w in what:
        globals()[w]()
