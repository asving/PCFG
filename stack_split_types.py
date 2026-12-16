# python stack_split_types.py   (from PCFG/). Is the parent's belief readable during a child of a DIFFERENT type (typed opens)? Light check on an existing checkpoint.
import sys, runpy
sys.path.insert(0, ".")
sys.argv = ["stack.py", "runs/mess3+open_night_d128_L4_T128_s0"]
g = runpy.run_path("stack.py")
np, X, bel, own, p, train, fit, r2, proc, ref = [g[k] for k in "np X bel own p train fit r2 proc ref".split()]
read = ref["read"]
typ_of = lambda pos: read[np.arange(len(read))[:, None], np.maximum(pos, 0)] - proc.OPEN0   # type named by an open token
child_open = own                                   # bracket active at t (opened at own[t])
parent_open = np.take_along_axis(own, np.maximum(p[1], 0), 1)
m = (p[1] >= 0) & (child_open >= 1) & (parent_open >= 1)       # both brackets' types named by tokens
same = typ_of(child_open) == typ_of(parent_open)
target = np.take_along_axis(bel, np.maximum(p[1], 0)[..., None], 1)
for name, sel in [("same type", same), ("different type", ~same)]:
    k = m & sel
    a = r2(target[k & ~train], fit(X[k & train], target[k & train])(X[k & ~train]))
    print(f"parent's belief at child tokens, child {name}: R^2 {a:.3f}  (n = {int((k & ~train).sum())})")
idx = ref["index"]
for name, sel in [("same type", same), ("different type", ~same)]:
    for lo, hi in [(0, 1), (2, 4), (5, 999)]:
        k = m & sel & (idx >= lo) & (idx <= hi)
        a = r2(target[k & ~train], fit(X[k & train], target[k & train])(X[k & ~train]))
        print(f"  {name}, child tokens read {lo}-{hi}: R^2 {a:.3f} (n = {int((k & ~train).sum())})")
print("belief dim", bel.shape[-1], "K S", proc.K, proc.S)
B = target.reshape(target.shape[:2] + (proc.K, proc.S))
pt = np.clip(typ_of(parent_open), 0, proc.K - 1)
st = np.take_along_axis(B, pt[..., None, None].repeat(proc.S, -1), 2)[..., 0, :]
st = st / np.maximum(st.sum(-1, keepdims=True), 1e-12)
print("state only (parent's Mess3 state under its own type):")
for name, sel in [("same type", same), ("different type", ~same)]:
    for lo, hi in [(0, 1), (2, 4), (5, 999)]:
        k = m & sel & (idx >= lo) & (idx <= hi)
        a = r2(st[k & ~train], fit(X[k & train], st[k & train])(X[k & ~train]))
        print(f"  {name}, child tokens read {lo}-{hi}: R^2 {a:.3f}")
# the parent's state read at its own last token, same subsets, with a probe fitted the same way (ceiling)
Xp = np.take_along_axis(X, np.maximum(p[1], 0)[..., None], 1)
k = m
print("ceiling, read at p_1:", round(r2(st[k & ~train], fit(Xp[k & train], st[k & train])(Xp[k & ~train])), 3))
