# Two influences on one next token · 2026-12-20

[Main answer](DECOMPOSITION.md) · [Figure](runs/decomposition.pdf) · [Marginal signal bound](CONTRACTION.md)

The [earlier diagnostic](JOINT.md) explicitly asked for two answers at every close. Here one language model predicts every token with one softmax. It never sees the internal labels and has no auxiliary loss. The two influences on its predictions can still be distinguished by interventions.

## A finite PCFG with a known Bayes law

Choose an ordered full binary tree with ten leaves. A leaf emits an independent uniform colour in 0..3, also its state. Each internal node emits a uniform opening tag, its left and right subtrees, a closing marker and one random continuation bit. There are 37 tokens plus the input start symbol. A table f maps the two child states to a parent state in 0..3, reused throughout the tree. Each state occurs four times in the table. The resulting states are uniform at each node, and disjoint subtrees are independent given shape.

Write T for the opening tag as ±1 and L for the high bit of the parent state as ±1. The continuation probability is

    P(1 | prefix) = .5 + .22 T + .22 L.

This is a PCFG. A root production can choose the shape and a uniform root state. At a node with given state, draw one of its four child pairs uniformly, and draw the opening tag and continuation as above. The probability of each ten-colour assignment is then 4⁻¹⁰. All prefix probabilities are exact. A trie sums the masses of compatible structural prefixes. Values already observed have the same likelihood for all compatible shapes since previous closes already determine their child spans. At each close, evaluate f bottom up. [Checks](runs/mix_check.txt) verify all 4,862 tree masses, independent decoding and 500 full chain probabilities per grammar.

Half the training examples contain an eight-leaf subtree. Its height, in edges, is uniform from three through seven. Every batch of 80 includes eight examples per height. Conditional on height, choose uniformly over compatible trees. The six outer contexts are equally likely at every height. The other half use the remaining 2,288 trees. This equalizes the focal query count, span, location distribution and total length. Other nodes still provide different amounts of practice. A second condition keeps only one internal shape per focal height, retaining all six outer contexts.

The main network has four layers, four heads, width 96 and learned positions. Training uses online batches and ordinary next-token cross entropy. We compare three random balanced tables and three Latin squares (independently permuted rows, columns and entries of addition mod four), two seeds per table except where specified. Each Latin row and column is a permutation, so either child alone is uninformative about its parent.

## Separating the effects

At the eight-leaf continuation let v be the difference of the model's probabilities for 1 and 0, divided by .44. Under Bayes, v = T + L. Regress v on T and L jointly with an intercept. Gains of one are correct on these directions. This test misses miscalibration in other directions and gains may exceed one. [Full results](runs/mix_summary.txt) report exact-law KL averaged over sampled inputs, plus independent tests on 10,000 fresh examples per fit.

| Training | Table | Tag gain | Label gain | Tag gain by flipping opener |
|---|---|---:|---:|---:|
| 1k | Balanced | .794 | .093 | .788 |
| 4k | Balanced | .980 | .274 | .980 |
| 12k | Balanced | .999 | .530 | 1.002 |
| 12k | Balanced, one shape per height | 1.008 | .509 | 1.006 |
| 12k | Latin | .999 | ≈0 | .999 |

The flip changes the focal opening tag only. Nothing else before this continuation is downstream of that tag. We measure the mean signed half-difference in v. An unrelated opener or a tag-independent predictor gives zero in expectation.

**Internal intervention.** Zero one attention head's output everywhere before the output projection. On 750 validation trees select the largest tag-gain drop minus label-gain drop, and separately the smallest. On the independent 10,000 trees, all six balanced fits had two distinguishable heads. Removing the first reduced tag gain by .964–1.009 with label changes from −.032 to .225 in the same drop convention. Removing the second reduced label gain by .172–.342 while tag drops ranged from −.051 to .011. Some effects overlap. This establishes selective dependence, without assuming the selected head implements a complete algorithm. [Code](cluster/mix/test.py).

## Leaf depth at equal span, length and height

A taller tree can have an easier shortcut. At 4k, mean label gain at height seven was .383 versus .147 at height three. A maximally tall tree has a leaf directly under its root. The balanced tree has none. To isolate distance through rules, use exactly the same maximally tall trees and vary **which leaf changes**. All eight leaves participate, with one each at path lengths one to six and two at seven.

Condition on all other leaves in the prefix, its structure, opening tags and previous outcomes. For each of four possible replacements of the selected leaf, recompute the likelihood of the observed continuation bits at its strict ancestors below the focal node. Normalize those products to obtain the exact conditional probabilities. All alternatives have positive mass. With that conditional expectation denoted by E*, report

    E[Cov*(v,L)] / E[Var*(L)].

Any predictor ignoring the selected leaf scores zero. Bayes scores one. This discounts cases where the leaf cannot change the high bit, or where earlier outcomes already predict the effect. All 384 placements and orientations have eight independent draws each. [Code](cluster/mix/path.py), [per-fit outputs and controls](runs/path_summary.txt).

| Updates | Tag flip | 1 rule | 2 | 3 | 4 | 5 | 6 | 7 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1k | .839 | .171 | .018 | .001 | .001 | .000 | .000 | .000 |
| 4k | .985 | .405 | .185 | .042 | .007 | .001 | −.001 | .000 |
| 8k | .954 | .509 | .314 | .143 | .047 | .012 | .002 | .001 |
| 16k | .994 | .643 | .476 | .331 | .186 | .084 | .037 | .019 |
| 32k | 1.005 | .778 | .679 | .580 | .471 | .357 | .246 | .193 |
| 48k | .999 | .848 | .776 | .704 | .621 | .515 | .412 | .350 |

These runs have their own 48k cosine schedule. At 48k, for every adjacent pair of depths from 2 vs 3 through 6 vs 7, restricting to common token lags and averaging those lags equally gives the larger gain to the shallower path in all six fits. Depths 1 and 2 have no common lag. At 8k, 6 vs 7 was still near zero and only two fits showed that ordering. Orientation, siblings and label sensitivity still differ across depths.

**Testing a literal exponential.** The first logged steps at which the mean gain stayed above .25 were 2k, 8k, 16k, 24k, 32k, 48k and 48k. If a single geometric law t(d) = c rᵈ described monotone crossings, the first two intervals require r > 2. Depths five and seven require r² < 2, since the former crosses after 24k and the latter by 48k. Each individual fit also has incompatible intervals at thresholds .10 and .25. This descriptive test uses the observed curves without sampling-error adjustments. It rejects a simple constant multiplier over these depths. It leaves asymptotic growth open. [A restricted detector](CONTRACTION.md) does have an exponential sample lower bound.

## How the Latin failure changes with training

From scratch at 12k, Latin models paid 132.891 mnat per continuation. The analytic tag-only cost is 132.896. A four-symbol control appends a random low bit within the continuation token, with cost 132.909. Making the low bit informative about the full state raises excess to 303.144, close to the corresponding tag-only 302.998. The high-bit response remains within .0004 of zero in each fit. Exchanging two table entries from different rows and columns restores nonzero child marginals while retaining identical label frequencies. All six fits now get focal label gains of .181–.257. [Results](runs/mix_summary.txt) and [ideal costs](runs/mix_bound.txt).

For the longer comparison, pair one training seed per Latin table with an identical initialization, random draws and optimizer. Use the exchanged table only for the first 5,984 updates in one arm, then revert to the true table without resetting weights or optimizer. Test on the original table throughout. After 48k, the cold models give essentially zero label gain even on two-leaf spans. With the temporary exchange the mean gain is .999 at two leaves, .401 at eight and .165 at ten. Mean gain on eight-leaf **height-seven** subtrees is .206. Earlier continuation outcomes can now help in addition to the leaf values. The paired change implicates training history. It does not isolate a unique gradient mechanism. [Results](runs/path_summary.txt).

## Which states become readable?

[Linear probes](cluster/mix/probe.py) use 7,500 examples to fit ridge regression on centered layer-normalized residuals at the close immediately before the continuation. Test on 7,500 independent examples. High and low refer to the bits of the true four-state label. The low bit never directly controls this node's outcome in the binary task. The first pair is the first completed two-leaf constituent within the focal span.

| Table and step | Focal tag R² | Focal high | Focal low | First pair high | First pair low |
|---|---:|---:|---:|---:|---:|
| Balanced, untrained | .292 | .023 | .016 | .245 | .155 |
| Balanced, 1k | .859 | .080 | .041 | .659 | .312 |
| Balanced, 8k | .991 | .415 | .162 | .992 | .825 |
| Balanced, 48k | .992 | .920 | .373 | .998 | .850 |
| Latin, 48k | 1.000 | −.004 | −.004 | −.004 | −.004 |
| Latin, temporary exchange, 48k | .997 | .383 | .015 | 1.000 | .747 |

At 48k in the balanced fits, the focal tag was already readable at block three with R² .994, versus .446 for the high bit, which rose to .920 at block four. [Blockwise results](runs/probe_report.txt). Negative R² signifies performance below a mean baseline. Linear probes can miss nonlinear representations, and a readable bit need not be causally used.

## Depth outside training

In the capped condition, training trees have total height at most seven and focal height 3, 4 or 5. The comparison condition replaces height 4 by 7. Both use 10% per included height and 70% identical nonfocal trees. On a common test, height-seven focal subtrees have total tree height eight or nine. At 24k, tag gain on these cases was .999 extrapolating and 1.002 with exposure. Label gain was .633 versus .666. On height four, it was .912 with exposure versus .788 when skipped. Each difference in label gain had the same sign across all six pairs. The held-in height-three results also differed (.994 vs .910), so the replacement changes difficulty elsewhere. The experiment controls sequence length and span. It does not establish generalization to arbitrary depths. [Results](runs/depth_report.txt).
