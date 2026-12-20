# Two questions at the same close · 2026-12-19

**The network learns to retrieve an opening tag much earlier than it learns to decode a large subtree.** Both outputs use the same positions, training examples and residual stream. Early in training, disabling different attention heads selectively disrupts the two outputs in both seeds. The tag effect persists to the end in only one seed.

This is a supervised diagnostic with one grammar and two training seeds. [Branch prediction](BRANCH_GRID.md) tests what survives under ordinary next-leaf training. [The factorization note](FACTOR.md) treats the distinction between routing, recursive messages and ambiguous boundaries.

## Experiment

Serialize a 16-leaf tree recursively. A leaf emits its label. An internal node emits a uniform random opening tag, its two subtrees and an untyped close. There are four tags and four labels. As in [BRANCH.md](BRANCH.md), a parent chooses uniformly from two disjoint child-pair rules per label, with the table determined by span scale. Shapes are either balanced or drawn by recursively splitting uniformly at a gap.

At every close, train the same causal transformer to predict (i) its opening tag and (ii) its node label. Average the two cross entropies. Earlier answers never enter the input. This can also be interpreted as evaluating a query inserted at a uniformly selected close, averaging over all 15 possible placements. Both Bayes losses are exactly zero. A stack retrieves the opening tag and a unique inverse rule retrieves the parent from two decoded children. An independent decoder checks both answers from each prefix.

Four layers, four heads, width 64, 46 positions, 6,000 updates with batch 32, grammar seed 0. [Generator and trainer](cluster/joint/joint.py), [raw logs](cluster/out/joint/), [summary](runs/joint_summary.txt) from `python joint_report.py`. The two models per shape share 1,024 held-out examples. One grammar limits generalization.

## Acquisition

First logged step with error below 5% at that and every subsequent evaluation on random trees. The two seeds agree in each cell. The final column is label error at 6,000 steps. Tag error rounds to zero for these spans at the end.

| Leaves under the close | Tag | Label | Final label error, seeds 0 / 1 |
|---|---:|---:|---:|
| 2 | 250 | 500 | 0 / 0% |
| 4 | 500 | 1,500 | 0 / 0% |
| 8 | 500 | 6,000 | 2.24 / 4.04% |
| 16 | 250 | >6,000 | 12.40 / 11.62% |

The root tag is a position shortcut because it is always first. Even excluding the root, acquisition separates. On the fixed tree, both outputs were below 5% on all these spans by 500 steps, including the root. Dense intermediate supervision makes this small balanced hierarchy easy. The label curve is sensitive to the distribution of shapes.

This does **not** show exponential time in tree depth. The check at equal span is informative. Among four-leaf nodes, balanced versus height-three label errors at 500 steps were 37.2 vs 49.0% and 39.1 vs 46.5%. Both shapes crossed by 1,500. At the root, taller trees were sometimes easier, with height-eight final errors 11.2 / 7.1% versus height-six 13.1 / 14.5%. Span, frequency, available positional shortcuts and depth are different variables. We did not independently vary maximum training depth here.

## Intervention and address test

[heads.py](cluster/joint/heads.py) zeros one attention head's value output at all positions before the block's output projection. On 256 validation trees choose the head maximizing the change in tag error minus the change in label error, then the head minimizing it. Report both changes on 2,048 independent trees, excluding the root. Units are percentage points. Within each pair, the first number is the tag effect and the second the label effect.

| Step | Seed | Head selected for tag | Head selected for label |
|---|---:|---:|---:|
| 500 | 0 | +4.96 / +0.23 | +0.97 / +29.30 |
| 500 | 1 | +10.24 / −0.29 | +0.10 / +7.68 |
| 1,500 | 0 | +0.09 / +0.03 | +0.76 / +45.22 |
| 1,500 | 1 | +30.39 / +3.32 | −0.02 / +18.59 |
| 6,000 | 0 | +0.02 / +0.22 | +0.45 / +53.51 |
| 6,000 | 1 | +32.52 / +0.68 | +0.32 / +22.73 |

[Sequence standard errors and head indices](runs/joint_summary.txt) are included for all interventions. The label-sensitive head remains in block two for both seeds. This establishes dependence on a head, without identifying which operation it performs.

[address.py](cluster/joint/address.py) uses 2,048 further trees. Among non-root spans of at least three leaves, the 500-step tag heads attend most to the matching opener 94.65 / 96.36% of the time. For a position control, match the query and key indices across different trees, require a close and an open at those indices and compare true matches to unrelated opens. Keep cells with at least five examples of each kind and weight by the number of matches. Mean attention was .750 / .761 on matches versus .076 / .048 on controls. By step 6,000 the selected heads reach 99.3 / 100% top-one accuracy, even though removing the seed-0 head barely affects tag error. Attention alone overstates causal necessity.

The direct readout makes the separation measurable but builds the two objectives into training. Replication across grammars, label-state probes, and a test of the same head separation under next-token supervision are still open.
