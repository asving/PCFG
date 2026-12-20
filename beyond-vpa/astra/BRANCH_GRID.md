# Hidden turns and binary branching, full grid · 2026-12-19

[Design](cluster/branch/README.md) and [pilot definitions](BRANCH.md). Each comparison holds samples and updates fixed across depths. The 72 training runs use width 128, four heads, online batch 64, 12,000 updates. Training seeds 0 and 1 are paired across modes within each family. Tree experiments use grammar seeds 0, 1 and 2. Known and hidden have identical leaf strings. Fixed uses balanced splits. Models receive the true outline in advance for known, an independent decoy for hidden and fixed.

[branch_grid_eval.py](branch_grid_eval.py) evaluates every saved checkpoint on 2,048 new examples per condition, sampling seed 91219. Loss here is mean KL above the exact predictor for that condition in mnat per colour on the last half of queries. The [full output](runs/branch_report.txt) lists training seeds within grammar seed, with sequence standard errors. Means below weight each fit equally. Repeated examples are possible, especially for the fixed tree with only 131,072 strings.

## Final excess above Bayes

| Process | 2 layers | 4 layers | 6 layers |
|---|---:|---:|---:|
| Visible turns | 0.019 | 0.011 | 0.012 |
| 80% accurate action cues | 7.267 | 5.031 | 4.222 |
| Blind turns | 3.759 | 2.348 | 1.974 |
| Fixed RHM | 0.278 | 0.184 | 0.177 |
| Random, outline given | 165.222 | 102.220 | 59.751 |
| Random, outline hidden | 5.107 | 4.803 | 4.688 |

The 80% cue condition had more excess than blind for each matched seed and layer count. It was still useful. Six layers recovered 22.04 of the 26.26 mnat available from noisy cues over exact blind prediction.

Depth helped most when the true outline was supplied. Each of six matched fits improved from two to four to six layers. Final six-layer losses were 90.35 / 101.48, 46.65 / 50.14 and 47.32 / 22.56 in grammar order. The shared average hides substantial grammar variation. In contrast, only two of six hidden-tree fits at six layers beat the four-leaf oracle by point estimate. No claim about statistical significance follows from this count.

## When does evidence from each level matter?

For each query give an exact observer the shape. Starting with no leaves, show it the preceding leaves inside the first, second, third and fourth ancestor in turn. Use the projection on each probability increment defined in [BRANCH.md](BRANCH.md). Zero is the expected score of any observer restricted to the previous level, one is Bayes. The shape column projects on the increment from position alone to shape alone. Values can exceed one. The following are six-layer averages over six fits with the random tree supplied.

| Updates | Shape | Parent | Grandparent | Third | Fourth | Excess |
|---:|---:|---:|---:|---:|---:|---:|
| 1,500 | .929 | .810 | .488 | .158 | .015 | 251.80 |
| 3,000 | .952 | .884 | .676 | .421 | .166 | 173.24 |
| 6,000 | .985 | .938 | .815 | .621 | .382 | 112.51 |
| 12,000 | .992 | .971 | .913 | .811 | .655 | 59.75 |

By 1,500 steps, the fixed-tree mean third and fourth gains were already .973 and .881. On the variable tree those effects develop much later. The high shape score measures use of shape-dependent marginal biases. It cannot establish that the model has learned stack routing. A predictor can exploit local outline features or correlations with observed leaves. The [joint experiment](JOINT.md) tests opener routing directly.

Giving the true outline is worth 616.41 mnat over the exact hidden law. The six-layer model saves 556.66 of that on average. Its remaining gap is large despite identical total conditional entropy to the balanced control. These small grammars leave several explanations open, including exposure to repeated balanced strings, less frequent deep subtrees, and the extra work of decoding an outline.

With the outline hidden, the best four-leaf observer leaves only 4.42 mnat late, and the eight-leaf observer 0.78. The six-layer model leaves 4.69 with gains .169 and .018 on evidence beyond four and eight. The small excess offers weak evidence of full parsing. In contrast, the blind stack model at six layers leaves 1.97 versus 14.53 from the last eight observations, with gain .889 beyond eight. The predictive value of resolving ambiguity depends strongly on the process.

## Audit

[branch_report.py](branch_report.py) verifies the four disjoint manifests, command digest, file sizes, complete logs and checkpoint steps. All 432 training files and 72 measurement files were checked against pod MD5 locally and on the shared store using [branch_collect.py](branch_collect.py). One truncated local transfer was retried and checked. [Execution details](cluster/branch/README.md) include the in-memory launcher. The plateau at a single training budget does not establish a lower bound. No length or depth extrapolation was tested.
