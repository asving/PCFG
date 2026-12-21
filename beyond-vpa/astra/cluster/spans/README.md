# Boundary and learnability experiments · 2026-12-21

[Boundary findings](../../SPANS.md) · [Learning results and proofs](../../LEARNABILITY.md) · [Boundary figure](../../runs/spans.pdf) · [Learning figure](../../runs/barrier.pdf)

## Local verification

From PCFG/beyond-vpa/astra with the project Python, NumPy, PyTorch and Matplotlib, run the following. Checks use small deterministic cases. Reports read the collected files in cluster/out. The audit compares local file digests with original pod manifests and checks log completion.

```sh
python cluster/spans/check.py
python spans_check.py
python barrier_check.py
python spans_report.py summary
python spans_report.py long
python delay_report.py
python barrier_report.py
python spans_report.py audit spans longsp rest delay
python spans_plot.py
```

Corresponding outputs are in runs/ under spans_check.txt, spans_oracle.txt, barrier_check.txt, spans_summary.txt, spans_long.txt, delay_summary.txt, barrier_summary.txt, spans_audit.txt and the PDF/PNG pairs spans and barrier. barrier_report.py includes the count-preserving boundary controls. In the compact console reports an undefined no-answer control for branching and the undefined variance score for a deterministic route print as zero. Use the raw JSON for missing values.

## Protocol

* Architecture in blocks.py is the earlier causal pre-norm model, learned positions, width 64, four heads, GELU MLP of width 256 and no dropout. AdamW uses betas .9/.98, default weight decay .01, global clipping at one, 250-step warmup and cosine decay from .0015. CUDA graphs after eight eager updates. All fits optimize full next-token categorical CE on fresh synthetic sequences. No probe labels enter training. All reported KLs use natural logs and average exact conditional KL over sampled prefixes. Seeds also index online streams.
* Tiling and noncrossing models use batch 64 and two seeds. 108 base fits cover six conditions by lengths 12/24/36 and L2/4/6 with 6,000 updates. The long runs are 12 new 24,000-update fits at n=24 L6. Delayed flags add 18 fits. Compare the long and base results as different training schedules. Shared evaluation samples use seed 815 with 2,048 sequences per law and length. Controls labeled prior use shape prior probabilities and actual payloads. Hard picks the largest next-address mass, including a fair open option for branching. No-answers conditions on the entire source but ignores prior returns. Tiling gain is the regression coefficient of model probability minus prior-only probability on Bayes minus prior-only probability, with no intercept. It uses half of one plus the difference between the two answer probabilities, assigning off-alphabet probability equally. KL charges for all off-alphabet mass.
* For tilings the exact method in tiles.py returns both reverse and source-only marginals, and forward weights. trace.py divides the latter by observed prefix likelihoods to obtain probabilities for the chart items anchored at each possible tile boundary. A separate coordinate represents being inside a tile. For branching, catalan.py sums weighted completed spans and incomplete prefixes. The delayed-flag control in delay.py shifts the visible grammar by two mark positions and verifies equality of full sequence probabilities. The last flag is redundant, and a final marker is carried in the delimiter slot. All posterior probes use centered linear ridge regression per position with penalty .001 times the mean diagonal of the centered feature Gram matrix plus 10⁻⁵. R² pools squared errors over nonconstant targets relative to the fit mean. Fit/test use 4,096 disjoint examples each. Embedding and random-network readouts are available in the base logs.
* Interventions in trace.py, route.py, shuffle.py and delay.py each use 4,096 pairs. The current query predicts tile index floor(m/2) for tilings or the last endpoint for branching. For each cut replay all 32 donor subsets. Project each change in probability onto the exact paired Bayes difference and average marginal contributions over group orders (Shapley). A complete response has unit gain for Bayes. ESS is the squared sum of squared changes divided by the sum of fourth powers. SE is the norm of the pairwise estimating residuals divided by the total squared Bayes change. These measure pair sampling error, excluding network variability. Regions for tilings are before the candidate window, within it, later source tokens, previous queries and the query. In delayed runs the separator belongs to the source. For the pure branching contrasts the five regions are early ineligible, early eligible, later eligible, later ineligible and query. The boundary at half length separates early from later. The raw delta probes use changes in query residuals to predict changes in address distribution. The main probe and intervention conclusions use held-out pairs and two training seeds, with no claim about variation across all hyperparameters.
* Product and table runs use batch 80, 8,000 steps, 4 blocks, 16 inputs and a final deterministic answer. Test samples use seed 8325 for 8,192 dense examples and 8326 for 4,096 singleton trials. Only final-token metrics compare different training distributions. The first 32 product fits pair grammar choice and training seed. The 24 order fits cross the two choices of grammar and both seeds at k=8 and 16 for three schedules. Eight of these repeat dense and ordered cells from the first group. Count strata use 1,024 examples each, and causal bit changes use 2,048 new dense examples. Accuracy on a count stratum is the sign of the final two-logit difference against the label. For a selected bit j the causal statistic averages Y times the difference in predicted signed preference before and after the flip, divided by two. Model accuracy for the ordinary dense evaluations uses the full vocabulary argmax.
* Staging sets active count to min(k,1+floor(sk/6000)) for each 32-step buffer starting at step s. A fresh uniform subset of that size is active on each example. Shuffling reorders only the buffers with count strictly below k, with seed 74631. Dense tail examples use matched random streams. This is a fixed one-permutation control. The mixture instead draws a singleton with probability .2. The table experiment uses another 12 fits. Coverage is the fraction of test keys previously drawn during the 640,000 training examples. The table lookup harness also logs a second independent evaluation under the inherited singleton key, which has no special meaning for this law. The precomputed training tables and online draws can be regenerated from the seed.

## Cluster run matrix

Use AGENTS.md first. The launcher scripts print detached in-memory Python invocations assembled from the local source files. This is the runtime workaround for the unavailable sync watcher. Do not execute component files separately except for the checks above. Use fresh output locations or restore the original dependencies before a rerun. Jobs write outside the synced tree to /home/dev/out, with matching archive directories under /mnt/simplex-shared/pcfg-beyond-vpa. The original workspace names were apsp0 through apsp5 for the main runs and apdelay0 through apdelay2 for the last control. No pods need to be active to rerun local analysis.

| Command template, replace i with the shard index | Dependencies | Output |
|---|---|---|
| python spans_run.py i train | none | spans |
| python spans_run.py i trace | base n24 checkpoints | spans |
| python spans_run.py i long | none | longsp |
| python spans_run.py i route | base and long fits | longsp |
| python spans_run.py i shuffle | base and long fits | shuffle |
| python barrier_run.py i barrier | none | barrier |
| python barrier_run.py i order | none | order |
| python barrier_run.py i counttest | order fits | counttest |
| python barrier_run.py i table | none | table |
| python delay_run.py i | none | delay |

For spans, index order is two, linear, square, many, visible, catalan. The barrier indices map to k=1,2,4,6,8,16. The order and counttest indices map to k=8 for the first three, k=16 for the last three, with dense, staged and shuffled respectively within each group. Table indices set b=4,8,12,16,20,24. Delay indices 0,1,2 map to n=12,24,36. Watch for the complete marker in both logs. spans_fetch.py accepts spans, longsp or rest followed by indices. delay_fetch.py accepts just the indices. These use branch_collect.py for archival and checksum verification. The sets contain 276, 84, 232 and 48 files respectively. The 640 artifacts cover 206 training jobs, including the eight repeated cells.
