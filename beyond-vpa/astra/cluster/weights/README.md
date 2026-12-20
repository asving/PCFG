# Reproducing the parse-weighting experiments

Read [the findings](../../WEIGHTS.md) and [the exact inference argument](../../WEIGHTS_THEORY.md). Run these commands in the astra directory in the project Python environment. The reports require the collected files under cluster/out.

```sh
python cluster/weights/check.py
python weights_count.py
python weights_report.py summary
python weights_report.py patches
python weights_report.py audit follow
python weights_growth.py
python weights_detail.py
python weights_plot.py
```

The growth report verifies every fetched file against the original md5 manifests, including the base grid. The analysis uses NumPy, PyTorch and Matplotlib. The outputs in runs/ are weights_check.txt, weights_count.txt, weights_summary.txt, weights_patch.txt, weights_follow.txt, weights_growth.txt, weights_detail.txt and weights.pdf or weights.png.

## Training and scoring

The model in blocks.py is the earlier causal pre-norm network with learned positions, width 64, four heads and 2, 4 or 6 blocks. Training uses full next-token cross entropy over all 4n+1 targets, including the deterministic delimiter. There is a dedicated BOS as input. Each update uses 64 fresh sequences. AdamW uses .9/.98 betas, default .01 decay, gradient norm clipping at one, 250-step warmup, .0015 peak scale and cosine decay over 6,000 steps. The CUDA graph starts after eight eager updates. Training seeds 0 and 1 use independent streams from seeds 907 and 908. Evaluation uses the same 2,048 examples at every checkpoint for a given law and length, from seed 815. Excess is the average exact conditional KL over these sampled prefixes. Training steps and sequences match across layers, FLOPs and parameter counts differ.

Base trials train the six laws in law.py at lengths 8, 16, 32 for 108 fits. growth.py adds 54 fits for the schedule controls including six intentional-equivalent repetitions at n=32 where the group counts coincide. polarity.py adds 12 independently initialized training runs using the same two seed values at n=16, L6. Polarity packs the fair orientation into the last vote alphabet. Its CE has one extra fair bit per frame in expectation. The return entropy is unchanged. For polarity use only the KL entries in stats.json. Local and extra gain fields are unused placeholders there.

For the other fits, local gain regresses the model answer preference on the exact preference given just its frame's votes. Extra gain uses the difference between full and local Bayes. Both are centered at .5, with a least-squares slope and no intercept. These are orthogonal in population by conditional expectation. Gain 1 indicates matched amplitude along the target, with possible remaining error. Logging steps are 0, 100, 250, 500, 1000, 2000, 3000, 4000, 6000. The figure plots means, and raw per-seed records remain under each fit.

## Readouts and interventions

At n=16, probe.py enumerates the joint path weights and compares marginals against the small recursion, using float64 accumulation for the consistency checks. Each position and layer has its own centered linear ridge regression. The penalty is .001 times the mean diagonal of the centered feature Gram matrix plus a small numerical floor. The 1,024-feature concatenated frame readout uses .015. The joint readout computes the equivalent test-to-training linear map before multiplying by all targets. The split is 4,096/4,096 fresh sequences, seed 814903. R² uses the training mean as baseline. For vector readouts we sum squared errors over columns before dividing. For maps each target coordinate has its own score. Negative scores are clipped only for color display. Top-three uses PyTorch topk at every answer, recomputing from the full posterior after each observation. The [first-answer lower bound](../../WEIGHTS_THEORY.md) avoids dependence on tie ordering.

In patch.py and sizedtest.py, each paired sample selects a frame uniformly, including the outermost for own-vote changes and excluding it for early-vote resampling. All nonintervened input tokens are identical. The latter intervention resamples noise on earlier triples with the path fixed. There are 4,096 pairs. For each cut the five groups are the changed source, remaining focal tokens, later triples, previous query positions and current query. In the past intervention all three focal tokens form the second group. Later irrelevant positions can be assigned arbitrarily by causality. For subset S the score is the inner product of the hybrid prediction change and Bayes change divided by the squared norm of the Bayes change. Average incremental contribution over all group orders gives the Shapley effect. Gains can be negative. ESS is the squared sum of squared changes divided by the sum of fourth powers. Paired standard errors describe variation across intervention pairs only.

swap.py and cross.py use first-two-vote patterns 01 and 10 with equal probabilities, with the other tokens from the shared sample. This is a designed contrast. The shared-bit case fixes total vote count to a tie and uses the deepest query. For reveal the operative perturbation flips the perfect last vote. In cross.py the recipient is always the initial example. For opposite orientation we subtract two single-region patches from donor examples with that orientation, differing in the intervened vote. This cancels the effect of replacing orientation alone. Every residual patch is followed by a full forward pass through the remaining blocks. Hybrid activations can be outside the training distribution.

## Launch order

[weights_run.py](../../weights_run.py) assembles the local definitions and prints detached in-memory Python commands. The programs depend on the indicated prelude, so run them through this launcher. The cluster file watcher is unavailable here. Use the AGENTS.md rules before provisioning pods. For each assigned pod index i from 0 through 5, run the emitted command on its single GPU over SSH. Keep the same indices throughout. File paths are relative to /home/dev/out. Use fresh output directories for a new experiment.

| Command to generate | Requires | Output directory |
|---|---|---|
| python weights_run.py i train | fresh | weights |
| python weights_run.py i probe | base n16 checkpoints | weights |
| python weights_run.py i patch | base n16 checkpoints | weights |
| python weights_run.py i swap | base n16 L6 | swap_wt |
| python weights_run.py i polarity | fresh | polarity_wt |
| python weights_run.py i cross | polarity checkpoints | cross_wt |
| python weights_run.py i growth | fresh | growth_wt |
| python weights_run.py i sizedtest | growth n16 L6 | sizedtest_wt |

The six base indices correspond in order to constant, linear, square, Markov, independent and reveal. Growth and sizedtest instead use index divided by two rounded down for switch, block and sqrt, with seed given by parity. Wait for the complete marker in the corresponding logs. The original workspace names were apwt0 through apwt5. [weights_fetch.py](../../weights_fetch.py) takes main, more or growth followed by the indices and calls branch_collect.py for shared archive and local checksums. The three groups contain 300, 96 and 168 files. The archive is under /mnt/simplex-shared/pcfg-beyond-vpa/ with the same relative directories. No active pods are needed for the local reports.
