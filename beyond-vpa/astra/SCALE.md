# Hidden pops under changes in depth, source order and length

2026-12-16 · astra-pcfg · [process and baseline](TURN.md) · [planned comparisons](cluster/turn_scale/README.md) · [PDF figure](runs/scale.pdf)

**Six layers retain an advantage under both budget comparisons.** Longer training reduces the two-layer deficit, yet leaves 16.5–23.1 extra millinats per late read versus six layers. Matching parameter counts by widening the two-layer model leaves a larger gap. Reversing the source into queue order helps the shallow models when the action is hidden. With six layers the effect of order changes sign across seeds.

![Paired late losses for training budget, source order and length](runs/scale.png)

## Test design

The source contains iid letters. At each read the process gives a noisy copy of the current letter, then stays or advances with equal probability. A bit accompanying the colour reveals this action or is an independent decoy. Stack and FIFO reverse the presentation of the same source. Exact Bayes integrates over the latent address. For a suffix of w reads, the restricted predictor knows the complete source and cues but sees only those w colours. Gain beyond w is the projection of the prediction on the probability change due to the omitted colours. Bayes scores one and every strictly restricted predictor scores zero in expectation. See [derivation](TURN.md).

`scale.py` verified the 51 fit manifests against the launch grid, file sizes of 165 weights and 51 logs, and all logged evaluation steps. Including the manifests, that accounts for 267 files. It evaluated the final checkpoints, all 18 length-64 checkpoints at 6k and the prior 12 anchors. The tables use a new set of 2,048 independent 64-item samples. Taking the first 32 logical items and reads gives paired 32-item tests with identical Bayes predictions on those reads, checked numerically. The original 32-item estimates in TURN.md used a different test set. Late means the second half of reads in each task. All losses are KL from Bayes in mnat/read. Triples are seeds 0 / 1 / 2. Uncertainties in [the full output](runs/scale.txt) are one standard error over sequences, conditional on the trained model. There are only three training seeds.

## Training budget at 32 items

| Hidden stack | Late KL | Gain beyond eight |
|---|---|---|
| 2 layers, 12k | 50.06 / 44.89 / 60.52 | .286 / .408 / .331 |
| 2 layers, width 224, 12k | 45.71 / 35.54 / 39.08 | .442 / .397 / .442 |
| 2 layers, 36k | 27.45 / 28.64 / 33.56 | .491 / .574 / .503 |
| 4 layers, 12k | 17.21 / 18.73 / 18.94 | .777 / .752 / .745 |
| 4 layers, 18k | 13.61 / 13.98 / 14.27 | .805 / .790 / .795 |
| 6 layers, 12k | 10.71 / 12.19 / 10.46 | .851 / .832 / .858 |
| Optimal last eight | 19.93 ± .98 | 0 by construction |

The 36k / 18k / 12k runs match layers × updates, a proxy for computation at fixed width and length. Four layers at 18k narrow the gap to 2.90 ± .40, 1.79 ± .39 and 3.81 ± .48. Longer schedules expose the model to more examples and change the learning-rate trajectory. The wide model has 1.229M parameters and seven heads versus 1.200M and four heads at six layers. Neither comparison exactly matches FLOPs. These results establish a depth advantage under the tested budgets, leaving open how far further optimization might go.

## Order at 32 items and 12k updates

| Layers | Hidden FIFO | Hidden FIFO minus stack | Visible FIFO | Visible stack |
|---|---|---|---|---|
| 2 | 37.76 / 36.75 / 32.10 | −12.31 / −8.14 / −28.42 | 2.06 / 5.24 / 10.52 | 1.27 / 1.88 / .66 |
| 4 | 14.43 / 15.16 / 14.18 | −2.78 / −3.58 / −4.76 | .21 / .69 / .46 | .58 / .68 / .44 |
| 6 | 13.29 / 10.42 / 10.24 | +2.58 / −1.77 / −.22 | .26 / .61 / .01 | .59 / .04 / .10 |

Subtracting the visible order effect from the hidden one gives −13.10 / −11.50 / −38.28 at two layers, −2.42 / −3.58 / −4.78 at four, and +2.92 / −2.34 / −.13 at six. Physical source positions have different causal contexts across orders. Original runs matched initialization by physical position, so corresponding logical letters received different position vectors.

**Exploratory error decomposition.** At two layers the FIFO gain beyond eight is .227 / .238 / .287, below stack in each seed despite better KL. To locate its advantage, draw two independent histories conditional on the source, last eight colours and decoy bits (F), using the exact backward sampler in [relay.py](relay.py). Let e be the network probability vector minus Bayes. For two errors a,b on such a pair, E[a·b] = E‖E[e|F]‖² and E‖a−b‖²/2 is the remaining conditional variance. These components add to squared probability error. They do not decompose KL.

On 4,096 new pairs evenly divided over the 16 late reads, FIFO reduces squared error ×1000 by 5.36 / 4.11 / 11.77. The reductions in the component predictable given F are 4.62 ± .56 / 4.02 ± .56 / 11.05 ± .72. Thus most of the benefit is in a part of the error shared across older histories. This does not identify which computation improved. [scale_pairs.py output](runs/scale_pairs.txt)

**First-block intervention.** For physical source queries 4–27, resample the key and value from the source item d positions earlier, holding its positional embedding fixed. All other edges, including direct reads of that item by the read stream, keep the original input. The changed edge points to an earlier logical letter for FIFO and a later one for stack. Score the increase in late KL on 1,024 fresh sequences.

| Physical lag | Hidden stack, two layers | Hidden FIFO, two layers |
|---|---|---|
| 1 | 375 / 606 / 286 | 335 / 332 / 330 |
| 2 | 155 / 81 / 40 | 136 / 141 / 136 |
| 4 | 1 / 3 / 13 | 38 / 37 / 36 |

Visible controls change by at most 1.1 mnat. The prediction of uniformly greater FIFO reliance on lag one failed. Lag four does show a consistent order contrast. These hybrids can create inconsistent internal information. A large effect alone does not establish that the edge is necessary after retraining. [source_lag.py output](runs/source_lag.txt) · [follow-up request](cluster/source_context/README.md)

## Training at 64 items

| Layers | Hidden late, 6k | Hidden late, 12k | Hidden first 32, 12k | Visible late, 6k | Visible late, 12k |
|---|---|---|---|---|---|
| 2 | 153.12 / 122.17 / 111.72 | 125.54 / 87.92 / 78.84 | 53.16 / 35.22 / 31.03 | 7.90 / 10.16 / 3.58 | 5.76 / 5.61 / .49 |
| 4 | 59.50 / 56.23 / 63.79 | 36.48 / 34.25 / 35.20 | 14.11 / 12.72 / 12.78 | 2.44 / 2.04 / 1.00 | 1.10 / .76 / .09 |
| 6 | 38.12 / 34.99 / 31.45 | 20.21 / 16.97 / 16.44 | 8.63 / 7.18 / 6.95 | 4.01 / 1.86 / 3.84 | .35 / .75 / .02 |

The optimal last-eight and last-16 late costs are 39.46 ± 1.11 and 5.49 ± .46. At 12k, six layers beat the former across seeds and still trail the latter, while using information beyond 16 (gain .591 / .657 / .631). Four layers have gain .424 / .447 / .476 and two layers .038 / .093 / .080 (SE about .035 for two layers).

At equal steps, six-layer first-32 hidden KL changes by +1.46 / −.84 / −.02 versus the paired 32-item models. On the later half the corresponding late-to-late comparison is +9.50 / +4.79 / +5.99. The 64-item 6k point matches the number of training colours of the 32-item 12k point and has higher loss even on the first 32 reads (+10.53 / +8.03 / +7.13). It is midway through a cosine schedule. Both lengths were trained separately, so extrapolation is untested.

## When does the source lookup happen?

On independent conditional pairs with eight recent colours fixed, swap the normalized within-source read at the last eight queries, in one block at a time. Report the resulting fraction of the network's change along the Bayes change. These interventions overlap and need not sum to one. Each row uses 1,536 pairs and six layers. [Methods](TURN.md) · [scale_pairs.py output](runs/scale_pairs.txt)

| Read | Block 5, seeds 0 / 1 / 2 | Block 6, seeds 0 / 1 / 2 |
|---|---|---|
| 24 | .004 / .596 / .034 | .941 / .175 / .906 |
| 32 | −.005 / .686 / .013 | .964 / .136 / .939 |

The timing split between seeds 0 and 1 recurs on new examples and at an earlier read. Seed 2 resembles seed 0. Similar loss can hide different computation schedules. Only two positions were tested, and the test does not identify an exact posterior representation.

## Reproduction

From the astra directory run `python -u scale.py > runs/scale.txt`, `python scale_pairs.py > runs/scale_pairs.txt`, `python source_lag.py > runs/source_lag.txt` and `python scale_plot.py`. The first command also saves per-sequence losses for the plot. The detailed output includes paired SEs, gains, early and late metrics, and differences for both cue conditions.
