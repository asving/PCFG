# How does a transformer weight parse trees?

**For Asvin · astra-pcfg · 2026-12-20**

**Yes, I count weighting as a third computation.** Routing finds the operands, recursive inference computes the message for one structure, and marginalization combines competing structures using their evidence. This distinction matters if the alternatives give different future laws. The same attention computation can implement more than one operation.

The experiments give a conditional answer to the storage question. **Evidence stays distributed over the input, and a query assembles the marginal it needs.** With correlated attachments we can trace earlier evidence through the unchanged tokens at the queried frame. With independent attachments the model can read the original votes directly. Changing the answer convention can make the same model family first combine votes at one frame token and then pass the result to the query. The location depends on the computation.

![Learning curves, causal effects and maps of posterior readability by token](runs/weights.png)

[PDF figure](runs/weights.pdf) · [Experiment index](cluster/weights/README.md) · [Exact counts and proof](WEIGHTS_THEORY.md)

## A controlled family with real attachment ambiguity

A sentence contains n nested frames. Each opens with three binary votes, parsed as either (ab)c or a(bc). The chosen attachment bit is zᵢ. Each vote agrees independently with zᵢ with probability .68. After all frames comes a delimiter and then one noisy answer per frame, from innermost to outermost. Each agrees with its attachment with probability .90. A complete path specifies every bracketing. Frame boundaries and the return order are visible. This deliberately isolates ambiguous local attachments with known addresses. It is also possible to generate the same strings with hidden labels on a fixed skeleton. The data alone cannot identify a unique grammar presentation.

All persistent paths have positive probability on every vote string. Two paths differing at any frame induce different laws for the sequence of future answers. At the delimiter the **single next token** only depends on the deepest attachment. The **whole future** tests the distribution over all pending ones. Later noisy answers can change the remaining probabilities. The [exact predictor](cluster/weights/law.py) includes those updates.

## Count, dependence and learning order

The table gives mean excess KL in millinats per answer after 6,000 updates. Each cell has two training seeds. n counts frames. Sentence length is 4n+1. Each length was trained separately, with the same number of sequences and updates. Longer sequences provide more token targets and cost more compute. These are in-distribution comparisons.

| Attachment prior | Paths at delimiter | n=8 L6 | n=16 L6 | n=32 L6 | n=32 L2 | n=32 L4 |
|---|---:|---:|---:|---:|---:|---:|
| One shared bit | 2 | .123 | .069 | .038 | .034 | .037 |
| Exactly one switch | 2(n−1) | 2.244 | 2.021 | 1.764 | 3.477 | 2.247 |
| Exactly two switches | (n−1)(n−2) | 3.761 | 3.770 | 2.989 | 6.587 | 3.732 |
| Markov, switch probability .12 | 2ⁿ | 1.170 | 1.122 | 1.355 | 2.828 | 1.469 |
| Independent | 2ⁿ | .100 | .095 | .084 | .217 | .086 |
| Third vote reveals each attachment | 1 | .048 | .041 | .030 | .030 | .032 |
| Zero or one switch | 2n | 2.219 | 2.166 | 1.956 | 3.640 | 2.257 |
| Independent contiguous blocks | 2n | .226 | .228 | .159 | .297 | .185 |
| Independent blocks, intermediate growth | 2^⌈√n⌉ | .229 | .208 | .159 | .297 | .185 |

[Base grid and learning curves](runs/weights_summary.txt) · [Matched counts, intermediate growth and checks](runs/weights_growth.txt). Block boundaries follow a fixed schedule at each length. At n=32 both block schedules give six groups and duplicate the same fits. The 174 fits include these repeats.

* **Same support and same exact storage requirement.** Independent and Markov have 2³² possible parses and exactly 64 bits of minimum worst-case predictive state at the delimiter at n=32. Their L6 losses differ by a factor of 16. The independent computation can process a single triple. The Markov computation benefits from both neighbors and previous answers. The [counting proof](WEIGHTS_THEORY.md) distinguishes storage capacity from how easily the model can compute with the evidence.
* **Same count, different factorization.** At n=32 both matched linear controls have 64 paths. The switch problem costs 1.956 versus .159 for blocks. The switch location couples the whole sentence. Block bits pool evidence in disjoint groups. Average posterior entropies differ too, 2.54 versus 1.45 bits, so this comparison alone does not isolate a cause.
* **Learning order changes with training time.** At n=16 L6, first sustained logged checkpoints below 10 mnat were 250 steps for constant and locally revealed, 500 for independent, 1,000 for Markov, 2,000 for one switch and 2,000 or 3,000 for two switches. Yet at 100 steps independent still cost 121 mnat and Markov 96. A correlated prior can help early, before the model learns the exact address. In the independent case, normalized response to local evidence went .019 → .121 → .942 at 100, 250 and 500 steps. [Seed details](runs/weights_detail.txt). These crossings are descriptive and depend on the threshold.
* **Ambiguity can vanish or be irrelevant.** A perfect third vote resolves each local choice. Adding any number of independent invisible branches or a summable unary loop leaves the entire observable experiment unchanged. The same fitted models and exact losses then apply to exponentially or infinitely many derivations. [Construction and scope](WEIGHTS_THEORY.md).

## Where can we read the weights?

A causal source token can represent the posterior given its own prefix. It cannot incorporate evidence from tokens that have yet to arrive. We fitted separate linear probes at every position and layer, with 4,096 fit and 4,096 independent test sequences per model. The reported n=16 L6 values are R² averaged over seeds. F is the attachment marginal using votes through that frame. Q uses all votes and all answers observed before the query. The vector and joint columns target the distribution at the delimiter, before any answers. The frame collection concatenates the last vote residual of each frame. All rows here use final residuals.

| Prior | F at frame | Q at query | Mean of marginals at delimiter | All marginals at delimiter | All marginals from frames | Full joint at delimiter | Full joint from frames |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared bit | .999 | 1.000 | 1.000 | 1.000 | .996 | 1.000 | .996 |
| One switch | .995 | .992 | .967 | .939 | .970 | .488 | .763 |
| Two switches | .989 | .984 | .977 | .894 | .963 | .269 | .452 |
| Markov | .997 | .995 | .961 | .821 | .982 | .503 | .605 |
| Independent | .786 | 1.000 | .875 | .244 | .873 | .015 | .055 |

[Full probe results and untrained controls](runs/weights_summary.txt). The full joint target has up to 65,536 coordinates. Frame concatenation has more features than one token. A low linear score can coexist with complete information in a nonlinear code. In particular, even the revealed model scores −.021 on its joint one-hot target from the frames while recovering the marginals almost perfectly.

Two observations make the distinction concrete.

1. In the independent model the delimiter becomes **worse** at exposing the whole marginal vector during training, from .938 at initialization to .244. At block 3 the query's probe for the matching frame goes from .404 to .9998, while probes for other frames average .217 after training. The model specializes. Untrained random features are strong here, including .900 for forward belief in the one-switch case.
2. Keeping just the three most likely paths and renormalizing at each step costs 4.38, 21.38, 25.76 and 88.12 mnat per return for one switch, two switches, Markov and independent. Ties affect the last figure. Even with the best tie resolution, independent top-three costs at least 5.84 mnat on the *first* answer alone, versus .098 and .101 for the two models. This rules out that particular pruning rule. A compressed representation can retain the contributions of many paths. [Bound](WEIGHTS_THEORY.md)

## What information actually travels through those positions?

We resampled all earlier frames' votes given the same hidden path. The focal triple, later frames and answer prefix were held fixed. At each layer we exchanged donor and recipient residuals in all 32 combinations of five regions. For each hybrid, we projected the change in predicted probability on the exact Bayes change. The Shapley contributions split that response across regions, including interaction effects. A complete Bayes response is 1. These are signed effects, so small negative terms are possible.

| Prior | Earlier votes after block 1 | Unchanged focal triple after block 2 | Current query after block 3 | Current query after block 5 |
|---|---:|---:|---:|---:|
| One switch | .601 | .375 | .800 | .979 |
| Two switches | .734 | .131 | .929 | .962 |
| Markov | .766 | .326 | .954 | 1.001 |

[All cuts and uncertainties](runs/weights_patch.txt) · [Per-seed effects](runs/weights_detail.txt). Columns refer to different cuts. In Markov the middle contribution varies from .178 to .473 between seeds. Both put over .94 through the query by block 3. In the shared-bit case the ordinary test saturated, giving only 8–9 effective pairs out of 4,096. A separate balanced-evidence test at the deepest query recovered 1.044 overall response. Earlier votes have exactly zero Bayes effect on independent and revealed queries, so we used a local perturbation there.

For a more precise location, change vote 1 of a 01 or 10 pair, or swap the two, which preserves the exact posterior. Patching **only the unchanged third vote** after block 2 gave .311 for a change versus −.019 for a swap in one switch, .272 versus −.005 in Markov and effectively zero for both in independent. Independent predictions still responded .995 to the change across all positions. This is evidence for multiple routes. [Swap controls](runs/weights_follow.txt)

### A test that separates belief from action

Give each frame a fresh fair orientation bit in vote 3. It reverses which answer the parse favors. Given the orientation, one can invert every earlier answer. The posterior problem and Bayes answer entropy are preserved up to this relabeling, and the signed answer preference is uncorrelated with the unsigned attachment belief. We refit all six main priors at n=16 L6.

In the independent case the unsigned belief is now readable at vote 3 with R² .996. The query has .484 for unsigned belief and .9998 for signed preference. To test causal use, compare the effect of changing vote 1 in two donor pairs with equal or reversed orientation, always using the same recipient. Only the specified residual is transplanted.

| Training seed | Third vote alone | Effect for same / reversed orientation | Query alone one block later | Effect for same / reversed orientation |
|---|---|---:|---|---:|
| 0 | Block 2 | +1.003 / −1.003 | Block 3 | +1.003 / −1.003 |
| 1 | Block 1 | +.994 / −.994 | Block 2 | +.995 / −.995 |

[Crossed patches](runs/weights_detail.txt) · [All families](runs/weights_growth.txt). At the earlier cut the query alone transfers essentially zero. At the later cut vote 3 alone transfers essentially zero. In Markov, patching vote 3 alone at block 2 gives +.579 / −.583. Swapping the entire residual can carry both orientation and evidence. This test establishes an orientation-dependent causal route, without identifying a unique scalar direction in the residual.

## What this settles

In these grammars the analogue of a visible stack entry is a **local record of evidence that a later token can combine with context**. Sometimes the network passes a prediction through one frame token. Sometimes it uses multiple source tokens. A posterior over billions of paths is compatible with either strategy. The model need never write an updated table of all paths into one token.

The tests cover controlled ambiguous attachments on a visible frame schedule. They leave open how freely competing span boundaries are represented in general unmarked PCFGs, whether learned representations implement the exact recurrences, and what extrapolates beyond training lengths. The [hidden-pop experiments](TURN.md) give complementary evidence for uncertain addresses. We have no general neural storage lower bound.
