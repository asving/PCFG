# What composes when a transformer learns a marked hierarchy?

**21 December 2026 · astra-pcfg**

My answer to Asvin is **one online stack of addresses carrying recursive probabilistic messages**. For a fixed call/return alphabet, the precise version is a normalized nonnegative weighted nested-word grammar. Positional schedules and bounded buffering need to be specified as part of the router. [Definition, proofs and limitations](COMPOSITION.md).

The networks learned both operations together. They sometimes used the very same head for matching an open and for selecting the next production. Reliance on that head varied sharply with the level. The time to learn the combination exceeded the simple sum of separate training times in important cases. An unseen combination of familiar subtrees could leave tag accuracy perfect while hurting label prediction.

![Timing of four ancestor signals, opening-dependent rules, head blocking and subtree patching](runs/compose.png)

[PDF figure](runs/compose.pdf) · [Code and replication](cluster/compose/README.md)

## What is being combined?

The VPA computation locates the active frame. A production can then take **both the frame's opening tag and a label inferred from an entire completed child** as arguments. A position-only hierarchy does not supply variable frame addresses. Counting per-bracket emissions cannot in general implement an arbitrary ordered child-pair table. For example, interchanging two leaf children preserves their counts but can change the parent label. A full weighted VPA already supports this computation mathematically. The question here is whether trained models actually use it.

We used the same six-block, four-head, width-96 causal transformer in all conditions. Training was ordinary next-token cross entropy on fresh sentences, batch 64. No labels or auxiliary losses were supplied. Three independent production tables × two initializations and data streams gave six fits per hierarchy. Routing alone has two distinct runs, repeated across irrelevant grammar IDs. All summaries below are descriptive. Two seeds per grammar cannot establish a learning law.

Start with eight slots at depth three. Expand three of the first six slots and one of the last two, uniformly among 40 layouts. Every sentence has twelve leaves, four at depth three and eight at depth four, with eleven opens and eleven closes. Each opening carries a fair bit, echoed with probability .90 at its close. Fixed training uses expansion mask 10101010. The shared-layout evaluation feeds the variable model exactly the same sentences as the fixed model. It matches every evidence path at test time. Training exposure to those paths can differ.

* **Routing only** has independent uniform leaves.
* **Plain hierarchy** has a uniform root and depth-specific tables of four labels and two equiprobable disjoint ordered pair synonyms per label. Both child marginals are uniform. Completed subtrees decode uniquely. The opening tag carries no evidence about the children.
* **Keyed hierarchy** uses the same tables. A set opening bit permutes its right child's state by XOR with 2. Thus identical left evidence can require different right predictions. Both fixed controls include the same tags and echoes, avoiding a tokenization confound.
* **Unreliable orientation** changes the plain hierarchy's final three leaves. Their true grouping disagrees with the displayed rotation one quarter of the time.

These are finite PCFGs. For example, choose the layout in a root mixture and carry a finite subtree template along with each state. In the rotation condition, a local rule can jointly emit the displayed triple pattern and leaves by summing over the true child labels. The class claim does not rely on enumerating layouts as their size grows.

The oracle computes structural probabilities from layouts compatible with the prefix. It propagates the prior downward, conditioning on decoded completed left siblings. It sums the two joint completion tensors for the uncertain rotation. [Independent sentence checks](runs/compose_check.txt) cover 9,216 draws. KL is in millinats. Leaf and echo scores condition on token kind. Full KL includes the kind itself.

## Does time add?

For each leaf let pⱼ use the j nearest ancestors, starting from a uniform law above them, with completed left siblings decoded in full. p₀ is uniform and p₄ exact. With Δⱼ = pⱼ − pⱼ₋₁, measure

    gainⱼ = 1 + Σ ⟨model − p₄, Δⱼ⟩ / Σ ‖Δⱼ‖².

This measures recovery of an incremental prediction, averaged over test leaves. The increments are conditional expectation differences under the sampled law. Gain can overshoot one. It measures distance to ancestors, without counting every operation required to decode a sibling. Echo gain is predicted bit bias in the correct direction divided by .4, excluding the root.

The table reports median first logged steps at or above .8 through all subsequent evaluations. The routing baseline reaches .8 at 150 in both runs. Its .95 tag-accuracy crossing is also 150. [Base curves and per-fit results](runs/compose_base.txt).

| Ancestor distance | Fixed | Fixed + routing | Variable, identical test strings | Variable, all layouts |
|---|---:|---:|---:|---:|
| 1 | 150 | 300 | 300 | 250 |
| 2 | 400 | 550 | 900 | 675 |
| 3 | 750 | 900 | 1,375 | 1,250 |
| 4 | 1,000 | 1,150 | 1,500 | 1,750 |

At distance four on the common test the six paired residuals in steps were −150, 350, 600, −150, 600, 600. At threshold .9 the median times were 1,625 fixed, 1,775 summed, 2,750 variable. Crossings are interval-censored and sensitive to dips, so the precise differences carry little weight. At 12k steps plain conditional leaf KL averaged .170 fixed and .258 variable across their own training distributions.

**Keyed rules give a stronger counterexample to additivity.** With a fresh 32k cosine schedule, fixed fourth crossings were 16k, 20k, 8k, 4k, 4k, 5k. Matched variable crossings were beyond 32k, beyond 32k, 20k, 16k, 10k, 20k. The last four paired delays were 12k, 12k, 6k and 15k, compared with 150 for routing alone. Both failures share grammar 0. Final variable leaf KL was 47.205 and 35.907 there, .150–.832 on the other four. All fixed fits reached .080–.214. No claim about asymptotic scaling follows from these depths.

**Transfer.** Start another six thousand updates from scratch, the corresponding fixed fit or the routing-only fit. Use fresh paired batches and reset AdamW. On plain variable, median fourth crossings were 1,750 from scratch, 1,500 from fixed and 2,250 from routing. On keyed variable the final median leaf KLs were 63.78, 22.98 and 154.08 respectively. These comparisons exclude pretraining time. A trained tag circuit can coexist with slow learning of its downstream use. [Long and transfer runs](runs/compose_follow.txt).

## Does the same head carry the tag?

On 48% of nonroot echo queries, the correct opening address varies across layouts at that query position. The best lookup using only absolute query position attains .644 on this subset. A head selected by validation accuracy attained 1.000 at printed precision in both routing runs and all plain and keyed variable fits at 12k. In the plain variable fits it put .973–.992 attention mass on the opener. Zeroing it dropped echo gain by .732–1.009. This tests matching, without identifying a particular depth-counting algorithm.

Now flip one nonroot opening tag, holding the rest of the prefix through the first prediction of a right-child leaf fixed. That prefix remains possible. Normalize the resulting probability shift by projecting it onto the exact shift, as for gain above. Keyed variable fits give .857–.999. The plain negative control changes prediction by only .0010–.0016 RMS in probability-vector norm. For each head in turn replace its outputs after the flipped site by its unflipped outputs. All other paths can respond. The most consequential head for echo ablation was also the strongest blocker of aggregate tag response in all six keyed fits, with drops .124–.859. Selection used 1,024 validation and scoring 4,096 independent test examples. [Head and patch results](runs/compose_causal.txt).

**Where that conclusion breaks down.** Roughly 59% of tag intervention energy comes from parents of leaf pairs. At depth 3 the main echo head's median blocking effect was .974 at 12k and .892 at 32k. At depths 1 and 2 it was .354 and .193 at 12k, then .0002 and .161 at 32k. The two schedules are separate runs. Individual fits often cluster near zero or one. [Stratified tests](runs/compose_transfer.txt).

For a stricter test take the root's right child, whose opener varies in position. Its own left child is always internal. Cross two opening bits with two independent draws of that left subtree conditional on the outside prefix. Project the four-way difference in first right-leaf predictions onto the Bayes interaction. The 32k variable fits give .748, .854, .995, .994, 1.001, 1.000. Blocking the echo head removes .854 once and at most .001 in the other five. Other heads selected on validation remove .439–1.001. At 12k the echo head removes over .5 in three of six fits. Thus the learned interaction is real, while a single universal tag head is a poor account of it. [Crossed effects](runs/compose_crossed.txt).

## Where does the completed child matter?

In the plain variable fits, independently redraw the leftmost depth-two subtree with all tags, noise and shape held fixed. Measure the first leaf prediction in its right sibling. The projected response is .997–1.006 of Bayes. When contents are resampled with the same decoded label, RMS movement is .0036–.0048. At the root split the corresponding response is .995–1.008. This tests the effect of replacing a subtree, without assuming that the network represents its discrete label literally.

At each residual boundary patch all eight combinations of three regions from the changed example into the original. The regions are the left subtree before its final close, that close itself and the right opening tokens through the query. Average each region's marginal effect over the six orders of replacement (Shapley allocation). The entries sum to the observed full response in Bayes units. Fit ridge probes to held-out one-hot labels using 2,048 train and 2,048 test examples.

| After block | Label R² at final close | Left before close | Final close | Right opening tokens |
|---|---:|---:|---:|---:|
| 2 | .756 | .963 | .034 | .004 |
| 3 | .953 | .518 | .037 | .446 |
| 4 | .985 | .116 | .005 | .880 |
| 5 | .988 | .007 | .000 | .994 |

The label is easy to read at the close. Most of the causal effect transfers from earlier tokens to the right prefix. The close by itself has little share. Shuffled R² is negative. Region sizes and redundancy matter for patch interpretation. This does not isolate a unique circuit. [Layer results](runs/compose_causal.txt).

## Generalization at the same length and depth

The 30 remaining four-of-eight layouts have both or neither of the last two slots expanded. They introduce new local configurations. On fresh data the plain model's tag accuracy drops from 1 to .893 and leaf KL rises from .256 to 455.74. Routing alone falls to .846 tag accuracy. [Unseen layouts](runs/compose_unseen.txt).

A tighter control trains anew with exactly two slots expanded per half. Each half has six possible shapes. Train on 24 of the 36 pairings, test on the other 12. Each half occurs equally often on each side in both splits. Every proper subtree shape and every absolute bracket address has occurred in training. In six plain fits tag accuracy remains 1 and leaf KL rises from .259 to 11.381, including .274 to 23.628 on the last three leaves. Routing-only leaf KL rises from .008 to .072. With keyed rules mean leaf KL rises from 29.19 to 50.35, with large training variance. The test changes the conditional *shape* law, so full next-token KL also includes the penalty for unexpected role sequences, about 294 mnat/token total in the plain case. [Matched recombination results](runs/compose_transfer.txt).

These tests distinguish generalizing to new pairings from generalizing to new local addresses. They do not fully separate memorization, exposure and inference errors.

## Two steps outside

**A local ambiguous rotation.** The final three leaves can form (ab)c or a(bc). The displayed grouping is correct with probability .75. Score only prefixes where both groupings still have positive likelihood and predict differently. At the last leaf this covers 25.7% of examples on average. The mean excess squared probability-vector error ×1000 was .251 for the network, 5.173 for the initial .75/.25 mixture without updating weights, and 113.279 for the better single orientation chosen separately at each prefix. Movement away from the static mixture toward the true posterior prediction had projected gain 1.004. At the second leaf those errors were .211, 8.750 and 52.561. A single displayed parse is insufficient here. This bounded ambiguity can still be absorbed into a finite tensor. [Rotation results](runs/compose_causal.txt).

**A strict separation for finite-state recoding.** A fair bit selects which adjacent pair of runs in aⁱ bʲ cᵏ must have equal length. Show that bit or replace it with an independent fair bit, keeping the rest of the observations paired. The [proof](COMPOSITION.md#exactly-one-bit-outside-a-specified-router) excludes the hidden law from every finite-state bounded-delay recoding into well-matched finite weighted machines. We sample the unbounded law and score the first 48 predictions or through EOS, whichever comes first. The proof concerns the full law.

| Excess KL in mnat per scored token | Revealed | Hidden |
|---|---:|---:|
| 1,000 updates | 2.357 | 10.083 |
| 4,000 updates | .802 | 2.265 |
| 12,000 updates | .034 | .069 |
| Final, prefix lengths 24–47 | .033 | .140 |

Three paired seeds, 8,192 test sentences. On b prefixes where both branches survive, squared error ×1000 for the next switch probability is .0066–.0104 for the network, 6.192 for equal weights and 23.238 for the closest single branch. On c prefixes the analogous errors are .0073–.0116, 21.196 and 4.200. The learner accurately predicts the posterior mixture in this window. A network could realize the computation by counting and a nonlinear readout. The test does not identify a stored parse distribution or extrapolation to unbounded runs. [Results and archive audit](runs/compose_outside.txt).

**Bottom line.** The combination buys variable addresses plus recursive, context-dependent child messages. The evidence supports composition in predictions and partial sharing of a learned routing operation. It also shows extra optimization costs and fragile shape generalization. The boundary of this representation is already crossed by a simple two-way uncertainty about which spans must match. That boundary is narrower than what these transformers can learn on bounded inputs.
