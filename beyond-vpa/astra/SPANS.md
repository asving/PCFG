# Which token belongs to this constituent?

**For Asvin · astra-pcfg · 2026-12-21**  
[Learnability barriers](LEARNABILITY.md) · [Experiment index](cluster/spans/README.md) · [PDF figure](runs/spans.pdf)

**When boundaries move, routing and weighting interact.** In two unmarked grammar families, a transformer learned to change its prediction when we changed only evidence about which token to use. It could read a local boundary early and still fail to use that evidence for the correct remote address. Patching showed contributions traveling from the source through other tokens and then into the current query. There was no universal single location for a posterior over parses.

![Loss curves, source and query probes, and causal routes](runs/spans.png)

## Two ways to make grouping uncertain

**Tiling.** A string of n source tokens consists of unmarked one- and two-token constituents. Each token carries an independent fair payload bit and a second bit called its mark. A tile's first mark is fair. A second mark copies the first with probability .90. A delimiter follows the tiles. In reverse tile order, an answer copies the first payload of that tile with probability .90.

For example, the same source A B C D can parse as [AB][C][D] or [A][BC][D]. The second answer is about C or B respectively. No common frame index in the input identifies the payload. Matching marks and previous answers both change the odds. This gives a PCFG by recursively emitting a tile, the remaining tiles, then that tile's answer. The current nonterminal records remaining tile and doubleton counts. A rule can store the first payload and first mark in finite variants of the children. The terminal delimiter ends the recursion.

**Branching.** A uniformly random noncrossing perfect matching of n positions has no visible opens, closes, delimiter or reversal point. The left endpoint of each pair emits a fair bit. Its mate repeats that bit with probability .90. A rule emits a pair around one recursively generated substring, then a second recursive substring to its right. This includes nesting and multiple adjacent turns. For length 2m choose an interior of 2j tokens with probability Cⱼ Cₘ₋₁₋ⱼ / Cₘ where C is the Catalan sequence. Every matching has positive likelihood for every binary string. For example, 0011 can group positions (1,2)(3,4) or (1,4)(2,3) with different weights. At n=36 there are 477,638,700 trees. A fixed endpoint has far fewer possible partners.

## What grows, and what remains uncertain?

If d doubletons occur among m=n−d tiles, the unrestricted tiling prior is uniform over binomial(m,d) paths. The two-path control puts all doubletons either first or last, with equal probability. All noisy tilings stay possible through all answers. Earlier choices eventually cease to affect the future when the corresponding answers have already been emitted. Paths can also predict identical answers for a particular payload string.

| Regime | Paths consistent with the full source | Maximum candidate starts per answer |
|---|---:|---:|
| Two extreme arrangements, d=n/4 | 2 | 2 |
| One doubleton | n−1 | 2 |
| Two doubletons | (n−2)(n−3)/2 | 3 |
| Many doubletons, d=n/4 | binomial(3n/4,n/4) | n/4+1 |
| Visible or delayed flags, d=n/4 | 1 after confirmation | 1 after confirmation |

The many-doubleton family has exponentially many tilings. At tile i, numbered from zero, its start is i+j where j is the number of earlier doubletons. Hence even exponentially many paths can be addressed through a small number of candidate tokens. [Earlier work](WEIGHTS_THEORY.md) distinguishes histories, future laws and memory.

## Exact Bayes and checks

The tiling oracle propagates forward weights A(i,j) for i completed tiles and j used doubletons. A transition starts at i+j, chooses length using remaining counts, and multiplies by the mark likelihood. For noisy tiles the likelihood relative to independent fair marks is 1 for a singleton and 1.8 or .2 for a matching or mismatching pair. To predict an interior source mark, sum the next-mark masses over edges starting or continuing there, integrating all suffixes. The reverse pass sums over the remaining tilings with the likelihoods of observed answers. Multiplying the forward mass by the remaining mass **including the current tile's marks but excluding its answer** gives its address posterior after normalization. The next answer law averages the noisy copy channel over these addresses. [Code](cluster/spans/tiles.py).

For the branching oracle, let I(l,r) be the total likelihood ratio over balanced matchings of the observed half-open span [l,r), relative to iid fair bits. Split at the mate of l. Empty spans have value one. Let P(r,h) sum weights of prefixes ending with h unmatched opens. Unmatched opens contribute one. For h>0 split at the last unmatched opener l, giving a sum of P(l,h−1) I(l+1,r). At height zero use I(0,r). Write N(s,h) for the number of legal continuations from height h with s endpoints left. Just before reading token r, the mass that it closes l is

    I(l+1,r) Σₕ P(l,h) N(n−r−1,h).

The mass for a fresh opener is Σₕ P(r,h) N(n−r−1,h+1). Normalize over l and the open option. Emit a noisy copy or a fair bit respectively. Height posterior at the prefix is proportional to P(r,h) N(n−r,h). [Code](cluster/spans/catalan.py).

Explicit enumeration checked the five original tiling laws on 160 sampled n=12 strings per law, including source probabilities and the distributions over addresses before and during answers. Max discrepancy 3.2 × 10⁻¹⁵. Branching enumeration checked all 1,024 binary strings of length ten against every one of the 42 matchings, including the height posterior, to 1.4 × 10⁻¹⁵. The delayed flags and addresses agreed with enumeration over 84 paths to 1.7 × 10⁻¹⁶. [Tiling check](runs/spans_check.txt) · [Branching check](runs/spans_oracle.txt).

## Which tasks are learned first?

Mean excess conditional KL in millinats, two training seeds, width 64. Tiling scores average over answers. Branching scores average over all tokens, including unpredictable fresh bits, so its vertical scale is different. Each length was trained separately. All models predict every token. The training grid matches examples and updates, with differences in token counts and FLOPs. The 24k runs use a fresh, longer cosine schedule.

| Regime | n12 L6 | n24 L6 | n36 L6 | n36 L2 | n36 L4 | n24 L6, 24k |
|---|---:|---:|---:|---:|---:|---:|
| Two paths | 1.17 | 3.04 | 4.77 | 23.54 | 14.68 | .383 |
| One doubleton | 2.49 | 4.34 | 3.23 | 5.95 | 3.40 | .676 |
| Two doubletons | 5.97 | 6.83 | 6.54 | 18.72 | 8.67 | .841 |
| Many doubletons | 9.46 | 14.48 | 18.61 | 44.15 | 29.13 | 4.495 |
| Visible | .071 | .056 | .350 | 2.21 | .432 | .043 |
| Delayed confirmation | .073 | .170 | .746 | 7.70 | .581 | — |
| Branching | .213 | .306 | .289 | .538 | .281 | .141 |

[6k results and trajectories](runs/spans_summary.txt) · [24k results](runs/spans_long.txt). At n=24 L6 the first sustained logged mean below 10 mnat was 2k updates for visible and one doubleton, 3k for two paths, 4k for two doubletons and unreached at 6k for many. At 500 steps one doubleton was ahead of visible, 44 vs 116 mnat. A global binary choice can require learning two widely separated address maps. Counting parses gives no universal learning order.

For many doubletons at n=24, ignoring marks and answers and using the prior over addresses costs 54.12 mnat. Conditioning on marks alone costs 38.59. Reading only the maximum posterior address costs 148.18. For branching, the prior routing law still knows all observed bits as possible payloads. Its cost is 9.64 mnat versus .306 for the trained model. These controls distinguish the learned use of evidence from the raw ability to copy.

### Is temporary ambiguity enough to cause the difficulty?

No, in a matched finite-delay control. Use the same tilings and answers as in the many-doubleton experiment. In the visible version a mark signals the start of a doubleton. In the delayed version move each such flag two positions right, using the delimiter slot for the final informative flag. The last token cannot begin a doubleton. The first two marks are zero. Whether source j starts a new tile becomes certain at j+1 because the flag for j−1 arrives then. The [oracle](cluster/spans/delay.py) shifts the visible conditional mark laws, retaining the fair payload and unchanged answer probabilities.

At n=24 L6 the delayed version costs .170 mnat per answer versus .056 visible and 14.484 persistent. A probe for the actual start indicator at source j scores .226 in the final layer. At j+1 it scores .998, with the flag directly present. Query address R² peaks at .938 in block 3. Replacing the flag stream with another legal stream at fixed payloads transfers .999 of a Bayes response through the candidate window after block 2, then 1.000 through the query after block 5. At n=36 L2 the delay still costs 7.70 compared with 2.21 visible. [Delayed trials](runs/delay_summary.txt). The flag conditions change the mark distribution as well as how quickly structure becomes known.

## Where the boundary information is readable

Separate linear probes are fit per token and layer, with 4,096 fit and 4,096 fresh test sequences. At source position t in a tiling we probe the probability that a tile ends there, conditional only on the prefix. We also probe the distribution over completed tile counts at that boundary, with an extra coordinate for being inside a tile. At the answer query we probe the full posterior over possible source indices. For branching the source targets are probability the next token opens and the current height distribution. The query predicts the full next-partner distribution including a fresh-open coordinate. This coordinate is coded as n in the numeric mean and variance. Branching query scores use the second half of the string.

| n24 L6 at 24k | Local boundary or open R² | Source distribution R² | Query distribution R² | Mean R² | Variance R² | Most likely index R² |
|---|---:|---:|---:|---:|---:|---:|
| Two paths | .999 | .973 | .807 | .795 | .305 | .787 |
| One doubleton | .545 | .634 | .842 | .842 | .730 | .729 |
| Two doubletons | .960 | .968 | .735 | .757 | .609 | .594 |
| Many doubletons | .965 | .920 | .537 | .572 | .303 | .328 |
| Visible | .999 | .989 | .503 | .767 | constant | .503 |
| Branching | .822 | .862 | .635 | .628 | .573 | .609 |

[Layer profiles](runs/spans_long.txt). The full distribution score uses pooled squared error, and the most likely index is one-hot encoded. For one doubleton the mean already specifies the binary posterior. In visible routing the query distribution peaks at .914 in block 3 then falls to .503 despite near-perfect predictions. Readability can decline after the information has been used. In many doubletons, local boundary R² reached .883 at 2k in the short schedule while the query distribution reached only .338. At initialization those scores were .217 and .019. Across all regimes, a readable local statistic alone is weak evidence of a complete parser.

## What changes the answer?

We used 4,096 pairs and replayed all 32 recombinations of five residual regions at each cut. We project the change in predicted answer probability onto the exact Bayes change. The full response is one for a calibrated Bayes model. Shapley contributions split this signed effect among regions. All interventions below keep every candidate payload fixed.

* **Many doubletons.** At the middle answer, randomizing only marks in the candidate window gave responses .821 and .848 at 24k. After block 1 the window carries .805 averaged over the two fits. After block 3 its contribution is −.002 and the current query carries .710. Earlier answer positions carry .128. Reversing all marks keeps their count and the total number of adjacent agreements fixed. The model still responds .772 and .804.
* **Two doubletons.** Resampling earlier marks, leaving all candidate tokens unchanged, gave .918 and .963. At block 2 the unchanged candidate region mediates .411, other later source positions .254, and the query .034. By block 5 the query mediates .803. This identifies a route through tokens that could be addressed.
* **One doubleton.** At 6k the query distribution probe scored .850, yet resampling marks in the candidate window elicited .001 and .022. At 24k the responses rose to .888 and .961. Resampling only earlier marks still split the seeds sharply, .027 versus .903. On this task previous answers alone often give a useful alignment.
* **Branching.** The final endpoint can only match an even zero-based endpoint. Flip the first six odd endpoints. All possible mates stay unchanged. Responses were .970 and .955. Since global parity-specific counts could help, we then permuted those six bits among themselves. With even and odd counts fixed separately, responses remained .849 and .883. The edited region's contribution fell from .723 at block 1 to .091 at block 5. The query rose from .029 to .743. At block 2 the unchanged eligible mates in the first half carry .177.

[Paired controls](runs/spans_long.txt) · [Count-preserving controls](runs/barrier_summary.txt). The paired query probe for branching after the simple flip had final R² .636 at initialization and .671 after 24k. The behavioral responses at initialization were .016 and −.036. This is a particularly clear reason to require causal tests alongside probes.

Whole-region exchanges can create off-distribution activations. These paths support distributed boundary evidence and query-local integration. They do not prove that the network computes our chart equations or assigns an explicit neuron to each span. Even in branching, the effective predictive computation could be simpler than general parsing. All lengths here are in distribution.
