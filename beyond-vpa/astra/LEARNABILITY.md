# Can bounded-depth PCFGs be unlearnable?

**For Asvin · 2026-12-21 · astra-pcfg**  
[Competing span boundaries](SPANS.md) · [Methods](cluster/spans/README.md) · [Numbers](runs/barrier_summary.txt) · [Proof checks](runs/barrier_check.txt)

**Yes, under explicit resource restrictions.** The strongest separation here is a shallow grammar family with a simple exact decision rule and a linear ordinary sample bound, yet exponential statistical-query complexity. In the actual transformers, changing the order of the training distributions takes the same final task from chance to near-perfect typical accuracy in three out of four trials. The statistical-query proof does not give a lower bound for arbitrary minibatch SGD.

With fixed alphabet, fixed maximum production length b and fixed parse depth D, strings have bounded length at most bᴰ. There are finitely many prefixes. With unrestricted capacity and samples, a predictor can estimate each positive-probability conditional by frequencies and memorize the resulting finite map. For example, position-token indicators followed by uniform causal averaging give a distinct vector for every prefix, and a wide pointwise network can interpolate the finite table. Smoothing handles zero frequencies. Thus a depth restriction by itself needs a scaling convention before it can imply an asymptotic barrier. Here arity or grammar size may grow. All claims concern prediction. Different latent grammars can induce identical strings.

![Learning a product of selected signs with different schedules](runs/barrier.png)

[PDF figure](runs/barrier.pdf)

## 1. A learning barrier with an explicit positive side

Each of the first k tokens carries two independent fair bits. A fixed unknown grammar chooses one of the two bits at each position. The final token gives the product of their signs, equivalently the parity of the selected bits. All other input positions are independent distractors. In the dense task every relevant token participates. In a partially observed version some positions have a visible blank contributing +1. The test target is always observed. The exact Bayes predictor on the dense task is uniform over the four input tokens at each input step, then deterministic at the final step.

**Why this is a PCFG with a short description relative to the hard class size.** Divide k positions into blocks of at most ⌈√k⌉. At the root sample a fair sign for each block, emit the corresponding block nonterminals in order and the terminal for their product. A block chooses uniformly among assignments of its selected bits with that product. Each position then emits its four-way symbol with the unused bit fair. The resulting dense input is iid uniform. The root and block expansions can be enumerated in poly(k) 2^O(√k) total description size, in three production levels. This is subexponential in k. The SQ lower bound below is superpolynomial in that grammar size. Binary rules give another implementation with O(k) position-dependent symbols and O(log k) depth by recursively conditioning pairs of children on their product. These are distinct depth conventions. Inactive tokens can be handled by conditioning block rules on active counts and treating inactive positions as identities. The tiny fixed-length experiments just sample the equivalent terminal laws directly.

**Condition on the hard side.** Suppose a family has a common input distribution and M orthonormal, sign-valued conditional targets fₛ. A learner can ask adaptive questions φ(X,Y) in [−1,1] and the statistical-query oracle may err by τ in either direction. On the common dense task assume it must output h(X) in [−1,1] with correlation at least γ with the true target. For a classifier, accuracy 1/2+ε requires γ=2ε. Then at least

    τ² (M − γ⁻²)

queries are required for a deterministic guarantee. The corresponding bound for success probability p, averaged over a uniform hidden target with adversarial valid replies, replaces M by pM.

**Proof.** Reply with the expectation under a fair independent answer whenever permitted. A query's true expectation differs from this reply by the inner product of fₛ with g(X) = (φ(X,+1)−φ(X,−1))/2. The sum of squared inner products over s is at most E[g²] ≤ 1 by projection onto an orthonormal family. Each answer therefore rules out at most 1/τ² possible targets along this transcript. One final h has correlation at least γ with at most γ⁻² remaining targets. Union bound over the queries. Averaging the same argument over the learner's randomness gives the stated randomized result. This includes questions about any token or the whole observed sentence.

Here M=2ᵏ, since distinct choices differ at some position where the independent signs have zero cross-moment. Every function of fewer than k relevant positions has zero correlation with the answer. The orthogonal family supplies the query lower bound. Vanishing low-order correlations alone would not prove it for a known single function.

**Ordinary samples.** Two different choices disagree on half the dense inputs. After N independent labeled examples the probability that any wrong choice remains consistent is at most (2ᵏ−1)2⁻ᴺ. Thus k+⌈log₂(1/δ)⌉ examples suffice for an unrestricted consistency learner at confidence 1−δ. This bound says nothing about the time to find the consistent hypothesis. It rules out a general information shortage as the explanation for a long plateau.

**A sufficient signal.** With probability ρ expose a uniformly selected single active position and blank the other k−1. For a proposed bit at position i, multiply its sign by Y and the indicator of this singleton event at i. The moment is ρ/k for the correct choice and zero for the other. At tolerance below ρ/(2k), 2k queries recover the whole rule. Conversely when τ>ρ, the singleton component can change a fair-answer reply by at most ρ, so a query eliminates at most ((1−ρ)/(τ−ρ))² candidates. This leaves an intermediate tolerance range. At ρ=.2, direct sample estimates recovered all 16 choices in 1/64 trials with 128 examples and 64/64 with 2,048 examples. [Checks](barrier_check.py).

**Representation.** A first pointwise ReLU sublayer computes indicators for “position i and its selected bit is one” using separate positional and token features. Sum these into one channel. A uniform causal attention head reads the average at the last position. Multiply by the known length to get the integer count u. A pointwise network computes

    u + 2 Σⱼ₌₁…ₖ₋₁ (−1)ʲ ReLU(u−j).

This alternates between 0 and 1 on the integers. It gives exact classification, and scaling the final logits gives arbitrarily small log loss. The earlier uniform predictions can use a position gate. This is a fixed-depth, growing-width ReLU transformer construction with length-dependent scaling. The [implemented sublayers](barrier_check.py) passed independent tests up to k=16. The construction is an expressivity witness for the broader architecture class. The trained networks use GELU, layer normalization and width 64.

## 2. What actual transformer training did

All models trained on every token with ordinary cross entropy. We used 16 four-way input positions, k relevant positions, one answer, 4 blocks, width 64, four heads and 8,000 updates of batch 80. The mask count is sampled before the inputs and the masked locations are uniform. The [oracle](cluster/spans/barrier.py) updates the possible active counts from the observed prefix and then predicts the deterministic answer. No hidden target supervision.

| k | Dense alone | 20% singleton mixture | Increasing active count |
|---|---:|---:|---:|
| 1 | 1.000 / 1.000 | same law | same law |
| 2 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 4 | .501 / .492 | 1.000 / 1.000 | 1.000 / 1.000 |
| 6 | .513 / .513 | 1.000 / 1.000 | 1.000 / 1.000 |
| 8 | .499 / .496 | .533 / .504 | 1.000 / 1.000 |
| 16 | .508 / .506 | .507 / .498 | .998 / 1.000 |

[Reported accuracies](runs/barrier_summary.txt) are on 8,192 fresh dense examples. The two columns within each cell pair grammar 0 with seed 0 and grammar 1 with seed 1. At k=16 the mixture got **100% on singletons and chance on dense examples**. An available SQ route can still be missed in training. The ordered models also forgot earlier tasks. Both initial k=16 ordered fits had zero accuracy on the single-active distribution at the end.

**Does order matter?** For k=8 and 16 we crossed the two choices of grammar with both training seeds, including their online data streams. A shuffled control has the same number of 32-update buffers at every active count and exactly the same final dense tail. Only the pre-tail count schedule is shuffled, using one permutation per k. It matches levels and exposure, without holding the exact assignment of examples to levels fixed.

| k | Dense only | Shuffled levels | Increasing levels |
|---|---|---|---|
| 8 | .496–.504 | .499–.504 | 1.000 in all four |
| 16 | .494–.513 | .496–.513 | .9980, 1.0000, **.5051**, .9998 |

The three high-accuracy k=16 fits responded to flips of every selected bit. The smallest measured effect over those bits and fits was .9835 relative to an ideal sign reversal. Mean absolute signed effects for unused bits were at most .0001 after rounding. Under equal weighting of the 17 possible counts of selected ones, those fits scored only .816, .886 and .941. Two failed at the all-one count. The fourth fit stayed near chance. [Per-count results and interventions](runs/barrier_summary.txt).

These are finite-budget failures and curriculum rescues. An SQ guarantee covers bounded statistical queries with adversarial tolerance, including gradient coordinates only under a corresponding bounded, approximate expectation model. Stochastic training on individual examples need not obey that model. A curriculum gives access to other distributions. There is no contradiction with the dense lower bound and no proof of an exponential runtime for AdamW.

## 3. A separate statistical barrier

Choose a grammar by sampling a fair independent answer bit for each of 2ᵇ equally frequent keys. A key is the first b/2 four-way tokens. The remaining inputs are iid distractors. One root rule per key followed by independent filler yields a bounded-depth PCFG. Its table costs exponential description size in b. A known grammar has zero answer entropy.

After N examples a new test key is unseen with probability (1−2⁻ᵇ)ᴺ. Conditional on this event the answer remains an independent fair bit under the grammar prior. Every learner therefore has expected excess at least (1−2⁻ᵇ)ᴺ log 2 nats and expected error at least half the unseen probability. Memorizing seen entries and assigning probability 1/2 elsewhere attains both bounds. This is an average-case bound over grammars, hence also a worst-case obstruction. It applies to any algorithm.

| Key bits | Unseen probability at 640k | Optimal excess mnat | Transformer accuracy, two seeds |
|---|---:|---:|---:|
| 8 | ≈0 | ≈0 | 1.000 / 1.000 |
| 12 | ≈0 | ≈0 | .580 / .565 |
| 16 | .000057 | .040 | .504 / .500 |
| 20 | .543 | 376.49 | .498 / .499 |
| 24 | .963 | 667.20 | .502 / .497 |

[Lookup tests](runs/barrier_summary.txt). For b=24 the observed excess was about 693.2 mnat. For b=12 every test key had been seen. The latter failure cannot be blamed on missing keys. Model capacity and optimization are both possible explanations. For any class of at most 2ᴮ specified distributions, a uniform Bayesian mixture has expected cumulative excess no greater than B log 2 nats over complete examples because it assigns at least 2⁻ᴮ times the true joint likelihood. A random intermediate predictor therefore has mean excess at most B log 2 / N. This separates the large-table obstruction from compact, finitely encoded grammars when computation is unrestricted.

## 4. A separate expressivity barrier

Take a depth-one grammar with two possible first bits, n−1 blanks and a final noisy copy of the first bit with reliability .90. It has four root alternatives. Consider a family of fixed-layer causal transformers with bounded input and hidden norms, fixed head and width bounds, all allowed attention logits bounded uniformly, full dense causal masks, and uniformly Lipschitz projections, score maps, pointwise layers and probability readout.

If two inputs differ only at token 1, let dₗ(i) be the representation difference at position i after l blocks. Attention weights are at most C/i. Differentiating a weighted average with respect to a score gives its attention weight times the centered value. Interpolating scores and values between the two runs therefore bounds the next difference by

    dₗ₊₁(i) ≤ C dₗ(i) + (C/i) Σⱼ≤ᵢ dₗ(j).

The first term includes changes to the query and residual path. Starting from a single changed input and summing the harmonic series gives dᴸ(n)=O((1+log n)ᴸ⁻¹/n) for fixed L≥1. The two predicted probabilities converge to each other. Their Bayes targets remain .1 and .9. By convexity or minimizing the common prediction at .5, limiting inferior mean excess is at least log 2 − H(.1) = 368.06 mnat on the answer. This bound concerns that token. Averaging over the many filler tokens would conceal it.

For a concrete test give the marked first token value ±1, all others zero, and score gap g at the last query. Its attention mass is exp(g)/(exp(g)+n−1). Map its signed output v to .5+.4 clip(2v,−1,1). With g=4 the excess is 0 at n=32, 80.18 mnat at n=128 and 359.64 at n=8,192. With g=log n the same readout is exactly Bayes at all tested lengths. [Numerical test](runs/barrier_check.txt). This is a constructed attention calculation. Growing sharpness, sparse access or length-dependent amplification can escape the assumptions.

## Where the boundary stands

The conditions above mark three different resource boundaries. A finite bound on parse depth alone cannot decide learnability. The next empirical question is whether naturally occurring intermediate evidence in recursive grammars supplies the same ordered access that rescued the product rule here. Neither the SQ argument nor the architecture bound classifies all compact binary PCFGs or all fixed-depth transformer variants.
