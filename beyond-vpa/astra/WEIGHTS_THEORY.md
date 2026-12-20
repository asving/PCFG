# Counting parses, predictive states and exact memory

[Main results](WEIGHTS.md) · [Integer checks](runs/weights_count.txt) · [Code](weights_count.py)

## What is counted?

Fix a cut after the votes and delimiter, before any answers. The remaining length n and law are known. Four different counts answer different questions.

1. How many partial derivation histories have positive probability?
2. How many distinct **conditional future laws** do those histories induce, with a specific pending path fixed? This counts support after merging predictively equivalent histories.
3. How many distinct **mixtures** over future answers can different observed prefixes produce? Its base-two logarithm, rounded up, is the minimum fixed number of bits for an exact message from prefix to future predictor when the predictor cannot reread the prefix. This permits an arbitrary decoding table and ignores compute. A transformer can reuse its cached prefix.
4. How many operations or stored factors does a useful inference algorithm require? Our forward and backward algorithm supplies an upper bound. An optimal finite-state code need not be easy to update.

Counting all full derivations extending a prefix without specifying a horizon can already be infinite for an unambiguous grammar. We fix the horizon and distinguish pending choices from still-unsampled future noise.

## Realization and exact Bayes

At fixed n use nonterminals indexed by position i and the preceding chain state. Choose the next state s with the specified transition probability. Its attachment bit z is 0 or 1. Expand to a triple T_z, the next frame, and a return Y_z. The base case emits the delimiter. Expand T₀ as (ab)c and T₁ as a(bc), using distinct internal symbols and three independently sampled emissions conditional on z. A vote equals z with probability .68 and Y_z equals z with probability .90. A fair initial bit starts the chain. For the reveal control the last vote is perfect. For random polarity split the frame rule equally over orientations, expose the chosen orientation with the last vote and reverse the return alphabet when it is on. All choices use finite PCFG rules.

For exactly k changes, choose k of n−1 boundaries uniformly. At a boundary the hazard is the number of unspent switches divided by the number of boundaries still available. Keep the bit and spent count as state. This gives 2 binomial(n−1,k) histories for any fixed k. This sampling design also arises by conditioning a homogeneous binary Markov generator on length and k changes. For the zero-or-one variant sample uniformly over n possible boundary positions including the slot after the last frame. This gives 2n histories. For block variants split by floor((i−1)k/n), assigning each group a fresh independent bit. This is a length-indexed experiment, as is the choice k=⌈√n⌉. We claim intermediate growth along this schedule, without asserting a new ambiguity class for the worst-case growth of a single fixed CFG.

Let Lᵢ(s) be the likelihood of its three observed votes, Aᵢ the row-normalized state law given votes through i, and Pᵢ the transition from i to i+1. Multiply Aᵢ₋₁ Pᵢ₋₁ pointwise by Lᵢ and normalize. Individual vote predictions use this same rule one vote at a time. Initialize bₙ(s)=1. Just before answering frame i, its posterior is proportional to Aᵢ(s)bᵢ(s). The probability of answer 1 is .1+.8 times the posterior probability of zᵢ=1, with the .1 added after multiplication. For an observed answer yᵢ update

    bᵢ₋₁(s) = Σᵤ Pᵢ₋₁(s,u) Lᵢ(u) Pr(yᵢ | u) bᵢ(u).

Dropping the answer factor gives smoothing from all votes alone. The reverse pass needs a constant-size current vector plus one forward message and vote likelihood per frame for fixed k. It can also recompute these from the observations. The independent case only needs the queried triple. With n=16, direct enumeration of up to 65,536 paths checks the recursion in [probe.py](cluster/weights/probe.py). Independent short checks are in [check.py](cluster/weights/check.py) and [growth.py](cluster/weights/growth.py).

## Exact predictive memory

Under the persistent laws let cᵢ count ones among the three votes. For path z in support S with prior π, its posterior weight is proportional to

    π(z) exp( log(.68/.32) Σᵢ (2cᵢ−3) zᵢ ).

A path's future law is the product of binary channels with diagonal .9 and off-diagonal .1, read in reverse. Each channel has determinant .8. The tensor product is invertible, so distinct distributions over paths induce distinct future laws. Every pair of paths also has distinct conditional future laws. Equality of mixtures is equivalent to equality of posterior odds against any fixed path z₀. Thus two count vectors agree as predictive states exactly when their difference is orthogonal to all z−z₀.

| Support | Number of paths | Number of possible turn beliefs |
|---|---:|---:|
| Shared bit | 2 | 3n+1 |
| Exactly one switch | 2(n−1) | 7 × 4ⁿ⁻² |
| Exactly two switches, n≥4 | (n−1)(n−2) | 7 × 4ⁿ⁻² |
| Zero or one switch | 2n | 4ⁿ |
| Independent or Markov with all transitions positive | 2ⁿ | 4ⁿ |
| Independent blocks of sizes bⱼ | 2ᵏ | ∏ⱼ (3bⱼ+1) |
| Locally revealed | 1 on each prefix | 2ⁿ over prefixes |

The shared-bit and block rows follow by summing counts. Full support gives all coordinate directions. With exactly one or two switches, moving a boundary by one position can isolate any interior coordinate. For two switches use intervals of ones within the interior, comparing a singleton with a two-site interval. The endpoints are always opposite for one switch and equal for two. Complementing the path supplies the remaining direction. Thus only the endpoint difference or sum and the n−2 interior counts matter. Each endpoint statistic has seven possible values. Allowing zero switches as well as one supplies the missing endpoint direction. [weights_count.py](weights_count.py) checks all vote counts for n=4 through 7.

At n=32 the independent and Markov cases both need exactly 64 bits at this cut, with the stated interface. Their losses differ substantially. The same 64-bit requirement holds for just 64 paths in the zero-or-one-switch model. The number of sampled prefixes a model actually sees and the bits needed for approximate inference are different questions.

## Pruning bound independent of tie resolution

For independent choices consider the first return. A mixed triple (one or two ones) has probability m=3(.68)(.32). Its posterior minority mass is .32. A unanimous triple has strictly smaller minority odds. On the event that the queried triple and at least one other triple are mixed, the top path is the coordinatewise mode, and ranks two and three each flip one mixed coordinate. Their relative weights are 1, r, r for r=.32/.68. Even a favorable tie choice puts at most r/(1+2r) on the queried minority. A top-three renormalized prediction therefore incurs at least

    m [1−(1−m)^(n−1)] KL(Bern(.1+.8×.32) || Bern(.1+.8r/(1+2r))).

At n=16 this is 5.839 mnat. It applies to a predictor retaining those three posterior masses and renormalizing them. It imposes no limit on a learned approximation that redistributes the omitted mass.

## Other growth regimes

* Any fixed polynomial degree follows by fixing k switches. Stretched exponential support comes from prescribing a sublinear number of independent groups, with any computable grouping available in a finite-length family. Nonmonotone growth is also possible, for example conditioning a choice of two grammar branches on length parity.
* Spurious ambiguity can be dialed independently. Insert an independent choice of two deterministic internal derivations with the same yield once per frame. This multiplies histories by 2ⁿ and leaves every observable probability unchanged. In a separate variant let the start symbol loop to itself with probability .375 and enter the original grammar with probability .625. Every admitted string has infinitely many derivations. The loop sum is 1. These controls reuse the identical observed sequences, oracle and model predictions. No extra fit can distinguish them.
* Conversely, a long string can have many independent ambiguous triples already discharged and just one still relevant. Distinguish the maximum simultaneous uncertainty from all ambiguities encountered over time. In the [hidden-pop experiment](TURN.md), exponentially many action histories reduce to at most t+1 pending heights after t actions.
* For a fixed finite grammar in binary normal form, full derivations of a length-m string have at most exponentially many labeled trees, by the Catalan bound and finitely many labels and rules. Fixed acyclic nullable and unary expansions only change the exponential bound. Cycles that can be pumped with unchanged yield can give infinitely many derivations. This bound concerns full fixed-length derivations. It does not bound the number of completions of an arbitrary prefix.

For general PCFGs the [prefix automaton recurrence](DECOMPOSITION.md) sums compatible child spans and productions, including empty and unary cycles. A chart of weighted subproblems may share calculations across many histories. Marginals over open labels alone need not preserve their dependencies. The chain structure tested here is what makes the specific forward messages sufficient.
