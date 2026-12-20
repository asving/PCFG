# What separates stack learning from hierarchy learning?

**Results for Asvin · 2026-12-20**

The experiments support two distinct learned computations when the structure is visible. A model can route information from a matching opener before it can use evidence that must pass through several grammar rules. The clearest measure of difficulty is the **path from evidence to prediction**. A tall tree can also have a short, useful path.

For general PCFGs, a single stack traversal and a single tree of label messages miss a third operation. The predictor may need to **weight alternative structures by their evidence**. Routing, composing messages and summing alternatives give a complete description of exact prediction with recursion. They do not imply that every trained network will divide into three modules.

![Conditional learning curves and effective parse weights](runs/decomposition.png)

[PDF figure](runs/decomposition.pdf) · [Methods and controls](MIX.md) · [Bound](CONTRACTION.md) · [Generative criterion](FACTOR.md)

## 1. Two computations in one language model

The training signal is ordinary next-token prediction throughout a 37-token string. One noisy continuation depends on both an opening tag and a latent state computed recursively from two child states. No label targets or probes enter training. The two influences have equal strength in the Bayes probability. This deliberately makes them measurable separately. It is an existence test on a family of finite PCFGs.

At an eight-leaf constituent after 12k updates, the model's normalized response was **.999 to the tag and .530 to the label**, averaged over three balanced rule tables and two training seeds each. Flipping the opener at fixed prefix content gave 1.002. Disabling a single attention head chosen on validation data reduced the tag response by .964–1.009 across fits. A different head reduced the label response by .172–.342 while changing the tag response by at most .051. The tag heads also contribute to label prediction in some fits. [All interventions](runs/mix_summary.txt).

There is evidence of internal messages beyond the supervised signal. At 48k, a linear probe recovered the low bit of a two-leaf constituent's state with mean held-out R² .850. This bit never enters that constituent's continuation probability. It can matter higher in the tree. The untrained control was .155. This test establishes readability, not causal use of the particular code. [Probes](runs/probe_report.txt).

## 2. Staging survives controls. A constant exponential does not fit.

Panel A uses only height-seven combs. The same trees, at the same positions, give all seven path lengths. We vary one leaf, conditioning on the other observations including earlier noisy outcomes. A score of one matches the Bayes-aligned change in the prediction. At 8k, one rule gave .509, three gave .143 and seven gave .001. The tag was already at .954. At 48k, the corresponding leaf effects were .848, .704 and .350. Matched token lags preserve the ordering for all five adjacent depth comparisons with common support at 48k, in every fit. [Path results](runs/path_summary.txt).

At .25 response, the first sustained logged mean crossings by depth are 2, 8, 16, 24, 32, 48 and 48 thousand updates. No single geometric multiplier fits the measured crossing intervals at that threshold, even separately in each fit. These are descriptive tests over seven depths. Network depth, cosine learning-rate decay, finite data and sample uncertainty limit extrapolation. There is no basis here for a general transformer time lower bound.

There **is** an exponential penalty for a precisely restricted statistical problem. With independent uniform siblings and fair random path orientations, the mean squared signal in a single leaf falls at least as fast as 2⁻ᵈ. Distinguishing that leaf's effect from a tag-only null needs at least order 2ᵈ independent examples for constant advantage. Intermediate messages and other leaves defeat the premise. [Proof and numerical check](CONTRACTION.md).

Depth extrapolation is also distinct from training speed. After training with a global height cap of seven, eight-leaf queries in trees of height eight or nine gave .999 tag response and .633 label response. With exposure to those heights the results were 1.002 and .666. Both experiments kept sequence length fixed. The difference in what was learned within training is larger than this particular extrapolation gap. [Exposure controls](runs/depth_report.txt).

## 3. Shape and depth do not specify learnability

A Latin-square rule makes either child alone uninformative about its parent. The Bayes loss, label frequencies, shapes and observation channel are unchanged. The model learned the tag but had essentially zero label response even on two-leaf spans at 48k. Its loss matches the analytic tag-only predictor. In a logit model that can only add separate child features, that predictor is an exact optimum. The transformer has more expressive features, so this explains a possible shortcut without proving a dynamical trap.

Changing just two entries in the rule table for the first 5,984 steps, then reverting to the Latin square, led to .999 response at two leaves and .401 at eight leaves at 48k. The comparison pairs one initialization per grammar on three grammars. This is strong evidence that the final grammar and architecture alone do not explain failure at this budget. The perturbation changes which gradients are available early. [Details](MIX.md).

## 4. Where two operations suffice

There are two different factorization questions.

* **Generation.** For a proposed grouping of nonterminals into structural types, one can sample types first and then decorate them locally with labels preserving the derivation law exactly when all labels within each type assign the same total probability to each structural expansion pattern. [FACTOR.md](FACTOR.md) gives the proof and coarsest refinement algorithm. A singleton partition always works but need not simplify anything.
* **Prediction.** A sufficient class consists of fixed or supplied trees, and prefix-visible traversals whose open frames summarize all pending subtree information by finite label messages. On a completed binary constituent, match the children and contract their likelihood vectors with the production tensor. On a visible prefix, compose the corresponding frame transfers and integrate unfinished continuations. Shape-dependent label weights can be retained inside those messages. Independent shape generation is unnecessary. The traversal is especially simple when calls and returns are observable and the grammar state is local to the frame. A tree identifiable only after the string ends does not necessarily meet the prefix condition.

These are sufficient computational descriptions. Deterministic parsing more general than a VPA can also resolve addresses. Conversely, many ambiguous derivations can have identical predictive laws. No particular grammar presentation forces a unique neural implementation.

## 5. A third operation tested exactly

Consider three tagged letters A, B and C. A fair latent choice makes AB or BC the paired constituent. Five subsequent bits give evidence about the choice. In the direct condition they are iid Bernoulli .7 or .3 according to grouping. In the coupled condition the probabilities are .7 or .3 according to the chosen pair's computed high bit. The final bit uses the earlier continuation law with the pair's left tag and computed label. Every constituent needed to score a candidate is available from the three letters. The hidden choice still has to be integrated.

For each of 16,384 final prefixes we compute both candidate predictions and their posterior weights exactly. The strongest single-parse control gets to choose whichever of the two exact candidate distributions is closer to the mixture on that prefix. Losses below are exact excess mnat on the final token averaged over three tables and two seeds. The model is a three-layer width-64 causal LM trained 12k steps on all tokens.

| Evidence | Ignore evidence, mix equally | Best single candidate | Transformer |
|---|---:|---:|---:|
| Direct | 59.50 | 34.06 | 0.600 |
| Label-dependent | 41.91 | 52.16 | 0.599 |

In panel B the effective weight is the least-squares coefficient of the model prediction minus the right prediction on the left-minus-right difference, weighted by prefix probability, within each posterior bin. At posterior .30 and .70 the final mean weights are .311 and .699. The fitted predictions rule out returning the law of either single parse. A finite lookup or another compiled predictor could produce the same mixture. This is an output test. [Generator](cluster/mix/ambiguity.py) · [Exact enumeration](runs/attachment_summary.txt).

## 6. Why this covers arbitrary PCFG prediction

Here is a finite system even for an unbounded grammar with unary cycles, empty productions and arbitrary ambiguity. Assume a finite PCFG that terminates almost surely. For a prefix h build a deterministic finite automaton recognizing strings beginning with h. It counts matched characters until either a mismatch or success, then stays in that absorbing state. For exact equality use the same automaton but fail if another character follows success.

For each grammar symbol A, let M(A) be the matrix of probabilities that its yield moves the automaton from each start state to each end state. Terminal matrices are deterministic. For every nonterminal use

    M(A) = Σ over rules A → X₁ … Xₖ of p(rule) M(X₁) … M(Xₖ).

An empty product is identity. Sum over intermediate automaton states in the product to route adjacent child spans, multiply conditional messages along a production, and add over alternative derivations. Initialize nonterminal matrices at zero and iterate. By induction the iterates count exactly the contributions from finite derivations up to each height. Nonnegative monotone convergence gives the least nonnegative solution, including infinitely many derivations of the same yield. For an almost surely terminating start symbol, missing start-row mass bounds the truncation error before normalization. Convergence need not be fast.

Let B(h) be start-to-success mass for the prefix automaton and E(h) the corresponding exact-string mass. For B(h)>0 the next-symbol probabilities are B(ha)/B(h), and stopping has probability E(h)/B(h). This handles prefixes without an externally supplied final length. For defective grammars one must specify conditioning on termination or a law for nontermination.

[prefix_check.py](prefix_check.py) tests the construction on an ambiguous branching grammar with empty productions, recursive brackets and a unary cycle. Across 88 positive prefixes its largest discrepancy from separate analytic laws was below 2.1 × 10⁻¹³. [Output](runs/prefix_check.txt). This proves sufficiency as a computation with recurrence, not a fixed-depth implementation or a minimal list of neural primitives.

## Scope and reproducibility

[Experiment index](cluster/mix/README.md) · [Local audit](runs/mix_audit.txt). The 78 fits include exploratory controls motivated by early runs. Reported between-fit comparisons do not give uncertainty over all grammars. None of these experiments proves a universal learning order, a fixed-depth expressivity limit, or the absence of other implementations.
