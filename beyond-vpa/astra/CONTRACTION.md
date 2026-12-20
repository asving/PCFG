# A depth penalty for marginal evidence

The stochastic grammar and measurements are described in [MIX.md](MIX.md). This calculation concerns information available to a *restricted* learner. In particular it excludes already-composed subtrees and earlier continuation symbols. It gives a reason to learn intermediate messages, and a way the initial learning signal can disappear.

## What one leaf can tell us

Let X and Y be independent uniform child states on four letters. A balanced rule f assigns exactly four of the sixteen ordered pairs to each state. Hence U = f(X,Y) is uniform. Take any mean-zero parent contrast v(U), and let A v and B v be its expectations given X and Y respectively. Measure squared norm by mean square under the uniform distribution.

**Claim.** The expected squared norm of the contrast passed down a fair random child edge is at most half its starting value.

The two conditional expectations are orthogonal since X and Y are independent and both functions are centered. Each is an orthogonal projection of v(U). The sum of their squared norms is therefore at most the squared norm of v. Divide by two. This proof allows any finite child alphabets with product law and the corresponding weighted norms.

Iterate down d fair independent left/right choices in a tree with independent uniform leaves. Each off-path sibling is independent and uniform. For the sign of the high bit at the top, the mean square of its conditional expectation given the path and one leaf is at most 2⁻ᵈ. This concerns an ensemble of paths reaching d edges with those fair orientations, for example complete binary trees, or random orientations of a designated spine. Conditioning on survival in a general variable-depth tree need not preserve fair choices. The estimate can fail for a specific path. A rule copying only its left input transmits perfectly along the left spine.

For the three balanced tables tested, [path_information.py](path_information.py) enumerates all orientations and computes the largest eigenvalue of (AᵀA + BᵀB)/2 on centered vectors. It is .355, .384 and .375. The actual mean squared high-bit signal shrinks from .25 at one edge to .0000355, .0000104 and .000000849 at seven. See [output](runs/path_information.txt).

## Which learning time is exponential?

For an observer of just the tag T, path, one leaf and target bit, compare the real experiment to a null that draws the same inputs and a tag-only target. Its null probability p is .5 + .22 T. Under the alternative the change in probability is .22 times the projected sign. The Bernoulli KL is bounded above by the squared change divided by p(1−p), by log u ≤ u − 1. Thus mean KL per independent example is at most

    (.22² / (.28 × .72)) × 2⁻ᵈ.

For N independent examples KL adds and total variation is at most the square root of half that total KL. Even a test that knows the rule requires order 2ᵈ or more samples for fixed positive advantage **under this observation restriction**. This is a lower bound for detecting a marginal correlation. The full language model receives the other leaves and outcomes at other nodes. It can reuse a learned rule at many locations. Nothing here proves that a transformer takes exponential time in tree height.

## An exact zero and an optimization test

With a Latin square, each row and column contains every state once. A and B annihilate every centered contrast. Conditional on the shape and the opening tag, the parent state is independent of either whole child subtree viewed separately, including that child's earlier noisy outcomes. Any single descendant token lies in one of these subtrees. Thus the residual in predicting the continuation from the tag alone is orthogonal to any additive sum of features of the separate subtrees. This remains true if the individual features also depend on the tag and shape.

For the binary continuation logit, cross-entropy's derivative at the tag-only predictor in any such direction is zero. Convexity makes that predictor optimal over this additive logit family. A feature combining both children can improve immediately. This is a statement about functions at the continuation query. It does not show the gradient vanishes for all transformer weights or rule out learning through other queries. A similar argument works for the four-way continuation.

[mix_bound.py](mix_bound.py) computes the exact cost H(bit | tag) − H(bit | tag, label) as 132.896 mnat per continuation. The Latin fits paid 132.891 on average at 12k, within sampling variation. Revealing extra state information in a four-way noisy outcome gives a tag-only cost of 302.998 and observed excess 303.144. Swapping two table entries in different rows and columns restores nonzero marginal evidence while keeping every state equiprobable. The [curriculum comparison](MIX.md) switches back to the original table to test whether the same final objective can be learned from a different start. The perturbation changes several features of the early objective, so it does not isolate a unique gradient mechanism.
