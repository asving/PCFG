# Which part of a PCFG is visible? · 2026-12-19

A useful separation is between **finding the children** and **computing their parent message**. For a known tree these can run on a single stack. A hidden tree can require maintaining and weighting several assignments of children at once. There is also a separate question, whether one can *generate* the shape independently of fine labels. Here are precise versions and their limits.

## A test for a generative factorization

Consider a finite, almost surely terminating binary PCFG with rules A → BC or A → x and a distribution on roots. Let q(A) be a proposed finite structural type, such as a remaining height. Call the expansion pattern either leaf or an ordered pair of child types. Sum the probabilities of all rules out of A with the same pattern e to obtain W(A,e). Terminals are summed over in the leaf case. Markers chosen as part of structure can instead be included in the pattern.

**Claim.** The grammar admits a top-down sampler that first draws a tree of these types, then draws fine labels and emissions locally given the types, with the original joint law on derivations, exactly when W(A,e) is constant over A in each type for every e. Here the structural transition depends only on the current type. The fine transition at a node may use its fine parent symbol (the left side of the production) and its local pattern. Only reachable symbols matter.

*Proof.* The first draw must have this same pattern law for every fine symbol of that type, giving necessity. Conversely, first draw the root type from the projected root law and the patterns from their common probabilities. Draw the fine root conditionally on its type. At each node use the original rule probabilities divided by the probability of the indicated pattern, restricting to rules with that pattern. Ignore zero-mass cases. Every denominator cancels a factor of the first draw. This works even when the two children's labels are strongly coupled.

There is a coarsest such refinement of any proposed grouping. Split each class by its vector of pattern probabilities, recompute using the finer classes and repeat until stable. Each strict iteration increases the number of classes. Any valid refinement must respect each split because summing its child-pattern probabilities back to the previous partition preserves equality. The final partition is therefore coarsest. The singleton solution is always available and explains nothing about a separation of learning. A many-to-one quotient can be informative. For example, the fixed and random trees in [the experiments](BRANCH.md) use span length as structural type. Conditional on length, the split law is independent of the four fine labels.

The test concerns a particular factorization of a given derivation law. It does not characterize all equivalent grammars for a terminal language. It also says nothing about whether the generated shape is recoverable from a prefix.

## A decomposition for prediction

On a supplied shape, assign each leaf a likelihood vector over its possible labels. The vector is all ones for an unseen leaf. For an internal node with pattern e and child vectors u,v, its component at A is

    M(A) = Σ_{B,C} P(B,C | A,e) u(B) v(C).

Local observations multiply this vector by a likelihood. A visible traversal can route the completed left child to its parent with a push and a matching pop. Closing a node applies the displayed map. A balanced positional tree supplies the routing for free. Under the quotient condition this is an ordinary conditional law given shape. Without that condition one can still use the original, unnormalized rule weights and normalize at the root, thereby including the probability of the shape. Conditioning on different candidates for a missing leaf and normalizing yields the next-colour distribution. Unfinished subtrees require continuation masses when their shape has yet to be drawn.

If a node's evidence fixes its label locally, the map can become unnecessary for that label. In a random hierarchy, disjoint sibling pairs instead give a deterministic bottom-up decoder on *completed* subtrees. In a general grammar even completed children may carry probability vectors. The recursive map is the shared computation. Neither exponential learning time nor a particular attention implementation follows from the identity.

With ambiguous boundaries, let h be the observed prefix, S the shape, and pₛ the predictive law conditional on h and S=s. Then

    p = Σₛ P(s | h) pₛ
    H(Y | h) − Eₛ H(Y | h,S=s) = Eₛ KL(pₛ || p).

The second line is zero exactly when all positive-posterior shapes agree on the predictive law. A single selected parse is exact only if its law equals the mixture. A simple example draws ((a b) c) or (a (b c)) equally often. The first shape gives a=1 with probability .8 and c=1 surely, the other gives a=1 with probability .2 and c=0 surely. Let b always be 0. After observing 10 the posterior weight of the first shape is .8. The next probability is .8, while either parse by itself predicts 0 or 1. This can be generated with structural types for the two alternatives and independent leaf emissions given type. The generative separation survives, but a single hard routing decision fails. Conversely, making c an independent fair bit in both shapes removes the entire predictive cost at this query.

An exact finite-length construction for any such binary grammar sums over split positions as well as over child labels, reusing equal spans. For a prefix and unknown total length, fix a candidate length, mask unseen leaves, and sum the resulting *joint* masses over lengths, including the end-of-string candidate. Almost sure termination ensures convergence. This is a representation result, not a practical truncation guarantee. For grammars with unary or empty productions the direct derivation sum still applies if they terminate, but a finite chart needs closure over those rules.

Thus visible routing and recursive label inference suffice on supplied trees. Posterior weighting of alternatives completes the calculation in general. It can sometimes be compiled into a smaller state, as in the two-shape example. This argument supplies no lower bound on the number of distinct circuits a transformer must learn. The [joint experiment](JOINT.md) tests the stronger claim about learned computations.
