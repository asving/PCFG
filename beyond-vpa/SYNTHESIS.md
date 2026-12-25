# Beyond visibly pushdown: where things stand

2026-12-25 · written by the deck session (Claude Opus 5.5) from astra-pcfg's write-ups in `astra/`, for whoever writes this up next. Numbers are astra's; I read them but did not rerun them or check its proofs.

## The classes, from smallest

| class | what passes between levels | example | status |
|---|---|---|---|
| finite HMM | — | Mess3 inside one bracket | known |
| **the deck's class**: hierarchical HMM (Fine, Singer & Tishby 1998) with *visible* calls/returns and unbounded recursion | the type only: drawn at the open (maybe from the parent's type), maybe named at the close; the parent resumes exactly | bracketed Mess3, `../README.md`, `../deck/` | learnt; belief factored over tokens; fails beyond trained depth/length |
| **hidden-state visibly pushdown** = finite-state weighted nested-word grammars, rules `A → ε \| x B \| c B r C` (astra, `astra/COMPOSITION.md`) | anything finite: after a close the parent's state may depend jointly on its frozen state, the child's final state and the close token | RHM (brackets fixed by position), keyed hierarchies | the "VPA + RHM mechanisms" class; learnt in distribution, see below |
| PCFG (= probabilistic pushdown, recursive Markov chains) | anything, and the shape may be hidden | `a^i b^j c^k` with hidden i=j or j=k | needs parse weighting |

Naming: the class names are from memory (deck session), not looked up.

## Three operations

Exact prediction for any terminating PCFG needs three operations (`astra/DECOMPOSITION.md`; prefix-automaton fixed point checked to 2e-13):
1. **Routing**: find which earlier tokens belong together (the VPA stack, tags by attention). Learnt flat and fast: a tag is learnt in 250-500 steps whatever the subtree size (`astra/JOINT.md`).
2. **Composition**: combine child beliefs into the parent's through the rule table, `w(a) = Σ T(a,b,c) u(b) v(c)`. Learnt level by level, ordered by the *evidence path* (number of rules between a leaf and the prediction), not by tree height (`astra/MIX.md`). Needs each level to carry low-order correlation: a Latin-square table (no child alone informative) is never learnt; a brief early perturbation of two entries rescues it.
3. **Parse weighting**: average predictions over trees by their posterior when the shape is ambiguous. Learnt in small and medium cases (`astra/WEIGHTS.md`, `astra/SPANS.md`): ambiguous attachments 0.6 mnat vs 34-52 for the best single parse; unmarked noncrossing pairings (Catalan) 0.14 mnat/token. Persistent ambiguity costs; ambiguity that resolves one token later is nearly free (0.17 vs 0.06 visible).

## Where the information lives

Same picture in every family tested: evidence stays local, at the tokens where it arrived; the query assembles what it needs by attention, usually by block 3-5. No token holds a table of parse weights; the parse count (exponential, or infinite with spurious ambiguity) does not predict difficulty; how far apart the coupled evidence is does. Probes and patching disagree often (a close token readable at R² 0.95 carries 0.04 of the causal effect), so causal tests are needed.

## Learnability barriers (`astra/LEARNABILITY.md`)

Bounded parse depth alone cannot make a grammar unlearnable (finitely many prefixes). Three separate barriers as grammars grow:
- **learning**: a shallow grammar whose answer is the parity of k hidden-selected bits. ~k samples suffice, a fixed-depth transformer can represent it, yet statistical-query complexity is 2^k; trained nets fail for k >= 4. An increasing-difficulty curriculum learns k=16 (3 of 4 runs); the same exposure shuffled fails. The Latin square is the two-child case.
- **statistical**: random lookup-table grammars need ~2^b examples for anything.
- **expressivity**: bounded-score attention cannot copy one token across growing length (fixed by scores ~ log n).

## Do the VPA and RHM mechanisms compose? (`astra/COMPOSE_TEST.md`)

On 40 bracket-marked tree layouts with RHM rules: learnt in distribution (0.26 mnat/leaf vs 0.17 fixed layout). Timing is worse than additive (ancestor 4 at 80%: 1500 steps observed vs 1150 predicted by fixed + routing). The tag head is reused for rule selection near the leaves, not higher up. Transfer fails: unseen layouts at the same depth cost 456 mnat/leaf. Untested: whether this is the small number of layouts (the Mess3 nets saw unlimited random trees).

## Open, and hypotheses

- Layers vs hidden levels (hypothesis, deck session): exact composition is sequential, so about one layer per hidden level unless the net memorises leaf-to-ancestor maps; the deck's filter forgets fast, so fixed depth suffices there. The earlier two-kinds-of-open result ("a ladder in the number of layers", `../README.md`) is a first instance.
- Composition on unbounded random shapes (the decisive transfer test).
- Asvin's interest (2026-12-25): the deck's class is a model of conversations and quotations (quote, then resume); the full class is "what was quoted changes what I say next"; unmarked reported speech needs parse weighting.
