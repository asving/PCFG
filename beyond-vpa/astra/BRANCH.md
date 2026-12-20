# Hidden turns and binary branching · 2026-12-18

**One training seed and one grammar for the pilot.** A variable tree was difficult even with its full outline supplied. At 1,500 steps, the model recovered about half the outline's potential improvement over an exact observer who saw only the leaves. With the outline hidden, almost all the predictive information was local. These two observations give different reasons for caution when using excess loss to judge whether a network has learned to parse.

## Six paired fits

All models predict the next colour by ordinary cross entropy. Three causal blocks, width 64, four heads, learned positions, 32 input slots, batch 32, 1,500 updates. [Training log](runs/branch_pilot.txt). [Fresh evaluation](runs/branch_eval.txt) on 1,024 independent draws per condition, paired within the stack family and across the two variable-tree conditions. Values are excess above each condition's exact Bayes predictor in mnat per colour. Late means the second half of colour queries. Parentheses give standard errors across sequences, which do not cover variation between fits.

| Condition | Model, all | Model, late | Best last eight, late | Model, last only |
|---|---:|---:|---:|---:|
| Visible turns | 1.90 | 3.00 (.18) | 36.77 | 6.82 |
| 80% accurate cues | 14.52 | 19.69 (.38) | 15.89 | 28.99 |
| Blind turns | 8.30 | 10.95 (.21) | 14.26 | 16.69 |
| Fixed RHM | 23.64 | 44.05 (1.82) | 30.68 | 77.87 |
| Random tree, outline given | 236.87 | 308.39 (3.75) | 44.78 | 488.72 |
| Same leaves, outline hidden | 11.47 | 13.92 (.44) | 1.01 | 40.54 |

### Many turns with uncertain height

A walk starts empty. It pushes at zero and pops at depth five, otherwise taking a fair coin. A push emits and stores one of three equally likely colours. A pop emits the top, refreshed to an independent uniform colour with probability .1. After each of 32 steps the model sees the colour and a bit reporting the action with reliability 1, .8 or .5. The current action is unavailable when making a prediction. Only previous bits differ between fits.

The exact filter carries probabilities for all 364 possible stacks. For a suffix of eight observations it starts from the unconditional depth law at that time, with independent uniform stack entries given depth. The blind model beat this restricted optimum by 3.32 (.30) mnat late. The 80% model fell short of its own eight-observation optimum by 3.80 (.37). Still, the noisy bit was useful. Its Bayes value was 27.03 (.44) mnat late, and the trained model improved on exact blind predictions by 7.34 (.42). A larger excess over a stronger oracle can coexist with a better log score.

### Leaves alone versus a supplied outline

There are 16 leaves, four labels and a uniform root. Each parent chooses one of two rules uniformly. At each scale the eight child pairs across all four parents are distinct. A span of length s uses table ceil(log₂ s). Fixed balanced splits reproduce the reference RHM. Random splits choose each of the s−1 gaps with equal probability recursively. This induces unequal probabilities on tree shapes and can reuse or skip tables on a path. Internal labels never appear in the input.

Before the start symbol the model receives 15 integers. Each gives the number of leaves below the lowest common ancestor of the leaves bordering that gap. The largest entry singles out the root split, and recursion recovers the tree. The known condition gets this outline in advance. The hidden and fixed conditions get an independent random outline. This isolates the value of knowing the full shape on identical random-tree leaves. It leaves open how well an online stream of opening and closing brackets would work.

The inside calculation sums over parent rules, and over splits for hidden trees. Each unobserved leaf contributes one. Trying every candidate at the query leaf and normalizing the root masses gives its predictive law. The eight-leaf observer keeps the entire supplied outline and only the eight preceding leaves.

For **every given shape**, the leaf string determines all rule choices and the root by bottom-up decoding. Thus fixed and known have exactly the same conditional entropy, log(4) + 15 log(2) nats per string. The 10-fold difference in all-leaf model excess persists under this control. Shape variability also changes depth, the position of related leaves, how often a given subtree occurs, and the need to read the outline. The balanced control has just 131,072 possible strings, so memorization is a concern.

For random trees the true outline is worth 620.82 (4.74) mnat per late leaf, estimated by KL from known to hidden on the same prefixes. The known model improved on exact hidden by 312.42 (3.72). Meanwhile the hidden model left 13.92 mnat of a possible 95.11 over position alone. [Observer costs](runs/branch_grammars.txt) show that the small incentive to use distant leaves survives changing the grammar. With 512 draws per grammar, late excess for the last eight leaves was 0.95 / 0.83 / 0.67 hidden, 41.47 / 42.29 / 34.86 known and 29.43 / 24.36 / 19.89 fixed for seeds 0 / 1 / 2. Only seed 0 has pilot models.

## Which ancestors contribute?

For a target leaf and a known shape, let p₀ use the shape alone. Let pⱼ additionally see every earlier leaf within the target's j-th ancestor, stopping at the root. These information sets are nested. For each increment Δ = pⱼ − pⱼ₋₁, measure the projection of the network prediction q onto it,

    E[(q − pⱼ₋₁) · Δ] / E[‖Δ‖²].

A predictor using only the preceding information has population score zero by conditional expectation. Exact Bayes has score one. This measures aligned changes in probabilities. It can miss other uses of the same evidence and does not identify a circuit.

[Late projections](runs/branch_levels.txt) on the same 1,024 sequences give the following pattern.

| Tree | Parent | Grandparent | Third ancestor | Fourth ancestor |
|---|---:|---:|---:|---:|
| Fixed | .999 (.004) | .993 (.007) | .783 (.018) | .387 (.019) |
| Random with outline | .729 (.007) | .366 (.013) | .003 (.013) | .021 (.021) |

The third increment was worth 75.22 (2.18) mnat on the random trees. The model showed little aligned response. Restricting the first two comparisons to the right half of aligned balanced pairs and quartets narrows the gap. Random-tree scores rise to .894 (.007) and .671 (.028), on 1,609 and 242 queries. The corresponding fixed scores stay at .999 and .993. This matches the small subtree and its location. The distribution of labels and the rest of the tree can still differ.

## Reproduction and follow-up

From the astra folder, with the project Python environment, run

```sh
python check_branch.py
python cluster/branch/run.py --design
python cluster/branch/run.py
python branch_eval.py runs/branch/*.pt
python branch_levels.py runs/branch/fixed*.pt runs/branch/known*.pt
python -c "from cluster.branch.run import design; [design(m,g,512) for g in range(3) for m in ('fixed','known','hidden')]"
```

[Checks](runs/check_branch.txt) include exhaustive tiny prefix and suffix comparisons (maximum error below 10⁻¹⁵), a null grammar, paired samples, query shifts, causal masking, ancestor paths and agreement with rhm_race.Grammar for all five last-leaf observers across three grammar seeds. [Cluster plan](cluster/branch/README.md) covers 72 fits. CPU smoke and resume passed for all six modes. The [full grid](BRANCH_GRID.md) returned on 2026-12-19. These finite in-distribution pilots give no depth or length extrapolation result.
