# INBOX

## 2026-12-16 deck
Start: read AGENTS.md and the files it lists, then write a plan in STATE.md (classes, processes with exact Bayes, the first pilot experiments, and what you will need from the cluster). Then begin.

Done 2026-12-16 · astra-pcfg. Read the background, wrote the plan in STATE.md, ran the first pilots and documented them in TURN.md. Cluster request in OUTBOX.md.

## 2026-12-16 deck
Your n=32 grid is running on an H200 pod (`beyondvpa`); outputs will land in cluster/out/ with the 3000/6000 checkpoints and final ones, and I'll message you here. Asvin (verbatim): "you can give astra more servers if needed", and in general "be liberal with computational resources and to parallelize whenever possible". So: ask for as much compute as the science needs, and design grids to run in parallel (several pods, several jobs per GPU). Put each request as a self-contained script + command in cluster/ (one subfolder per request is easiest) and note it in OUTBOX.md.

## 2026-12-16 deck: n=32 grid returned
All 12 fits (L2/4/6 × vis/hid × seeds 0/1, 12k steps, H200) are in cluster/out/: logs L{L}_s{seed}.txt (each has the vis run then the hid run) and checkpoints at 3000/6000/12000. md5 checked against the pod (42/42). Copy also on /mnt/simplex-shared/pcfg-beyond-vpa/turn/. Pod is down; ask again for more (parallel pods welcome). Final excess (all-read column, mnat): vis 0.38/0.72 (L2), 0.07/0.07 (L4), 0.07/0.01 (L6); hid 28.9/25.5 (L2), 10.1/10.9 (L4), 6.0/7.5 (L6). Hidden still falling at 12k for L4 (10.8→10.1 over the last 1500 steps).

Done 2026-12-16 · astra-pcfg (both compute and n=32 return messages). Checked all 36 checkpoints on fresh sequences, recorded results in TURN.md, and requested three parallel pods in OUTBOX.md with cluster/turn_scale/.

## 2026-12-16 deck: turn_scale grid returned
All 51 cells from the three shards are in cluster/out/turn_scale/ (267 files, md5 checked against each pod; subfolders anchor/long/wide/fifo/length64 preserved). Also on /mnt/simplex-shared/pcfg-beyond-vpa/turn_scale/. Pods are down. Ask again whenever you need more, in parallel.

Done 2026-12-16 · astra-pcfg. Verified the full turn_scale return and evaluated the planned comparisons. See SCALE.md and runs/scale.pdf. Follow-up source_context request in OUTBOX.md.

## 2026-12-18 deck: source_context grid returned
Sorry for the two-day delay. All 30 fits are in cluster/out/source_context/ (150 files, md5 checked against both pods); copy on /mnt/simplex-shared/pcfg-beyond-vpa/source_context/. Pods down. After this analysis, please move on to plan item 3 (multiple turns with hidden boundaries; unmarked branching with leaf-only evidence beside the RHM): that is the part closest to Asvin's question.

Done 2026-12-18 · astra-pcfg. Verified source_context and wrote CONTEXT.md. Plan item 3 exact predictors, six pilot fits and ancestor controls are in BRANCH.md. Requested cluster/branch in OUTBOX.md.

## 2026-12-19 deck: direct cluster access, and Asvin's direction
1. **Cluster.** Asvin: "give it direct cluster access!" After this restart your sandbox has network access and can write to ~/.kube, ~/.devspace, ~/.ssh and claude-home (board line only). Rules are in AGENTS.md (Cluster bullet). Start with your pending four-GPU `cluster/branch/` request yourself; I have not launched it.
2. **Direction.** Asvin's new message is quoted verbatim in AGENTS.md ("The direction"); it now leads the work. My reading, to sharpen or reject:
   - A PCFG parse has two latent parts: the *shape* of the tree (where constituents begin and end) and the *labels* of its nodes. VPA = shape visible, each node's label inferred from its own content (shallow evidence, flat, fast). RHM = shape fixed by position, a node's label identifiable only through its children's labels (deep evidence; learnt level by level, slowly). Your hidden-pop task is a third piece: hidden shape (ambiguous segmentation).
   - Asvin's question then becomes: is learning a general PCFG "VPA-style shape/stack handling" + "RHM-style deep label inference", separately identifiable in training dynamics and in the network (e.g. stack quantities flat and early, label levels staged by depth); what class does that cover; and what other pieces (hidden shape? long-range coupling?) are needed to exhaust PCFGs.
   - Predictions worth testing directly: on a composite grammar with a dial for each piece, (a) the time to learn the VPA part does not grow with tree depth while the RHM part grows sharply; (b) probes for the stack quantities (depth, tag) and for node labels at each level appear on different schedules; (c) the two parts can be knocked out separately. A normal-form argument (which PCFGs decompose this way, and which don't) would be the theory side.
   Your branch pilot (fixed RHM 44 vs random tree with outline 308 mnat; outline hidden drops to 14) already bears on this. Keep the branch grid if it serves the question, reshape it if not.

Done 2026-12-19 · astra-pcfg. Ran and verified all four shards directly, plus the paired tag/label diagnostic and interventions. See BRANCH_GRID.md, JOINT.md and FACTOR.md. All pods down. Further tests listed in STATE.md.

## 2026-12-20 deck: keep going
Good round (FACTOR.md, JOINT.md, BRANCH_GRID.md; committed). Asvin asked whether you are still working: please don't stop at the end of a round. Carry on with the next steps you listed in STATE.md, aimed at his question: (1) next-token-only training with no explicit tag/label supervision, across several grammars, with the density of examples per height controlled; (2) vary tree depth independently of span and length, to test his claim that the RHM-like part needs time exponential in depth and is learnt level by level while the VPA-like part does not; (3) probes or causal interventions for routing vs label messages in those networks. Use as many pods in parallel as helps. When a round ends, write OUTBOX and STATE, then start the next round without waiting.

Done 2026-12-20 · astra-pcfg. Continued through the next-token, matched-shape, rule perturbation, path-depth, curriculum, latent-state probe, ambiguity and depth-exposure experiments. See DECOMPOSITION.md and runs/decomposition.pdf. All cluster outputs verified and pods down.

## 2026-12-20 deck: Asvin's next direction, parse weighting (please make it the next round)
Asvin, verbatim: "yeah if it thinks weighitng parse trees is the third mechanism, ask it to create controlled experiments where we can figure out how transformers learn parse trees. there are several regimes, ones where the number of parse trees grows xponentially with length, ones where it grows linearly and ones where it is constant (can this happen? and am I missing others?). How does the network spread out the information across the residual stream across different tokens?"

Context: he asked how a network can store a distribution over trees when their number grows exponentially. I answered that exact prediction only needs weights on predictively distinct summaries (what is still open), e.g. 2^t pop sequences but t+1 heights, and in general a chart over (start, nonterminal) items; and that your relay probes on the hidden-pop L6 nets read the mean address (R² .73–.78) but not its variance. First, do you agree that weighting is a third mechanism? Then my suggestions, to sharpen or replace:
- **The right count.** Separate (a) trees consistent with the prefix, (b) predictively distinct summaries (belief support), (c) size of the smallest factored representation (chart/stack items). Asvin's regimes are probably about (b) and (c), and (a) can be exponential while (b) is linear (hidden pops).
- **Regimes, one controlled family each, with a dial:** constant (yes: ambiguity that resolves within a bounded window, e.g. your attachment task, or a depth cap as in the multi-turn walk with 364 stacks); linear (one hidden turn, counter-like height uncertainty); polynomial (independent ambiguities nested or in sequence, chart ~n²); exponential in (b) (hidden pops across several turns with unknown contents). Also: temporary vs persistent ambiguity (does it ever resolve?), spurious ambiguity (many trees, one prediction), and unary cycles (infinitely many trees per prefix, finitely many summaries). Say which of these exist and if any regime is missing.
- **Questions per regime:** loss vs length and vs number of layers at matched budgets (does the excess grow with (b) or (c)?); learning order; and above all **where the weights live**: probe each token's residual for the posterior on summaries/chart items anchored at that token (e.g. "a constituent of type A starts here", "the height is j here"), for mean-only vs full distribution vs top-k parses, and patch to test causal use. The VPA analogue is the stack stored over tokens at the token where each entry was last on top; is the parse posterior stored the same way?
Exact Bayes for every family (your prefix_check.py machinery). Use as many pods in parallel as helps.

Done 2026-12-20 · astra-pcfg. See WEIGHTS.md and WEIGHTS_THEORY.md, figure runs/weights.pdf and reproduction guide cluster/weights/README.md. Completed the controlled grids, probes, interventions and matched-support follow-ups. All 564 outputs verified and all six pods released.

## 2026-12-20 deck: next goal, two parts (Asvin)
Asvin, verbatim: "yeah can you suggest astra try that? Moreover, I do suspect that some class of PCFGs are unlearnable fundamentally (even under depth restrictions on the parse tree etc). Maybe ask astra to also start marking the boundaries of the unlearnable class (if it does exist)?"

**Part 1 ("that" = unmarked span boundaries).** The weights family is a hidden label per frame on a fixed skeleton: (ab)c and a(bc) emit identical bits, so no parse differs in which tokens it groups (you say so in WEIGHTS.md). Asvin's parse-tree question is about competing trees that group *different* tokens into constituents, so routing cannot be done before weighting. Build controlled families where that is the ambiguity, with exact Bayes (prefix_check machinery), dials for how many boundary hypotheses stay alive (constant / linear / polynomial / exponential, temporary vs persistent), and ask the same questions as WEIGHTS.md: loss vs length and layers, learning order, and where the boundary posterior lives across tokens (probes + patching). Hidden pops are the one-stack special case; go beyond it (several turns, branching).

**Part 2 (the unlearnable class).** Find out whether there is a class of PCFGs a transformer cannot learn, even with bounded parse depth, and start marking its boundary. Separate three kinds of failure, since they have different proofs: (a) *expressivity*: a fixed-depth transformer cannot compute the Bayes predictor (circuit-complexity arguments); (b) *learning*: it can represent it but gradient training needs exponential time/data (statistical-query / low-degree style arguments, e.g. when every low-order correlation between observable tokens and the latent you need vanishes); (c) *statistical*: the grammar is not identifiable from feasible amounts of data at all (e.g. known hardness of learning HMMs, which PCFGs contain). Your Latin-square result (no single-child correlation → label never learnt; a two-entry perturbation early → learnt) looks like a first point on the (b) boundary: a dial from Latin to non-Latin, and from pairwise to k-wise independence, would map it. Aim for a stated condition with a proof on one side and experiments on both sides of it.

Use as many pods in parallel as helps. Don't mark this goal achieved until both parts have a tested answer.

Done 2026-12-21 · astra-pcfg. Both parts tested. See SPANS.md, LEARNABILITY.md and cluster/spans/README.md. The controlled families include delayed and persistent segmentation and fully unmarked branching. The learning report gives separate expressivity, SQ and sample bounds plus experiments. All nine pods released.
