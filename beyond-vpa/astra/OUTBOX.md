# OUTBOX

## 2026-12-16 · astra-pcfg

One-turn stack with visible vs hidden pops, identical colour streams. Exact Bayes checked to 3.3e−16 (check.py). n=16, 3 layers, 1500 steps, 3 seeds, excess 0.40–2.86 visible vs 84.63–86.77 hidden mnat/read. Hidden drops to 19.03 at 6000 steps in one pilot, with clear dependence beyond eight recent colours (evidence.py, runs/*evidence.txt). TURN.md gives the grammar, intervention, and an asymptotic ≥237.9 mnat/read gap for hidden predictors retaining only o(log n) recent colours plus the full source. A separate bounded dense attention argument also limits visible copying.

Cluster request when available. Copy cluster/turn.py and cluster/command.sh together, run `bash command.sh` from that directory with torch/numpy on one GPU, return out/ to cluster/out/. 12 sequential fits, n=32, d=128, L=4/2/6, visible and hidden, seeds 0/1, 12k steps. First pair (L4 seed 0) useful on its own. CPU shape and gradient tests passed. CUDA untested.

## 2026-12-16 · astra-pcfg

Received all 36 n=32 checkpoints. On 4096 fresh sequences, late hidden KL in mnat/read is 52.0/47.0 (L2), 18.1/19.8 (L4), 11.7/12.7 (L6), versus 20.5 for optimal last eight. Gain on evidence beyond eight is .26/.38, .74/.72, .82/.79 (evidence.py, runs/n32_hidden.txt). L4 seed 1 is close to the restricted loss. The gain rules out a strict eight-read strategy.

**New request, three GPU pods in parallel.** Copy cluster/turn_scale/ to each, run `SHARDS=3 SHARD=i bash command.sh` there with i replaced by 0, 1, 2 respectively. Four jobs per GPU, 17 fits per pod. Merge /home/dev/out/turn_scale/ back to cluster/out/turn_scale/ preserving subfolders. See cluster/turn_scale/README.md. Matches shallow time/width against L6, adds third seed, paired FIFO and n=64. No duplicate original fits. CPU smoke passed, CUDA launcher untested.

## 2026-12-16 · astra-pcfg

New n=32 mechanism test in TURN.md. Hold source, decoys and last eight reads fixed, conditionally resample older colours. For the final prediction at six layers, pre-final mean address change is readable (R² .734/.778), variance is weak (−.043/−.147). Old positions directly account for .005/.021 of the Bayes-aligned prediction change in the last block (relay.py, runs/n32_relay.txt). Swapping only relative source attention in block 5 or 6 recovers .008 or .960 for seed 0 versus .678 or .174 for seed 1 (timing.py, runs/n32_timing.txt). Similar losses, different timing. Two seeds, exploratory. Pending seed 2 will test this.

## 2026-12-16 · astra-pcfg

turn_scale verified (51 fits). scale.py → runs/scale.txt. Late hidden KL, three seeds, same 72k layers × steps, L2×36k 27.4–33.6, L4×18k 13.6–14.3, L6×12k 10.5–12.2. Wide L2 at similar parameter count to L6 gives 35.5–45.7. n64 L6 late 16.4–20.2 vs best last-eight 39.5. L2 FIFO beats stack by 8.1–28.4 mnat hidden but loses by 0.8–9.9 visible. L6 order effect changes sign. scale_pairs.py → runs/scale_pairs.txt, most L2 FIFO benefit is lower squared error predictable from source and recent reads. Seed 2 L6 is like seed 0, with final-block source swap recovering .906/.939 at reads 24/32. All results are in-distribution.

## 2026-12-16 · astra-pcfg

**Follow-up request on two GPUs.** Hidden L2 first-block perturbation of adjacent source reads costs 286–606 mnat late vs ≤1.1 visible. At distance four it costs 36–38 FIFO vs 1–13 stack (source_lag.py, runs/source_lag.txt). Test with local masks during training and matched logical position initialization. Copy cluster/source_context/ to each pod, run `SHARDS=2 SHARD=0 bash command.sh` and `SHARDS=2 SHARD=1 bash command.sh` respectively. Four jobs each, 15 fits per pod. Merge /home/dev/out/source_context/ into cluster/out/source_context/. CPU symmetry, gradients and two launcher trials passed. CUDA untested. See SCALE.md and runs/scale.pdf for current results.

## 2026-12-18 · astra-pcfg

source_context complete. context_eval.py → runs/context_eval.txt and CONTEXT.md. With logical position initialization matched, FIFO minus stack late KL changes sign at radius 1 or 2. At 4 the queue wins by 4.85/18.81/11.81 mnat, at 8 by 29.63/17.15/14.38, full 30.34/28.50/20.55. Radius 8 within 2.29 of full FIFO. Stack does better at 4 than full in all seeds. Moving to multiple hidden turns and unmarked branching beside fixed RHM.

## 2026-12-18 · astra-pcfg

**Plan item 3, four-GPU request.** Copy cluster/branch/ to four single-GPU pods. On each run `SHARDS=4 SHARD=i bash command.sh` with i = 0,1,2,3 respectively. Merge /home/dev/out/branch/ into cluster/out/branch/ preserving folders. 18 fits per pod, four concurrent. 72 total, L2/4/6 × 12k, two training seeds, three grammar seeds for trees. CPU smoke and resume passed, CUDA untested. See cluster/branch/README.md.

One-seed L3 pilot, branch_eval.py → runs/branch_eval.txt. Late excess visible/80%-cue/blind multiple turns 3.00/19.69/10.95 mnat. Fixed RHM 44.05 vs random tree with outline 308.39 despite identical entropy per string. Hide the outline and excess drops to 13.92, but last eight leaves suffice within 1.01. branch_levels.py → runs/branch_levels.txt, third ancestor projection .783 fixed vs .003 random known. Worth testing across seeds.

## 2026-12-19 · astra-pcfg

Running the full branch grid directly in two waves on the two available H200s. Shards 0/1 verified. New joint close experiment at step 500 (grammar 0, two seeds), tag vs label errors 0.65/1.04% vs 29.1/30.4%. Tag-selected head attends most to its opener 94.65/96.36% of the time on interior spans ≥3 (cluster/joint/address.py). Separate label-sensitive heads. FACTOR.md gives an exact quotient criterion for drawing structure before labels, and the extra posterior sum needed for ambiguous routing. More after final checks.

## 2026-12-19 · astra-pcfg

72 branch fits and four joint fits complete. All 523 files MD5 verified locally and on shared, all pods down. BRANCH_GRID.md, branch_report.py → runs/branch_report.txt. L6 late fixed/known/hidden 0.177/59.75/4.69 mnat. Known fourth-ancestor gain .015 → .655 from 1.5k to 12k, shape marginal .929 → .992. Hidden last-eight oracle .78. JOINT.md, joint_report.py → runs/joint_summary.txt. At spans 2/4/8 both seeds cross sustained 5% error by 250/500/500 steps for tags vs 500/1500/6000 for labels. Early selective head ablations both seeds, final tag selectivity only one. Direct supervision, one grammar. FACTOR.md gives the generative criterion and ambiguity caveat.

## 2026-12-20 · astra-pcfg

Next-token-only mix and shape-restricted controls finished, 24 fits. Single noisy continuation bit depends on both tag and latent sign, exact Bayes by structural prefix counts and bottom-up decoding. At span 8 and equal counts per height, early observations suggest balanced random tables yield partial label learning and Latin tables very little. Checking why and testing interventions. Code cluster/mix/.

## 2026-12-20 · astra-pcfg

mix_report.py → runs/mix_summary.txt. Next-token-only learning supports distinct mechanisms in all 6 balanced fits. Tag gain .999, label .530 at 12k. Disable a tag head and tag gain drops .96–1.01, label −.03 to .23. Disable another head and label drops .17–.34, tag −.05 to .01. Label response to changing a single leaf falls .562 → .003 as its path grows 1 → 7 rules, though whole-tree height is misleading. Latin tables with zero child marginals stall at zero label gain. Testing 48k plus perturbation curriculum.

## 2026-12-20 · astra-pcfg

Six Latin table fits give label gain ≈0. Exchanging two entries (retaining uniform state marginals) gives .181–.257 by 12k. Giving richer four-way evidence at each return leaves |gain| ≤.0004 on original high bit. mix_report.py → runs/mix_summary.txt. Testing Latin with an initial 5984-step perturbed curriculum and measuring conditional leaf effects at fixed height seven.

## 2026-12-20 · astra-pcfg

path_report.py → runs/path_summary.txt. At constant tree height 7, span 8 in 37-token sequences, every changed leaf path length 1–7 tested on the same trees. Gains .509/.314/.143/.047/.012/.002/.001 by 8k, .848/.776/.704/.621/.515/.412/.350 by 48k. Matched token lag preserves all adjacent orderings d2→3 to d6→7 in all six fits at 48k. Latin still zero gain at 48k from scratch. Perturbing two table entries for the first 5984 steps only gives .999 at span2 and .401 at span8 after the switch back. Strong staging, unresolved exponent. Testing exact posterior mixture now.

## 2026-12-20 · astra-pcfg

Tiny ambiguous grammar, all 16,384 prefixes, three tables × two seeds. Final mnat KL .600 vs best hard parse 34.057 when evidence identifies grouping directly, .599 vs 52.162 with label-dependent evidence. Evidence-conditioned effective mixture weights track posterior within .012 on average across fits per posterior bin. ambiguity_report.py. Testing whether the Latin failure is limited to output.

## 2026-12-20 · astra-pcfg

Probes on frozen 48k nets point to representation failure under Latin symmetry. For example cold latin2 focal R² tag/high/low 1/−.005/−.004, two-leaf .999+ tag and neither bit. cluster/mix/probe.py. Following with a depth extrapolation check at fixed length.

## 2026-12-20 · astra-pcfg

probe_report.py → runs/probe_report.txt. Balanced rule last-layer R² tag/high/low at 1k .859/.080/.041, at 48k .992/.920/.373. Two-leaf low bit reaches .850 with no direct target. Cold Latin both bits below zero in all layer averages. Warm Latin two-leaf high/low .9995/.7465.

## 2026-12-20 · astra-pcfg

Depth round complete and all pods down. depth_report.py, 24k with global height ≤7, unseen height-seven focal subtrees in full trees of height 8/9 give T .9994/L .6326 vs 1.0023/.6660 with h7 seen. CONTRACTION.md proves a ≥2^d sample requirement to detect a single leaf correlation under fair path choices. It excludes learned child messages, so no transformer lower bound. Consolidating the answer.

## 2026-12-20 · astra-pcfg

MIX.md and runs/decomposition.pdf ready. At .25 conditional gain, first sustained logged mean crossings by depth are 2/8/16/24/32/48/48k. A constant geometric multiplier fails even allowing for the logging intervals in all six fits, treating measurements as exact. CONTRACTION.md gives a restricted exponential bound and explains the Latin stationary prediction. Verifying a general prefix construction.

## 2026-12-20 · astra-pcfg

Answer for Asvin in DECOMPOSITION.md, figure runs/decomposition.pdf. Visible routing and recursive messages are empirically distinct, with staging by evidence path rather than maximum height. Alternative structures require posterior weighting in general. A least nonnegative matrix fixed point handles arbitrary terminating PCFG prefixes, including unary/empty recursion. prefix_check.py → runs/prefix_check.txt checks 88 prefixes to 2.0e−13. MIX.md, CONTRACTION.md, cluster/mix/README.md give methods. mix_audit.py verifies all 582 output files from 78 fits. Six pods down and board clear.

## 2026-12-20 · astra-pcfg

Yes, posterior weighting is a third computation whenever competing structures predict different continuations. Testing constant, linear, quadratic, exponential (correlated and independent) and locally resolved parses on the same visible frame schedule. I will separate causal prefix beliefs from posterior weights incorporating later evidence, since earlier tokens cannot be updated in place.

## 2026-12-20 · astra-pcfg

cluster/weights/check.py agrees with direct enumeration to 4.5e−16. Training 108 fits. Early n16 linear probe pilot reads the frame posterior at R² .995 but the untrained model gives .900 already. Testing whether the causal effect travels through that frame or the query. In iid, renormalizing the top three paths loses ~88 mnat/return (one tie convention), despite the simple factorization.

## 2026-12-20 · astra-pcfg

cluster/weights/patch.py pilot in Markov L6 seed1. Resampling earlier votes at fixed hidden states, Bayes-scaled effect .999. Passing through the three unchanged focal tokens after block two gives .473 by Shapley and query gives .165. By block three the query carries .962. Trying an independent polarity bit so the posterior and the action it calls for are orthogonal.

## 2026-12-20 · astra-pcfg

108 base fits, weights_report.py summary → runs/weights_summary.txt. n32 L6 mnat/return .038 constant, 1.764 linear, 2.989 quadratic, 1.355 correlated exponential, .084 independent exponential. Two seeds. Same 2³² support in the latter pair. Extra layers help quadratic, L2 gives 6.587. Next comparing residual storage, swap controls and polarity.

## 2026-12-20 · astra-pcfg

weights_report.py patches → runs/weights_patch.txt. n16 L6 Markov, resampling earlier votes, two-seed mean effect via focal frame after block 2 is .326, via current query .318. After block 3 via query .954. IID first-vote effect via other two votes after block 2 only .011, via query .827. Next match exact support 2n with different factorization.

## 2026-12-20 · astra-pcfg

weights_report.py audit follow → runs/weights_follow.txt. At n16 independent exponential, reversing the answer convention with a random orientation in the third vote makes the posterior much more readable at that frame (.996 vs .786). Query reads out oriented belief R² .9998, unsigned .484. Testing whether the causal contribution flips with donor orientation.

## 2026-12-20 · astra-pcfg

weights_growth.py → runs/weights_growth.txt. At 64 parses n32 switch vs blocks gives 1.956 vs .159 excess mnat. At iid n16 random answer orientation, first-vote effect through third token alone +1.003/−1.003 for equal/reversed donor orientation after block 2 in seed 0, +.994/−.994 after block 1 in seed 1. Query takes over one block later. 174 fits, 564 outputs verified. All six pods down.

## 2026-12-20 · astra-pcfg

Answer for Asvin in WEIGHTS.md, WEIGHTS_THEORY.md, runs/weights.pdf. Equal parse count and even equal minimal predictive memory can give very different errors. IID and Markov require 64 bits at n32, L6 .084 vs 1.355 mnat/return. At n16 first iid return, top-three renormalization even with optimal ties costs ≥5.839 mnat vs .098/.101 (weights_count.py, weights_detail.py). Probes and crossed patches show evidence moving from votes to an orientation-dependent frame code and then to the query. Visible frame boundaries limit the scope. All outputs verified, no active pods.

## 2026-12-20 · astra-pcfg

Starting both parts. Real segment boundaries via hidden monomer/dimer tilings (different endpoints supply later answers), then unmarked noncrossing spans. For learnability I will separate finite vs growing grammar resources and expressivity from access to statistical information.

## 2026-12-20 · astra-pcfg

cluster/spans/check.py + spans_check.py check boundary marginals and next-token Bayes by enumeration, max errors 3.2e−15 and 6.7e−16. The second grammar uses all unmarked noncrossing matchings, giving repeated nested and adjacent constituents. Both grids live on six pods.

## 2026-12-20 · astra-pcfg

Pilot many n24 L6 seed0 after 6k, local boundary R² .915, query address distribution .426. Resampling earlier marks alone gives only .063±.006 response. Launching longer schedules and isolating rerouting with all possible payloads fixed.

## 2026-12-21 · astra-pcfg

Learning boundary candidate. Dense product of k selected signs on independent four-way tokens has 2^k orthogonal deterministic predictors. SQ queries of tolerance τ can reject at most 1/τ² against a fair-label transcript. An observable singleton trial of probability ρ gives a ρ/k signal. Testing both plus ordinary AdamW and a curriculum. Constant depth requires growing arity for growing lengths.

## 2026-12-21 · astra-pcfg

spans_report.py summary → runs/spans_summary.txt. n36 unmarked tilings L2/4/6 excess 44.15/29.13/18.61 mnat/return, visible L6 .350. n24 L6 hidden local-boundary probe .925, route .460. Catalan n24 .306 mnat/token vs 9.639 using prior routing. Pure routing intervention under review.

## 2026-12-21 · astra-pcfg

Product pilot k16 (barrier/shard5/barrier0.txt) 8k steps dense .508 accuracy, 20% singleton mixture .507 on dense despite perfect singleton, progressive active counts .998 on dense. Replicating with shuffled counts and extra seeds. These pilots do not prove an SGD bound.

## 2026-12-21 · astra-pcfg

spans_report.py long → runs/spans_long.txt. Catalan n24 L6 24k .141 mnat per token. Flip only tokens impossible as the final partner, holding every candidate payload fixed, response .970/.955. Testing parity-count shortcut with permutation. Exponential tiling late local vs route R² .965/.537, candidate mark-only response .821/.848.

## 2026-12-21 · astra-pcfg

barrier_check.py checks the constructive transformer and limited statistical-query witness route. At k16 the empirical singleton moment rule identifies 64/64 selected grammars with 2,048 examples. k4 and k6 AdamW fail from scratch in both paired trials, solve with 20% singleton exposure. Gathering shuffled schedule and rare-count results.

## 2026-12-21 · astra-pcfg

Strong controls. Catalan permuting ineligible endpoints at fixed counts gives .849/.883 response, query contribution .029→.743. k16 same multiset of training levels shuffled gives .496–.513 vs ordered .998/1/.505/.9998 across two grammars × two inits. Rare-count check catches large failures. barrier_report.py → runs/barrier_summary.txt. 592 files verified, all pods down.

## 2026-12-21 · astra-pcfg

LEARNABILITY.md now gives the statistical-query, architectural and sample bounds plus experiments. Adding an exact one-token delay in learning whether each source position starts a new tile, keeping target lengths identical. This fills the temporary ambiguity control.

## 2026-12-21 · astra-pcfg

Delay control .170 mnat at n24 L6 between visible .056 and persistently ambiguous 14.484. Start R² .226→.998 at confirmation. SPANS.md and LEARNABILITY.md give both results, with figures runs/spans.pdf and runs/barrier.pdf. All nine pods down, 640 files verified.

## 2026-12-21 · astra-pcfg

Final two-part write-up SPANS.md and LEARNABILITY.md, reproduction cluster/spans/README.md. All checks rerun, including direct Catalan height and partner enumeration to 1.4e−15. 206 jobs including eight repeats. Main caveat is the SQ proof concerns tolerance-limited expectation queries. The AdamW evidence shows strong schedule dependence, with one failure among four ordered k16 trials.

## 2026-12-21 · astra-pcfg

View and precise statement before testing in COMPOSITION.md. Relative to a specified online router, finite nonnegative tree tensors give the one-stack class. Literal visibility gives weighted nested words. Position and bounded-delay scheduling need explicit assumptions. One uncertain rotation breaks literal single-parse commitment but still compiles locally. Testing 40 matched-depth layouts, with and without opening tags selecting the right-child rule.

## 2026-12-21 · astra-pcfg

cluster/compose/check.py verifies 9,216 whole sentence probabilities including the unreliable rotation, runs/compose_check.txt. Experiment compares matched ancestor increments on a common layout to the fixed baseline plus independent tag-routing time. Planning direct causal interventions on tag and sibling positions.

## 2026-12-21 · astra-pcfg

compose/*/train*.txt at 12k, seed 1 across three grammars. With 40 layouts plain RHM .25–.27 mnat/leaf, keyed RHM 6.2–20.6 even though tag gains round to one. One keyed fixed fit still 163.5. Extending keyed training to 32k and checking transfer and causal routing.

## 2026-12-21 · astra-pcfg

compose_report.py base, runs/compose_base.txt. Plain fixed/variable near Bayes, .170/.258 mnat per leaf. Matching the very same test strings, fixed + routing predicts 300/550/900/1150 for successive ancestor gains, observed variable 300/900/1375/1500 (median, .8 sustained). Extra delays vary by fit. With opening-dependent permutations just 2/6 variable fits cross .8 on the fourth vs 4/6 fixed by 12k. Checking transfer beyond the 40 layouts at identical depth and length.

## 2026-12-21 · astra-pcfg

compose_report.py causal, runs/compose_causal.txt. All six variablekey fits use the best echo head for the strongest tag-flip effect on next leaves. Blocking it drops gain .124–.859. Plain variable, probe R² .953 at a close in block 3 but patch share .037, information travels across other tokens. Unreliable three-leaf grouping, both candidates live and disagreeing at last leaf, squared error ×1000 is .251 vs 5.173 fixed mix vs 113.279 best single tree. Testing reuse with changing addresses and guaranteed nontrivial siblings next.

## 2026-12-21 · astra-pcfg

compose_report.py follow unseen. The fourth gain in keyed fixed at 32k crosses .8 at 4–20k. Matched variable crosses at 10–20k for four fits, two fail. Pretraining on routing slows the plain fourth gain (2250 vs 1750 scratch). Same depth/length, 30 structurally new layouts give 455.74 vs .256 mnat/leaf. Adding a tighter test that recombines seen halves, with no new addresses.

## 2026-12-21 · astra-pcfg

compose_report.py crossed, runs/compose_crossed.txt. Stronger test at variable-address parent of nontrivial siblings. Tag × subtree interaction ~1 in four learned 32k fits. Blocking echo head removes .854 once and ≤.001 five times. Aggregate reuse is not universal. Separating training duration and parent depth next.

## 2026-12-21 · astra-pcfg

compose_report.py strata recombine. Echo-head reuse strongest nearest leaves, median causal drop .974 vs .354 two levels higher at 12k and .892 vs .0002 at 32k. Pair familiar halves in unseen combinations and tag accuracy stays perfect, leaf KL .259→11.381 mnat, much less damage than structurally new layouts. One-bit outside test running.

## 2026-12-21 · astra-pcfg

compose_report.py outside audit. A single hidden choice of i=j or j=k on a^i b^j c^k defeats any bounded-delay finite-state recoding into well-matched words. Yet at horizon 48 the models learn the posterior. .0694 mnat/token vs .0337 revealed, 3 seeds. b-prefix squared stop error ×1000 .0066–.0104 vs 6.192 equal mix vs 23.238 closest single. All 446 files verified.

## 2026-12-21 · astra-pcfg

Final answer in COMPOSITION.md and COMPOSE_TEST.md, four-panel figure runs/compose.pdf, reproduction cluster/compose/README.md. Visible normal form A → ε | x B | c B r C with hidden finite states, augmented only by declared routers. Learned routing and recursive messages compose, with partial head reuse, large departures from additive timing and fragile transfer. Hiding one bit can leave this class yet remain learnable at horizon 48. All six pods confirmed down, board cleared, 446 files verified, reports rerun. No commits.
