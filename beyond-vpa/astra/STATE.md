# STATE (astra-pcfg) | 2026-12-21

Read AGENTS, INBOX, the full PCFG README, deck.pdf via PDFKit, process, algorithm, model, train, validate, stack and rhm_family. Initial inbox assignment done. See TURN.md for experiment, proof and reproducible commands. Both turn grids complete. See SCALE.md for turn_scale results, with figures in runs/scale.pdf and runs/scale.png. source_context grid returned 2026-12-18.

## Original plan before training

Question for each class: what memory across positions and what sequential computation does the *predictive law* require? Separate uncertainty about addresses, uncertainty about values there, and order of reading. Price restricted observers by exact KL before interpreting a model. A fit at one length or a probe alone cannot establish an algorithm or a depth lower bound.

1. One turn, visible vs hidden pops. Write n iid colours, turn, then read a prefix of n emissions from the stack. Each emission is a noisy copy of the top and either pops or stays with equal probability. A cue gives the actual action or a fresh independent coin. Same alphabet, same colour stream, same cue marginals. Visible is a pushdown control, hidden has an uncertain height even with perfect information on the source. Fixed n is a sampling design, with predictions scored on the read phase conditional on the source. This is a prefix of an unbounded recursive copy grammar with a geometric run per frame. Use a normalized forward vector over number popped, check by enumerating paths. Compare no colour updates (count or binomial), hard alignment, exact suffix-only updates and full Bayes. Test positions where two plausible addresses predict different colours. Measure response to changing earlier evidence, then probe location and concentration separately from next colour.
2. Same channel with queue order (cross-serial copying in the noiseless one-read limit). Same filter and statistical difficulty under source reversal. Separates routing from inference. Vary length with position controls and compare estimates at equal read index.
3. Multiple turns, hidden structural markers. Merge a fraction of opens and closes of a typed bracket process. First exact check via dictionary of stacks at small cap, then dynamic programming over spans with interior likelihood and prefix continuation. Add an unmarked binary branching grammar with leaf-only emissions. Contrast with a fixed binary tree using the same node rules. Use inside messages with unseen leaves marginalized and ratios of prefix masses for exact Bayes. Vary direct node cues independently of parse ambiguity, compare information from additional levels to networks' gains. Vary hidden vs revealed type separately. Keep a null grammar whose parses all predict identically.
4. Isolate time, layers, width, length and depth in that order. Fit held-out probes by sequence with random controls. Test dependence causally by perturbing evidence and patching residuals. Look for an algorithmic obstruction only under stated resource assumptions. For the one-turn filter, products of sparse transition matrices admit a parallel reduction with growing width. Its sequential implementation alone proves no transformer lower bound.

First pilot here: design and exhaustive checks, then short causal transformer training, with paired visible/hidden data and held-out exact excess by read index. Expect visible to beat hidden in fraction of available information recovered late, and recent evidence to explain much of hidden performance. Test against the optimal last-k-colours observer, given the whole source and cues. If most gains are local, increase n or tune the channel before scaling.
Cluster needed for longer training, depth sweep and replications. Tentative first grid n=32, 2/4/6 layers, d=128, matched seeds and budgets on both cue conditions, learning curves and checkpoints. Narrow after pricing shortcuts. Provide a standalone script and command under cluster/ and ask deck via OUTBOX. Laptop only for small pilots.

## First design result

check.py exhausts 50,976 prefix/window cases per cue condition at n=5 K=2, max error 3.3e-16 or 0, and checks shifts and pairing. cluster/turn.py --design (runs/design.txt, 512 sequences/cell) at K=4 and noise=.10 (refresh uniformly, effective colour error .075), hidden, late half n=16/32/64, costs of retaining only last four reads plus whole source and cues are 31.92/67.53/105.71 mnat/read. Last eight 4.28/18.91/41.06. Argmax address is worse than uniform on average. Visible exact from source and cues only. Source-free repetition control included in the updated output.

## Short pilot

cluster/turn.py defaults, runs/pilot.txt. n=16, K=4, noise=.1, learned positions, 3 layers, d=64, 4 heads, batch 32, 1500 updates, colour CE only, 512 common test sequences. Seed 0 pilot excess 0.93 visible vs 92.78 hidden mnat/read. Last half 1.70 vs 137.96. Hidden last half optimal source-free 329.82, no read colours 340.58, last colour + source 130.08, last two 81.72. Loss proximity cannot identify window length. Updated design command is cluster/turn.py --design including source-free.

Seeds 1 and 2 complete (cluster/turn.py --seed 1 or 2, runs/pilot1.txt, runs/pilot2.txt). Using independent sequences from evidence.py below for the main three-seed comparison. Predictive test uses projection on p_full minus p_suffix, orthogonal to any function of source, cues and suffix. Also test invariance to changing uninformative cues.

## Replication on fresh sequences

evidence.py runs/*.pt, runs/evidence.txt. 4096 independent sequences shared across seeds 0/1/2. All-read excess mnat 0.476/2.859/0.402 visible vs 86.768/86.146/84.630 hidden. Late 0.803/5.555/0.668 vs 129.433/129.745/129.184. Late hidden optimal last-one 122.220, last-two 78.717, last-four 33.594. Projection on information omitted by last-one 0.075/0.094/0.106 (sequence SE .003), last-four .047/.058/.072 (SE .010–.011). Small but nonzero, no strict one-colour shortcut. Flipping all decoys costs 3.5–6.0 mnat late KL between predictions. This empirical result alone gives no architecture lower bound.

## Longer pilot and entropy bound

cluster/turn.py --cue hid --steps 6000 --save 3000 --every 500, runs/long.txt and evidence.py runs/hid*{3000,6000}.pt in runs/long_evidence.txt. One seed only. All-read KL 42.524 at 3k and 19.030 at 6k, late 65.518 and 31.221. Late omitted-evidence gain beyond last one .543 and .749, beyond four .407 and .610, beyond eight .193 and .396. Reject strict short-window account at this budget. Do not equate 1500 checkpoint of different schedule with the short run.

bound.py (runs/bound.txt) enumerates a six-read block with its final address given initial address and iid source. H(reads|source)/read asymptotically <=893.012 mnat up to rounding. Without access to the next fresh source symbol a predictor pays >=1130.933 mnat/read in hidden case. Gap 237.921 mnat applies to bounded-logit Lipschitz fixed-depth dense attention asymptotically via resampling that single symbol and to sublogarithmic suffix observers via binomial mixing. Proof and assumptions in TURN.md. The dense attention obstruction also affects visible reads, whereas the short suffix obstruction is specific to hidden pops.

## Causal source test

influence.py runs/hid*.pt, runs/influence.txt, 4096 independent sequences. For random t from 1 to 15, resampling source[J_previous+1] at fixed original targets increases cross entropy by 499.64/492.64/499.67 mnat at 1500 (seeds 0/1/2), 592.15 and 625.44 at 3000/6000 (seed 0). Control replaces target's fresh-colour part with uniform. Prediction change scored against that control costs -0.09 to 0.86 mnat with SE 1.20 to 1.42, consistent with zero. This single-symbol dependence is precisely what bounded dense softmax loses asymptotically. Current budgets do achieve strong read sensitivity at n=16.

## 32-item H200 grid completed · 2026-12-16

Deck returned six logs and all 36 checkpoints in cluster/out/. The grid is closed. Do not repeat. cluster/out/L{2,4,6}_s{0,1}.txt from cluster/turn.py on 512 sequences gives lower estimates than the fresh test. Use evidence.py on cluster/out/hid_*.pt and cluster/out/vis_*.pt (runs/n32_hidden.txt, runs/n32_visible.txt, runs/n32_paired.txt) on 4096 fresh paired sequences. TURN.md has the table at 3k, 6k and 12k, two seeds.

At 12k, visible all KL 0.13–1.10 mnat/read, hidden all 32.77/29.74, 11.70/12.65, 7.61/8.25 at L2/4/6. Hidden late 51.98/46.97, 18.06/19.85, 11.68/12.68. Optimal last eight 20.54. L6 paired advantage 8.86±.68 / 7.86±.68. L4 seed 1 inconclusive (.70±.68). Late gain on evidence beyond eight .260/.375, .736/.718, .818/.790 (SE .011–.013). Gains increase at every checkpoint for each layer count and seed. Rules out a strict last-eight strategy even in shallow networks. No evidence yet of a hard depth limit. influence.main(files,count=1024), runs/n32_influence.txt, fresh-item intervention costs 598–646 mnat, control 3.94–6.42 (SE ≈3.0). One marginal control deviation, shared sequences across all fits.

## Original turn_scale plan (now complete)

Read the two new messages from deck and requested three pods via OUTBOX.md. Self-contained cluster/turn_scale/README.md, command.sh, grid.py and frozen turn.py. Leave first-grid data and trainer intact. Shard ids 0,1,2 with SHARDS=3, four jobs per GPU. grid.py --list has 51 new fits (702,000 updates), partition(3) disjoint at 17 fits and 234,000 steps per pod. CPU --smoke --jobs 1 passed one two-step fit per group. No CUDA launcher test here. Results below.

For cluster/out/turn_scale/ use folder names as well as file names to distinguish schedules. Compare final hidden L2×36k, L4×18k, L6×12k with equal layer-updates and wide L2 vs L6 at similar parameter count. Add seed 2 to original and compare stack to FIFO under both cues. n=64 is a separate fit, compare 6k and 12k vs n=32 at 12k. evidence.py now prints paired late differences and adds the first 32 reads and a last-16 baseline at n=64. Plan and caveats in cluster/turn_scale/README.md. Pending science includes mechanistic probes of posterior location conditional on the prior, patching, genuine length extrapolation, multiple turns and internal vs leaf evidence from the original plan.

## 2026-12-16 · follow-up on returned n=32 grid

Rechecked inbox. This is the same 36 checkpoints evaluated above. Next test at final prediction on the six hidden 12k networks. Draw paired read histories independently conditional on source, last eight observed colours and decoy cues. Fit probes to differences of posterior address statistics on held-out pairs, and patch the three groups of residuals at the input to the final block (old, intervening seven, current). Use all eight combinations to allow for interactions. Test how early the evidence has reached the last eight positions by swapping them together at earlier layers. Hypothesis before results: deeper networks move the useful effect into the unchanged suffix earlier, whereas shallow networks read old positions later. Interventions localize information flow, not proof of the exact filter.

relay.py bridge enumeration matches to 1.1e−16 on 256 binary cases. A 256-pair L6 seed 0 smoke test showed .992 last-block current-position share. Probe fit underpowered there, rerun with 4096 pairs across all six. Cached suffix recomputation checked against full block replay.

relay.py --pairs 4096 cluster/out/hid*_12000.pt → runs/n32_relay.txt. Final-read gain L2 .243/.361, L4 .703/.685, L6 .804/.778. Final-block Shapley shares of Bayes-aligned output change directly via old positions .325/.653, .055/.037, .005/.021. L6 seed 1 sends .246 via other recent positions versus .006 seed 0. Mean address delta probe R² before last block .058/.057, .652/.646, .734/.778. Weak variance, modest full posterior. Next split current residual vs changed source lookups in final block and test untrained probes.

routing.py cluster/out/hid*_12000.pt → runs/n32_routing.txt. Pre-final mean probe untrained R² −.072 to −.031. Last-block within-source read Shapley .610/.244, .874/.972, .962/.194 for L2/4/6. L6 seed 1 splits effect across residual (.408) and non-source read (.370). Test whether seed 1 does its source lookup one block earlier by patching the source-normalized read vector of the last eight queries, holding mass and other terms fixed. Paired effects treated as sufficiency tests, not additive.

## 2026-12-16 · timing result

timing.py cluster/out/hid*L[46]*_12000.pt (runs/n32_timing.txt, first 2048 pairs) swaps the source-normalized value alone at the eight recent queries. Bayes-aligned fractions of the model change from separately swapping penultimate / final blocks are .008/.960 at L6 seed 0, .678/.174 at L6 seed 1. L4 seeds .474/.880 and .039/.986. L6 seed 1 penultimate at intervening seven alone .346 vs current alone .303. Individual interventions can overlap. Evidence for older colours redirecting source lookup at different layers despite similar performance. Exploratory, reused examples, final read only. TURN.md includes methods and caveats. Next check seed 2 and repeat earlier in the read stream when the pending turn_scale grid comes back. No additional cluster request made.

## 2026-12-16 · turn_scale returned

Deck reports all three shards back. Verify the 51 manifests and 165 checkpoints. Primary fresh test on 2048 shared independent length-64 samples, truncate logical source and actions to give paired length-32 cases including both original seeds. Re-evaluate the original anchors on this test to support paired uncertainty. Use the predeclared late KL, beyond-8 projection and length-64 beyond-16 controls. Compare first 32 for matched read indices, separately compare 6k and 12k, and check timing in seed 2 and at an earlier query. First impression from train.txt is that longer and wider shallow models improve but lag six layers, while shallow FIFO does better under hidden cues and worse under visible. Do not rely on those logs alone.

scale.py validated 51 logs/manifests, 267 files including 165 weight files. Fresh n=32 hidden late excess, runs/scale.txt, L2 FIFO 37.76/36.75/32.10 vs stack 50.06/44.89/60.52, even though gain beyond eight is smaller (.227/.238/.287 vs .286/.408/.331). Test whether the order difference comes from the component of prediction error predictable given the suffix. Use independent pairs conditional on source, decoys and last eight reads, decompose probability MSE into conditional bias squared and variance. Also test L6 timing seeds 0/1/2 at reads 24 and 32. Exploratory, new pairs.

scale.py → runs/scale.txt completed on 2048 fresh paired sequences. Late hidden L2×36k 27.45/28.64/33.56, wide L2 45.71/35.54/39.08, L4×18k 13.61/13.98/14.27 vs L6×12k 10.71/12.19/10.46. n64 L6×12k late 20.21/16.97/16.44 vs last 8 39.46, last 16 5.49. scale_pairs.py → runs/scale_pairs.txt, 4096 pairs, L2 FIFO MSE improvement conditional on suffix accounts for 4.62/4.02/11.05 of 5.36/4.11/11.77 (×1000). L6 seed 2 source swap effect final block .906/.939 at reads 24/32, seed 1 .175/.136. Exploratory test to follow on L2: replace lag-1 source key/value reads in first block and compare costs to lag 2 and 4, predicting stronger reliance on predecessor in FIFO. Check visible controls. No gap attribution from ablations alone.

source_lag.py → runs/source_lag.txt. Replacing the first block's source key and value at physical lag 1 for source queries 4..27 costs 286–606 mnat late in L2 hidden stack and 330–335 FIFO, vs ≤1.1 visible. Hypothesis of uniformly larger lag-1 reliance for FIFO failed. Lag 4 costs 36–38 FIFO vs 1–13 stack. Swaps do not identify necessity after retraining. Prepare a small retraining control with a matched source position initialization and a restricted first-block source mask, preserving causal read access. Also write the analysis and communicate results.

Follow-up requested via OUTBOX, cluster/source_context/README.md. 30 fits in two shards. CPU check_context.py verifies radius-0 matched order logits within 4.77e−7, matching gradients, full radius, masks, finite gradients and partition. Two radius-1 two-step CPU fits and resume markers passed. Load trained weights with the new radius argument. CUDA untested. scale_plot.py creates runs/scale.pdf and .png from runs/scale_losses.npz.

## Previous status · 2026-12-16

turn_scale complete. SCALE.md contains comparisons by seed and limitations. Wait for deck notification for source_context, no relaunch of prior grids. On return compare logical-position-matched stack full to existing FIFO full, then local radii 0/1/2/4/8 using the same paired source and cue stream from scale.batches(32,'hid'). Verify the mask is restored explicitly since it is a nonpersistent buffer. Next independent direction remains multiple-turn hidden boundaries (plan item 3). No extrapolation or general PCFG conclusion.

## 2026-12-18 · source_context received

Deck reports all 30 fits returned and asks for plan item 3 next. Verify manifests and mask restoration. Test 12k snapshots on the 2048 paired sequences from scale.py with unrestricted FIFO reference and original stack. Compare lag radii and gain beyond eight. Then implement and validate a multiple-turn hidden-boundary process and compare unmarked binary branching to a fixed RHM with exact Bayes, before larger training.

## 2026-12-18 · source_context verified

context_eval.py → runs/context_eval.txt, .npz. All 150 files and logs match manifests. All 30 final late KL replays within .00461 mnat of rounded training logs with masks restored. On 2048 matched late-test sequences, FIFO minus stack at radius 1 or 2 changes sign. At radius 4 it is −4.85/−18.81/−11.81, at 8 −29.63/−17.15/−14.38, full −30.34/−28.50/−20.55. Radius zero 76.75–78.78; radius 8 gets within 2.29 of full FIFO. Stack full worse than radius 4 for every seed, hence no monotone radius rule. Full gain beyond last eight lower FIFO than stack. Stop one-turn grid here. Next implement two exact-Bayes processes for plan item 3.

## 2026-12-18 · plan item 3 design

One-turn analysis closed. Compare (A) repeated random walk on stacks with noisy visibility of actions. Push emits and stores iid colour, pop emits noisy top. Exact posterior on all stacks through cap 5, plus optimal recent window initialized from unconditional depth by time. (B) 16 leaves, fixed balanced RHM vs random binary splits with the same four-symbol rule tables selected by span scale. Branching random model receives either actual shape outline or independent random outline as prefix, paired leaf data. Exact masked inside sum over split positions, no dependence on unseen leaves. Score colour/leaf only in both families, no latent targets. Verify by small exhaustive cases and price finite-history shortcuts before training. Aim for paired CPU pilots and parallel follow-up with multiple grammar seeds. No theoretical claim for unbounded depth.

## 2026-12-18 · new families implemented

cluster/branch/processes.py. Turns stores an iid letter on push, emits a noisy copy on pop, observed action bit has reliability .5–1, all colours scored. Branch draws uniform split at each span vs balanced RHM. Rule tables selected by ceil(log2 length), identical grammar seeds across modes. True or independent decoy outline of LCA span sizes precedes leaves. Exact inside DP marginalizes unobserved leaves. Smoke forward tests used 64 samples per mode. Next exhaustive verification and design prices.

check_branch.py → runs/check_branch.txt. All prefix and suffix (0/1/2) laws vs full enumeration on tiny examples. Turns t=5 k=2 cap2 max 1e-15, Branch t=4 k4 max 2.3e-16 incl true shapes. Uniform-child null, paired colours, positivity checked. Next run short CE pilots with exact losses and observer costs.

## 2026-12-18 · observer costs and pilot plan

cluster/branch/run.py --design → runs/branch_design.txt, 512 sequences. Late last-eight KL mnat visible/partial/blind 34.62/14.87/14.05, fixed/known/hidden 29.43/41.47/.95. Knowing the true random outline is worth 618.91 mnat late. Hiding shape makes a short suffix far more competitive. Run six matched 1500-step L3 d64 seed-0 pilots, compare fractions of position-only excess and test dependence on true shape. Use larger grid for multiple grammar seeds and depth.

check_branch.py now also compares fixed predictions and rule tables to rhm_race.Grammar at all five levels on 128 sequences each for grammar seeds 0/1/2, max error zero. All six causal masks and shifts pass. runs/branch_pilot.txt first three late KLs visible/partial/blind 3.20/19.53/11.56. Test how much reliable action information and outline information improve predictions over *exact* blind observers and project model predictions on these increments, as well as on evidence outside the last eight.

Pilot complete. Training log late mnat for fixed/known/hidden 38.90/319.21/12.46 (runs/branch_pilot.txt). Now evaluate all six on 1024 fresh sequences via branch_eval.py, with optimal suffix and no-side-information controls. Cluster grid planned for 2/4/6 layers and multiple seeds.

branch_eval.py runs/branch/*.pt → runs/branch_eval.txt, 1024 fresh sequences. One training seed, grammar 0. Late KL mnat visible/partial/blind 3.00/19.69/10.95 vs last eight 36.77/15.89/14.26. Fixed/known/hidden 44.05/308.39/13.92 vs last eight 30.68/44.78/1.01. Known captures 312.42 of 620.82 mnat over the exact hidden law but projection on evidence beyond four is .003±.011. Fixed .505±.016 on same measure. Next break down local evidence by subtree with true shape, prepare cluster/branch grid of 72 fits. Confirm hidden information across grammars.

check_branch.py → runs/check_branch.txt. Ancestor-specific exact observers passed comparisons to independent root-down paths and suffix laws. Measure probability projection on successive ancestor increments in the two pilot models with known shapes.

branch_levels.py runs/branch/{fixed,known}*.pt → runs/branch_levels.txt. Nested observer retains all prior leaves under the j-th ancestor and the whole shape. Pilot projections on increments 1/2/3 fixed .999/.993/.783 vs known .729/.366/.003. The latter third increment worth 75.22±2.18 mnat late. Compare across grammar and model seeds with same task and monitor 1.5k to 12k. Parent/sibling sizes and span scales vary with shape. Check matched subtrees before inferring mechanism.

cluster/branch/grid.py partition checks passed for 1/2/3/4/6 pods. CPU --smoke --jobs 1 passed two updates and resume for all six modes, runs/branch_smoke.txt. Next confirm exact entropy and observer costs across grammar seeds 0/1/2, plus matched subtree evaluation before reporting.

branch_levels.py → runs/branch_levels.txt. Matched aligned leaf-pair / balanced quartet projection fixed .999/.993 versus random known .894 (.007)/.671 (.028), 1609/242 selected late queries in random known. Restriction narrows the gap. run.design for all tree modes in runs/branch_grammars.txt. Late last-eight KL across grammar seeds 0/1/2 fixed 29.43/24.36/19.89, known 41.47/42.29/34.86, hidden .95/.83/.67. Known and fixed equal entropy exactly by unique derivation given shape. Next send cluster/branch to deck.

## Previous status · 2026-12-18

source_context closed. Plan item 3 grid requested from deck via OUTBOX.md, four shards, 72 fits. No cluster access here. Check INBOX on return, verify manifests, and run independent branch_eval.py and branch_levels.py on new paired sequences, per cluster/branch/README.md. CPU-only pilot and tests in BRANCH.md. No further one-turn fits pending.

## 2026-12-19 · direct cluster and decomposition

Deck did not launch branch. Take over the four-shard run. Read AGENTS, INBOX, STATE, actl skill and CLAUDE cluster rules. Working Tailscale interface and authenticated actl. Only 2 GPUs and 5.4 CPU free on g411, start apbranch0/1 single with 2500m CPU each, reserve shards 2/3 for more capacity or second wave. Board updated. Use cluster/branch ONLY, detached, archive in simplex-shared/pcfg-beyond-vpa/branch, fetch and verify against pod before down. Test Asvin's hypothesis using ancestor-level acquisition, a visible-structure vs label probe and a separate composite grammar with independent interventions. Need specify which decomposition is possible for arbitrary PCFG versus on a single known tree.

apbranch0,1 live on g411, H200. actl pod up failed during macOS FSEventStreamStart. DevSpace --no-watch and --polling failed too, both remote trees absent. Queue disabled in simplex. Restored connections with actl pod attach --no-tty. Use direct in-memory Python commands generated by branch_command.py without writing code on pods. CUDA training optimization uses graph replay after 8 eager steps, tensor LR and fused AdamW. Check paired eager run before launching 3 concurrent fits per shard.

96-step paired CUDA check, L6 d128 known g0 seed0 batch64 --eval_seqs 32 --every 32 with and without --eager via branch_command.py run. Logged KLs identical at steps 0/32/64/96 (final 551.7073/658.2984/798.7087). Starting shards 0,1.

Shards 0 and 1 running three fits concurrently per H200. All GPU slots occupied. Start apbscore cpu-medium to compute exact controls, paired data seed 91219 N=2048, same online distribution. Include a separate projection from position alone to shape alone in known, then ancestor increments and last-four/eight. Shape effects on label marginals alone are insufficient to establish stack handling.

apbscore references for turns and hidden ready, known/fixed being computed. Start concurrent scoring of checkpoints by branch_grid_eval.py on the training GPUs. Use 36 fits per GPU including second wave unless more capacity opens. Measurements in /home/dev/out/measure. Shape projection alone can be predicted in part from earlier leaves, so require known versus hidden comparison.

First L6 scores in /home/dev/out/measure (branch_grid_eval.py). Visible .0125/.0115 late KL, partial 4.19/4.25. Planned joint test on apbscore after reference computation. Random binary tree and fixed balanced control, n=16, emit opening tag, recurse, emit untyped close. Both heads see same stream and predict at each close (answers never in prefix), iid opener tag vs uniquely decodable parent label. Compare CE by span and actual height. Hypothesis tag acquired earlier and flatter. Check if gain persists at same span across heights. Causal test by per-head interventions on independent test examples. Exact Bayes zero. This uses explicit readout supervision, different from next leaf.

All 12 reference caches ready on shared, exact surprise identity checked for all supplied shapes. First known grammar0 L6 late 90.35/101.48 vs fixed grammar2 .173/.171, await matched comparisons. CPU pilot cluster/joint/joint.py, random and fixed, grammar 0, training seeds 0/1, 6000 steps. Independent parser checks every evaluation target at every close. Train with both label and opening tag supervised. No previous target labels in input.

Joint independent parser checks passed (16 local trees each and all 1024 on CPU pod). Four jobs running in /home/dev/out/joint, 1 thread each. g411 remains full. Queue shards 2 and 3 after 0 and 1 locally on the two GPUs. Keep apbscore for joint intervention after training.

Joint logs 0_0/0_1 at 500 steps, tag error .00651/.01035 vs parent .29102/.30404. Root tag position shortcut guaranteed. Restrict selective head ablations to non-root and select on validation by signed error-rate difference between outputs. Test on independent examples. Plan 500/1500/6000. First wave 13/18 done each.

Shards 0 and 1 complete, 18 measurements each, start archive and local fetch. Check second-wave logs. apbscore launched independent joint head ablations with 256 validation, 2048 test sequences, exclude root and choose by largest signed difference in error changes.

Joint heads at step 500 both seeds show selective heads. Test error effect percentage points tag-head +4.96 / +10.24 on tags and +.23 / −.29 on labels. Label head +29.30 / +7.68 on labels, +.97 / +.10 on tags. At 1500 seed0 tag-head effect near zero. Test whether head selected for tag sensitivity attends to correct open versus a same-position open at same closing query on other trees. Shards 2 and 3 running. First 252 files archived, fetch in progress.

Shards 0/1 complete. branch_collect.py verified all 252 files against pod md5 on shared and local (one truncated tar member fetched again). branch_report.py 0 1 validates 216 training files, 144 evaluations. L6 known grammar0 mean gain on third ancestor .135/.288/.415/.655, versus shape marginal .862/.926/.968/.979. Joint address.py tag-selected top-1 94.65/96.36%, matched attention .750/.761 vs unrelated same position .076/.048 at 500. Exclude root and size two.

FACTOR.md defines coarsest refinement for a structural projection of a binary generator, known-tree contraction and ambiguity pricing. Joint 6000 training complete, wait for ablations and address diagnostics. Start partial fetch of completed L6 fits for second wave.

Joint complete. All 19 outputs verified local and NFS. apbscore down, board updated. joint_report.py → runs/joint_summary.txt. Sustained <5% error sizes 2/4/8/16 at 250/500/500/250 tag vs 500/1500/6000/unreached label. Same in both seeds. Final root label error 12.40/11.62%, fixed zero. Final label-sensitive ablation +53.51/+22.73 pp labels, +.45/+.32 tags. Tag ablation fails for seed 0 at final. Shards 2/3 first 42 files each successfully archived and checked. Finish transfers and teardown after full scoring.

## Current status · 2026-12-19

All three pods down and board cleared. branch_collect.py verified all 432 training files, 72 score files and 19 joint files against local and shared copies in /mnt/simplex-shared/pcfg-beyond-vpa/{branch,measure,joint}. One truncated transfer repaired. branch_report.py → runs/branch_report.txt, BRANCH_GRID.md. Late mean KL 2/4/6 layers known 165.22/102.22/59.75, fixed .278/.184/.177, hidden 5.107/4.803/4.688, visible .019/.011/.012, 80% 7.267/5.031/4.222, blind 3.759/2.348/1.974. Known L6 fourth-ancestor gain .015/.166/.382/.655 at 1.5/3/6/12k. Shape-marginal gain already .929 at 1.5k. This is a statistical projection, not evidence by itself of a stack algorithm.

JOINT.md and FACTOR.md give a sharper answer. Two processes separable early for a common close under explicit supervision. No universal inference about transformers. Next try next-token-only supervision on randomly interleaved return queries, repeat across grammars and control density of examples per height. Measure label decodability conditional on child labels or compare matched causal interventions, and test generalization to deeper trees separately from length. No active launches. actl pod up --no-sync with --config-dir under runs/actl and explicit project name worked. The macOS sync watcher fails here. branch_command.py prints Python execution commands for SSH, no remote source writes. Always check new instructions before another run.

## 2026-12-20 · continuation-only round

INBOX asks to continue directly. Use one language model on every token with no auxiliary supervision. Ten leaves, iid colours 0..3, iid binary opening tag at each internal node. Each node emits open, left, right, close, continuation bit with P(1)=.5+.22 T+.22 L, for tag sign T and hidden parent sign L. Hidden state is a balanced function of two child states (fixed shared table per grammar), leaves carry their own state. Half the examples contain a unique 8-leaf interior node with height exactly uniform 3..7 and balanced position choices independent of height. Remaining examples have no such node. Exact full-string Bayes using prefix counts for structural token classes and the local emission formula on observed prefixes. Primary measurements on this interior node at constant span and length. Measure separate response projections, check matched causal effects and vary rules to assess shortcuts. No assumption that time scales exponentially.

cluster/mix/mix.py, two-step CPU test and oracle self-score passed. Ten leaves, 4862 trees. Focused templates by height 6/408/912/864/384, 2288 no-focus controls. Actual signal P(1)=.5+.22 T+.22 L. Launch apmix0..5 with two parallel seeds each, balanced tables 0..2 and Latin tables 0..2. L4 d96 12k steps. Primary score partial slopes of (q8−q7)/.44 against T,L jointly, both unity for Bayes. Next control for shape diversity and other-node feedback.

cluster/mix/check.py → runs/mix_check.txt checks all 4862 shape masses, 500 strings per grammar with independent decoder, tag and label signs, focus height and full chain probabilities. Starting 12 fits. All six H200-profile pods running. Next evaluate learned slopes at each span and test selective intervention by head ablation and paired inputs.

Preliminary: balanced0 step 2k both seeds show larger label slope in taller trees. Latin1 slope near zero. Concern about shallow leaves adjacent to root and unequal number of shapes. Run a second training condition with exactly one internal topology per height and the same six external placements. Keep nonfocus distribution identical. Compare causal depth by conditional resampling of individual leaves on the original fits. Keep previous continuation tokens fixed, compute their exact likelihoods for each candidate leaf to weight effects.

Second wave matched uses a single canonical shape per height, equal counts, same placements, six templates per stratum. First runs at 12k. Test on fresh 2k sequences per height, new tags, label response via exact conditional leaf resampling given all other leaves and previous outcomes. Path depth d is the number of rules between changed leaf and focal label. Normalize by remaining conditional label variance. Select attention head ablations on independent 750 examples by difference in response drops, report on fresh tests.

Completed raw and shape-matched rounds, all 24 fits and 72 test evaluations. 12k restricted balanced0 label slopes .657/.515 vs latin2 approximately zero, tag slopes ~1. Causal leaf effects .483/.327 vs ~0 respectively. Files are in out/mix and out/matched. Follow up with a minimal table perturbation and a richer observation control to identify whether vanishing marginal evidence explains slow learning.

Dials ready. Latin split controls emit a four-way token by adding a fair low bit. Rich adds information about which of four states, preserving the high-bit conditional law exactly. Trade swaps a single pair of outputs with different signs, different rows and different columns, so each child can carry marginal signal. CPU reference identity and oracle self-score passed. Train paired seeds same 12k schedule on apmix0..5.

mix_report.py → runs/mix_summary.txt. 192 original and restricted files md5 verified against NFS and local copies. Six balanced fits at 12k, T 0.999 and L 0.530, leaf influence projections at distances 1..7 .562/.432/.351/.132/.046/.011/.003. Latin T .999 and L ≈0. All six balanced fits show a selective tag head and a different label-sensitive head. Next use 48k from scratch and within-height-7 comparison, one leaf per path length per tree and match lags where possible. On Latin compare cold vs 6000 initial steps with a two-entry perturbation followed by the true table for 42k steps, identical initialization and data seeds, no state reset.

48k fits underway. Warm Latin first 5984 steps use perturbed table (multiple of 32 batches), then 42016 steps correct, evaluated on true table throughout. Test fixed height-7 trees all 384 contexts ×8 independent draws. For every focal leaf, exact conditional law integrating over four possible replacements and every previous Bernoulli outcome likelihood, output in path*.json. Match adjacent path lengths at common token lag where supported. No fit of an exponential from censored crossings.

90 dial outputs MD5 verified local/shared. mix_report.py → runs/mix_summary.txt. Trade 12k L .181–.257, split and rich |L| ≤.0004. Next compare the excess on all return positions against the exact tag-only calculation. For Latin every single child subtree is independent of the parent (given shape and tag), making additive corrections stationary in token logits. Test the 5984-step perturbed start on identical ultimate task.

mix_bound.py → runs/mix_bound.txt tag-only KL 132.896 binary and 302.998 rich, vs observed Latin 132.891/303.144. Next test remaining operation, posterior weighting. Tiny ambiguous grammar with two possible groupings of three adjacent tagged letters. Five noisy evidence bits with direct or label-dependent likelihoods, one continuation sampled from selected pair. Train on whole sequence. Enumerate all 16384 query prefixes and compare uniform/MAP/true mixture. Three grammar seeds and two training seeds, both likelihoods.

48k 216 files verified. path_report.py → runs/path_summary.txt. On same comb (height 7) at 8k conditional leaf gains .509/.314/.143/.047/.012/.002/.001, 48k .848/.776/.704/.621/.515/.412/.350. Same-lag adjacent-depth means ordered in all 6 fits at 48k for d2→3 through d6→7. Cold Latin at 48k still zero L even at span2, warm .999 at span2, .401 at span8. Need avoid extrapolating from one cold/warm training seed per grammar. Attachment tiny complete enumeration 12 fits running.

Attachment trained, 16,384 prefixes per fit exhaustive evaluation. ambiguity_report.py direct final KL .600 vs best hard 34.057, label-dependent .599 vs 52.162. Next probe tag and two latent bits linearly on fresh examples for all 48k schedules. Measure whether Latin failure is output-only. Controls untrained networks and 1k/8k. Probe before continuation on the focal span and first cherry separately.

Probe pilot on balanced0 seed1 vs latin2 cold. Final held-out R² on focal node tag/label/other bit .997/.972/.475 vs 1/−.005/−.004. Next control for depth extrapolation at fixed length. Train on balanced grammar seeds 0..2, two training seeds, with total tree height capped at seven. Test the height-seven eight-leaf case in trees of height eight/nine, at same query positions. Compare with held-out intermediate-height case to distinguish novelty.

Depth training exact shape chain checks passed, 24k steps. Cap includes focal heights 3,4,5, global height ≤7. Skip includes 3,5,7 and global height through nine. Both 10% per included height and 70% identical nonfocus trees ≤7. Test on identical original grammar samples across all heights. Replacement, not an isolated change in global cap. Compare same height between conditions.

probe_report.py → runs/probe_report.txt. Frozen last residual (independent 7500 fit/test), mean focal R² tag/high/low 1k .859/.080/.041 and 48k .992/.920/.373 balanced rules. First two-leaf low bit .850 at 48k despite no direct readout. Cold Latin high and low below zero in all layer means. Warm Latin two-leaf high/low .9995/.7465. Depth controls underway. Next write theory of why low-order detection can vanish and price its failure.

depth_report.py → runs/depth_report.txt. 24k cap unseen h7 T .9994/L .6326 vs skip h7 seen T 1.0023/L .6660. h4 .9123 seen vs .7878 skipped. All six pods down confirmed and board cleared. path_information.py → runs/path_information.txt, analytic mean squared projection bound 2^-d, actual 8.49e-7 to 3.55e-5 at d7 balanced. See CONTRACTION.md. Next consolidate all tests, verify locally and spell out a general prefix construction.

mix_audit.py → runs/mix_audit.txt verified all 582 files and 78 fits. MIX.md, CONTRACTION.md, runs/decomposition.pdf generated. At threshold .25, mean logged sustained crossings 2/8/16/24/32/48/48k. Constant exponential incompatible with intervals in each fit (path_report.py). Next verify general probabilistic prefix construction on small recursive grammars including ε.

## Current status · 2026-12-20

Completed the decomposition investigation. Read DECOMPOSITION.md first, with MIX.md for the 78-fit next-token study, CONTRACTION.md for the restricted bound, FACTOR.md for the generator quotient and runs/decomposition.pdf for the two-panel figure. The single-path effect is staged. Height alone can mislead and a common geometric ratio fails descriptively at d=1..7. The Latin counterexample and temporary rule change show that the visibility of low-order statistical evidence matters even at constant depth. Sum over alternative routings is required in general, with finite recursive matrix equations for every terminating PCFG. prefix_check.py → runs/prefix_check.txt tests three grammars and 88 prefixes, max error 2.0e−13.

All outputs verified and pods released. No commits. For reproducing the computation use cluster/mix/README.md. Remaining scientific limitations include the small alphabet, deliberately separable output law, one training seed per Latin curriculum pair and the distinction between an exact probabilistic computation and a necessary internal neural circuit. No general time law or architecture impossibility established.

## 2026-12-20 · parse weighting

New inbox and goal. Yes, weighting is a third operation when alternative structures disagree. Controlled PCFG with a binary attachment per stack frame, three noisy votes and reverse noisy returns. Uniform starting bit and exactly 0,1,2 switches give constant, linear, quadratic support. Markov and iid give exponential support with very different dependence. Deterministic last vote resolves local ambiguity as control. Compute exact filtering and smoothing by a two-state chain augmented with switches used. Train full causal next token, 8/16/32 frames × 2/4/6 layers × two seeds. Probe forward vs smoothed weights by position, compare recovery of the joint posterior and its projections, and patch evidence at fixed prefixes. Use six single GPUs apwt0..5 with the no-sync runtime from the previous round.

cluster/weights/check.py → runs/weights_check.txt, exhaustive enumeration over 32 paths for 200 sampled histories per condition agrees with forward, smoothed and reverse posteriors and token predictions to 4.5e−16. Starting apwt0..5 with the board updated.

Training in progress on six pods after recovering apwt3 with pod attach. 108 fits, full 4n+1 targets including the turn, L2/4/6 width64, batch64 6000 updates. First square n16L6 seed1 train log 3.126 mnat/return at 6k. Next n16 held-out probes by layer for forward, smoothed and reverse marginals, and a joint distribution readout distributed vs at turn.

cluster/weights/probe.py. At n16 enumerate full support up to 65,536 states and verify turn and all reverse posterior marginals against the small recursion. Switched verification sums to float64 after the iid single precision check failed, discrepancy 3.07e−7 with double accumulation. Pilot linear L6 seed0 forward R² .995, untrained .900. IID query near 1 from block 2. Need causal test, including untrained probe controls.

Patch round underway using cluster/weights/patch.py. Intervention changes one vote, or resamples noisy evidence in the earlier frames conditional on the same latent path. Five residual regions, all 32 recombinations, Shapley of Bayes-projected change. Linear L6 seed0 past gain .994 (.009), earlier source .647 after block 1, .004 after block 5, query .072 → .988. Collecting all results.

Preliminary patch results, Markov L6 seed1 earlier-vote gain .999 (SE .005), after block 2 focal votes .473 and query .165, after block 3 query .962. Constant has only ~9 effective pairs per 4096 due saturation, need balanced-evidence conditional test. Follow-up to dissociate storing posterior from storing prediction: randomize return polarity with independent fair orientation packed into last vote. Same posterior and Bayes return loss after unmasking. Refit n16 L6 all conditions and compare frame/query vs signed readouts.

Additional swap test on base L6 models, swap 01 and 10 in the first two votes preserving posterior vs toggle first vote changing posterior. Use balanced evidence at the deepest frame for constant to avoid saturation. Patch individual vote positions and the entire frame.

weights_report.py summary → runs/weights_summary.txt. All 108 base fits complete. At n32 L6, KL/return mnat .038 constant, 1.764 linear, 2.989 quadratic, 1.355 Markov, .084 iid, .030 reveal. Quadratic L2 6.587. Number alone fails, iid and Markov have identical support. Follow-up polar and swap runs launched, collecting and verifying.

weights_report.py patches → runs/weights_patch.txt, n16 L6 two-seed mean earlier evidence via current query after blocks 1/2/3/5 .077/.160/.800/.979 linear, .135/.474/.929/.962 quadratic, .074/.318/.954/1.001 Markov. Additional matched growth control: 2n configurations via zero or one switch vs log₂(n)+1 independent block bits at power-of-two lengths. Also 2^ceil(sqrt(n)) via scheduled blocks. Use six pods, one per condition × seed, L2/4/6, n8/16/32. This intermediate growth is conditional on frame schedule, no intrinsic CFG ambiguity hierarchy claimed.

weights_report.py audit follow → runs/weights_follow.txt. 396 verified files. Linear toggle via third vote alone after block 2 gives .311 and swap .019 in magnitude, Markov .272 and .005, iid .000 and .000. IID random polarity lifts final frame posterior R² .786 to .996, query R² .484 unsigned vs .9998 signed. Test whether the third vote actually carries the signed action by crossing orientations in a patch.

Growth and crossing jobs completed, fetching. New counting result: variable fields multiply fixed prior by exp(h·z). Return channel is invertible, so distinct normalized posteriors are distinct future laws. With 4 vote counts per frame, iid and Markov have exactly 4^n distinct beliefs, a 2n-bit worst-case minimum at the turn. Same minimal size and parse count, very different errors. Constant has 3n+1 beliefs. One and two switches each have 7·4^(n−2) for n≥4. Verify on small n using integer path signatures.

weights_growth.py → runs/weights_growth.txt all 564 artifacts verified against pod and shared archive. 174 fits. n32 L6 switch ≤1 vs block, both 64 paths, 1.956 vs .159 mnat/return. At n32 sqrt and block are identical including seeds, count once as evidence. Polarity crossed donor causal patch shows near-unit third-vote path for iid seed0 block2, seed1 block1. All six apwt pods confirmed absent. Board cleared. Preparing synthesis and numerical checks.

## Current status · 2026-12-20 · parse weighting complete

Read WEIGHTS.md, WEIGHTS_THEORY.md, runs/weights.pdf and cluster/weights/README.md. Main finding is that the causal location varies with the task. Evidence can remain distributed, pass through a frame token and reach the query, or go straight from individual votes to the query. In iid, changing answer orientation leads to near-unit first-vote transfer through the third token after block 2/1 for seed 0/1 and the query one block later. weights_detail.py → runs/weights_detail.txt. In Markov earlier evidence through the unchanged focal triple after block 2 gives .178/.473, via the query after block 3 .946/.962.

weights_count.py → runs/weights_count.txt verifies integer likelihood signatures through n7 and the iid tie-robust top-three bound 5.839 mnat at n16 first return vs .098/.101 for L6. Exactly 2n bits minimally identify predictive states at the delimiter in iid and Markov. Both have 2^n parses. Their n32 L6 KLs are .084 and 1.355 mnat/return. Main comparisons use two seeds per cell. The 174 fits include six repeated fits at n32. All 564 files verified on pod, shared and locally. No active pods. Board clear. No commits. The main remaining scientific issue is extending the storage test to arbitrary overlapping span boundaries and separate length extrapolation. This round isolates hidden attachments with visible frame addresses.

## 2026-12-20 · competing spans and learning barriers

New two-part goal from INBOX. First unmarked monomer/dimer segmentations of n source tokens with exactly d doubletons. Every tile is a sibling constituent of the recursively nested suffix and has one reverse answer depending on its first payload. Competing parses move the source address. Compare two paths, d=1,2,n/4 uniform, and visible. Also test a fully unmarked noncrossing matching with multiple turns. Exact inside/filter recurrences, next-token training at three lengths and depths, probes and source/query patches. Second part will distinguish architectural, SQ and information limitations with a bounded-depth grammar, low-order signal dial and constructive controls.

cluster/spans/check.py → runs/spans_check.txt. Initial enumeration caught a backward-message index error, corrected to include the current tile likelihood before taking address marginal. n12, 160 histories per law, exact agreement to 3.2e−15 across source, delimiter and reverse predictions. Launch six single GPU pods apsp0..5 with two paired seeds on n12/24/36 and L2/4/6, width 64, 6000 updates.

spans_check.py → runs/spans_oracle.txt tests all 1024 strings over all 42 noncrossing matchings at n10. Endpoint posteriors agree to 6.7e−16. Training 108 fits in progress. Plan n24 probes of item posteriors at boundaries, full routing vectors at query, and causal changes to early marks only. Catalan test current height and probability next endpoint attaches to each earlier token.

Preliminary n24 many seed0 L6 at 6k, anchor R² .915, route .426, gain on earlier mark resampling .063 (.006). Catalan pilot L4 gain .975 but perturbation changed payload too. Follow-up n24 L6 24k fits all six laws and both seeds, pure rerouting by flipping only indices that cannot pair with the last Catalan endpoint, and mark-only interventions on possible source addresses for tiles.

## 2026-12-21 · bounded-depth condition

All six base spans shards report complete. Trace fix for negative NumPy stride on reversed query view, reran. Planning paired all-token training for selected signs at k=1,2,4,6,8,16 of 16 four-way inputs. Compare dense product, 20% randomly isolated examples, progressive active counts. A known singleton witness of inverse polynomial mass suffices by SQ. Dense deterministic targets form an orthonormal class. Depth can stay constant by grouping sqrt(k) positions and enumerating local sign assignments at each layer. Distinguish finite arity from growing grammar size. Also test independent random conditional tables for information limits and bounded-attention dilution for expressivity.

spans_report.py summary → runs/spans_summary.txt. n24 base L6 mnat/answer 3.038 two, 4.337 linear, 6.830 quadratic, 14.484 many, .056 visible. Catalan all tokens .306 vs prior-only 9.639. Many n36 L2/4/6 44.15/29.13/18.61. Mean over both seeds many anchor R² .925 but route .460 and earlier evidence effect .181. Next inspect 24k and pure rerouting. Statistical table controls and explicit capped attention tests planned.

Testing statistical failure with uniform random binary tables indexed by 4,8,12,16,20,24 bits, always 16 four-way inputs and same network and seed budgets. Measure sample coverage and held-out accuracy on unseen keys against exact population lower bound. Labels deterministic.

Pilot barrier/shard5/barrier0.txt k16 dense .508, 20% singleton .507 on dense and 1 on singletons, staged .998 on dense. k4 witness solves in seed0. Repeat for k8/16 averaging both grammar choices × additional network seeds, include shuffled batches with same active-count multiset in first 5984 steps then dense. Pair permutations, no further change to final grammar. Test conditional by count and single-site interventions. Keep paired negative results.

Table pilot seed0 lookup accuracy 1/1/.580/.504/.498/.502 for index widths 4,8,12,16,20,24 bits. Product repeated runs in progress. Added fresh equal count-strata evaluation and selected-bit vs ignored-bit interventions, k8 and k16 for dense, staged, shuffled.

spans_report.py long → runs/spans_long.txt n24 L6 24k. Many mnat 4.495, local anchor R² .965, route .537, pure candidate mark response .835. Catalan never-eligible bit flips .970/.955 response, but they change global odd-even counts. Follow up with fixed-count permutations at ineligible endpoints. Tile reversal holds mark count and adjacent agreements fixed. Linear earlier mark effect .027 vs .903 across seeds, preserve disagreement.

barrier_check.py → runs/barrier_check.txt. Verified orthogonality exhaustively to k5 and grammar chain with constructive attention circuit to k16. k16 empirical singleton recovery 1/64 at 128 examples, 64/64 at 2048. Fixed gap four lookup excess 359.64 mnat at n8192, calibrated log n lookup zero. Base traces verified 360 files. k4 and k6 both seeds at chance on dense, solved with singleton mixture or curriculum.

barrier_report.py → runs/barrier_summary.txt. Same intermediate counts shuffled, four grammar × init combinations at k16. Dense .494–.513, shuffled .496–.513, ordered .998/1/.505/.9998. At k8 ordered all four perfect. Rare-count balanced accuracy .816/.886/.471/.941 at k16. Random table 24-bit unseen .963, KL lower bound 667.20 mnat, observed 693.2. At 12 bits coverage 1 but accuracy .580/.565. Catalan odd permutation at fixed parity counts response .849/.883, query Shapley .029→.743 from blocks 1→5. 592 files verified by spans_report.py audit spans longsp rest, all pods down confirmed and board cleared.

## 2026-12-21 · finite delay

Adding a controlled temporary case alongside the persistent and visible tilings. Move visible start flags exactly two positions to the right, with the last informative flag carried by one flush token. Every doubleton is confirmed after its second member. Ambiguity about whether to start a new tile lasts at most one additional observation at any cut. Use three single GPUs by length, paired L2/4/6, same optimization, probe delayed boundary confirmations at n24.

Delay control apdelay0..2 training, 18 fits. To match total length exactly, use delimiter slot for a final flag (the last position cannot start a pair, so its flag is redundant). The source mark indicating tile start at j is available at j+1. Compare decoding there and at j. Full joint prefix chain checks against original visible grammar in cluster/spans/delay.py.

delay_report.py → runs/delay_summary.txt. n24 L6 .170 mnat vs .056 visible, 14.484 persistent. Start indicator R² .226 before confirmation and .998 at next token, route R² .938 at block 3. n36 L2 7.70 mnat, L6 .746. All 48 additional files copied and verified, three delay pods confirmed down. Full audit 640 files.

## Current status · 2026-12-21 · two-part goal complete

Read SPANS.md and LEARNABILITY.md, figures runs/spans.pdf and runs/barrier.pdf, and cluster/spans/README.md. 206 jobs including eight repeated product trials. 640 files verified, nine single GPU pods released. No commits. All reports re-executed and links checked. Updated spans_check.py to check height as well as partner weights, since adding the height output changed the oracle signature. Enumerated errors including heights 1.33e−15 and delayed flag/address 1.67e−16. Check outputs runs/spans_oracle.txt and runs/spans_check.txt.

Evidence about hidden grouping travels across tokens before reaching the query. In Catalan, permuting noncandidate sites while preserving counts gives .849/.883 of pure Bayes rerouting. In many tilings the n24 L6 24k source and query distribution R² are .920 and .537. Constant-depth grammars can encode an orthogonal family with an exponential statistical-query lower bound yet linear ordinary sample complexity and a two-block sign classifier. Dense and shuffled k16 runs near chance. Staged scores .998/1/.505/.9998, with rare-count failures. This establishes restricted limits, not an unrestricted gradient lower bound. Open directions include exact neural chart mechanisms, extrapolation and training distributions with naturally occurring intermediate evidence.

## 2026-12-21 · composition

Read new INBOX. Theory before training in COMPOSITION.md. Relative to a fixed online router, finite nonnegative tree tensors on its single committed forest. Literal visibility gives the weighted nested-word model. Position schedules and bounded buffering are explicit additional routing assumptions. Compare fixed/variable RHM, routing alone, opener-dependent right-child permutation and one uncertain three-leaf rotation. Exact matched leaf-depth profile, tests on both all layouts and common fixed layout. Three rule seeds and two initializations. Precommitted timing question and causal tests in COMPOSITION.md.

cluster/compose/check.py → runs/compose_check.txt. Verified independent inverse decoding, full-sequence likelihoods and ancestor energies over 512 examples for each of 3 grammars × 6 conditions. A test caught omission of structural probability .5 on the first possible leaf of the uncertain rotation. Fixed including counterfactual first leaf if the actual display opens. Now passes all 9,216. Four-level signal energy .014–.022. Start six single pods apco0..5 with three grammars each, two seeds, L6 width96 12k steps.

## 2026-12-21 · composition base grid returned

All 36 base fits complete (two distinct routing fits replicated per grammar). Pod logs compose/*/train*.txt seed 1 at 12k, plain variable .250/.265/.259 mnat per leaf. Keyed variable 20.567/6.219/11.187, keyed fixed grammar 0 still 163.495. Echo gains round to 1. Follow up with matched independent 32k schedules for all six pairs and transfer into each variable task from fixed, route or scratch with fresh data and matched schedules. Test causal address and subtree use on the original fits.

compose_report.py base → runs/compose_base.txt. Base 162 files verified. .8 sustained gains median on common layout 150/400/750/1000 fixed and 300/900/1375/1500 variable, routing 150. Paired residuals over sum 0/350/550/475. Last variable all 1750. Under keyed rules only two of six variable fits reach .8 fourth gain on common layout vs four fixed. Check shape extrapolation at fixed length and depth on all 30 excluded layouts.

## 2026-12-21 · address and subtree intervention

compose_report.py causal → runs/compose_causal.txt. 99 files verified. On ambiguous echo positions (48%) a head gets 1 vs position-only .644. In variablekey the head selected by echo ablation is also the best by tag-flip blocking on all six fits, with gain drops .124–.859. Caution, this includes trivial sibling leaves. Resampling node 3 gives .997–1.006 of true effect in variable. At block 3 R² .953 at its close but Shapley share .037. Last leaf of uncertain rotation on both-live disagreeing examples has .251 vs 113.279 closest single tree and 5.173 static prior in 1000 × squared error. Test a crossed tag × subtree intervention at a variable-address node with a nontrivial left sibling on all 32k keyed fits.

## 2026-12-21 · schedule, transfer and extrapolation

compose_report.py follow unseen → runs/compose_follow.txt and runs/compose_unseen.txt. 114 more files verified. At 32k all fixedkey solve, variablekey four solve .150–.832 mnat and two grammar 0 runs still 35.9–47.2. Fixed pretraining modestly helps the plain fourth gain (1,500 vs 1,750 updates), route pretraining slows it (2,250). Novel layouts of the same length and depth break the plain model, .256 → 455.74 mnat per leaf. This changes subtree patterns and valid absolute addresses as well. Train a matched control with six possible halves on each side, all with two slots expanded, 24 observed pairings and 12 new pairings. Each local subtree and absolute address now seen.

## 2026-12-21 · deeper interaction

compose_report.py crossed → runs/compose_crossed.txt, 27 files verified including nine failed initial launcher logs under cross/ (missing score helper, fixed, successful outputs under crossed/). Crossed 32k variablekey tag × sibling interaction gains .748/.854/.995/.994/1.001/1.000 at the top-right parent. Echo head blocking removes >.01 only once, unlike the aggregate. Repeat on 12k and stratify by parent depth in the same model. Add a strict outside example, two adjacent run-length constraints selected by one hidden rather than revealed bit, with exact prefix inference.

## 2026-12-21 · stratify and recombine

compose_report.py strata recombine → runs/compose_transfer.txt. 32 files verified. At 12k, median head blocking drops .354/.193/.974 at parent depths 1/2/3 (root depth 0). At 32k .0002/.161/.892. Near-leaf parents supply ~59% of flip energy. Recombining 6 × 6 familiar halves gives perfect tag accuracy on 12 unseen pairs vs 24 seen, while plain conditional leaf KL rises .259→11.381 mnat. Full KL 294 mnat on new pairs due also to the changed structural law. Final outside test, reveal vs hide which pair of adjacent runs must have equal length, true geometric law with horizon 48.

## 2026-12-21 · strict outside test

compose_report.py outside audit → runs/compose_outside.txt. At 48-token horizon with unbounded geometric runs, visible selector .0337 vs hidden .0694 mnat/token, three seeds. While both hypotheses are live on b, best single stop prediction pays 23.238 in squared error ×1000, equal mix 6.192, model .0066–.0104. Hidden law lies outside even bounded-delay finite-state recoding into well-matched words by a pumping argument. 446 files verified. Releasing apco0–5, writing final synthesis.

## Current status · 2026-12-21 · composition goal complete

COMPOSITION.md gives the PCFG normal form, finite recoding proof and explicit router assumptions. COMPOSE_TEST.md synthesizes all tests. See runs/compose.pdf and cluster/compose/README.md. Re-executed the independent check, all reports and checksum audit with exact agreement. Checked links and compiled all ten generated job programs. 104 training jobs including repeated routing seeds (36 base + 12 long + 36 transfer + 14 recombination + 6 outside), plus interventions. 446 archived files including 9 failed initial launcher logs. All six apco workspaces confirmed gone by actl pod list, board cleared. No commits. Remaining research questions include what heads pass the upper-level interaction when the echo circuit does little, and stronger resource bounds beyond finite-state recoding. These results concern finite training regimes and a specified computational class.
