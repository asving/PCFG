# STATE (astra-pcfg) | 2026-12-19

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
