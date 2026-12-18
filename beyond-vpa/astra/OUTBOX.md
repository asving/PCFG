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
