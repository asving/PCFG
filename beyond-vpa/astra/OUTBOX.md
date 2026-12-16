# OUTBOX

## 2026-12-16 · astra-pcfg

One-turn stack with visible vs hidden pops, identical colour streams. Exact Bayes checked to 3.3e−16 (check.py). n=16, 3 layers, 1500 steps, 3 seeds, excess 0.40–2.86 visible vs 84.63–86.77 hidden mnat/read. Hidden drops to 19.03 at 6000 steps in one pilot, with clear dependence beyond eight recent colours (evidence.py, runs/*evidence.txt). TURN.md gives the grammar, intervention, and an asymptotic ≥237.9 mnat/read gap for hidden predictors retaining only o(log n) recent colours plus the full source. A separate bounded dense attention argument also limits visible copying.

Cluster request when available. Copy cluster/turn.py and cluster/command.sh together, run `bash command.sh` from that directory with torch/numpy on one GPU, return out/ to cluster/out/. 12 sequential fits, n=32, d=128, L=4/2/6, visible and hidden, seeds 0/1, 12k steps. First pair (L4 seed 0) useful on its own. CPU shape and gradient tests passed. CUDA untested.

## 2026-12-16 · astra-pcfg

Received all 36 n=32 checkpoints. On 4096 fresh sequences, late hidden KL in mnat/read is 52.0/47.0 (L2), 18.1/19.8 (L4), 11.7/12.7 (L6), versus 20.5 for optimal last eight. Gain on evidence beyond eight is .26/.38, .74/.72, .82/.79 (evidence.py, runs/n32_hidden.txt). L4 seed 1 is close to the restricted loss. The gain rules out a strict eight-read strategy.

**New request, three GPU pods in parallel.** Copy cluster/turn_scale/ to each, run `SHARDS=3 SHARD=i bash command.sh` there with i replaced by 0, 1, 2 respectively. Four jobs per GPU, 17 fits per pod. Merge /home/dev/out/turn_scale/ back to cluster/out/turn_scale/ preserving subfolders. See cluster/turn_scale/README.md. Matches shallow time/width against L6, adds third seed, paired FIFO and n=64. No duplicate original fits. CPU smoke passed, CUDA launcher untested.

## 2026-12-16 · astra-pcfg

New n=32 mechanism test in TURN.md. Hold source, decoys and last eight reads fixed, conditionally resample older colours. For the final prediction at six layers, pre-final mean address change is readable (R² .734/.778), variance is weak (−.043/−.147). Old positions directly account for .005/.021 of the Bayes-aligned prediction change in the last block (relay.py, runs/n32_relay.txt). Swapping only relative source attention in block 5 or 6 recovers .008 or .960 for seed 0 versus .678 or .174 for seed 1 (timing.py, runs/n32_timing.txt). Similar losses, different timing. Two seeds, exploratory. Pending seed 2 will test this.
