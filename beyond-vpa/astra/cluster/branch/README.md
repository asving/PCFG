# Hidden turns and binary branching

Copy this directory to four single-GPU pods with Python, PyTorch and NumPy. From the directory, run one line per pod.

```sh
SHARDS=4 SHARD=0 bash command.sh
SHARDS=4 SHARD=1 bash command.sh
SHARDS=4 SHARD=2 bash command.sh
SHARDS=4 SHARD=3 bash command.sh
```

Four concurrent fits per GPU by default. Override with JOBS. A single pod can run everything with `bash command.sh`. Reruns check file sizes and skip completed fits. Merge /home/dev/out/branch/ into cluster/out/branch/, preserving subfolders. Each fit writes train.txt, done.json, and 1.5k, 3k, 6k and 12k weights. Expect 72 directories and 432 files in total. Preview with `python grid.py --list` or test with `python grid.py --smoke --device cpu --jobs 1`. No automatic transfer.

## Comparisons set before the grid

- All fits use online samples, next-colour cross entropy, learned positions, 2/4/6 layers, width 128, four heads, batch 64, 12k steps, peak learning rate .001 and training seeds 0/1. This is a fixed update and sample budget. Depth changes parameter count and compute. Each family uses 32 input positions.
- 18 fits cover 32 steps of a stack walk at cap five, with the previous action correct 100%, 80% or 50% of the time (visible, partial, blind). The colour stream is identical across modes within each seed. Compare late KL to the best last-eight observer. Check whether the noisy cue still leaves a larger excess over its own oracle than the blind condition, and whether it improves log score against exact blind prediction.
- 54 fits use 16 leaves, four letters, two disjoint rules per label, grammar seeds 0/1/2. Compare balanced RHM (fixed), random splits with a true outline (known) and the very same random leaves with a decoy outline (hidden). Fixed gets a decoy too. The full tree is revealed in advance for known. It carries no labels. The last eight queries are primary, with all positions and last leaf reported separately.
- For fixed and known, compare the gain on the second and third ancestor increments across layers and training time, then restrict the first two to aligned balanced pairs and quartets. Pilot prediction is slower acquisition on known. For hidden, measure the value and gain beyond four and eight leaves before inferring any need to parse. Estimate late loss saved by the known model over exact hidden Bayes on the same leaves. Report each grammar and training seed separately.
- All evaluations are in distribution. The fixed tree has only 131,072 possible leaf strings for each grammar. Repeated examples are expected. Successful prediction alone does not identify a learned algorithm.

Run `python run.py --design` for exact observer costs averaged over samples. The companion scripts in the parent research folder are check_branch.py, branch_eval.py and branch_levels.py. They are unnecessary on the pods.

## Execution on 2026-12-19

The direct run used two available H200s, shards 0 and 1 followed by 2 and 3, with three simultaneous fits per GPU. On CUDA the trainer uses fused AdamW with the same schedule and graph replay after eight eager updates. The 96-step check matched all four logged predictions of excess to four decimal places with --eager.

The sandbox could not start the macOS file watcher. From astra, branch_command.py prints a command to execute the locally maintained program in memory with no source writes on the pod. Use arguments 0, 1, 2 or 3 for the training shards, refs for reference construction on a CPU pod and score 36 for scoring the two shards on each GPU. The executed trainer's hash replaces the command body in done.json. The joint training and interventions use arguments joint, heads and address on a CPU pod. branch_collect.py archives, downloads and verifies completed outputs. Use branch_report.py and joint_report.py on the returned files.
