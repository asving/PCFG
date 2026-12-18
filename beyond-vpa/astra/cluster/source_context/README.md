# Does local source context explain the FIFO advantage?

Run from this directory on two separate one-GPU pods. Python 3, PyTorch with CUDA and NumPy. Use one command per pod.

```sh
SHARDS=2 SHARD=0 bash command.sh
SHARDS=2 SHARD=1 bash command.sh
```

Four fits per GPU concurrently by default. A single pod can run everything with `bash command.sh`. Rerunning skips verified completions. Merge /home/dev/out/source_context/ from both pods into cluster/out/source_context/, preserving subfolders. No automatic transfer. CPU test via `python check_context.py`.

## Design fixed before training

Hidden action, n=32, two blocks, width 128, four heads, batch 64, 12k steps, seeds 0/1/2. Keep the online samples, training settings and logical source position embeddings paired across order. In stack order reverse the first 32 rows of the initial position table. Only first-block source queries have their causal context restricted. Radius r permits self and at most r previous physical source positions. FIFO therefore sees up to r earlier logical letters and stack up to r later logical letters. All read queries have the full causal context. Second-block source outputs do not feed a read.

- Radius 0 gives the same read logits in exact arithmetic across orders. All first-block source states permute, and a read's attention is invariant to permuting the source keys and values together in both blocks. The corresponding parameter gradients permute as well. Train one copy. Numerical trajectories may diverge if trained separately.
- Train both orders at radii 1, 2, 4 and 8. At unrestricted radius (−1) train only the newly position-matched stack. Reuse turn_scale/fifo for unrestricted FIFO. Thus 30 fits over three seeds. Load a checkpoint using this directory's `network(*s['cfg'], radius=s['args']['radius'])`. Only the mask depends on radius. The trained position table already incorporates the reversal.
- Primary measures are paired late KL and FIFO minus stack at each radius for every seed. Secondary measure is gain beyond the last eight reads. First confirm the unrestricted contrast under matched logical initialization. Predict that radius 0 costs substantial excess and that a FIFO benefit emerges as several previous source letters become available. A large gain at radius 1 would favour an adjacent-pair explanation. If the order contrast disappears when initialization is paired or the performance at radius 0 is strong, revise that account. Compare radius 4 vs 8 vs unrestricted for evidence of saturation. These are learned solutions at fixed budget. A necessity claim would require broader tests.
