# Continuation experiment index · 2026-12-20

Start with [the conclusion](../../DECOMPOSITION.md) and [experiment details](../../MIX.md). Run the following in the astra folder using the project Python environment. The reports use the already collected outputs. Recreating the figure requires Matplotlib.

```sh
python cluster/mix/check.py
python mix_audit.py
python mix_report.py
python path_report.py
python probe_report.py
python depth_report.py
python ambiguity_report.py
python mix_bound.py
python path_information.py
python prefix_check.py
python mix_plot.py
```

All training used synthetic online samples, token cross entropy, AdamW with betas .9/.98, peak LR .0015, 300 warmup steps with cosine decay, batch 80, clipping at one and no dropout. The common network uses four heads in each pre-normalized block, learned positions and a fourfold feedforward expansion. CUDA graph replay begins after eight eager updates. [blocks.py](blocks.py) uses the branch network. NumPy and PyTorch are the only required cluster dependencies.

## Run matrix

| Output under cluster/out | Training | Fits | Evaluation |
|---|---|---:|---|
| mix | Balanced and Latin, 12k | 12 | 4k sequences for logs, fresh 10k focal queries for interventions |
| matched | Same, one shape per focal height | 12 | Same protocol |
| trade | Two Latin entries exchanged, 12k | 6 | 4k sequences |
| split, rich | Four-way continuation, 12k | 12 | 4k sequences |
| longmix | Up to 48k | 12 | All comb placements, other spans and probes |
| attachment | Three tagged letters, five cues, final bit | 12 | All 16,384 final prefixes |
| depth | Cap and skip, 24k | 12 | Original law, 20k sequences |

The six runtime indices i = 0,…,5 use rule-table seed i mod 3. Trials 0 and 1 normally indicate training seeds. In longmix/latin only, both trials use seed 0. Trial 1 uses the two-entry perturbation for exactly 5,984 updates, correctly aligned to the 32-batch buffer. Its logs evaluate the final Latin law even before the switch.

## Regenerating the runs

The launchers in the astra folder print shell commands. Each combines the local definitions into one in-memory Python program. Run the emitted command on its assigned single-GPU pod over SSH after following AGENTS.md. This works with the file watcher unavailable. Outputs are relative to /home/dev/out. Use fresh output directories for any rerun. Each row below depends on completed checkpoints in earlier rows if it scores models.

| Local command generator | Purpose |
|---|---|
| `python mix_command.py i` | Main paired fits |
| `python mix_command.py i matched` | Shape restriction |
| `python mix_command.py i test` | Focus, ablations and conditional responses for both |
| `python dial_command.py i` | Trade at i<3 and split plus rich at i≥3 |
| `python long_command.py i` | Longer schedules and initial perturbation |
| `python dial_command.py i path.py` | Single-leaf path effects and by-span responses |
| `python dial_command.py i probe.py` | Independent probes at four training times |
| `python ambiguity_command.py i` | Direct and coupled attachments |
| `python depth_command.py i` | Exposure controls |

The driver scripts incorporate [restrict.py](restrict.py), [dials.py](dials.py) or [depth.py](depth.py) as applicable. They adapt the shared training loop in [mix.py](mix.py). The analysis scripts [test.py](test.py), [probe.py](probe.py) and [path.py](path.py) depend on those combined definitions. They are not standalone modules.

Six single-GPU pods ran the parallel jobs. The collectors used the archive and MD5 checks in [branch_collect.py](../../branch_collect.py), then the pods were released. The shared store is /mnt/simplex-shared/pcfg-beyond-vpa/ with the same eight output subfolders. The [audit](../../mix_audit.py) checks all local files against the returned manifests, fits against the matrix, checkpoint presence and finite JSON. It does not retrain the networks.
