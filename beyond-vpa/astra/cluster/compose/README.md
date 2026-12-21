# Reproducing the composition study

Read [class](../../COMPOSITION.md) and [results](../../COMPOSE_TEST.md). Run from the astra folder with the Python environment in AGENTS.md. Reports require NumPy. Plotting also uses Matplotlib.

```sh
python cluster/compose/check.py
python compose_report.py base causal follow unseen crossed strata recombine outside audit
MPLCONFIGDIR="$PWD/runs/mpl" python compose_plot.py
```

The independent decoder checks full-string likelihood and hidden-label recovery. The runs experiment also checks each complete test sentence's chain likelihood against its direct geometric probability. The audit checks local files against manifests obtained on each pod and verified against shared storage. Model weights under cluster/out may be ignored by git. The same relative output paths are archived under /mnt/simplex-shared/pcfg-beyond-vpa. The original audit includes nine initial failed launch logs in cross/ on shards 0–2. The corrected jobs write crossed/. A fresh run does not require the failed logs.

## Training

Follow the current board and cluster rules in AGENTS.md. The six shard indices 0 through 5 map to fixed, variable, route, fixedkey, variablekey and uncertain. Launch from here using the existing single-GPU pods after bringing them up from cluster/compose. The driver prints a detached shell command using the local sources as a Python command string. The generated script sets one torch thread per process. There is no remote code file to edit.

```sh
ssh workspace.actl-ws-asving-apco$i.devspace "$(python compose_run.py "$i" train)"
```

The same command takes each run name below in place of train. Wait for the corresponding logs under /home/dev/out to end with complete. Fetch after each group with the collector. Use a fresh archive location for a new study to avoid overwriting the original run.

| Run | Shards | Inputs and outputs |
|---|---|---|
| train | all | Writes compose/MODE/gGsS, checkpoints at 500, 2000, 12000 and stats. Use compose_fetch.py compose 0 1 2 3 4 5 before transfer. |
| heads | all | Reads own 12k fits for address and head interventions. |
| sibling | all except 2 | Reads own 12k fits for patches or uncertain mixtures. Collect heads and sibling with compose_collect.py causal 0 1 2 3 4 5. |
| longkey | all | Uses grammar i mod 3 and seed floor(i/3). Independent 32k cosine schedule, both keyed tasks. |
| warm | all | Initializes from the shared compose archive. Shards 0–2 target plain variable, 3–5 keyed variable. Within a triple, initialize from corresponding fixed, routing or scratch. |
| extrapolate | 0–4 | Tests all 40 and other 30 layouts on 12k fits. Collect these three runs with compose_collect.py extra 0 1 2 3 4 5. |
| cross | all | Uses local longkey models. Collect with compose_collect.py cross 0 1 2 3 4 5. |
| strata | all | Uses shared 12k and local 32k variablekey weights. |
| recombine | all | Same grammar and seed mapping as longkey. Collect both runs with compose_collect.py transfer 0 1 2 3 4 5. |
| outside | all | 0–2 revealed, 3–5 hidden, seed i mod 3. Collect with compose_collect.py outside 0 1 2 3 4 5. |

Training uses AdamW with learning rate .0015, 250-step warmup times a cosine decay, betas .9/.98, gradient norm clip 1, learned absolute positions and a fourfold GELU feedforward expansion. Test curves use 2,048 samples per cell except where specified in the report. The shared-layout curves are conditional leaf diagnostics, with structural logits trained under the variable law. The ancestor truncation uses the exact incoming uniform marginal and decoded left siblings. Opening bits are echo targets at nonroot closes, and the root is included in the training loss. The special first tag in the runs experiment is a conditioning input, fair under both laws.

Intervention scripts use heap numbering from zero. Parent 1's left subtree is node 3 in sibling.py. Parent 2's left subtree is node 5 in cross.py. An opening at target position t has residual index t+1 because the input includes BOS. The prediction of target t is at index t. Counterfactual tag flips are read only through the first right prediction, before any changed right content or parent echo. No reweighted future is visible under causal masking.
