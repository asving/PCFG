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
