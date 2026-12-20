# Which source neighbours help? · 2026-12-18

The queue advantage survived matching the initial position vector of each logical source item. **It appeared consistently once each source position could see four earlier positions.** With only one or two neighbours the sign changed across seeds. This result is for two layers, 32 items, hidden actions and 12,000 updates.

The [training plan](cluster/source_context/README.md) restricts only the first block's source queries. Read queries always see the full causal past. In queue order the source neighbours are earlier letters in logical read order. In stack order they are later letters. At radius zero the two presentations are equivalent after permuting the position table. One fit per seed serves both orders there. Unrestricted FIFO comes from the previous grid.

[context_eval.py](context_eval.py) checked all 30 manifests and 150 files, reconstructed each nonpersistent mask, and reproduced each final 512-sequence late KL to within 0.00461 mnat of the rounded log. On the same 2,048 held-out sequences as [SCALE.md](SCALE.md), late excess over Bayes in mnat/read follows. Each triple gives seeds 0 / 1 / 2. Parentheses are paired standard errors over sequences. See [complete output](runs/context_eval.txt).

| First-block radius | FIFO | Stack | FIFO minus stack |
|---|---|---|---|
| 0 | 78.78 / 77.05 / 76.75 | same | 0 by symmetry |
| 1 | 63.37 / 71.53 / 64.81 | 75.14 / 67.72 / 69.96 | −11.77 (.95) / +3.81 (.77) / −5.15 (.75) |
| 2 | 63.27 / 49.24 / 54.31 | 54.97 / 56.38 / 55.77 | +8.30 (.95) / −7.14 (.67) / −1.46 (.75) |
| 4 | 41.72 / 38.26 / 37.05 | 46.58 / 57.07 / 48.86 | −4.85 (.97) / −18.81 (.94) / −11.81 (.92) |
| 8 | 36.11 / 34.72 / 34.39 | 65.74 / 51.87 / 48.77 | −29.63 (1.17) / −17.15 (.99) / −14.38 (.91) |
| Full | 37.76 / 36.75 / 32.10 | 68.09 / 65.25 / 52.65 | −30.34 (1.18) / −28.50 (1.12) / −20.55 (1.02) |

Adding one neighbour helped relative to self alone, but left FIFO 25.6–34.8 mnat above its unrestricted fit. Radius eight came within 2.29 mnat of full FIFO for each seed. The stack was **better** at radius four than at full access by 21.52 / 8.18 / 3.79 mnat. Changing stack position initialization alone moved its full loss by +18.03 / +20.36 / −7.87 mnat compared with the prior grid. Optimization is a real confound.

Full FIFO's gain on evidence beyond the last eight reads was .227 / .238 / .287 versus .322 / .322 / .344 for stack. Better accuracy here coexists with weaker use of older evidence. The direction in which nearby source letters can be combined is consequential under this budget. The results neither establish a minimal context radius nor show a fundamental grammar-class limit.
