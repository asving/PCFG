# deck/

Slides for Simplex (draft 3, 41 slides; draft 3 replaced most tables by pictures): what a PCFG is and what visibly pushdown keeps of it; the known picture of belief subspaces; the simplest bracketed process (one type) in detail, including where each stack entry lives; then one element at a time (typed opens, hidden types, parent-child coupling, kinds of open); then refreshing, subspaces across depth, width, depth and length beyond training; and what visibly pushdown leaves out.

- `deck.tex` → `deck.pdf` (build: `tectonic deck.tex`). Modelled on `circuit-race/deck/`: text defines, pictures explain, the speaker narrates.
- `compute_attn.py`: the best own-bracket reader head of a network, on one held-out sequence (used for the one-type network).
- `compute.py`: everything that needs a trained network (one example sequence, per-type belief scatter, one attention map, depth means). Seconds per network on the laptop; writes `data/*.npz`.
- `figs.py`: all figures in `figures/`. Numbers not in `data/` are copied from `../runs/*.txt` and `../figures/data.json`; the source is named beside each.

From `PCFG/`, with a Python that has torch and matplotlib (e.g. `../group-belief/.venv/bin/python`):

    python deck/compute.py
    python deck/figs.py
    cd deck && tectonic deck.tex

The one-type section uses `mess3_single_single_d128_L4_T128_s0` and `../stack.py runs/... --save deck/data/stack_single.npz`. Networks used elsewhere: `night_d128_L4_T128_s1` (Mess3, hidden opens; examples, scatter, attention, depth), `mess3+open_night_d128_L4_T128_s0` (typed opens), the pilot (probe-by-block figure and `figures/data.json`), and the `depthin`, `tagin`, `deprot`, `rotboth`, `vpa_*` runs for the later sections. Tables quote the main README.

## Draft 3 (2026-12-15)

- `movie.py`: two movies, one frame per token (slides "+ the open names the type", "+ the type is hidden"), from the
  typed-opens and hidden-type networks on one sequence. Ring = exact belief, dot = last block's linear readout; a suspended
  bracket's dot is read at the token where it is held. Frames go to `movie_typed/`, `movie_hidden/` (not committed; run
  `python deck/movie.py` from `PCFG/` before building) and GIFs `movie_*.gif`. The deck uses the `animate` package: the
  movies play in Acrobat, Okular and PDF-XChange, not in macOS Preview, where only the first frame shows.
- `visuals.py`: high-resolution fractals (exact against network readout on held-out sequences, colour = exact belief),
  the attention arc diagram, and plots of the numbers that draft 2 showed as tables (values copied from draft 2's tables).
