# deck/

Slides for Simplex: how a transformer spreads a stack of beliefs across tokens, told through six processes of growing difficulty (flat HMM; brackets with typed opens; hidden types; depth beyond training; coupled brackets with one kind of open; two kinds of open).

- `deck.tex` → `deck.pdf` (build: `tectonic deck.tex`). Modelled on `circuit-race/deck/`: text defines, pictures explain, the speaker narrates.
- `compute.py`: everything that needs a trained network (one example sequence, per-type belief scatter, one attention map, depth means). Seconds per network on the laptop; writes `data/*.npz`.
- `figs.py`: all figures in `figures/`. Numbers not in `data/` are copied from `../runs/*.txt` and `../figures/data.json`; the source is named beside each.

From `PCFG/`, with a Python that has torch and matplotlib (e.g. `../group-belief/.venv/bin/python`):

    python deck/compute.py
    python deck/figs.py
    cd deck && tectonic deck.tex

Networks used: `night_d128_L4_T128_s1` (Mess3, hidden opens; examples, scatter, attention, depth), `mess3+open_night_d128_L4_T128_s0` (typed opens), the pilot (probe-by-block figure and `figures/data.json`), and the `depthin`, `tagin`, `deprot`, `rotboth`, `vpa_*` runs for the later sections. Tables quote the main README.
