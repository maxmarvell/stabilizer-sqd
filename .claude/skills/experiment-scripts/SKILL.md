---
name: experiment-scripts
description: stabilizer-sqd bindings for the global experiment-script-pattern. Use when writing a new run / plot script in the stabilizer-sqd repo — this skill names the project's concrete import paths, palette defaults, and data/ groups. Defer to experiment-script-pattern for all underlying conventions (atomic writes, run_NNNN/, metadata.json, checkpoint/resume, plot styling). Triggers on "write a run script for…", "make a plot of…", "experiment that sweeps…" inside the stabilizer-sqd repo.
---

# experiment-scripts (stabilizer-sqd)

Project-local skill: stabilizer-sqd's bindings for the global `experiment-script-pattern`. Follow that skill for all conventions (layout, atomic writes, checkpoint/resume, plot styling, "what not to do", etc.). This file lists only what is project-specific.

## Concrete imports

io and plotting helpers come from `scilib` (added as an `experiment` extra in `pyproject.toml`). Install with `pip install -e ".[experiment,plot]"`.

Run scripts:
```python
from scilib.io import (
    atomic_write_json, atomic_write_npz, atomic_write_npy,
    next_run_dir, build_metadata, utc_now,
)
```

Plot scripts:
```python
from scilib.plotting import (
    apply_style, plot_band, save_figure,
    WONG_BLUE, WONG_VERMILION, WONG_GREEN, WONG_ORANGE, WONG_PINK, WONG_BLACK,
)
```

## `data/` groups

Examples of valid groups in use: `data/k_neighbours_dist/`, `data/tfim/clifford/adaptive/`, `data/tfim/clifford/non_adaptive/`, `data/tfim/clifford_adaptive/`. Pick a group when scripts share a theme; otherwise the script's own folder is fine (`data/<script-name>/run_NNNN/`).

## Templates

- `run_template.py` (sibling) — minimal run-script skeleton, scilib imports already wired.
- `plot_template.py` (sibling) — minimal plot-script skeleton.

## Project conventions on top of the generic pattern

- Default series colors: `WONG_BLUE` for the primary series, `WONG_VERMILION` for the comparison; extend with `WONG_GREEN, WONG_ORANGE, WONG_PINK, WONG_BLACK` for multi-curve sweeps.
- `linewidth=0.8` (the `plot_band` default) keeps line plots consistent with the project default.
- Multi-panel figures use `(-0.12, 1.02)` for the left panel label and `(-0.14, 1.02)` for the right.

## Canonical worked examples

In-repo references for the run + plot patterns:

- Run with combined `--plot` mode: `scripts/clifford/adaptive/ferromagnetic.py`, `scripts/clifford/non_adaptive/ferromagnetic.py` — full checkpoint/resume, summary panels via `plot_band`, NaN-safe aggregation.
- Pure run script: `scripts/clifford/h_sweep.py`, `scripts/clifford/phase_size.py` — adaptive grower + per-iteration callback wiring.
- Pure plot script: `scripts/clifford/plots/h_sweep/plot.py`, `scripts/clifford/plots/plot_clifford_adaptive_phase_size/plot_clifford_adaptive_phase_size.py` — own `run_NNNN/` + `metadata.json` for figure provenance.
