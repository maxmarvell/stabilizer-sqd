"""Energy error vs adaptive basis size, one band per h, fixed N.

Reads ``results.npz`` produced by ``clifford_adaptive_h_sweep.py``.
By default the figure is written to a fresh ``run_NNNN/`` directory
next to this script, alongside a ``metadata.json`` capturing the input
npz path and CLI args.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scilib.io import (
    atomic_write_json,
    build_metadata,
    next_run_dir,
    utc_now,
)
from scilib.plotting import (
    apply_style,
    plot_band,
    save_figure,
    WONG_BLUE,
    WONG_VERMILION,
    WONG_GREEN,
    WONG_ORANGE,
    WONG_PINK,
    WONG_BLACK,
)

apply_style()


_PALETTE = (WONG_BLUE, WONG_VERMILION, WONG_GREEN, WONG_ORANGE, WONG_PINK, WONG_BLACK)
_FIG_STEM = Path(__file__).stem


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Path to results.npz")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Parent dir under which run_NNNN/ is created. Default: dir of this script.",
    )
    p.add_argument("--tag", type=str, default=None,
                   help="Optional tag appended to run dir name (run_NNNN_<tag>).")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Explicit output stem (no extension). Overrides --output-dir/--tag run-dir behavior.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.output is None:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        output_stem = run_dir / _FIG_STEM
        meta = build_metadata(Path(__file__), args, input=str(args.input.resolve()))
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")
    else:
        run_dir = None
        output_stem = args.output

    data = np.load(args.input)
    h_values = data["h_values"]
    basis_sizes = data["basis_sizes"]
    ritz = data["ritz_energies"]
    exact = data["exact_energies"]

    fig, ax = plt.subplots(figsize=(7, 4.8))

    abs_err = np.abs(ritz - exact[:, None, None])

    with np.errstate(invalid="ignore"):
        mean_err = np.nanmean(abs_err, axis=1)
        std_err = np.nanstd(abs_err, axis=1)

    for h_idx, h in enumerate(h_values):
        color = _PALETTE[h_idx % len(_PALETTE)]
        if np.all(np.isnan(mean_err[h_idx])):
            print(f"[warn] h={h:.3f}: all reps NaN, skipping")
            continue
        plot_band(
            ax,
            basis_sizes,
            mean_err[h_idx],
            std_err[h_idx],
            color=color,
            label=rf"$h={h:g}$",
            marker="o",
            connect=True,
        )

    ax.axhline(1e-12, color="grey", linestyle="--", linewidth=0.6, alpha=0.7, zorder=0)
    ax.set_yscale("log")
    ax.set_xlabel(r"Adaptive basis size $k$")
    ax.set_ylabel(r"$|E_k - E_\mathrm{exact}|$")
    ax.minorticks_on()
    ax.legend(loc="upper right", frameon=True)

    save_figure(fig, output_stem)

    if run_dir is not None:
        meta["finished"] = utc_now()
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
