"""Adaptive convergence vs basis size, sliced by N (panel a) and h (panel b).

Reads ``results.npz`` from ``clifford_adaptive_phase_size.py`` and emits
a two-panel figure: panel (a) fixes h and stacks N; panel (b) fixes N
and stacks h. By default the figure is written to a fresh ``run_NNNN/``
directory next to this script, with a ``metadata.json`` capturing the
input npz path and CLI args.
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
    p.add_argument(
        "--h-fixed",
        type=float,
        default=None,
        help="h value at which panel (a) is sliced (default: closest to 1.0).",
    )
    p.add_argument(
        "--n-fixed",
        type=int,
        default=None,
        help="N value at which panel (b) is sliced (default: max in grid).",
    )
    return p.parse_args()


def _closest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(values - target)))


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
    n_qubit_values = data["n_qubit_values"]
    basis_sizes = data["basis_sizes"]
    ritz = data["ritz_energies"]
    exact = data["exact_energies"]

    abs_err = np.abs(ritz - exact[:, :, None, None])

    h_fixed = args.h_fixed if args.h_fixed is not None else 1.0
    n_fixed = args.n_fixed if args.n_fixed is not None else int(np.max(n_qubit_values))
    h_idx_fixed = _closest_index(h_values, h_fixed)
    n_idx_fixed = _closest_index(n_qubit_values.astype(float), float(n_fixed))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 4.5))

    with np.errstate(invalid="ignore"):
        mean_a = np.nanmean(abs_err[h_idx_fixed], axis=1)
        std_a = np.nanstd(abs_err[h_idx_fixed], axis=1)
    for n_idx, N in enumerate(n_qubit_values):
        if np.all(np.isnan(mean_a[n_idx])):
            print(f"[warn] panel (a) N={N}: all reps NaN, skipping")
            continue
        plot_band(
            ax_a,
            basis_sizes,
            mean_a[n_idx],
            std_a[n_idx],
            color=_PALETTE[n_idx % len(_PALETTE)],
            label=rf"$N={int(N)}$",
            marker="o",
            connect=True,
        )
    ax_a.axhline(1e-12, color="grey", linestyle="--", linewidth=0.6, alpha=0.7, zorder=0)
    ax_a.set_yscale("log")
    ax_a.set_xlabel(r"Adaptive basis size $k$")
    ax_a.set_ylabel(r"$|E_k - E_\mathrm{exact}|$")
    ax_a.minorticks_on()
    ax_a.text(-0.12, 1.02, "(a)", transform=ax_a.transAxes,
              fontsize=11, fontweight="bold", va="bottom")
    ax_a.legend(title=rf"$h={h_values[h_idx_fixed]:g}$", loc="upper right", frameon=True)

    with np.errstate(invalid="ignore"):
        mean_b = np.nanmean(abs_err[:, n_idx_fixed], axis=1)
        std_b = np.nanstd(abs_err[:, n_idx_fixed], axis=1)
    for h_idx, h in enumerate(h_values):
        if np.all(np.isnan(mean_b[h_idx])):
            print(f"[warn] panel (b) h={h:.3f}: all reps NaN, skipping")
            continue
        plot_band(
            ax_b,
            basis_sizes,
            mean_b[h_idx],
            std_b[h_idx],
            color=_PALETTE[h_idx % len(_PALETTE)],
            label=rf"$h={h:g}$",
            marker="o",
            connect=True,
        )
    ax_b.axhline(1e-12, color="grey", linestyle="--", linewidth=0.6, alpha=0.7, zorder=0)
    ax_b.set_yscale("log")
    ax_b.set_xlabel(r"Adaptive basis size $k$")
    ax_b.set_ylabel(r"$|E_k - E_\mathrm{exact}|$")
    ax_b.minorticks_on()
    ax_b.text(-0.14, 1.02, "(b)", transform=ax_b.transAxes,
              fontsize=11, fontweight="bold", va="bottom")
    ax_b.legend(title=rf"$N={int(n_qubit_values[n_idx_fixed])}$",
                loc="upper right", frameon=True)

    save_figure(fig, output_stem)

    if run_dir is not None:
        meta["finished"] = utc_now()
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
