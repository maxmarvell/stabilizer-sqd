"""K-convergence figure: ΔE_k vs basis size k for selected R values.

Reads ``bond_sweep`` results and plots the Ritz curve E_k for each method,
one panel per selected R. The chemical-accuracy line is drawn on each panel
so 'how many basis states to reach 1.6 mHa at this geometry?' can be read off.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scilib.io import atomic_write_json, build_metadata, next_run_dir, utc_now
from scilib.plotting import (
    apply_style,
    plot_band,
    save_figure,
    WONG_BLUE,
    WONG_VERMILION,
    WONG_GREEN,
    WONG_BLACK,
)

apply_style()


_FIG_STEM = Path(__file__).stem
_METHOD_STYLE = {
    "bitstring": (WONG_BLUE, "bitstring", "s"),
    "bg_m1": (WONG_VERMILION, r"bell-greedy ($m=1$)", "o"),
    "bg_mK": (WONG_GREEN, r"bell-greedy ($m=K$)", "^"),
}
_CHEM_ACCURACY_HA = 1.6e-3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Path to bond_sweep results.npz")
    p.add_argument(
        "--r-values", type=float, nargs="+", default=None,
        help="Which R values to panel. Defaults to first, middle, last.",
    )
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("-o", "--output", type=Path, default=None)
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

    data = np.load(args.input, allow_pickle=False)
    r_values_all = data["r_values"]
    e_fci = data["e_fci"]
    sre = data["sre"]
    methods = [str(m) for m in data["method_names"]]
    ritz = data["ritz_energies"]   # (N_R, N_M, n_reps, K)
    K = ritz.shape[-1]
    k_axis = np.arange(1, K + 1)

    if args.r_values is None:
        idx = [0, len(r_values_all) // 2, len(r_values_all) - 1]
    else:
        idx = [int(np.argmin(np.abs(r_values_all - r))) for r in args.r_values]

    fig, axes = plt.subplots(1, len(idx), figsize=(4 * len(idx), 4.5), sharey=True)
    if len(idx) == 1:
        axes = [axes]

    for j, ri in enumerate(idx):
        ax = axes[j]
        dE_k = np.abs(ritz[ri] - e_fci[ri])    # (N_M, n_reps, K)
        for mi, method in enumerate(methods):
            if method not in _METHOD_STYLE:
                continue
            color, label, marker = _METHOD_STYLE[method]
            with np.errstate(invalid="ignore"):
                mean_e = np.nanmean(dE_k[mi], axis=0)
                std_e = np.nanstd(dE_k[mi], axis=0)
            plot_band(
                ax, k_axis, mean_e, std_e,
                color=color, label=label if j == 0 else None,
                marker=marker, connect=True,
            )
        ax.axhline(
            _CHEM_ACCURACY_HA, color=WONG_BLACK, linestyle="--",
            linewidth=0.6, alpha=0.7, zorder=0,
            label="chemical accuracy" if j == 0 else None,
        )
        ax.set_yscale("log")
        ax.set_xlabel(r"basis size $k$")
        if j == 0:
            ax.set_ylabel(r"$|E_k - E_\mathrm{FCI}|$ (Ha)")
        ax.set_title(rf"$R={r_values_all[ri]:.2f}$ \AA,  $M_2={sre[ri]:.2f}$")
        ax.minorticks_on()
        if j == 0:
            ax.legend(loc="upper right", frameon=True, fontsize=8)

    save_figure(fig, output_stem)
    if run_dir is not None:
        meta["finished"] = utc_now()
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
