"""Headline figure: ΔE vs R for each SQD method, with SRE on twin axis.

Reads results.npz produced by ``scripts/molecule/bond_sweep.py``. Two panels:

  (a) ΔE_K = |E_K - E_FCI| vs R for each method on log-y, with the chemical
      accuracy line at 1.6 mHa.
  (b) SRE_alpha vs R on a separate axis for context (the magic axis).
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
    r_values = data["r_values"]
    e_fci = data["e_fci"]
    sre = data["sre"]
    methods = [str(m) for m in data["method_names"]]
    ritz = data["ritz_energies"]   # (N_R, N_M, n_reps, K)
    with np.errstate(invalid="ignore"):
        final = np.nanmin(ritz, axis=-1)               # (N_R, N_M, n_reps)
    dE_K = np.abs(final - e_fci[:, None, None])

    fig, (ax_e, ax_s) = plt.subplots(1, 2, figsize=(11, 4.5))

    for mi, method in enumerate(methods):
        if method not in _METHOD_STYLE:
            print(f"[warn] no style for method {method}, skipping")
            continue
        color, label, marker = _METHOD_STYLE[method]
        with np.errstate(invalid="ignore"):
            mean_e = np.nanmean(dE_K[:, mi], axis=-1)
            std_e = np.nanstd(dE_K[:, mi], axis=-1)
        plot_band(
            ax_e, r_values, mean_e, std_e,
            color=color, label=label, marker=marker, connect=True,
        )

    ax_e.axhline(
        _CHEM_ACCURACY_HA, color=WONG_BLACK, linestyle="--",
        linewidth=0.6, alpha=0.7, zorder=0, label="chemical accuracy",
    )
    ax_e.set_yscale("log")
    ax_e.set_xlabel(r"bond length $R$ (\AA)")
    ax_e.set_ylabel(r"$|E_K - E_\mathrm{FCI}|$ (Ha)")
    ax_e.minorticks_on()
    ax_e.legend(loc="best", frameon=True)
    ax_e.text(-0.12, 1.02, "(a)", transform=ax_e.transAxes,
              fontsize=11, fontweight="bold", va="bottom")

    ax_s.plot(
        r_values, sre, color=WONG_BLACK, marker="d",
        linewidth=0.8, label=r"SRE$_2(\psi_\mathrm{FCI})$",
    )
    ax_s.set_xlabel(r"bond length $R$ (\AA)")
    ax_s.set_ylabel(r"stabilizer R\'enyi entropy $M_2$")
    ax_s.minorticks_on()
    ax_s.legend(loc="best", frameon=True)
    ax_s.text(-0.14, 1.02, "(b)", transform=ax_s.transAxes,
              fontsize=11, fontweight="bold", va="bottom")

    save_figure(fig, output_stem)
    if run_dir is not None:
        meta["finished"] = utc_now()
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
