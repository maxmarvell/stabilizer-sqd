"""ΔE vs m (n_states_per_lagrangian) for bell-greedy at multiple R values.

Reads results.npz from scripts/molecule/m_sweep.py. One panel per R; bitstring
SQD is drawn as a horizontal reference line. The optimum-m vs SRE story is
the main thing to read off this figure.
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
    WONG_ORANGE,
    WONG_PINK,
    WONG_BLACK,
)

apply_style()


_FIG_STEM = Path(__file__).stem
_R_PALETTE = (WONG_BLUE, WONG_VERMILION, WONG_GREEN, WONG_ORANGE, WONG_PINK, WONG_BLACK)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Path to m_sweep results.npz")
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
    m_values = data["m_values"]
    e_fci = data["e_fci"]
    sre = data["sre"]
    ritz_bg = data["ritz_bg"]    # (N_R, N_M, n_reps, K)
    ritz_bs = data["ritz_bs"]    # (N_R, n_reps, K)

    with np.errstate(invalid="ignore"):
        dE_bg = np.abs(np.nanmin(ritz_bg, axis=-1) - e_fci[:, None, None])
        dE_bs = np.abs(np.nanmin(ritz_bs, axis=-1) - e_fci[:, None])

    fig, ax = plt.subplots(figsize=(6.5, 4.8))

    for ri, R in enumerate(r_values):
        color = _R_PALETTE[ri % len(_R_PALETTE)]
        with np.errstate(invalid="ignore"):
            mean_bg = np.nanmean(dE_bg[ri], axis=-1)
            std_bg = np.nanstd(dE_bg[ri], axis=-1)
            mean_bs = float(np.nanmean(dE_bs[ri]))
        plot_band(
            ax, m_values, mean_bg, std_bg,
            color=color, label=rf"$R={R:.2f}$,  $M_2={sre[ri]:.2f}$",
            marker="o", connect=True,
        )
        ax.axhline(
            mean_bs, color=color, linestyle=":", linewidth=0.7, alpha=0.7, zorder=0,
        )

    ax.axhline(
        1.6e-3, color=WONG_BLACK, linestyle="--",
        linewidth=0.6, alpha=0.7, zorder=0, label="chemical accuracy",
    )
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel(r"states per Lagrangian $m$  (dotted: bitstring at same $K$)")
    ax.set_ylabel(r"$|E_K - E_\mathrm{FCI}|$ (Ha)")
    ax.minorticks_on()
    ax.legend(loc="best", frameon=True, fontsize=8)

    save_figure(fig, output_stem)
    if run_dir is not None:
        meta["finished"] = utc_now()
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
