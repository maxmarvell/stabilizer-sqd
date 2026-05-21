"""ΔE vs N_samples: bitstring SQD converges to bell-greedy m=K from above.

Reads results.npz from scripts/molecule/sampling_noise.py. The two curves
should approach each other as N → ∞, with bg(m=K) the finite-K Ritz floor and
bitstring suffering O(1/sqrt(N)) noise on top.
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
    WONG_BLACK,
)

apply_style()


_FIG_STEM = Path(__file__).stem


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Path to sampling_noise results.npz")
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
    n_samples = data["n_samples_values"]
    e_fci = float(data["e_fci"][0])
    sre = float(data["sre"][0])
    ritz_bs = data["ritz_bs"]      # (N_N, n_reps, K)
    ritz_bgK = data["ritz_bgK"]    # (N_N, n_reps, K)

    with np.errstate(invalid="ignore"):
        dE_bs = np.abs(np.nanmin(ritz_bs, axis=-1) - e_fci)
        dE_bg = np.abs(np.nanmin(ritz_bgK, axis=-1) - e_fci)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    with np.errstate(invalid="ignore"):
        mean_bs = np.nanmean(dE_bs, axis=-1)
        std_bs = np.nanstd(dE_bs, axis=-1)
        mean_bg = np.nanmean(dE_bg, axis=-1)
        std_bg = np.nanstd(dE_bg, axis=-1)

    plot_band(
        ax, n_samples, mean_bs, std_bs,
        color=WONG_BLUE, label="bitstring", marker="s", connect=True,
    )
    plot_band(
        ax, n_samples, mean_bg, std_bg,
        color=WONG_VERMILION, label=r"bell-greedy $m=K$", marker="^", connect=True,
    )

    ax.axhline(
        1.6e-3, color=WONG_BLACK, linestyle="--",
        linewidth=0.6, alpha=0.7, zorder=0, label="chemical accuracy",
    )
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel(r"samples $N$")
    ax.set_ylabel(r"$|E_K - E_\mathrm{FCI}|$ (Ha)")
    ax.set_title(rf"$M_2(\psi_\mathrm{{FCI}})={sre:.3f}$")
    ax.minorticks_on()
    ax.legend(loc="best", frameon=True)

    save_figure(fig, output_stem)
    if run_dir is not None:
        meta["finished"] = utc_now()
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
