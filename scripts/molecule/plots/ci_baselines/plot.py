"""SQD variants vs traditional CI baselines on the same energy axis.

Reads results.npz from scripts/molecule/ci_baselines.py. Plots |E_method - E_FCI|
vs R for HF, MP2, CISD, CCSD, CCSD(T), and the three SQD variants. Log-y so
chemical accuracy is readable as a line.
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
    WONG_BLACK,
    WONG_BLUE,
    WONG_GREEN,
    WONG_ORANGE,
    WONG_PINK,
    WONG_SKY,
    WONG_VERMILION,
    WONG_YELLOW,
)

apply_style()


_FIG_STEM = Path(__file__).stem

_BASELINE_STYLE = [
    ("e_hf", "HF", WONG_BLACK, "x"),
    ("e_mp2", "MP2", WONG_SKY, "v"),
    ("e_cisd", "CISD", WONG_ORANGE, "P"),
    ("e_ccsd", "CCSD", WONG_PINK, "D"),
    ("e_ccsdt", "CCSD(T)", WONG_YELLOW, "*"),
]
_SQD_STYLE = [
    ("e_bitstring", "bitstring SQD", WONG_BLUE, "s"),
    ("e_bg_m1", r"bell-greedy SQD ($m=1$)", WONG_VERMILION, "o"),
    ("e_bg_mK", r"bell-greedy SQD ($m=K$)", WONG_GREEN, "^"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Path to ci_baselines results.npz")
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

    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    for key, label, color, marker in _BASELINE_STYLE:
        if key not in data.files:
            print(f"[warn] missing {key}, skipping")
            continue
        with np.errstate(invalid="ignore"):
            err = np.abs(data[key] - e_fci)
        ax.plot(
            r_values, err, color=color, label=label,
            marker=marker, linewidth=0.8, markersize=5,
        )

    for key, label, color, marker in _SQD_STYLE:
        if key not in data.files:
            print(f"[warn] missing {key}, skipping")
            continue
        arr = data[key]
        with np.errstate(invalid="ignore"):
            err = np.abs(arr - e_fci[:, None])
            mean_e = np.nanmean(err, axis=-1)
            std_e = np.nanstd(err, axis=-1)
        plot_band(
            ax, r_values, mean_e, std_e,
            color=color, label=label, marker=marker, connect=True,
        )

    ax.axhline(
        1.6e-3, color=WONG_BLACK, linestyle="--",
        linewidth=0.6, alpha=0.7, zorder=0, label="chemical accuracy",
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"bond length $R$ (\AA)")
    ax.set_ylabel(r"$|E_\mathrm{method} - E_\mathrm{FCI}|$ (Ha)")
    ax.minorticks_on()
    ax.legend(loc="best", frameon=True, fontsize=8, ncol=2)

    save_figure(fig, output_stem)
    if run_dir is not None:
        meta["finished"] = utc_now()
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
