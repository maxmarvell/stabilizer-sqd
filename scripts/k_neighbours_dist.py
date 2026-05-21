"""Distribution of k-neighbour stabilizer states.

Iterate over n (number of qubits) from 1 to ``n_max`` and k from 1 to n,
compute ``probability_mass_k_neighbour(n, k)`` exactly via ``Fraction``
arithmetic, save the (n, k) table plus the Born-weighted measurement
marginal ``P_meas(k|n) = count(n,k) * 2^{-k} / Z(n)`` to ``results.npz``
under ``data/k_neighbours_dist/run_NNNN/``, and plot both side by side:
raw P(k) (where the stabilizer states live) and P_meas(k|n) (which
shell a single Born-weighted sample is likely to come from).
"""

from __future__ import annotations

import argparse
import math
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from scilib.io import (
    atomic_write_json,
    atomic_write_npz,
    build_metadata,
    next_run_dir,
    utc_now,
)
from scilib.plotting import apply_style, save_figure


DEFAULT_OUTPUT_DIR = Path("data/k_neighbours_dist")
DEFAULT_N_MAX = 10


def count_k_neighbours(n: int, k: int) -> Fraction:
    factor = Fraction(2) ** (k * (k + 1 - n))
    prod = Fraction(1)
    for j in range(k):
        num = Fraction(4 ** n, 2 ** j) - 2 ** n
        denom = (2 ** k) - (2 ** j)
        prod *= num / denom
    return factor * prod


def count_n_stabs(n: int) -> int:
    return 2 ** n * math.prod(2 ** (n - i) + 1 for i in range(n))


def probability_mass_k_neighbour(n: int, k: int) -> Fraction:
    return count_k_neighbours(n, k) / (count_n_stabs(n) - 1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None,
                   help="Optional human-readable tag appended to run dir name.")
    p.add_argument("--n-max", type=int, default=DEFAULT_N_MAX)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    apply_style()

    n_max = args.n_max
    run_dir = next_run_dir(args.output_dir, tag=args.tag)
    meta = build_metadata(Path(__file__), args)
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[new run] {run_dir}  n_max={n_max}")

    ns = np.arange(1, n_max + 1, dtype=np.int64)
    ks = np.arange(1, n_max + 1, dtype=np.int64)
    probability_mass = np.full((n_max, n_max), np.nan)
    counts = np.full((n_max, n_max), np.nan)
    totals = np.full(n_max, np.nan)

    for n in range(1, n_max + 1):
        totals[n - 1] = float(count_n_stabs(n))
        for k in range(1, n + 1):
            cnt = count_k_neighbours(n, k)
            counts[n - 1, k - 1] = float(cnt)
            probability_mass[n - 1, k - 1] = float(probability_mass_k_neighbour(n, k))
        print(
            f"[n={n:2d}] |S_n|={int(totals[n - 1]):>14d}  "
            f"sum_k P(k)={np.nansum(probability_mass[n - 1]):.6f}"
        )

    born_weight = 2.0 ** (-ks.astype(np.float64))
    measurement_mass = counts * born_weight[None, :]
    Z = np.nansum(measurement_mass, axis=1)
    measurement_pmf = measurement_mass / Z[:, None]

    results_path = run_dir / "results.npz"
    atomic_write_npz(
        results_path,
        ns=ns,
        ks=ks,
        probability_mass=probability_mass,
        measurement_mass=measurement_mass,
        measurement_pmf=measurement_pmf,
        counts=counts,
        totals=totals,
    )

    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=1, vmax=n_max)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax_raw, ax_born = axes

    for n in range(1, n_max + 1):
        x = (n - np.arange(1, n + 1)).astype(float)
        color = cmap(norm(n))
        ax_raw.plot(
            x, probability_mass[n - 1, :n],
            marker="o", linestyle="-", color=color,
            linewidth=0.8, markersize=4, mfc="none",
        )
        ax_born.plot(
            x, measurement_pmf[n - 1, :n],
            marker="o", linestyle="-", color=color,
            linewidth=0.8, markersize=4, mfc="none",
        )

    for ax in axes:
        ax.set_xlabel(r"$n - k$ (distance from farthest neighbour)")
        ax.set_xlim(-0.5, n_max - 0.5)
        ax.minorticks_on()

    ax_raw.set_ylabel(r"$P(k\text{-neighbour})$")
    ax_born.set_ylabel(r"$P_\mathrm{meas}(k \mid n)$")
    ax_raw.set_yscale("log")
    ax_born.set_yscale("log")

    ax_raw.text(-0.12, 1.02, "(a)", transform=ax_raw.transAxes,
                fontsize=11, fontweight="bold", va="bottom")
    ax_born.text(-0.14, 1.02, "(b)", transform=ax_born.transAxes,
                 fontsize=11, fontweight="bold", va="bottom")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=axes, label=r"$n$ (qubits)", ticks=ns)

    save_figure(fig, run_dir / "k_neighbours_dist")

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
