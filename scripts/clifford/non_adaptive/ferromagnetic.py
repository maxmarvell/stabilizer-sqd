"""TFIM h=0: basis size required for non-adaptive convergence vs shot budget.

Sweep over (N, n_samples) on the trivial point h=0. For each setting,
draw the Clifford shadow channel once, take the top-k most-frequent
snapshots as the basis, and solve the GEP for every k = 1..max_K from a
single overlap/Hamiltonian matrix construction. Post-processing extracts
k*_eps(N, n_samples), the smallest basis size at which |E_k - E_exact|
drops below epsilon — a tradeoff curve between shot budget and basis
size at fixed accuracy, one curve per system size N.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scilib.io import (
    atomic_write_json,
    atomic_write_npz,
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
from stabilizer_sqd.sampling import (
    SamplingConfig,
    sample_stabilizers,
    snapshot_to_stabilizer_state,
)
from stabilizer_sqd.subspace import build_S_and_H, solve_gep
from stabilizer_sqd.tfim import build_hamiltonian, ground_state

apply_style()

DEFAULT_OUTPUT_DIR = Path("data/tfim/clifford/non_adaptive/ferromagnetic")
DEFAULT_N_QUBIT_VALUES = [2, 3, 4, 5, 6]
DEFAULT_N_REPS = 5
DEFAULT_MAX_BASIS_STATES = 64
DEFAULT_J = 1.0
DEFAULT_EPSILON = 1e-3
DEFAULT_BUDGET_FN = "2N"
DEFAULT_SEED = 0

_PALETTE = (WONG_BLUE, WONG_VERMILION, WONG_GREEN, WONG_ORANGE, WONG_PINK, WONG_BLACK)
_FIG_STEM = Path(__file__).stem


def _default_n_samples_grid() -> np.ndarray:
    return np.unique(np.logspace(2, 5, 13).astype(np.int64))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-qubit-values", type=int, nargs="+", default=DEFAULT_N_QUBIT_VALUES)
    p.add_argument(
        "--n-samples-grid",
        type=int,
        nargs="+",
        default=None,
        help="Override the default logspace(2, 6, 13) shot grid.",
    )
    p.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    p.add_argument("--max-basis-states", type=int, default=DEFAULT_MAX_BASIS_STATES)
    p.add_argument("--J", type=float, default=DEFAULT_J)
    p.add_argument("--periodic", action="store_true")
    p.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    p.add_argument(
        "--budget-fn",
        choices=["2N", "4N", "N**2", "2**N"],
        default=DEFAULT_BUDGET_FN,
        help="Plot-time basis-size budget B(N) used in the summary panels.",
    )
    p.add_argument("--plot", type=Path, default=None,
                   help="Run dir containing results.npz; if set, "
                   "plot from that dir instead of running.")
    return p.parse_args()


def _budget(spec: str, N: int) -> int:
    if spec == "2N":
        return 2 * N
    if spec == "4N":
        return 4 * N
    if spec == "N**2":
        return N * N
    if spec == "2**N":
        return 2 ** N
    raise ValueError(spec)


def _interp_log_x(x: np.ndarray, y: np.ndarray, target: float) -> float:
    """Interpolate the (log x, y) crossing of y == target.

    Returns NaN if y is monotone above the target (never reached).
    Returns x[0] if the very first point is already below target.
    """
    mask = ~np.isnan(y)
    if not mask.any():
        return float("nan")
    xv, yv = x[mask], y[mask]
    if yv[0] <= target:
        return float(xv[0])
    if np.all(yv > target):
        return float("nan")
    idx = int(np.argmax(yv <= target))
    if idx == 0:
        return float(xv[0])
    x0, x1 = float(xv[idx - 1]), float(xv[idx])
    y0, y1 = float(yv[idx - 1]), float(yv[idx])
    if y0 == y1:
        return float(x1)
    lx0, lx1 = np.log(x0), np.log(x1)
    frac = (y0 - target) / (y0 - y1)
    return float(np.exp(lx0 + frac * (lx1 - lx0)))


def plot(args: argparse.Namespace) -> None:
    run_dir: Path = args.plot
    data = np.load(run_dir / "results.npz")
    n_qubit_values = data["n_qubit_values"]
    n_samples_grid = data["n_samples_grid"]
    ritz = data["ritz_energies"]                # (n_N, n_ns, n_reps, max_K)
    exact = data["exact_energies"]              # (n_N,)

    _plot_summary_panels(args, run_dir, n_qubit_values, n_samples_grid, ritz, exact)
    _plot_k_eps(args, run_dir, n_qubit_values, n_samples_grid, ritz, exact)


def _plot_summary_panels(
    args: argparse.Namespace,
    run_dir: Path,
    n_qubit_values: np.ndarray,
    n_samples_grid: np.ndarray,
    ritz: np.ndarray,
    exact: np.ndarray,
) -> None:
    """Two panels: (a) min|ΔE| vs n_samples per N, (b) n* vs N with exponent fit."""
    abs_err = np.abs(ritz - exact[:, None, None, None])
    n_N = len(n_qubit_values)
    n_ns = len(n_samples_grid)
    n_reps = ritz.shape[2]
    max_K = ritz.shape[3]

    min_abs_err_budgeted = np.full((n_N, n_ns, n_reps), np.nan)
    for n_idx, N in enumerate(n_qubit_values):
        B = min(_budget(args.budget_fn, int(N)), max_K)
        with np.errstate(invalid="ignore"):
            min_abs_err_budgeted[n_idx] = np.nanmin(abs_err[n_idx, :, :, :B], axis=-1)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 4.5))

    with np.errstate(invalid="ignore"):
        median_a = np.nanmedian(min_abs_err_budgeted, axis=2)
        lower_a = np.nanpercentile(min_abs_err_budgeted, 25, axis=2)
        upper_a = np.nanpercentile(min_abs_err_budgeted, 75, axis=2)
    for n_idx, N in enumerate(n_qubit_values):
        if np.all(np.isnan(median_a[n_idx])):
            print(f"[warn] panel (a) N={N}: all NaN, skipping")
            continue
        band_a = np.stack([median_a[n_idx] - lower_a[n_idx], upper_a[n_idx] - median_a[n_idx]])
        plot_band(
            ax_a,
            n_samples_grid,
            median_a[n_idx],
            band_a,
            color=_PALETTE[n_idx % len(_PALETTE)],
            label=rf"$N={int(N)}$",
            marker="o",
            connect=True,
        )
    ax_a.axhline(args.epsilon, color="grey", linestyle="--", linewidth=0.6,
                 alpha=0.7, zorder=0,
                 label=rf"$\varepsilon={args.epsilon:g}$")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlabel(r"Number of Clifford-channel shots $n_\mathrm{samples}$")
    ax_a.set_ylabel(rf"$\min_{{k\le B(N)}} |E_k - E_\mathrm{{exact}}|$")
    ax_a.minorticks_on()
    ax_a.text(-0.12, 1.02, "(a)", transform=ax_a.transAxes,
              fontsize=11, fontweight="bold", va="bottom")
    ax_a.legend(title=rf"$B(N)={args.budget_fn}$", loc="lower left", frameon=True)

    n_star = np.full((n_N, n_reps), np.nan)
    for n_idx in range(n_N):
        for rep in range(n_reps):
            n_star[n_idx, rep] = _interp_log_x(
                n_samples_grid.astype(float),
                min_abs_err_budgeted[n_idx, :, rep],
                args.epsilon,
            )

    finite_any = np.array([np.any(~np.isnan(n_star[i])) for i in range(n_N)])

    with np.errstate(invalid="ignore"):
        median_b = np.array([
            np.nanmedian(n_star[i]) if finite_any[i] else np.nan for i in range(n_N)
        ])
        lower_b = np.array([
            np.nanpercentile(n_star[i], 25) if finite_any[i] else np.nan for i in range(n_N)
        ])
        upper_b = np.array([
            np.nanpercentile(n_star[i], 75) if finite_any[i] else np.nan for i in range(n_N)
        ])

    Nf = n_qubit_values.astype(float)

    band_b = np.stack([
        median_b[finite_any] - lower_b[finite_any],
        upper_b[finite_any] - median_b[finite_any],
    ])
    plot_band(
        ax_b,
        Nf[finite_any],
        median_b[finite_any],
        band_b,
        color=WONG_BLUE,
        label=r"$n^*$ (median over reps)",
        marker="s",
        connect=True,
    )

    if (~finite_any).any():
        miss = n_qubit_values[~finite_any]
        print(
            f"[warn] panel (b): N={list(miss)} never reached "
            f"epsilon={args.epsilon:g} within B(N)={args.budget_fn}"
        )

    ax_b.set_yscale("log")
    ax_b.set_xlabel(r"System size $N$")
    ax_b.set_ylabel(r"$n_\mathrm{samples}^*$")
    ax_b.minorticks_on()
    ax_b.text(-0.14, 1.02, "(b)", transform=ax_b.transAxes,
              fontsize=11, fontweight="bold", va="bottom")
    ax_b.legend(loc="upper left", frameon=True)

    save_figure(fig, run_dir / _FIG_STEM)
    print(f"[plot] {run_dir}/{_FIG_STEM}.{{pdf,svg,png}}")


def _plot_k_eps(
    args: argparse.Namespace,
    run_dir: Path,
    n_qubit_values: np.ndarray,
    n_samples_grid: np.ndarray,
    ritz: np.ndarray,
    exact: np.ndarray,
) -> None:
    """Single panel: k_eps = min{k : |E_k - E_exact| <= eps} vs n_samples per N.

    Center line is the median over reps, asymmetric band runs from min to max
    realisation. Naturally floored at k=1 since k_eps >= 1 by construction.
    """
    abs_err = np.abs(ritz - exact[:, None, None, None])
    hit = abs_err <= args.epsilon
    any_hit = hit.any(axis=-1)
    first = hit.argmax(axis=-1)
    k_eps = np.where(any_hit, first + 1, np.nan).astype(float)

    fig, ax = plt.subplots(figsize=(6, 4.5))

    with np.errstate(invalid="ignore"):
        median_y = np.nanmedian(k_eps, axis=2)
        lower_y = np.nanpercentile(k_eps, 25, axis=2)
        upper_y = np.nanpercentile(k_eps, 75, axis=2)

    for n_idx, N in enumerate(n_qubit_values):
        if np.all(np.isnan(median_y[n_idx])):
            print(f"[warn] N={int(N)}: never reached epsilon={args.epsilon:g}, skipping")
            continue
        band = np.stack([median_y[n_idx] - lower_y[n_idx], upper_y[n_idx] - median_y[n_idx]])
        plot_band(
            ax,
            n_samples_grid,
            median_y[n_idx],
            band,
            color=_PALETTE[n_idx % len(_PALETTE)],
            label=rf"$N={int(N)}$",
            marker="o",
            connect=True,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Number of Clifford-channel shots $n_\mathrm{samples}$")
    ax.set_ylabel(r"$k^*_\varepsilon = \min\{k : |E_k - E_\mathrm{exact}| \le \varepsilon\}$")
    ax.minorticks_on()
    ax.legend(title=rf"$\varepsilon={args.epsilon:g}$", loc="upper right", frameon=True)

    stem = f"{_FIG_STEM}_k_eps"
    save_figure(fig, run_dir / stem)
    print(f"[plot] {run_dir}/{stem}.{{pdf,svg,png}}")


def main() -> None:
    args = parse_args()

    if args.plot is not None:
        plot(args)
        return

    if args.resume is not None:
        run_dir = args.resume
        if not run_dir.exists():
            sys.exit(f"--resume: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        a = meta["args"]
        n_qubit_values = list(a["n_qubit_values"])
        n_samples_grid = np.asarray(a["n_samples_grid"], dtype=np.int64)
        n_reps = a["n_reps"]
        max_K = a["max_basis_states"]
        J = a["J"]
        periodic = a["periodic"]
        base_seed = a["seed"]
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        print(f"[resume] {run_dir}")
    else:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        n_qubit_values = list(args.n_qubit_values)
        if args.n_samples_grid is None:
            n_samples_grid = _default_n_samples_grid()
        else:
            n_samples_grid = np.unique(np.asarray(args.n_samples_grid, dtype=np.int64))
        n_reps = args.n_reps
        max_K = args.max_basis_states
        J = args.J
        periodic = args.periodic
        base_seed = args.seed

        n_N = len(n_qubit_values)
        n_ns = int(n_samples_grid.shape[0])
        per_step_shape = (n_N, n_ns, n_reps, max_K)
        results = {
            "n_qubit_values": np.asarray(n_qubit_values, dtype=np.int64),
            "n_samples_grid": np.asarray(n_samples_grid, dtype=np.int64),
            "basis_sizes": np.arange(1, max_K + 1, dtype=np.int64),
            "ritz_energies": np.full(per_step_shape, np.nan),
            "snapshot_frequencies": np.full(per_step_shape, np.nan),
            "final_energy": np.full((n_N, n_ns, n_reps), np.nan),
            "final_basis_size": np.full((n_N, n_ns, n_reps), np.nan),
            "exact_energies": np.full(n_N, np.nan),
        }
        meta = build_metadata(
            Path(__file__),
            args,
            n_qubit_values=n_qubit_values,
            n_samples_grid=n_samples_grid.tolist(),
            h=0.0,
            epsilon=args.epsilon,
        )
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    print(
        f"non-adaptive clifford channel on TFIM h=0: N_grid={n_qubit_values}, "
        f"n_samples_grid={n_samples_grid.tolist()}, "
        f"J={J}, periodic={periodic}, max_K={max_K}, n_reps={n_reps}"
    )

    results_path = run_dir / "results.npz"

    def checkpoint() -> None:
        atomic_write_npz(results_path, **results)

    n_ns = int(n_samples_grid.shape[0])

    for n_idx, N in enumerate(n_qubit_values):
        ham = build_hamiltonian(N, J=J, h=0.0, periodic=periodic)
        gs = ground_state(ham, N)
        results["exact_energies"][n_idx] = gs.energy
        ref = gs.state
        print(f"[N={N}] E_exact={gs.energy:+.6f}")

        for ns_idx, n_samples in enumerate(n_samples_grid):
            n_samples = int(n_samples)
            if not np.isnan(results["final_energy"][n_idx, ns_idx, :]).any():
                print(f"[N={N} ns={n_samples}] all {n_reps} reps already done, skipping")
                continue

            for rep in range(n_reps):
                if not np.isnan(results["final_energy"][n_idx, ns_idx, rep]):
                    continue

                run_seed = (
                    base_seed
                    + rep
                    + ns_idx * n_reps
                    + n_idx * n_reps * n_ns
                )
                pool = sample_stabilizers(
                    ref, SamplingConfig(n_samples=n_samples, seed=run_seed)
                )
                top = pool.most_common(max_K)
                k_avail = len(top)
                states = [snapshot_to_stabilizer_state(snap) for snap, _ in top]
                counts = np.fromiter((c for _, c in top), dtype=np.int64, count=k_avail)
                S, H = build_S_and_H(states, ham)

                ritz_curve = np.full(max_K, np.nan)
                for k in range(1, k_avail + 1):
                    gep = solve_gep(H[:k, :k], S[:k, :k])
                    ritz_curve[k - 1] = gep.ground_energy

                results["ritz_energies"][n_idx, ns_idx, rep, :] = ritz_curve
                results["snapshot_frequencies"][n_idx, ns_idx, rep, :k_avail] = counts
                results["final_energy"][n_idx, ns_idx, rep] = ritz_curve[k_avail - 1]
                results["final_basis_size"][n_idx, ns_idx, rep] = k_avail
                checkpoint()

                abs_err_curve = np.abs(ritz_curve - gs.energy)
                k_min = int(np.nanargmin(abs_err_curve)) + 1
                min_err = float(np.nanmin(abs_err_curve))
                hit = np.nonzero(abs_err_curve <= args.epsilon)[0]
                k_eps = (int(hit[0]) + 1) if hit.size else None
                k_eps_str = f"{k_eps:>3d}" if k_eps is not None else "  -"
                print(
                    f"[N={N} ns={n_samples} rep={rep:>2d}] "
                    f"k_avail={k_avail:>3d}  "
                    f"min|ΔE|={min_err:.3e} at k={k_min:>3d}  "
                    f"k*(eps)={k_eps_str}  "
                    f"E_final={ritz_curve[k_avail - 1]:+.6f}"
                )

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
