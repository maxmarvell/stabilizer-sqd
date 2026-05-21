"""TFIM h=0: shot count required for adaptive convergence vs system size.

Sweep over (N, n_samples) on the trivial point h=0. For each setting,
run the adaptive Clifford grower and capture the per-iteration
ritz_energy trajectory. Post-processing extracts the smallest n_samples
at which the adaptive search reaches a target gap with a budget basis
size B(N) — a sample-complexity vs N curve for the best-case strategy.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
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
from stabilizer_sqd import CliffordConfig, find_ground_state_clifford
from stabilizer_sqd.methods.clifford import AdaptiveConfig, AdaptiveStep
from stabilizer_sqd.tfim import build_hamiltonian, ground_state

apply_style()

DEFAULT_OUTPUT_DIR = Path("data/tfim/clifford/adaptive/ferromagnetic")
DEFAULT_N_QUBIT_VALUES = [2, 3, 4, 5, 6]
DEFAULT_N_REPS = 5
DEFAULT_MAX_BASIS_STATES = 64
DEFAULT_J = 1.0
DEFAULT_T = 0.0
DEFAULT_SCHUR_THRESHOLD = 1e-3
DEFAULT_SEED_STRATEGY = "energy"
DEFAULT_PRINT_EVERY = 8
DEFAULT_SEED = 0

_PALETTE = (WONG_BLUE, WONG_VERMILION, WONG_GREEN, WONG_ORANGE, WONG_PINK, WONG_BLACK)
_FIG_STEM = Path(__file__).stem


def _default_n_samples_grid() -> np.ndarray:
    return np.unique(np.logspace(2, 6, 13).astype(np.int64))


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
    p.add_argument("--T", type=float, default=DEFAULT_T)
    p.add_argument("--schur-threshold", type=float, default=DEFAULT_SCHUR_THRESHOLD)
    p.add_argument(
        "--seed-strategy", choices=["energy", "frequency"], default=DEFAULT_SEED_STRATEGY
    )
    p.add_argument("--print-every", type=int, default=DEFAULT_PRINT_EVERY)
    p.add_argument("--plot", type=Path, default=None, 
                   help="Run dir containing results.npz; if set, "
                   "plot from that dir instead of running.")
    p.add_argument("--epsilon", type=float, default=1e-3)
    p.add_argument(
        "--budget-fn",
        choices=["2N", "4N", "N**2", "2**N"],
        default="2N",
        help="Plot-time basis-size budget B(N) used in the summary panels.",
    )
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
        T = a["T"]
        schur_threshold = a["schur_threshold"]
        seed_strategy = a["seed_strategy"]
        base_seed = a["seed"]
        print_every = args.print_every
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
        T = args.T
        schur_threshold = args.schur_threshold
        seed_strategy = args.seed_strategy
        base_seed = args.seed
        print_every = args.print_every

        n_N = len(n_qubit_values)
        n_ns = int(n_samples_grid.shape[0])
        per_step_shape = (n_N, n_ns, n_reps, max_K)
        results = {
            "n_qubit_values": np.asarray(n_qubit_values, dtype=np.int64),
            "n_samples_grid": np.asarray(n_samples_grid, dtype=np.int64),
            "basis_sizes": np.arange(1, max_K + 1, dtype=np.int64),
            "ritz_energies": np.full(per_step_shape, np.nan),
            "final_energy": np.full((n_N, n_ns, n_reps), np.nan),
            "final_basis_size": np.full((n_N, n_ns, n_reps), np.nan),
            "exact_energies": np.full(n_N, np.nan),
            "pool_size_before": np.full(per_step_shape, np.nan),
            "pruned_parallel": np.full(per_step_shape, np.nan),
            "pruned_zero_score": np.full(per_step_shape, np.nan),
            "n_scored": np.full(per_step_shape, np.nan),
            "chosen_score": np.full(per_step_shape, np.nan),
            "max_score": np.full(per_step_shape, np.nan),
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
        f"adaptive Clifford on TFIM h=0: N_grid={n_qubit_values}, "
        f"n_samples_grid={n_samples_grid.tolist()}, "
        f"J={J}, periodic={periodic}, max_K={max_K}, "
        f"n_reps={n_reps}, T={T}, schur_threshold={schur_threshold}, "
        f"seed_strategy={seed_strategy}"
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

                cfg = CliffordConfig(
                    n_qubits=N,
                    n_samples=n_samples,
                    n_basis_states=max_K,
                    seed=(
                        base_seed
                        + rep
                        + ns_idx * n_reps
                        + n_idx * n_reps * n_ns
                    ),
                    adaptive=AdaptiveConfig(
                        T=T, threshold=schur_threshold, seed_strategy=seed_strategy
                    ),
                )

                def on_step(
                    step: AdaptiveStep,
                    _n=n_idx,
                    _s=ns_idx,
                    _r=rep,
                    _exact=gs.energy,
                    _eps=args.epsilon,
                ) -> bool:
                    k = step.basis_size_after
                    if 1 <= k <= max_K:
                        j = k - 1
                        results["ritz_energies"][_n, _s, _r, j] = step.ritz_energy
                        results["pool_size_before"][_n, _s, _r, j] = step.pool_size_before
                        results["pruned_parallel"][_n, _s, _r, j] = step.pruned_parallel
                        results["pruned_zero_score"][_n, _s, _r, j] = step.pruned_zero_score
                        results["n_scored"][_n, _s, _r, j] = step.n_scored
                        results["chosen_score"][_n, _s, _r, j] = step.chosen_score
                        results["max_score"][_n, _s, _r, j] = step.max_score
                    if step.iteration % print_every == 0 or k == max_K:
                        chosen = (
                            f"{step.chosen_score:+.3e}"
                            if not np.isnan(step.chosen_score)
                            else "    seed   "
                        )
                        print(
                            f"    iter={step.iteration:>3d}  |pool|={step.pool_size_before:>6d}  "
                            f"cut_par={step.pruned_parallel:>5d}  "
                            f"cut_M=0={step.pruned_zero_score:>5d}  "
                            f"|basis|={k:>3d}  E={step.ritz_energy:+.6f}  chosen={chosen}"
                        )
                    return abs(step.ritz_energy - _exact) <= _eps

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = find_ground_state_clifford(
                        ham, ref, cfg, on_adaptive_step=on_step
                    )
                results["final_energy"][n_idx, ns_idx, rep] = result.ground_energy
                results["final_basis_size"][n_idx, ns_idx, rep] = len(result.basis)
                checkpoint()

                if any("pool exhausted" in str(w.message).lower() for w in caught):
                    print(
                        f"[warn] N={N} ns={n_samples} rep={rep}: "
                        f"pool exhausted at |basis|={len(result.basis)}"
                    )

                de = result.ground_energy - gs.energy
                early = (
                    " early"
                    if len(result.basis) < max_K and abs(de) <= args.epsilon
                    else ""
                )
                print(
                    f"[N={N} ns={n_samples} rep={rep:>2d}] "
                    f"|basis|={len(result.basis):>3d}  E={result.ground_energy:+.6f}  "
                    f"ΔE={de:+.3e}{early}"
                )

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
