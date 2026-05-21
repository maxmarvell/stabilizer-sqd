"""TFIM Ritz energy vs adaptive basis size, sweep both h and N.

Same per-iteration adaptive callback as ``clifford_adaptive_h_sweep.py``,
extended over a 2-D grid of (h, n_qubits) to expose system-size scaling
of best-case adaptive selection at fixed shot budget.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scilib.io import (
    atomic_write_json,
    atomic_write_npz,
    build_metadata,
    next_run_dir,
    utc_now,
)
from stabilizer_sqd import CliffordConfig, find_ground_state_clifford
from stabilizer_sqd.methods.clifford import AdaptiveConfig, AdaptiveStep
from stabilizer_sqd.tfim import build_hamiltonian, ground_state


DEFAULT_OUTPUT_DIR = Path("data/tfim/clifford_adaptive/clifford_adaptive_phase_size")
DEFAULT_N_QUBIT_VALUES = [2, 3, 4, 5, 6, 7, 8]
DEFAULT_H_VALUES = [0.0, 0.5, 1.0, 2.0]
DEFAULT_N_SAMPLES = 10_000
DEFAULT_N_BASIS_STATES = 32
DEFAULT_N_REPS = 8
DEFAULT_J = 1.0
DEFAULT_T = 0.0
DEFAULT_SCHUR_THRESHOLD = 1e-3
DEFAULT_SEED_STRATEGY = "energy"
DEFAULT_OVERLAP_THRESHOLD = 1e-8
DEFAULT_PRINT_EVERY = 4
DEFAULT_SEED = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-qubit-values", type=int, nargs="+", default=DEFAULT_N_QUBIT_VALUES)
    p.add_argument("--h-values", type=float, nargs="+", default=DEFAULT_H_VALUES)
    p.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    p.add_argument("--n-basis-states", type=int, default=DEFAULT_N_BASIS_STATES)
    p.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    p.add_argument("--J", type=float, default=DEFAULT_J)
    p.add_argument("--periodic", action="store_true")
    p.add_argument("--T", type=float, default=DEFAULT_T)
    p.add_argument("--schur-threshold", type=float, default=DEFAULT_SCHUR_THRESHOLD)
    p.add_argument(
        "--seed-strategy", choices=["energy", "frequency"], default=DEFAULT_SEED_STRATEGY
    )
    p.add_argument("--overlap-threshold", type=float, default=DEFAULT_OVERLAP_THRESHOLD)
    p.add_argument("--print-every", type=int, default=DEFAULT_PRINT_EVERY)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.resume is not None:
        run_dir = args.resume
        if not run_dir.exists():
            sys.exit(f"--resume: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        a = meta["args"]
        n_qubit_values = list(a["n_qubit_values"])
        h_values = list(a["h_values"])
        n_samples = a["n_samples"]
        K = a["n_basis_states"]
        n_reps = a["n_reps"]
        J = a["J"]
        periodic = a["periodic"]
        T = a["T"]
        schur_threshold = a["schur_threshold"]
        seed_strategy = a["seed_strategy"]
        overlap_threshold = a["overlap_threshold"]
        base_seed = a["seed"]
        print_every = args.print_every
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        print(f"[resume] {run_dir}")
    else:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        n_qubit_values = list(args.n_qubit_values)
        h_values = list(args.h_values)
        n_samples = args.n_samples
        K = args.n_basis_states
        n_reps = args.n_reps
        J = args.J
        periodic = args.periodic
        T = args.T
        schur_threshold = args.schur_threshold
        seed_strategy = args.seed_strategy
        overlap_threshold = args.overlap_threshold
        base_seed = args.seed
        print_every = args.print_every

        n_h = len(h_values)
        n_N = len(n_qubit_values)
        per_step_shape = (n_h, n_N, n_reps, K)
        results = {
            "h_values": np.asarray(h_values, dtype=np.float64),
            "n_qubit_values": np.asarray(n_qubit_values, dtype=np.int64),
            "basis_sizes": np.arange(1, K + 1, dtype=np.int64),
            "ritz_energies": np.full(per_step_shape, np.nan),
            "final_energy": np.full((n_h, n_N, n_reps), np.nan),
            "final_basis_size": np.full((n_h, n_N, n_reps), np.nan),
            "exact_energies": np.full((n_h, n_N), np.nan),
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
            h_values=h_values,
        )
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    print(
        f"adaptive Clifford on TFIM: N_grid={n_qubit_values}, h_grid={h_values}, "
        f"J={J}, periodic={periodic}, n_samples={n_samples}, K={K}, "
        f"n_reps={n_reps}, T={T}, schur_threshold={schur_threshold}, "
        f"seed_strategy={seed_strategy}"
    )

    results_path = run_dir / "results.npz"

    def checkpoint() -> None:
        atomic_write_npz(results_path, **results)

    for n_idx, N in enumerate(n_qubit_values):
        for h_idx, h in enumerate(h_values):
            if not np.isnan(results["final_energy"][h_idx, n_idx, :]).any():
                print(f"[N={N} h={h:+.3f}] all {n_reps} reps already done, skipping")
                continue

            ham = build_hamiltonian(N, J=J, h=h, periodic=periodic)
            gs = ground_state(ham, N)
            results["exact_energies"][h_idx, n_idx] = gs.energy
            ref = gs.state

            print(
                f"[N={N} h={h:+.3f}] E_exact={gs.energy:+.6f}  "
                f"({n_reps} reps × n_samples={n_samples} × K={K})"
            )

            for rep in range(n_reps):
                if not np.isnan(results["final_energy"][h_idx, n_idx, rep]):
                    continue

                cfg = CliffordConfig(
                    n_qubits=N,
                    n_samples=n_samples,
                    n_basis_states=K,
                    seed=base_seed + rep + h_idx * n_reps + n_idx * n_reps * len(h_values),
                    overlap_threshold=overlap_threshold,
                    adaptive=AdaptiveConfig(
                        T=T, threshold=schur_threshold, seed_strategy=seed_strategy
                    ),
                )

                def on_step(step: AdaptiveStep, _h=h_idx, _n=n_idx, _r=rep) -> None:
                    k = step.basis_size_after
                    if 1 <= k <= K:
                        j = k - 1
                        results["ritz_energies"][_h, _n, _r, j] = step.ritz_energy
                        results["pool_size_before"][_h, _n, _r, j] = step.pool_size_before
                        results["pruned_parallel"][_h, _n, _r, j] = step.pruned_parallel
                        results["pruned_zero_score"][_h, _n, _r, j] = step.pruned_zero_score
                        results["n_scored"][_h, _n, _r, j] = step.n_scored
                        results["chosen_score"][_h, _n, _r, j] = step.chosen_score
                        results["max_score"][_h, _n, _r, j] = step.max_score
                    if step.iteration % print_every == 0 or k == K:
                        chosen = (
                            f"{step.chosen_score:+.3e}"
                            if not np.isnan(step.chosen_score)
                            else "    seed   "
                        )
                        print(
                            f"    iter={step.iteration:>3d}  |pool|={step.pool_size_before:>6d}  "
                            f"cut_par={step.pruned_parallel:>5d}  cut_M=0={step.pruned_zero_score:>5d}  "
                            f"|basis|={k:>3d}  E={step.ritz_energy:+.6f}  chosen={chosen}"
                        )

                result = find_ground_state_clifford(ham, ref, cfg, on_adaptive_step=on_step)
                results["final_energy"][h_idx, n_idx, rep] = result.ground_energy
                results["final_basis_size"][h_idx, n_idx, rep] = len(result.basis)
                checkpoint()

                print(
                    f"[N={N} h={h:+.3f} rep={rep:>2d}] |basis|={len(result.basis):>3d}  "
                    f"E={result.ground_energy:+.6f}  "
                    f"ΔE={result.ground_energy - gs.energy:+.3e}"
                )

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
