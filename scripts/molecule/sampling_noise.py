"""Sampling-noise sanity check: bitstring SQD vs bell_greedy m=K vs N_samples.

At fixed (molecule, R, K), sweeps N_samples and runs both methods. With the
new n_states_per_lagrangian=K variant, bell_greedy with L = L_Z is the
infinite-samples limit of bitstring SQD; this script measures the gap and how
fast it closes.

results.npz fields:
  n_samples_values   (N_N,) int
  e_fci              scalar (stored as (1,) for npz)
  e_qubit            scalar
  sre                scalar
  ritz_bs            (N_N, n_reps, K)
  basis_size_bs      (N_N, n_reps)
  completed_bs       (N_N, n_reps) u8
  ritz_bgK           (N_N, n_reps, K)
  basis_size_bgK     (N_N, n_reps)
  completed_bgK      (N_N, n_reps) u8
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
from stabilizer_sqd import (
    BitstringConfig,
    find_ground_state_bell_greedy,
    find_ground_state_bitstring,
)
from stabilizer_sqd.magic import stabilizer_renyi_entropy
from stabilizer_sqd.molecule import build, linear_h_chain
from stabilizer_sqd.subspace import build_S_and_H, solve_gep


DEFAULT_OUTPUT_DIR = Path("data/molecule/sampling_noise")
DEFAULT_N_SAMPLES_VALUES = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000]
DEFAULT_R = 0.73
DEFAULT_N_ATOMS = 4
DEFAULT_BASIS = "sto-3g"
DEFAULT_N_BASIS_STATES = 16
DEFAULT_N_REPS = 10
DEFAULT_SRE_ALPHA = 2.0
DEFAULT_OVERLAP_THRESHOLD = 1e-8
DEFAULT_SEED = 0

BS_SEED_OFFSET = 6_000_000
BG_SEED_OFFSET = 7_000_000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--n-samples-values", type=int, nargs="+", default=DEFAULT_N_SAMPLES_VALUES
    )
    p.add_argument("--R", type=float, default=DEFAULT_R)
    p.add_argument("--n-atoms", type=int, default=DEFAULT_N_ATOMS)
    p.add_argument("--basis", type=str, default=DEFAULT_BASIS)
    p.add_argument("--n-basis-states", type=int, default=DEFAULT_N_BASIS_STATES)
    p.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    p.add_argument("--sre-alpha", type=float, default=DEFAULT_SRE_ALPHA)
    p.add_argument("--overlap-threshold", type=float, default=DEFAULT_OVERLAP_THRESHOLD)
    return p.parse_args()


def ritz_curve(basis, hamiltonian, overlap_threshold, K):
    e_k = np.full(K, np.nan, dtype=np.float64)
    if not basis:
        return e_k
    S, H = build_S_and_H(basis, hamiltonian, on_add=None)
    K_actual = min(len(basis), K)
    for k in range(1, K_actual + 1):
        try:
            gep = solve_gep(H[:k, :k], S[:k, :k], overlap_threshold)
            e_k[k - 1] = gep.ground_energy
        except RuntimeError:
            e_k[k - 1] = np.nan
    return e_k


def main() -> None:
    args = parse_args()

    if args.resume is not None:
        run_dir = args.resume
        if not run_dir.exists():
            sys.exit(f"--resume: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        a = meta["args"]
        n_samples_values = list(a["n_samples_values"])
        R = a["R"]
        n_atoms = a["n_atoms"]
        basis_name = a["basis"]
        K = a["n_basis_states"]
        n_reps = a["n_reps"]
        alpha = a["sre_alpha"]
        overlap_threshold = a["overlap_threshold"]
        base_seed = a["seed"]
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        print(f"[resume] {run_dir}")
    else:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        n_samples_values = list(args.n_samples_values)
        R = args.R
        n_atoms = args.n_atoms
        basis_name = args.basis
        K = args.n_basis_states
        n_reps = args.n_reps
        alpha = args.sre_alpha
        overlap_threshold = args.overlap_threshold
        base_seed = args.seed
        N_N = len(n_samples_values)
        results = {
            "n_samples_values": np.asarray(n_samples_values, dtype=np.int64),
            "e_fci": np.full(1, np.nan),
            "e_qubit": np.full(1, np.nan),
            "sre": np.full(1, np.nan),
            "ritz_bs": np.full((N_N, n_reps, K), np.nan),
            "basis_size_bs": np.full((N_N, n_reps), -1, dtype=np.int64),
            "completed_bs": np.zeros((N_N, n_reps), dtype=np.uint8),
            "ritz_bgK": np.full((N_N, n_reps, K), np.nan),
            "basis_size_bgK": np.full((N_N, n_reps), -1, dtype=np.int64),
            "completed_bgK": np.zeros((N_N, n_reps), dtype=np.uint8),
        }
        meta = build_metadata(Path(__file__), args)
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint():
        atomic_write_npz(results_path, **results)

    mol = linear_h_chain(n_atoms=n_atoms, spacing=R, basis=basis_name)
    sys_ = build(mol)
    if np.isnan(results["e_fci"][0]):
        results["e_fci"][0] = sys_.fci_energy
        results["e_qubit"][0] = sys_.ground_energy
        results["sre"][0] = stabilizer_renyi_entropy(sys_.ground_state, alpha=alpha)
        checkpoint()

    print(
        f"sampling_noise: n_atoms={n_atoms}, R={R}, K={K}, n_reps={n_reps}\n"
        f"  E_FCI={results['e_fci'][0]:+.6f}  "
        f"SRE_{alpha:g}={results['sre'][0]:.4f}"
    )

    for ni, n_samples in enumerate(n_samples_values):
        for rep in range(n_reps):
            if not results["completed_bs"][ni, rep]:
                seed = base_seed + BS_SEED_OFFSET + ni * 10_000 + rep
                cfg = BitstringConfig(
                    n_qubits=sys_.n_qubits,
                    n_samples=int(n_samples),
                    n_basis_states=K,
                    seed=seed,
                    overlap_threshold=overlap_threshold,
                )
                bs = find_ground_state_bitstring(sys_.hamiltonian, sys_.ground_state, cfg)
                results["ritz_bs"][ni, rep, :] = ritz_curve(
                    bs.basis, sys_.hamiltonian, overlap_threshold, K
                )
                results["basis_size_bs"][ni, rep] = len(bs.basis)
                results["completed_bs"][ni, rep] = 1
                checkpoint()
            if not results["completed_bgK"][ni, rep]:
                seed = base_seed + BG_SEED_OFFSET + ni * 10_000 + rep
                bg = find_ground_state_bell_greedy(
                    sys_.hamiltonian,
                    sys_.ground_state,
                    n_qubits=sys_.n_qubits,
                    n_samples=int(n_samples),
                    max_basis_states=K,
                    seed=seed,
                    threshold=overlap_threshold,
                    n_states_per_lagrangian=K,
                )
                results["ritz_bgK"][ni, rep, :] = ritz_curve(
                    bg.basis, sys_.hamiltonian, overlap_threshold, K
                )
                results["basis_size_bgK"][ni, rep] = len(bg.basis)
                results["completed_bgK"][ni, rep] = 1
                checkpoint()
        with np.errstate(invalid="ignore"):
            dE_bs = np.nanmin(results["ritz_bs"][ni], axis=-1) - results["e_fci"][0]
            dE_bg = np.nanmin(results["ritz_bgK"][ni], axis=-1) - results["e_fci"][0]
        print(
            f"  N={n_samples:>6d}: "
            f"dE_bs = {np.nanmean(dE_bs):+.3e} ± {np.nanstd(dE_bs):.2e}  "
            f"dE_bgK = {np.nanmean(dE_bg):+.3e} ± {np.nanstd(dE_bg):.2e}"
        )

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
