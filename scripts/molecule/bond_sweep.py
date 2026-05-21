"""Bond-length sweep on a linear H_n chain: SRE and SQD method gap vs R.

For each R, builds the chain via PySCF, JW-maps the Hamiltonian to qubit form,
diagonalizes for the exact electronic ground state (= FCI), measures SRE_alpha
of that state, and runs three SQD variants:

  - bitstring                          (BitstringConfig)
  - bell_greedy with m = 1             (n_states_per_lagrangian=1)
  - bell_greedy with m = K             (n_states_per_lagrangian=max_basis_states)

Each variant is repeated for n_reps seeds. We save the full Ritz curve
E_k on the leading k basis states for k = 1..K, so post-hoc plots can show
either the final E_K or the convergence with k.

results.npz fields:
  r_values         (N_R,)
  e_hf, e_fci      (N_R,)              # PySCF
  e_qubit          (N_R,)              # = eigsh of JW Hamiltonian
  sre              (N_R,)
  method_names     (N_M,) str
  ritz_energies    (N_R, N_M, n_reps, K)
  basis_sizes      (N_R, N_M, n_reps)
  completed        (N_R, N_M, n_reps) u8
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


DEFAULT_OUTPUT_DIR = Path("data/molecule/bond_sweep")
DEFAULT_R_VALUES = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.8, 2.1, 2.5, 3.0, 3.5]
DEFAULT_N_ATOMS = 4
DEFAULT_BASIS = "sto-3g"
DEFAULT_N_SAMPLES = 5000
DEFAULT_N_BASIS_STATES = 5
DEFAULT_N_REPS = 5
DEFAULT_SRE_ALPHA = 2.0
DEFAULT_OVERLAP_THRESHOLD = 1e-8
DEFAULT_SEED = 0

METHOD_NAMES = ("bitstring", "bg_m1", "bg_mK")
SEED_OFFSETS = (1_000_000, 2_000_000, 3_000_000)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--r-values", type=float, nargs="+", default=DEFAULT_R_VALUES)
    p.add_argument("--n-atoms", type=int, default=DEFAULT_N_ATOMS)
    p.add_argument("--basis", type=str, default=DEFAULT_BASIS)
    p.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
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


def run_method(method, sys_, n_samples, K, seed, overlap_threshold):
    if method == "bitstring":
        cfg = BitstringConfig(
            n_qubits=sys_.n_qubits,
            n_samples=n_samples,
            n_basis_states=K,
            seed=seed,
            overlap_threshold=overlap_threshold,
        )
        return find_ground_state_bitstring(sys_.hamiltonian, sys_.ground_state, cfg)
    m = 1 if method == "bg_m1" else K
    return find_ground_state_bell_greedy(
        sys_.hamiltonian,
        sys_.ground_state,
        n_qubits=sys_.n_qubits,
        n_samples=n_samples,
        max_basis_states=K,
        seed=seed,
        threshold=overlap_threshold,
        n_states_per_lagrangian=m,
    )


def main() -> None:
    args = parse_args()

    if args.resume is not None:
        run_dir = args.resume
        if not run_dir.exists():
            sys.exit(f"--resume: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        a = meta["args"]
        r_values = list(a["r_values"])
        n_atoms = a["n_atoms"]
        basis_name = a["basis"]
        n_samples = a["n_samples"]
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
        r_values = list(args.r_values)
        n_atoms = args.n_atoms
        basis_name = args.basis
        n_samples = args.n_samples
        K = args.n_basis_states
        n_reps = args.n_reps
        alpha = args.sre_alpha
        overlap_threshold = args.overlap_threshold
        base_seed = args.seed
        N_R, N_M = len(r_values), len(METHOD_NAMES)
        results = {
            "r_values": np.asarray(r_values, dtype=np.float64),
            "method_names": np.asarray(METHOD_NAMES),
            "e_hf": np.full(N_R, np.nan),
            "e_fci": np.full(N_R, np.nan),
            "e_qubit": np.full(N_R, np.nan),
            "sre": np.full(N_R, np.nan),
            "ritz_energies": np.full((N_R, N_M, n_reps, K), np.nan),
            "basis_sizes": np.full((N_R, N_M, n_reps), -1, dtype=np.int64),
            "completed": np.zeros((N_R, N_M, n_reps), dtype=np.uint8),
        }
        meta = build_metadata(Path(__file__), args)
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint():
        atomic_write_npz(results_path, **results)

    print(
        f"bond_sweep: n_atoms={n_atoms}, basis={basis_name}, "
        f"|R|={len(r_values)}, K={K}, n_reps={n_reps}, n_samples={n_samples}"
    )

    for ri, R in enumerate(r_values):
        if np.isnan(results["e_fci"][ri]):
            mol = linear_h_chain(n_atoms=n_atoms, spacing=R, basis=basis_name)
            sys_ = build(mol)
            results["e_hf"][ri] = sys_.hf_energy
            results["e_fci"][ri] = sys_.fci_energy
            results["e_qubit"][ri] = sys_.ground_energy
            results["sre"][ri] = stabilizer_renyi_entropy(sys_.ground_state, alpha=alpha)
            checkpoint()
        else:
            mol = linear_h_chain(n_atoms=n_atoms, spacing=R, basis=basis_name)
            sys_ = build(mol)
        print(
            f"[R={R:.3f}] E_HF={results['e_hf'][ri]:+.6f}  "
            f"E_FCI={results['e_fci'][ri]:+.6f}  SRE_{alpha:g}={results['sre'][ri]:.4f}"
        )

        for mi, method in enumerate(METHOD_NAMES):
            for rep in range(n_reps):
                if results["completed"][ri, mi, rep]:
                    continue
                seed = base_seed + SEED_OFFSETS[mi] + ri * 10_000 + rep
                result = run_method(method, sys_, n_samples, K, seed, overlap_threshold)
                e_k = ritz_curve(result.basis, sys_.hamiltonian, overlap_threshold, K)
                results["ritz_energies"][ri, mi, rep, :] = e_k
                results["basis_sizes"][ri, mi, rep] = len(result.basis)
                results["completed"][ri, mi, rep] = 1
                checkpoint()
            with np.errstate(invalid="ignore"):
                final = np.nanmin(results["ritz_energies"][ri, mi], axis=-1)
            dE = final - results["e_fci"][ri]
            print(
                f"  {method:>10s}: mean dE_K = {np.nanmean(dE):+.3e}  "
                f"std = {np.nanstd(dE):.2e}  "
                f"|basis|_mean = {np.nanmean(results['basis_sizes'][ri, mi]):.1f}"
            )

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
