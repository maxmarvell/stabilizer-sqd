"""SQD vs traditional CI baselines (HF, MP2, CISD, CCSD, CCSD(T), FCI).

Locates each method on the same energy axis at a single (molecule, R) so the
SQD variants are comparable against established selected-CI baselines.

For each R in --r-values, runs:
  HF, MP2, CISD, CCSD, CCSD(T) via PySCF; FCI via PySCF / qubit-diag.
  bitstring, bg(m=1), bg(m=K) SQD at fixed K, averaged over n_reps seeds.

results.npz fields:
  r_values         (N_R,)
  e_hf, e_mp2, e_cisd, e_ccsd, e_ccsdt, e_fci          (N_R,)
  e_qubit_fci      (N_R,)                              # eigsh of JW H
  sre              (N_R,)
  e_bitstring      (N_R, n_reps)
  e_bg_m1          (N_R, n_reps)
  e_bg_mK          (N_R, n_reps)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pyscf import cc, ci, gto, mp, scf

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


DEFAULT_OUTPUT_DIR = Path("data/molecule/ci_baselines")
DEFAULT_R_VALUES = [0.7, 1.1, 1.5, 2.0]
DEFAULT_N_ATOMS = 4
DEFAULT_BASIS = "sto-3g"
DEFAULT_N_SAMPLES = 5000
DEFAULT_N_BASIS_STATES = 16
DEFAULT_N_REPS = 5
DEFAULT_SRE_ALPHA = 2.0
DEFAULT_OVERLAP_THRESHOLD = 1e-8
DEFAULT_SEED = 0

BS_OFFSET = 8_000_000
BG_M1_OFFSET = 9_000_000
BG_MK_OFFSET = 10_000_000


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


def pyscf_baselines(n_atoms: int, R: float, basis: str) -> dict[str, float]:
    geom = "; ".join(f"H 0 0 {i * R}" for i in range(n_atoms))
    mol = gto.M(atom=geom, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    mp2 = mp.MP2(mf).run()
    cisd = ci.CISD(mf).run()
    ccsd_obj = cc.CCSD(mf).run()
    e_ccsdt = ccsd_obj.e_tot + ccsd_obj.ccsd_t()
    return {
        "e_hf": float(mf.e_tot),
        "e_mp2": float(mp2.e_tot),
        "e_cisd": float(cisd.e_tot),
        "e_ccsd": float(ccsd_obj.e_tot),
        "e_ccsdt": float(e_ccsdt),
    }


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
        N_R = len(r_values)
        results = {
            "r_values": np.asarray(r_values, dtype=np.float64),
            "e_hf": np.full(N_R, np.nan),
            "e_mp2": np.full(N_R, np.nan),
            "e_cisd": np.full(N_R, np.nan),
            "e_ccsd": np.full(N_R, np.nan),
            "e_ccsdt": np.full(N_R, np.nan),
            "e_fci": np.full(N_R, np.nan),
            "e_qubit_fci": np.full(N_R, np.nan),
            "sre": np.full(N_R, np.nan),
            "e_bitstring": np.full((N_R, n_reps), np.nan),
            "e_bg_m1": np.full((N_R, n_reps), np.nan),
            "e_bg_mK": np.full((N_R, n_reps), np.nan),
        }
        meta = build_metadata(Path(__file__), args)
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint():
        atomic_write_npz(results_path, **results)

    print(f"ci_baselines: n_atoms={n_atoms}, basis={basis_name}, K={K}, n_reps={n_reps}")

    for ri, R in enumerate(r_values):
        mol = linear_h_chain(n_atoms=n_atoms, spacing=R, basis=basis_name)
        sys_ = build(mol)
        if np.isnan(results["e_fci"][ri]):
            base = pyscf_baselines(n_atoms, R, basis_name)
            results["e_hf"][ri] = base["e_hf"]
            results["e_mp2"][ri] = base["e_mp2"]
            results["e_cisd"][ri] = base["e_cisd"]
            results["e_ccsd"][ri] = base["e_ccsd"]
            results["e_ccsdt"][ri] = base["e_ccsdt"]
            results["e_fci"][ri] = sys_.fci_energy
            results["e_qubit_fci"][ri] = sys_.ground_energy
            results["sre"][ri] = stabilizer_renyi_entropy(sys_.ground_state, alpha=alpha)
            checkpoint()
        print(
            f"[R={R:.3f}] HF={results['e_hf'][ri]:+.6f}  "
            f"MP2={results['e_mp2'][ri]:+.6f}  CISD={results['e_cisd'][ri]:+.6f}  "
            f"CCSD={results['e_ccsd'][ri]:+.6f}  CCSD(T)={results['e_ccsdt'][ri]:+.6f}  "
            f"FCI={results['e_fci'][ri]:+.6f}  SRE_{alpha:g}={results['sre'][ri]:.3f}"
        )

        for rep in range(n_reps):
            if np.isnan(results["e_bitstring"][ri, rep]):
                seed = base_seed + BS_OFFSET + ri * 10_000 + rep
                bs = find_ground_state_bitstring(
                    sys_.hamiltonian,
                    sys_.ground_state,
                    BitstringConfig(
                        n_qubits=sys_.n_qubits,
                        n_samples=n_samples,
                        n_basis_states=K,
                        seed=seed,
                        overlap_threshold=overlap_threshold,
                    ),
                )
                results["e_bitstring"][ri, rep] = bs.ground_energy
            if np.isnan(results["e_bg_m1"][ri, rep]):
                seed = base_seed + BG_M1_OFFSET + ri * 10_000 + rep
                bg1 = find_ground_state_bell_greedy(
                    sys_.hamiltonian,
                    sys_.ground_state,
                    n_qubits=sys_.n_qubits,
                    n_samples=n_samples,
                    max_basis_states=K,
                    seed=seed,
                    threshold=overlap_threshold,
                    n_states_per_lagrangian=1,
                )
                results["e_bg_m1"][ri, rep] = bg1.ground_energy
            if np.isnan(results["e_bg_mK"][ri, rep]):
                seed = base_seed + BG_MK_OFFSET + ri * 10_000 + rep
                bgK = find_ground_state_bell_greedy(
                    sys_.hamiltonian,
                    sys_.ground_state,
                    n_qubits=sys_.n_qubits,
                    n_samples=n_samples,
                    max_basis_states=K,
                    seed=seed,
                    threshold=overlap_threshold,
                    n_states_per_lagrangian=K,
                )
                results["e_bg_mK"][ri, rep] = bgK.ground_energy
            checkpoint()
        print(
            f"    bitstring={np.nanmean(results['e_bitstring'][ri]):+.6f}  "
            f"bg(m=1)={np.nanmean(results['e_bg_m1'][ri]):+.6f}  "
            f"bg(m=K)={np.nanmean(results['e_bg_mK'][ri]):+.6f}"
        )

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
