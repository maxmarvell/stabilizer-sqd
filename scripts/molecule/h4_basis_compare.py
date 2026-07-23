"""Greedy Bell SQD: MO basis vs Löwdin-AO basis on linear H4, with magic.

Builds the H4 chain in two orbital bases (canonical RHF MO and symmetric Löwdin
AO), runs the greedy Bell sampling protocol on each at two `n_states_per_lagrangian`
settings, harvests the Ritz curve E_k on the leading-k basis states, and records
the order-α stabilizer Rényi entropy of each ground state. SRE is the canonical
proxy for "how stabilizer-state-friendly" the target is, so we save M_2 and M_3
alongside the ΔE_k convergence for the companion plot.

Output: data/molecule/h4_basis_compare/run_NNNN/results.npz + metadata.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import qulacs

from scilib.io import (
    atomic_write_json,
    atomic_write_npz,
    build_metadata,
    next_run_dir,
    utc_now,
)
from stabilizer_sqd import StabilizerState, find_ground_state_bell_greedy
from stabilizer_sqd.magic import stabilizer_renyi_entropy
from stabilizer_sqd.molecule import (
    MolecularSystem,
    build,
    build_lowdin,
    linear_h_chain,
)
from stabilizer_sqd.subspace import build_S_and_H, solve_gep


DEFAULT_OUTPUT_DIR = Path("data/molecule/h4_basis_compare")
DEFAULT_BOND_LENGTH = 0.73
DEFAULT_N_HYDROGEN = 4
DEFAULT_N_SAMPLES = 5000
DEFAULT_N_BASIS_STATES = 12
DEFAULT_SEED = 0
DEFAULT_OVERLAP_THRESHOLD = 1e-8
DEFAULT_SRE_ALPHAS = (2.0, 3.0)

# Two greedy variants: one state per Lagrangian vs many states per Lagrangian.
# "K" here means "= n_basis_states" — collapsed to a single Lagrangian.
_BASIS_LABELS = ("MO", "Lowdin")  # ASCII for npz; rendered as "Löwdin" in plot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--n-hydrogen", type=int, default=DEFAULT_N_HYDROGEN)
    p.add_argument("--bond-length", type=float, default=DEFAULT_BOND_LENGTH)
    p.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    p.add_argument("--n-basis-states", type=int, default=DEFAULT_N_BASIS_STATES)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--overlap-threshold", type=float, default=DEFAULT_OVERLAP_THRESHOLD)
    p.add_argument(
        "--sre-alphas",
        type=float,
        nargs="+",
        default=list(DEFAULT_SRE_ALPHAS),
        help="Stabilizer-Rényi entropy orders to compute (α=1 not supported).",
    )
    return p.parse_args()


def _ritz_curve(
    basis: List[StabilizerState],
    hamiltonian: qulacs.Observable,
    overlap_threshold: float,
) -> np.ndarray:
    K = len(basis)
    e_k = np.full(K, np.nan, dtype=np.float64)
    if K == 0:
        return e_k
    S, H = build_S_and_H(basis, hamiltonian, on_add=None)
    for k in range(1, K + 1):
        try:
            gep = solve_gep(H[:k, :k], S[:k, :k], overlap_threshold)
            e_k[k - 1] = gep.ground_energy
        except RuntimeError:
            e_k[k - 1] = np.nan
    return e_k


def _run_greedy(sys: MolecularSystem, m: int, K: int, n_samples: int, seed: int,
                overlap_threshold: float):
    return find_ground_state_bell_greedy(
        sys.hamiltonian,
        sys.ground_state,
        n_qubits=sys.n_qubits,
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
        n_hydrogen = a["n_hydrogen"]
        bond_length = a["bond_length"]
        n_samples = a["n_samples"]
        K = a["n_basis_states"]
        seed = a["seed"]
        overlap_threshold = a["overlap_threshold"]
        sre_alphas = list(a["sre_alphas"])
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        print(f"[resume] {run_dir}")
    else:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        n_hydrogen = args.n_hydrogen
        bond_length = args.bond_length
        n_samples = args.n_samples
        K = args.n_basis_states
        seed = args.seed
        overlap_threshold = args.overlap_threshold
        sre_alphas = list(args.sre_alphas)

        m_values = np.array([1, K], dtype=np.int64)
        results = {
            "basis_labels": np.array(_BASIS_LABELS),
            "m_values": m_values,
            "basis_sizes": np.arange(1, K + 1, dtype=np.int64),
            "ritz_curves": np.full((len(_BASIS_LABELS), len(m_values), K), np.nan),
            "final_energies": np.full((len(_BASIS_LABELS), len(m_values)), np.nan),
            "final_basis_size": np.full((len(_BASIS_LABELS), len(m_values)), np.nan),
            "hf_energies": np.full(len(_BASIS_LABELS), np.nan),
            "ground_energies": np.full(len(_BASIS_LABELS), np.nan),
            "fci_energies": np.full(len(_BASIS_LABELS), np.nan),
            "nuclear_repulsion": np.full(1, np.nan),
            "n_qubits": np.full(1, -1, dtype=np.int64),
            "n_electrons": np.full(1, -1, dtype=np.int64),
            "sre_alphas": np.asarray(sre_alphas, dtype=np.float64),
            "sre_values": np.full((len(_BASIS_LABELS), len(sre_alphas)), np.nan),
            "e_exact": np.full(1, np.nan),
        }
        meta = build_metadata(
            Path(__file__),
            args,
            n_hydrogen=n_hydrogen,
            bond_length=bond_length,
        )
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint() -> None:
        atomic_write_npz(results_path, **results)

    mol = linear_h_chain(n_atoms=n_hydrogen, spacing=bond_length)
    print(
        f"system: {mol.description}  (K={K}, n_samples={n_samples}, "
        f"seed={seed}, overlap_threshold={overlap_threshold})"
    )

    # Build each system, harvest SRE + scalars.
    systems = {}
    for b_idx, (label, builder) in enumerate(
        zip(_BASIS_LABELS, (build, build_lowdin))
    ):
        sys_x = builder(mol, run_fci=True)
        systems[label] = sys_x

        results["hf_energies"][b_idx] = sys_x.hf_energy
        results["ground_energies"][b_idx] = sys_x.ground_energy
        results["fci_energies"][b_idx] = sys_x.fci_energy
        results["nuclear_repulsion"][0] = sys_x.nuclear_repulsion
        results["n_qubits"][0] = sys_x.n_qubits
        results["n_electrons"][0] = sys_x.n_electrons

        # Magic: skip if already populated (resume).
        if np.all(np.isnan(results["sre_values"][b_idx])):
            for a_idx, alpha in enumerate(sre_alphas):
                m_alpha = stabilizer_renyi_entropy(sys_x.ground_state, alpha=alpha)
                results["sre_values"][b_idx, a_idx] = m_alpha
                print(f"  [{label}] M_{alpha:g}(|GS>) = {m_alpha:+.5f}")
            checkpoint()
        print(
            f"  [{label}] E_HF={sys_x.hf_energy:+.6f}  "
            f"E_GS={sys_x.ground_energy:+.6f}"
        )

    # FCI is basis-invariant; record one number for plot convenience.
    results["e_exact"][0] = float(
        np.nanmin(results["ground_energies"])  # robust to round-off
    )
    fci_gap = abs(
        results["ground_energies"][0] - results["ground_energies"][1]
    )
    print(f"|E_GS(MO) - E_GS(Lowdin)| = {fci_gap:.2e}")

    # Greedy Bell sweep.
    m_values = results["m_values"].tolist()
    for b_idx, label in enumerate(_BASIS_LABELS):
        for m_idx, m in enumerate(m_values):
            if not np.isnan(results["final_energies"][b_idx, m_idx]):
                print(f"  greedy[{label}, m={m}] already done, skipping")
                continue
            res = _run_greedy(
                systems[label], m, K, n_samples, seed, overlap_threshold
            )
            ek = _ritz_curve(res.basis, systems[label].hamiltonian, overlap_threshold)
            results["ritz_curves"][b_idx, m_idx, : len(ek)] = ek
            results["final_energies"][b_idx, m_idx] = res.ground_energy
            results["final_basis_size"][b_idx, m_idx] = len(res.basis)
            checkpoint()
            print(
                f"  greedy[{label:>6}, m={m:>2}]  "
                f"E={res.ground_energy:+.8f}  "
                f"ΔE={res.ground_energy - results['e_exact'][0]:+.2e}  "
                f"|basis|={len(res.basis)}"
            )

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
