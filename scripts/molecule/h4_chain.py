"""Stabilizer-SQD vs bitstring SQD on a linear H_n chain.

Builds the STO-3G H_n chain via PySCF, Jordan-Wigner maps it to a qubit
Hamiltonian, takes the exact ground state of that qubit Hamiltonian as the
reference (equivalent to FCI in this basis), then runs three SQD variants:

  - bell_greedy with n_states_per_lagrangian = 1   (one state per Lagrangian)
  - bell_greedy with n_states_per_lagrangian = K   (many states per Lagrangian)
  - bitstring                                       (many states inside L_Z)

For each we compute the Ritz curve E_k on the leading k basis states — the
variational ground energy in the k-dimensional subspace, monotonically
non-increasing in k.
"""

from typing import List

import numpy as np
import qulacs

from stabilizer_sqd import (
    BitstringConfig,
    StabilizerState,
    find_ground_state_bell_greedy,
    find_ground_state_bitstring,
)
from stabilizer_sqd.molecule import build, linear_h_chain
from stabilizer_sqd.subspace import build_S_and_H, solve_gep


BOND_LENGTH = 0.73
N_SAMPLES = 5000
N_BASIS_STATES = 10
SEED = 0
OVERLAP_THRESHOLD = 1e-8
N_HYDROGEN = 4
N_STATES_PER_LAGRANGIAN_MULTI = N_BASIS_STATES


def ritz_curve(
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


def main() -> None:
    mol = linear_h_chain(n_atoms=N_HYDROGEN, spacing=BOND_LENGTH)
    sys = build(mol)

    print(f"system: {mol.description}")
    print(f"  n_qubits     = {sys.n_qubits}")
    print(f"  n_electrons  = {sys.n_electrons}")
    print(f"  E_nuc        = {sys.nuclear_repulsion:+.8f}")
    print(f"  E_HF         = {sys.hf_energy:+.8f}")
    print(f"  E_FCI (pyscf)= {sys.fci_energy:+.8f}")
    print(f"  E_GS  (qubit)= {sys.ground_energy:+.8f}")
    print()

    bg1 = find_ground_state_bell_greedy(
        sys.hamiltonian,
        sys.ground_state,
        n_qubits=sys.n_qubits,
        n_samples=N_SAMPLES,
        max_basis_states=N_BASIS_STATES,
        seed=SEED,
        threshold=OVERLAP_THRESHOLD,
        n_states_per_lagrangian=1,
    )
    bgM = find_ground_state_bell_greedy(
        sys.hamiltonian,
        sys.ground_state,
        n_qubits=sys.n_qubits,
        n_samples=N_SAMPLES,
        max_basis_states=N_BASIS_STATES,
        seed=SEED,
        threshold=OVERLAP_THRESHOLD,
        n_states_per_lagrangian=N_STATES_PER_LAGRANGIAN_MULTI,
    )
    bs = find_ground_state_bitstring(
        sys.hamiltonian,
        sys.ground_state,
        BitstringConfig(
            n_qubits=sys.n_qubits,
            n_samples=N_SAMPLES,
            n_basis_states=N_BASIS_STATES,
            seed=SEED,
            overlap_threshold=OVERLAP_THRESHOLD,
        ),
    )

    e_bg1 = ritz_curve(bg1.basis, sys.hamiltonian, OVERLAP_THRESHOLD)
    e_bgM = ritz_curve(bgM.basis, sys.hamiltonian, OVERLAP_THRESHOLD)
    e_bs = ritz_curve(bs.basis, sys.hamiltonian, OVERLAP_THRESHOLD)
    e_exact = sys.ground_energy

    print(f"final E_bg (m=1)       = {bg1.ground_energy:+.8f}  (|basis|={len(bg1.basis)})")
    print(f"final E_bg (m={N_STATES_PER_LAGRANGIAN_MULTI:>2d})      = {bgM.ground_energy:+.8f}  (|basis|={len(bgM.basis)})")
    print(f"final E_bitstring      = {bs.ground_energy:+.8f}  (|basis|={len(bs.basis)})")
    print(f"      E_exact          = {e_exact:+.8f}")
    print()

    K = max(len(e_bg1), len(e_bgM), len(e_bs))
    print("Ritz curve E_k on leading-k basis states (ΔE = E_k - E_exact):")
    print(
        f"  {'k':>3}  "
        f"{'ΔE_bg(m=1)':>12}  "
        f"{'ΔE_bg(m=K)':>12}  "
        f"{'ΔE_bitstring':>14}"
    )
    for k in range(K):
        def fmt(arr):
            if k < len(arr) and not np.isnan(arr[k]):
                return f"{arr[k] - e_exact:+.4e}"
            return "       —    "
        print(f"  {k + 1:>3d}  {fmt(e_bg1):>12}  {fmt(e_bgM):>12}  {fmt(e_bs):>14}")


if __name__ == "__main__":
    main()
