"""Fermi-Hubbard chains as qulacs.Observable + exact sector ground state.

openfermion's fermi_hubbard builds the FermionOperator with interleaved spin
ordering (mode 2p = up/alpha on site p, mode 2p+1 = down/beta — the same
convention as molecule.py and observables.py), Jordan-Wigner gives the qubit
Hamiltonian, and the exact ground state is found by dense diagonalization of
the (N, Sz) sector block of the sparse operator. Pinning the sector directly
fixes the filling exactly at any U/t, with no chemical-potential tuning.

H = -t sum_{<ij>,s} (c^dag_{i,s} c_{j,s} + h.c.) + U sum_i n_{i,up} n_{i,down}
"""

from dataclasses import dataclass

import numpy as np
import qulacs

import openfermion as of

from .molecule import _be_to_le, _qubit_operator_to_qulacs


@dataclass
class HubbardSystem:
    n_sites: int
    n_qubits: int
    hamiltonian: qulacs.Observable
    ground_energy: float
    ground_state: qulacs.QuantumState
    n_electrons: int
    two_sz: int
    t: float
    u: float


def _sector_indices(n_qubits: int, n_electrons: int, two_sz: int) -> np.ndarray:
    """Fock-space indices of the (N, 2Sz) sector in openfermion's big-endian
    convention (qubit q <-> bit n_qubits-1-q of the basis index)."""
    alpha_mask = 0
    for q in range(0, n_qubits, 2):
        alpha_mask |= 1 << (n_qubits - 1 - q)
    idx = [
        j
        for j in range(1 << n_qubits)
        if bin(j).count("1") == n_electrons
        and 2 * bin(j & alpha_mask).count("1") - n_electrons == two_sz
    ]
    if not idx:
        raise ValueError(
            f"empty sector: n_electrons={n_electrons}, 2Sz={two_sz} on {n_qubits} qubits"
        )
    return np.asarray(idx, dtype=np.intp)


def build_hubbard_chain(
    n_sites: int,
    u: float,
    t: float = 1.0,
    periodic: bool = False,
    n_electrons: int | None = None,
    two_sz: int = 0,
) -> HubbardSystem:
    """1D Fermi-Hubbard chain; default half filling (n_electrons = n_sites), Sz = 0."""
    if n_electrons is None:
        n_electrons = n_sites
    if (n_electrons + two_sz) % 2:
        raise ValueError(f"n_electrons={n_electrons} and 2Sz={two_sz} have mixed parity")

    fermion_op = of.fermi_hubbard(
        n_sites, 1, tunneling=t, coulomb=u, periodic=periodic
    )
    qubit_op = of.jordan_wigner(fermion_op)
    n_qubits = 2 * n_sites
    obs = _qubit_operator_to_qulacs(qubit_op, n_qubits)

    H_sparse = of.get_sparse_operator(qubit_op, n_qubits=n_qubits).tocsr()
    sector = _sector_indices(n_qubits, n_electrons, two_sz)
    H_block = H_sparse[sector, :][:, sector].toarray()
    eigvals, eigvecs = np.linalg.eigh(H_block)
    energy = float(eigvals[0])

    psi_full = np.zeros(1 << n_qubits, dtype=np.complex128)
    psi_full[sector] = eigvecs[:, 0]
    psi = _be_to_le(psi_full, n_qubits)

    state = qulacs.QuantumState(n_qubits)
    state.load(psi)
    state.normalize(state.get_squared_norm())

    return HubbardSystem(
        n_sites=n_sites,
        n_qubits=n_qubits,
        hamiltonian=obs,
        ground_energy=energy,
        ground_state=state,
        n_electrons=n_electrons,
        two_sz=two_sz,
        t=t,
        u=u,
    )
