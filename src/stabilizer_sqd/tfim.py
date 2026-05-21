"""1D Transverse Field Ising Model: Hamiltonian and Lanczos ground state.

H = -J sum_i Z_i Z_{i+1} - h sum_i X_i; periodic adds the Z_{n-1} Z_0 term.
"""

from dataclasses import dataclass

import qulacs


def build_hamiltonian(
    n_qubits: int, J: float, h: float, periodic: bool = False
) -> qulacs.Observable:
    H = qulacs.Observable(n_qubits)
    for i in range(n_qubits - 1):
        H.add_operator(-J, f"Z {i} Z {i + 1}")
    if periodic and n_qubits > 2:
        H.add_operator(-J, f"Z {n_qubits - 1} Z 0")
    for i in range(n_qubits):
        H.add_operator(-h, f"X {i}")
    return H


@dataclass
class GroundState:
    energy: float
    state: qulacs.QuantumState


def ground_state(
    H: qulacs.Observable, n_qubits: int, iter_count: int = 200, seed: int = 0
) -> GroundState:
    """Lanczos ground state via Qulacs."""
    state = qulacs.QuantumState(n_qubits)
    state.set_Haar_random_state(seed)
    ev = H.solve_ground_state_eigenvalue_by_lanczos_method(state, iter_count)
    norm2 = state.get_squared_norm()
    if norm2 <= 0:
        raise RuntimeError("ground_state: Lanczos returned a zero-norm state")
    state.normalize(norm2)
    return GroundState(float(ev.real), state)
