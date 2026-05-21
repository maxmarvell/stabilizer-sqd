"""Overlap matrix S, Hamiltonian matrix H, and regularized GEP solver.

State vectors are materialised once and shared between the S and H builders
(the C++ version computed them twice).
"""

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np
import qulacs
import scipy.linalg
import stim

from .scoring import schur_residual


@dataclass
class StabilizerState:
    generators: List[stim.PauliString]
    n_qubits: int


def bitstring_to_stabilizer(bits: int, n_qubits: int) -> StabilizerState:
    """|b> stabilized by {(-1)^{b_i} Z_i}. Little-endian: bit i <-> qubit i."""
    gens = []
    for i in range(n_qubits):
        chars = ["_"] * n_qubits
        chars[i] = "Z"
        sign = "-" if (bits >> i) & 1 else "+"
        gens.append(stim.PauliString(sign + "".join(chars)))
    return StabilizerState(gens, n_qubits)


def stabilizer_to_state_vector(stab: StabilizerState) -> qulacs.QuantumState:
    """Build the Qulacs QuantumState |psi> stabilized by the generators.

    stim.Tableau.from_stabilizers returns the Clifford T mapping Z_i -> g_i.
    Applying T to |0..0> gives a state stabilized by the input generators.
    """
    tab = stim.Tableau.from_stabilizers(
        list(stab.generators),
        allow_redundant=True,
        allow_underconstrained=True,
    )
    sim = stim.TableauSimulator()
    sim.do_tableau(tab, list(range(stab.n_qubits)))
    amps = np.asarray(sim.state_vector(endian="little"), dtype=np.complex128)
    state = qulacs.QuantumState(stab.n_qubits)
    state.load(amps.tolist())
    return state


@dataclass
class GEPResult:
    ground_energy: float
    coefficients: np.ndarray  # shape (k,), complex


@dataclass
class AdditionDiagnostic:
    """Per-state record emitted as the basis is grown one state at a time.

    schur_residual is eta_k = <psi_k|psi_k> - s^dagger S_{k-1}^+ s, the squared
    norm of the component of |psi_k> orthogonal to the span of {|psi_0>, ...,
    |psi_{k-1}>}. For normalized states eta_k in [0, 1]: 1 means orthogonal,
    0 means redundant.
    """

    index: int
    overlap_column: np.ndarray       # s_i = <psi_i|psi_k> for i < index, shape (index,)
    schur_residual: float
    cumulative_log_volume: float     # sum_{j<=k} log eta_j  ==  log det S_{k+1}
    min_eigenvalue: float            # smallest eigenvalue of S_{k+1}


OnAddition = Callable[[AdditionDiagnostic, "StabilizerState"], None]


def compute_overlap_matrix(states: List[StabilizerState]) -> np.ndarray:
    """k x k Hermitian overlap matrix S_ij = <psi_i|psi_j>."""
    return _build_matrices(states, hamiltonian=None)[0]


def compute_hamiltonian_matrix(
    states: List[StabilizerState], hamiltonian: qulacs.Observable
) -> np.ndarray:
    """k x k Hermitian H_ij = <psi_i|H|psi_j> via Qulacs's transition amplitude."""
    return _build_matrices(states, hamiltonian=hamiltonian)[1]


def build_S_and_H(
    states: List[StabilizerState],
    hamiltonian: qulacs.Observable,
    on_add: Optional[OnAddition] = None,
    schur_threshold: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Build both matrices in one pass, materialising state vectors once.

    If on_add is provided, it is invoked once per basis state (in list order)
    with an AdditionDiagnostic and the StabilizerState that was just added.
    """
    return _build_matrices(
        states, hamiltonian=hamiltonian, on_add=on_add, schur_threshold=schur_threshold
    )


def _build_matrices(
    states: List[StabilizerState],
    hamiltonian: qulacs.Observable | None,
    on_add: Optional[OnAddition] = None,
    schur_threshold: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray | None]:
    k = len(states)
    qs_list: List[qulacs.QuantumState] = []
    vecs: List[np.ndarray] = []
    S = np.zeros((k, k), dtype=np.complex128)
    H = np.zeros((k, k), dtype=np.complex128) if hamiltonian is not None else None
    log_volume = 0.0

    for j, st in enumerate(states):
        qs = stabilizer_to_state_vector(st)
        v = np.asarray(qs.get_vector())

        s_col = np.array([np.vdot(vecs[i], v) for i in range(j)], dtype=np.complex128)
        S[:j, j] = s_col
        S[j, :j] = s_col.conj()
        S[j, j] = np.vdot(v, v)

        if H is not None:
            for i in range(j):
                h_ij = hamiltonian.get_transition_amplitude(qs_list[i], qs)
                H[i, j] = h_ij
                H[j, i] = np.conj(h_ij)
            H[j, j] = hamiltonian.get_transition_amplitude(qs, qs)

        qs_list.append(qs)
        vecs.append(v)

        if on_add is not None:
            eta = schur_residual(
                S[:j, :j], s_col, float(np.real(S[j, j])), schur_threshold
            )
            log_volume += float(np.log(max(eta, 1e-300)))
            min_eig = float(scipy.linalg.eigvalsh(S[: j + 1, : j + 1])[0])
            on_add(
                AdditionDiagnostic(
                    index=j,
                    overlap_column=s_col,
                    schur_residual=eta,
                    cumulative_log_volume=log_volume,
                    min_eigenvalue=min_eig,
                ),
                st,
            )

    return S, H


def solve_gep(H: np.ndarray, S: np.ndarray, threshold: float = 1e-8) -> GEPResult:
    """Canonical-orthogonalization solver for H c = E S c.

    1. Diagonalise S (ascending eigenvalues).
    2. Drop directions with s_i < threshold; build X = v_i / sqrt(s_i).
    3. H_eff = X^dagger H X, diagonalise, return lowest.
    """
    s_evals, s_evecs = scipy.linalg.eigh(S)
    keep = s_evals >= threshold
    if not keep.any():
        raise RuntimeError("solve_gep: every overlap eigenvalue below threshold")
    X = s_evecs[:, keep] / np.sqrt(s_evals[keep])
    H_eff = X.conj().T @ H @ X
    h_evals, h_evecs = scipy.linalg.eigh(H_eff)
    return GEPResult(float(h_evals[0]), X @ h_evecs[:, 0])
