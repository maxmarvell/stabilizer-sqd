"""Overlap matrix S, Hamiltonian matrix H, and regularized GEP solver.

State vectors are materialised once and shared between the S and H builders
(the C++ version computed them twice).
"""
from dataclasses import dataclass
from typing import List

import numpy as np
import qulacs
import scipy.linalg

from . import conversions
from .types import StabilizerState


@dataclass
class GEPResult:
    ground_energy: float
    coefficients: np.ndarray  # shape (k,), complex


def _materialise(states: List[StabilizerState]) -> List[qulacs.QuantumState]:
    return [conversions.stabilizer_to_state_vector(s) for s in states]


def compute_overlap_matrix(states: List[StabilizerState]) -> np.ndarray:
    """k x k Hermitian overlap matrix S_ij = <psi_i|psi_j>."""
    return _build_matrices(states, hamiltonian=None)[0]


def compute_hamiltonian_matrix(
    states: List[StabilizerState], hamiltonian: qulacs.Observable
) -> np.ndarray:
    """k x k Hermitian H_ij = <psi_i|H|psi_j> via Qulacs's transition amplitude."""
    return _build_matrices(states, hamiltonian=hamiltonian)[1]


def build_S_and_H(
    states: List[StabilizerState], hamiltonian: qulacs.Observable
) -> tuple[np.ndarray, np.ndarray]:
    """Build both matrices in one pass, materialising state vectors once."""
    return _build_matrices(states, hamiltonian=hamiltonian)


def _build_matrices(
    states: List[StabilizerState], hamiltonian: qulacs.Observable | None
) -> tuple[np.ndarray, np.ndarray | None]:
    qs_list = _materialise(states)
    vecs = [np.asarray(qs.get_vector()) for qs in qs_list]
    k = len(qs_list)
    S = np.empty((k, k), dtype=np.complex128)
    H = np.empty((k, k), dtype=np.complex128) if hamiltonian is not None else None
    for i in range(k):
        S[i, i] = np.vdot(vecs[i], vecs[i])
        if H is not None:
            H[i, i] = hamiltonian.get_transition_amplitude(qs_list[i], qs_list[i])
        for j in range(i + 1, k):
            s_ij = np.vdot(vecs[i], vecs[j])
            S[i, j] = s_ij
            S[j, i] = np.conj(s_ij)
            if H is not None:
                h_ij = hamiltonian.get_transition_amplitude(qs_list[i], qs_list[j])
                H[i, j] = h_ij
                H[j, i] = np.conj(h_ij)
    return S, H


def solve_gep(
    H: np.ndarray, S: np.ndarray, threshold: float = 1e-8
) -> GEPResult:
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
