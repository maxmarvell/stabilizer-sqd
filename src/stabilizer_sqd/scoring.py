"""Candidate ranking primitives for adaptive basis growth.

Three concerns live here:

1. Temperature-softmax sampling from a weight vector or Counter, with the
   T -> 0 limit collapsing to argmax (consumed by bell_greedy and clifford).
2. Regularised projection of a candidate onto the span of an existing basis,
   yielding both the linear coefficients alpha = S^+ s and the Schur residual
   eta = <phi|phi> - s^dagger alpha (used as an orthogonality diagnostic and
   as a guard against parallel candidates).
3. The Davidson / Epstein-Nesbet energy-lowering score that fuses (2) with
   the Hamiltonian coupling between the current Ritz vector and the
   orthogonalised candidate, giving a single ranking with units of energy.
"""

from collections import Counter
from typing import Hashable, TypeVar

import numpy as np
import scipy.linalg

_K = TypeVar("_K", bound=Hashable)


def sample_index(weights: np.ndarray, T: float, rng: np.random.Generator) -> int:
    """Argmax (T == 0) or temperature-softmax index sample over `weights`.

    Works in log-space so small T does not overflow. Weights must be
    non-negative; zeros are handled (their log is -inf, which exp drops to 0).
    """
    weights = np.asarray(weights, dtype=float)
    if weights.size == 0:
        raise ValueError("sample_index: empty weights")
    if T <= 0.0:
        return int(np.argmax(weights))
    with np.errstate(divide="ignore"):
        logw = np.log(weights) / T
    logw -= logw.max()
    p = np.exp(logw)
    p /= p.sum()
    return int(rng.choice(len(weights), p=p))


def sample_from_counter(counter: Counter[_K], T: float, rng: np.random.Generator) -> _K:
    """Argmax / temperature-softmax pick from a Counter, treating counts as weights."""
    items = list(counter.keys())
    weights = np.fromiter(counter.values(), dtype=float, count=len(items))
    return items[sample_index(weights, T, rng)]


def project_onto_span(
    s_col: np.ndarray, S_prev: np.ndarray, threshold: float
) -> tuple[np.ndarray, float]:
    """Regularised pseudo-solve alpha = S_prev^+ s_col.

    Returns (alpha, quad) where quad = s_col^dagger alpha = s_col^dagger S_prev^+ s_col.
    Modes with S_prev eigenvalue below `threshold` are dropped (canonical
    orthogonalisation), so this is well-defined even when S_prev is rank
    deficient. For an empty S_prev returns (empty, 0.0).
    """
    if S_prev.size == 0:
        return np.zeros(0, dtype=np.complex128), 0.0
    w, U = scipy.linalg.eigh(S_prev)
    keep = w >= threshold
    if not keep.any():
        return np.zeros(S_prev.shape[0], dtype=np.complex128), 0.0
    Uk = U[:, keep]
    proj = Uk.conj().T @ s_col
    alpha = Uk @ (proj / w[keep])
    quad = float(np.real(np.vdot(s_col, alpha)))
    return alpha, quad


def schur_residual(
    S_prev: np.ndarray, s_col: np.ndarray, s_kk: float, threshold: float
) -> float:
    """eta = s_kk - s_col^dagger S_prev^+ s_col, the squared norm of the
    component of the new state orthogonal to span(S_prev). 0 = redundant,
    s_kk = fully orthogonal."""
    _, quad = project_onto_span(s_col, S_prev, threshold)
    return float(s_kk - quad)


def davidson_score(
    s_col: np.ndarray,
    h_col: np.ndarray,
    s_phi: float,
    h_phi: complex,
    S: np.ndarray,
    H: np.ndarray,
    c: np.ndarray,
    E0: float,
    threshold: float,
    *,
    exact_2x2: bool = True,
) -> float:
    """Energy-lowering score for adding |phi> to the current basis.

    Inputs describe the candidate against the existing k-state basis:
      s_col[i] = <psi_i|phi>,  h_col[i] = <psi_i|H|phi>,
      s_phi    = <phi|phi>,    h_phi    = <phi|H|phi>,
      S, H     = existing k x k overlap and Hamiltonian matrices,
      c, E0    = current Ritz pair (H c = E0 S c).

    Computes alpha = S^+ s_col, then
        eta    = s_phi - s_col^dagger alpha           (Schur residual)
        E_perp = (h_phi - <h_col, alpha> - <alpha, h_col>
                  + alpha^dagger H alpha) / eta        (<phi_perp|H|phi_perp>)
        M      = (<c, h_col> - E0 * <c, s_col>) / sqrt(eta)   (<psi_curr|H|phi_perp>)

    By default returns the exact 2x2 lowering E0 - lambda_min from the
    block-diagonalisation in (psi_curr, phi_perp), which behaves correctly in
    all regimes including E_perp < E0. With exact_2x2=False returns the
    Epstein-Nesbet PT2 form |M|^2 / (E_perp - E0) (only valid when E_perp > E0).

    Returns 0.0 if the candidate is parallel to the span (eta <= threshold).
    """
    if s_col.size == 0:
        raise ValueError("davidson_score: empty basis (k=0); no Ritz vector defined")

    alpha, quad = project_onto_span(s_col, S, threshold)
    eta = float(s_phi - quad)
    if eta <= threshold:
        return 0.0

    E_perp_num = (
        h_phi
        - np.vdot(h_col, alpha)
        - np.vdot(alpha, h_col)
        + np.vdot(alpha, H @ alpha)
    )
    E_perp = float(np.real(E_perp_num) / eta)

    M = (np.vdot(c, h_col) - E0 * np.vdot(c, s_col)) / np.sqrt(eta)
    M2 = float(np.real(M * np.conj(M)))

    if exact_2x2:
        half_gap = 0.5 * (E0 - E_perp)
        return half_gap + float(np.sqrt(half_gap * half_gap + M2))

    gap = E_perp - E0
    if gap <= 0.0:
        return float("inf")
    return M2 / gap
