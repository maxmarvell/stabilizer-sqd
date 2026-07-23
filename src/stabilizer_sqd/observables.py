"""Symmetry observables (particle number N, spin projection Sz) for stabilizer bases.

Under Jordan-Wigner with n_i = (1 - Z_i)/2 and interleaved spin-orbital ordering
(qubit 2p = alpha spatial p, qubit 2p+1 = beta — matching molecule.py), both N
and Sz are real linear combinations of Z-strings. Operators are stored as
{z_mask: coeff}: bit i of the mask set means Z on qubit i (little-endian
throughout, matching qulacs/stim). Z-strings mutually commute and square to
identity, so products reduce to mask XOR with no phase bookkeeping — squaring
an operator stays inside the representation, which is what makes variances easy.

Two evaluation paths:

* ``stabilizer_moments`` — exact per-stabilizer-state mean and variance read
  off the stim tableau (every Pauli expectation on a stabilizer state is 0 or
  +/-1). No 2^n statevector is ever built.
* ``zmask_diagonal`` + ``state_moments``/``ansatz_moments`` — dense diagonal
  arrays for arbitrary statevectors, e.g. the GEP ground-state ansatz
  |Psi> = sum_i c_i |s_i>. All Z-mask operators are diagonal in the
  computational basis, so moments are weighted sums over |psi_b|^2.
"""

from collections import defaultdict
from typing import Dict, Sequence, Union

import numpy as np
import qulacs
import stim

from .magic import _parity_u64
from .subspace import StabilizerState, stabilizer_to_state_vector

ZMaskOp = Dict[int, float]


def number_operator(n_qubits: int) -> ZMaskOp:
    """N = sum_i n_i = n/2 - (1/2) sum_i Z_i."""
    op: ZMaskOp = {0: n_qubits / 2.0}
    for i in range(n_qubits):
        op[1 << i] = -0.5
    return op


def sz_operator(n_qubits: int) -> ZMaskOp:
    """Sz = (1/2) sum_p (n_{2p} - n_{2p+1}) = (1/4) sum_p (Z_{2p+1} - Z_{2p})."""
    if n_qubits % 2:
        raise ValueError("interleaved spin-orbital ordering requires even n_qubits")
    op: ZMaskOp = {}
    for p in range(n_qubits // 2):
        op[1 << (2 * p)] = -0.25
        op[1 << (2 * p + 1)] = 0.25
    return op


def zmask_product(a: ZMaskOp, b: ZMaskOp) -> ZMaskOp:
    out: defaultdict = defaultdict(float)
    for ma, ca in a.items():
        for mb, cb in b.items():
            out[ma ^ mb] += ca * cb
    return {m: c for m, c in out.items() if c != 0.0}


def _z_pauli(mask: int, n_qubits: int) -> stim.PauliString:
    return stim.PauliString(
        "".join("Z" if (mask >> q) & 1 else "_" for q in range(n_qubits))
    )


def stabilizer_moments(stab: StabilizerState, op: ZMaskOp) -> tuple[float, float]:
    """Exact (mean, variance) of a Z-mask operator on a stabilizer state.

    Each Z-string expectation is +/-1 if the string is in the (signed)
    stabilizer group and 0 otherwise; stim reads this off the tableau, so the
    cost is O(|op|^2) Pauli lookups with no statevector.
    """
    tab = stim.Tableau.from_stabilizers(
        list(stab.generators),
        allow_redundant=True,
        allow_underconstrained=True,
    )
    sim = stim.TableauSimulator()
    sim.do_tableau(tab, list(range(stab.n_qubits)))

    def expect(o: ZMaskOp) -> float:
        total = 0.0
        for mask, coeff in o.items():
            if mask == 0:
                total += coeff
            else:
                total += coeff * sim.peek_observable_expectation(
                    _z_pauli(mask, stab.n_qubits)
                )
        return total

    mean = expect(op)
    var = expect(zmask_product(op, op)) - mean * mean
    return mean, max(var, 0.0)


def zmask_diagonal(op: ZMaskOp, n_qubits: int) -> np.ndarray:
    """d[b] = <b|O|b> over all 2^n computational basis indices (little-endian)."""
    b = np.arange(1 << n_qubits, dtype=np.uint64)
    d = np.zeros(b.shape[0], dtype=np.float64)
    for mask, coeff in op.items():
        d += coeff * (1.0 - 2.0 * _parity_u64(b & np.uint64(mask)))
    return d


def state_moments(
    state: Union[np.ndarray, qulacs.QuantumState], diag: np.ndarray
) -> tuple[float, float]:
    """(mean, variance) of a diagonal operator on an arbitrary statevector."""
    psi = (
        np.asarray(state.get_vector())
        if isinstance(state, qulacs.QuantumState)
        else np.asarray(state)
    )
    p = psi.real**2 + psi.imag**2
    norm = float(p.sum())
    if norm <= 0.0:
        raise ValueError("state_moments: zero-norm state")
    mean = float((diag * p).sum() / norm)
    second = float((diag * diag * p).sum() / norm)
    return mean, max(second - mean * mean, 0.0)


def ansatz_moments(
    basis: Sequence[StabilizerState], coefficients: np.ndarray, diag: np.ndarray
) -> tuple[float, float]:
    """(mean, variance) of a diagonal operator in |Psi> = sum_i c_i |s_i>.

    The GEP coefficients need not be normalized; state_moments normalizes.
    """
    if len(basis) == 0:
        raise ValueError("ansatz_moments: empty basis")
    psi = np.zeros(1 << basis[0].n_qubits, dtype=np.complex128)
    for c, st in zip(coefficients, basis):
        psi += c * np.asarray(stabilizer_to_state_vector(st).get_vector())
    return state_moments(psi, diag)
