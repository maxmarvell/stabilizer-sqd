"""Generator-basis invariance of `make_signed_stabilizer`.

The joint-argmax sign assignment depends only on the Lagrangian L, not on
which generators we picked to span it. The legacy per-generator rule does
not have this property -- the test below documents both.
"""

import numpy as np
import qulacs

from stabilizer_sqd.methods._bell_common import make_signed_stabilizer
from stabilizer_sqd.subspace import stabilizer_to_state_vector


N_QUBITS = 4


def _haar_reference(seed: int) -> qulacs.QuantumState:
    state = qulacs.QuantumState(N_QUBITS)
    state.set_Haar_random_state(seed)
    return state


def _state_overlap(a, b) -> float:
    va = np.asarray(a.get_vector())
    vb = np.asarray(b.get_vector())
    return float(np.abs(np.vdot(va, vb)))


# Lagrangian L on 4 qubits spanned by {Z_0, Z_1, X_2 X_3, Z_2 Z_3}.
# Symplectic encoding: bit q = X on qubit q, bit n+q = Z on qubit q.
_Z0 = 1 << (N_QUBITS + 0)            # 16
_Z1 = 1 << (N_QUBITS + 1)            # 32
_X2X3 = (1 << 2) | (1 << 3)          # 12
_Z2Z3 = (1 << (N_QUBITS + 2)) | (1 << (N_QUBITS + 3))  # 192

_BASIS_A = [_Z0, _Z1, _X2X3, _Z2Z3]
_BASIS_B = [_Z0, _Z0 ^ _Z1, _X2X3, _X2X3 ^ _Z2Z3]


def test_joint_argmax_is_generator_basis_invariant():
    ref = _haar_reference(seed=0)
    sa = make_signed_stabilizer(_BASIS_A, N_QUBITS, ref, sign_mode="joint_argmax")
    sb = make_signed_stabilizer(_BASIS_B, N_QUBITS, ref, sign_mode="joint_argmax")
    psi_a = stabilizer_to_state_vector(sa)
    psi_b = stabilizer_to_state_vector(sb)
    assert np.isclose(_state_overlap(psi_a, psi_b), 1.0, atol=1e-10)


def test_per_generator_is_not_generator_basis_invariant():
    """Documents the bug being fixed: per-generator can give different states
    for different generating sets of the same Lagrangian."""
    ref = _haar_reference(seed=0)
    sa = make_signed_stabilizer(_BASIS_A, N_QUBITS, ref, sign_mode="per_generator")
    sb = make_signed_stabilizer(_BASIS_B, N_QUBITS, ref, sign_mode="per_generator")
    psi_a = stabilizer_to_state_vector(sa)
    psi_b = stabilizer_to_state_vector(sb)
    # For a Haar-random reference these two basis-choices generally produce
    # distinct signed states.
    assert _state_overlap(psi_a, psi_b) < 1.0 - 1e-6


def test_joint_argmax_maximises_reference_overlap():
    """For each of the 2**k sign patterns, the joint_argmax pick should give
    the largest overlap with the reference."""
    ref = _haar_reference(seed=1)
    chosen = make_signed_stabilizer(
        _BASIS_A, N_QUBITS, ref, sign_mode="joint_argmax"
    )
    chosen_overlap = _state_overlap(stabilizer_to_state_vector(chosen), ref)

    # Brute-force over all 2**4 sign patterns by reusing the per-generator
    # interface but with rigged signs via the random_rng path.
    from stabilizer_sqd.methods._bell_common import symplectic_to_pauli
    from stabilizer_sqd.subspace import StabilizerState

    best_overlap = -1.0
    for s in range(1 << len(_BASIS_A)):
        gens = [
            symplectic_to_pauli(sv, N_QUBITS, sign=bool((s >> i) & 1))
            for i, sv in enumerate(_BASIS_A)
        ]
        psi = stabilizer_to_state_vector(StabilizerState(gens, N_QUBITS))
        best_overlap = max(best_overlap, _state_overlap(psi, ref))

    assert np.isclose(chosen_overlap, best_overlap, atol=1e-10)
