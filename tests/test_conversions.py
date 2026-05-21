"""PauliString helpers and stabilizer materialisation."""
import numpy as np
import stim

from stabilizer_sqd import subspace
from stabilizer_sqd.methods._bell_common import pauli_to_qulacs_string, symplectic_to_pauli


def test_symplectic_to_pauli_respects_negative_sign():
    bits = 0b1 | (0b1 << 1)  # n=1, layout [x_0 | z_0]: x=1, z=1 -> Y
    p = symplectic_to_pauli(bits, 1, sign=True)
    assert str(p) == "-Y"


def test_bitstring_to_stabilizer_zero_state():
    # |00> stabilized by +Z_0, +Z_1
    stab = subspace.bitstring_to_stabilizer(0b00, 2)
    assert len(stab.generators) == 2
    state = subspace.stabilizer_to_state_vector(stab)
    amps = np.asarray(state.get_vector())
    assert np.isclose(amps[0], 1.0)
    assert np.allclose(amps[1:], 0.0)


def test_bitstring_to_stabilizer_three_state():
    # |11> stabilized by -Z_0, -Z_1
    stab = subspace.bitstring_to_stabilizer(0b11, 2)
    state = subspace.stabilizer_to_state_vector(stab)
    amps = np.asarray(state.get_vector())
    assert np.isclose(abs(amps[3]), 1.0)
    assert np.allclose(amps[:3], 0.0)


def test_pauli_to_qulacs_string_xzy_with_identity():
    p = stim.PauliString("+XZY_")
    assert pauli_to_qulacs_string(p) == "X 0 Z 1 Y 2"


def test_pauli_to_qulacs_string_identity_is_empty():
    p = stim.PauliString(3)
    assert pauli_to_qulacs_string(p) == ""
