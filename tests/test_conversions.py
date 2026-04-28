"""PauliString <-> symplectic round-trips and stabilizer materialisation."""
import numpy as np
import stim

from stabilizer_sqd import conversions


def test_pauli_to_symplectic_layout_x0_z1_y2_i3():
    p = stim.PauliString("+X_ZY")  # q0=X, q1=I, q2=Z, q3=Y; len 4
    # Wait — stim's string is left-to-right qubit 0..n-1, so "X_ZY" -> q0=X, q1=_, q2=Z, q3=Y.
    bits = conversions.pauli_to_symplectic(p)
    n = 4
    # x bits: q0(X)=1, q3(Y)=1 -> x mask = 0b1001
    # z bits: q2(Z)=1, q3(Y)=1 -> z mask = 0b1100
    expected = 0b1001 | (0b1100 << n)
    assert bits == expected


def test_pauli_symplectic_round_trip():
    p = stim.PauliString("+XZYI")
    bits = conversions.pauli_to_symplectic(p)
    p2 = conversions.symplectic_to_pauli(bits, len(p))
    # Compare strings (sign defaults to +).
    assert str(p2) == str(p)


def test_symplectic_to_pauli_respects_negative_sign():
    bits = 0b01 | (0b10 << 1)  # n=1: x=1, z=1 -> Y
    p = conversions.symplectic_to_pauli(bits, 1, sign=True)
    assert str(p) == "-Y"


def test_identity_maps_to_zero():
    p = stim.PauliString(4)  # all identity, length 4
    assert conversions.pauli_to_symplectic(p) == 0


def test_bitstring_to_stabilizer_zero_state():
    # |00> stabilized by +Z_0, +Z_1
    stab = conversions.bitstring_to_stabilizer(0b00, 2)
    assert len(stab.generators) == 2
    state = conversions.stabilizer_to_state_vector(stab)
    amps = np.asarray(state.get_vector())
    assert np.isclose(amps[0], 1.0)
    assert np.allclose(amps[1:], 0.0)


def test_bitstring_to_stabilizer_three_state():
    # |11> stabilized by -Z_0, -Z_1
    stab = conversions.bitstring_to_stabilizer(0b11, 2)
    state = conversions.stabilizer_to_state_vector(stab)
    amps = np.asarray(state.get_vector())
    assert np.isclose(abs(amps[3]), 1.0)
    assert np.allclose(amps[:3], 0.0)


def test_pauli_to_qulacs_string_xzy_with_identity():
    p = stim.PauliString("+XZY_")
    assert conversions.pauli_to_qulacs_string(p) == "X 0 Z 1 Y 2"


def test_pauli_to_qulacs_string_identity_is_empty():
    p = stim.PauliString(3)
    assert conversions.pauli_to_qulacs_string(p) == ""
