"""S, H, and GEP solver."""
import numpy as np
import qulacs

from stabilizer_sqd import conversions, subspace


def test_self_overlap_is_one():
    stab = conversions.bitstring_to_stabilizer(0, 2)
    S = subspace.compute_overlap_matrix([stab])
    assert np.isclose(S[0, 0].real, 1.0)


def test_orthogonal_bitstrings_diagonal():
    s00 = conversions.bitstring_to_stabilizer(0b00, 2)
    s11 = conversions.bitstring_to_stabilizer(0b11, 2)
    S = subspace.compute_overlap_matrix([s00, s11])
    assert np.allclose(S, np.eye(2))


def test_overlap_matrix_hermitian():
    states = [conversions.bitstring_to_stabilizer(b, 2) for b in (0b00, 0b01, 0b10)]
    S = subspace.compute_overlap_matrix(states)
    assert np.allclose(S, S.conj().T)


def test_h_matrix_for_z_hamiltonian_diagonal():
    H = qulacs.Observable(1)
    H.add_operator(1.0, "Z 0")
    s0 = conversions.bitstring_to_stabilizer(0, 1)
    s1 = conversions.bitstring_to_stabilizer(1, 1)
    Hm = subspace.compute_hamiltonian_matrix([s0, s1], H)
    assert np.isclose(Hm[0, 0].real, 1.0)
    assert np.isclose(Hm[1, 1].real, -1.0)
    assert np.isclose(abs(Hm[0, 1]), 0.0)


def test_gep_with_identity_overlap_recovers_eigenvalues():
    H = np.diag([3.0, -2.0, 1.0]).astype(np.complex128)
    S = np.eye(3, dtype=np.complex128)
    res = subspace.solve_gep(H, S)
    assert np.isclose(res.ground_energy, -2.0)


def test_gep_2x2_known():
    H = np.array([[1.0, 0.5], [0.5, -1.0]], dtype=np.complex128)
    S = np.eye(2, dtype=np.complex128)
    res = subspace.solve_gep(H, S)
    # Eigenvalues are 0 +- sqrt(1 + 0.25) shifted by 0; solve by hand:
    # lambda = (1 + -1)/2 +- sqrt(((1-(-1))/2)^2 + 0.25) = 0 +- sqrt(1.25)
    assert np.isclose(res.ground_energy, -np.sqrt(1.25))


def test_build_S_and_H_matches_separate_calls():
    states = [conversions.bitstring_to_stabilizer(b, 2) for b in (0b00, 0b01)]
    H = qulacs.Observable(2)
    H.add_operator(1.0, "Z 0")
    H.add_operator(0.5, "X 1")
    S_sep = subspace.compute_overlap_matrix(states)
    H_sep = subspace.compute_hamiltonian_matrix(states, H)
    S_pair, H_pair = subspace.build_S_and_H(states, H)
    assert np.allclose(S_sep, S_pair)
    assert np.allclose(H_sep, H_pair)
