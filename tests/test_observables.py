"""N/Sz Z-mask observables: tableau moments vs dense diagonals, known states."""
import numpy as np
import stim

from stabilizer_sqd import observables
from stabilizer_sqd.subspace import (
    StabilizerState,
    bitstring_to_stabilizer,
    stabilizer_to_state_vector,
)


def _stab_from_strings(gens: list[str], n_qubits: int) -> StabilizerState:
    return StabilizerState([stim.PauliString(g) for g in gens], n_qubits)


def test_number_operator_diagonal_is_popcount():
    n = 4
    diag = observables.zmask_diagonal(observables.number_operator(n), n)
    expected = np.array([bin(b).count("1") for b in range(1 << n)], dtype=float)
    assert np.allclose(diag, expected)


def test_sz_operator_diagonal():
    n = 4
    diag = observables.zmask_diagonal(observables.sz_operator(n), n)
    # qubit 0, 2 = alpha (+1/2 each when occupied); qubit 1, 3 = beta (-1/2).
    expected = np.array(
        [
            0.5 * (((b >> 0) & 1) + ((b >> 2) & 1) - ((b >> 1) & 1) - ((b >> 3) & 1))
            for b in range(1 << n)
        ]
    )
    assert np.allclose(diag, expected)


def test_hf_determinant_sharp_n_and_sz():
    # |1111 0000...> on 8 qubits: 2 alpha + 2 beta electrons.
    n = 8
    stab = bitstring_to_stabilizer(0b00001111, n)
    n_op = observables.number_operator(n)
    sz_op = observables.sz_operator(n)
    mean_n, var_n = observables.stabilizer_moments(stab, n_op)
    mean_sz, var_sz = observables.stabilizer_moments(stab, sz_op)
    assert np.isclose(mean_n, 4.0)
    assert np.isclose(var_n, 0.0)
    assert np.isclose(mean_sz, 0.0)
    assert np.isclose(var_sz, 0.0)


def test_ghz_number_variance():
    # (|0000> + |1111>)/sqrt(2): N in {0, 4} equiprobable -> mean 2, var 4.
    n = 4
    stab = _stab_from_strings(["XXXX", "ZZ__", "_ZZ_", "__ZZ"], n)
    mean, var = observables.stabilizer_moments(stab, observables.number_operator(n))
    assert np.isclose(mean, 2.0)
    assert np.isclose(var, 4.0)
    # Both branches have 1 alpha + 1 beta doubled or nothing: Sz = 0 sharp.
    mean_sz, var_sz = observables.stabilizer_moments(stab, observables.sz_operator(n))
    assert np.isclose(mean_sz, 0.0)
    assert np.isclose(var_sz, 0.0)


def test_singlet_pair_sz_variance():
    # (|01> + |10>)/sqrt(2): N = 1 sharp; Sz = -/+ 1/2 -> mean 0, var 1/4.
    n = 2
    stab = _stab_from_strings(["XX", "-ZZ"], n)
    mean_n, var_n = observables.stabilizer_moments(stab, observables.number_operator(n))
    mean_sz, var_sz = observables.stabilizer_moments(stab, observables.sz_operator(n))
    assert np.isclose(mean_n, 1.0)
    assert np.isclose(var_n, 0.0)
    assert np.isclose(mean_sz, 0.0)
    assert np.isclose(var_sz, 0.25)


def test_tableau_matches_statevector_on_random_stabilizers():
    n = 6
    n_op = observables.number_operator(n)
    sz_op = observables.sz_operator(n)
    n_diag = observables.zmask_diagonal(n_op, n)
    sz_diag = observables.zmask_diagonal(sz_op, n)
    for _ in range(20):
        tab = stim.Tableau.random(n)
        gens = [tab.z_output(i) for i in range(n)]
        stab = StabilizerState(gens, n)
        vec = stabilizer_to_state_vector(stab)
        for op, diag in ((n_op, n_diag), (sz_op, sz_diag)):
            m_tab, v_tab = observables.stabilizer_moments(stab, op)
            m_sv, v_sv = observables.state_moments(vec, diag)
            assert np.isclose(m_tab, m_sv, atol=1e-10)
            assert np.isclose(v_tab, v_sv, atol=1e-10)


def test_ansatz_moments_two_determinants():
    # |Psi> = (|0011> + |1100>)/sqrt(2) built from two determinant basis states:
    # N = 2 sharp; Sz = 0 sharp (each determinant has 1 alpha + 1 beta).
    n = 4
    basis = [bitstring_to_stabilizer(0b0011, n), bitstring_to_stabilizer(0b1100, n)]
    coeffs = np.array([1.0, 1.0], dtype=np.complex128)
    n_diag = observables.zmask_diagonal(observables.number_operator(n), n)
    sz_diag = observables.zmask_diagonal(observables.sz_operator(n), n)
    mean_n, var_n = observables.ansatz_moments(basis, coeffs, n_diag)
    mean_sz, var_sz = observables.ansatz_moments(basis, coeffs, sz_diag)
    assert np.isclose(mean_n, 2.0)
    assert np.isclose(var_n, 0.0)
    assert np.isclose(mean_sz, 0.0)
    assert np.isclose(var_sz, 0.0)


def test_zmask_product_squares_number_operator():
    # <N^2> on |1111...> (all n occupied) must be n^2 exactly.
    n = 5
    n_op = observables.number_operator(n)
    n_sq = observables.zmask_product(n_op, n_op)
    stab = bitstring_to_stabilizer((1 << n) - 1, n)
    tab_mean, tab_var = observables.stabilizer_moments(stab, n_op)
    assert np.isclose(tab_mean, n)
    assert np.isclose(tab_var, 0.0)
    diag_sq = observables.zmask_diagonal(n_sq, n)
    expected = np.array([bin(b).count("1") ** 2 for b in range(1 << n)], dtype=float)
    assert np.allclose(diag_sq, expected)
