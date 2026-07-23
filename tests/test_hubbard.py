"""Hubbard chain builder: exact energies and sector pinning."""
import numpy as np
import pytest

from stabilizer_sqd import observables
from stabilizer_sqd.hubbard import build_hubbard_chain


@pytest.mark.parametrize("u", [0.0, 2.0, 4.0, 8.0])
def test_two_site_half_filling_analytic(u):
    # Half-filled 2-site Hubbard singlet: E0 = U/2 - sqrt((U/2)^2 + 4 t^2).
    t = 1.0
    sys_ = build_hubbard_chain(2, u=u, t=t)
    expected = u / 2.0 - np.sqrt((u / 2.0) ** 2 + 4.0 * t**2)
    assert np.isclose(sys_.ground_energy, expected, atol=1e-10)


def test_four_site_free_fermions():
    # U=0 open chain, half filling: E = 2 sum of the two lowest single-particle
    # energies -2t cos(k pi / 5) = -2 sqrt(5) t.
    sys_ = build_hubbard_chain(4, u=0.0, t=1.0)
    assert np.isclose(sys_.ground_energy, -2.0 * np.sqrt(5.0), atol=1e-10)


def test_ground_state_matches_energy_and_sector():
    sys_ = build_hubbard_chain(4, u=4.0, t=1.0)
    # qulacs observable expectation on the loaded state reproduces the eigenvalue
    e = sys_.hamiltonian.get_expectation_value(sys_.ground_state)
    assert np.isclose(float(np.real(e)), sys_.ground_energy, atol=1e-9)
    # sharp N = n_sites, Sz = 0
    n = sys_.n_qubits
    n_diag = observables.zmask_diagonal(observables.number_operator(n), n)
    sz_diag = observables.zmask_diagonal(observables.sz_operator(n), n)
    mean_n, var_n = observables.state_moments(sys_.ground_state, n_diag)
    mean_sz, var_sz = observables.state_moments(sys_.ground_state, sz_diag)
    assert np.isclose(mean_n, 4.0, atol=1e-10)
    assert np.isclose(var_n, 0.0, atol=1e-10)
    assert np.isclose(mean_sz, 0.0, atol=1e-10)
    assert np.isclose(var_sz, 0.0, atol=1e-10)


def test_doped_sector():
    sys_ = build_hubbard_chain(4, u=4.0, n_electrons=2, two_sz=0)
    n = sys_.n_qubits
    n_diag = observables.zmask_diagonal(observables.number_operator(n), n)
    mean_n, var_n = observables.state_moments(sys_.ground_state, n_diag)
    assert np.isclose(mean_n, 2.0, atol=1e-10)
    assert np.isclose(var_n, 0.0, atol=1e-10)
