"""TFIM Hamiltonian and Lanczos ground state."""
import numpy as np

from stabilizer_sqd import tfim


def test_term_count_open_chain():
    # n-1 ZZ terms + n X terms.
    H = tfim.build_hamiltonian(4, J=1.0, h=1.0)
    assert H.get_term_count() == 3 + 4


def test_term_count_periodic():
    H = tfim.build_hamiltonian(4, J=1.0, h=1.0, periodic=True)
    assert H.get_term_count() == 4 + 4


def test_j_zero_pure_field_energy():
    # H = -h sum X_i has E0 = -h*n.
    n, h = 4, 1.5
    H = tfim.build_hamiltonian(n, J=0.0, h=h)
    gs = tfim.ground_state(H, n, iter_count=200, seed=0)
    assert np.isclose(gs.energy, -h * n, atol=1e-6)


def test_lanczos_state_normalized():
    H = tfim.build_hamiltonian(4, 1.0, 1.0)
    gs = tfim.ground_state(H, 4, iter_count=200, seed=0)
    assert np.isclose(gs.state.get_squared_norm(), 1.0, atol=1e-10)


def test_lanczos_energy_negative_for_n4():
    H = tfim.build_hamiltonian(4, 1.0, 1.0)
    gs = tfim.ground_state(H, 4, iter_count=300, seed=0)
    assert gs.energy < 0
