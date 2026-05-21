"""Sanity that stim, qulacs, and the package itself import and basic ops work."""
import numpy as np
import qulacs
import stim


def test_stim_circuit_metadata():
    c = stim.Circuit("H 0\nCNOT 0 1")
    assert c.num_qubits == 2


def test_qulacs_state_basics():
    s = qulacs.QuantumState(2)
    assert s.get_qubit_count() == 2
    assert len(s.get_vector()) == 4


def test_int_xor_is_gf2_addition():
    assert (0b1010 ^ 0b0110) == 0b1100


def test_package_imports():
    from stabilizer_sqd import (  # noqa: F401
        BitstringConfig,
        CliffordConfig,
        Weyl,
        find_ground_state_bell_clique,
        find_ground_state_bell_greedy,
        find_ground_state_bitstring,
        find_ground_state_clifford,
    )
    assert Weyl(0, 2).bits == 0
