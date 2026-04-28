"""Bell-basis sampling: support, normalization, ordering, determinism."""
import numpy as np
import qulacs

from stabilizer_sqd import bell_sampling
from stabilizer_sqd.types import Weyl


def _zero_state(n: int) -> qulacs.QuantumState:
    s = qulacs.QuantumState(n)
    s.set_zero_state()
    return s


def _plus_state(n: int) -> qulacs.QuantumState:
    s = qulacs.QuantumState(n)
    s.set_zero_state()
    c = qulacs.QuantumCircuit(n)
    for i in range(n):
        c.add_H_gate(i)
    c.update_quantum_state(s)
    return s


def _bell_state() -> qulacs.QuantumState:
    s = qulacs.QuantumState(2)
    s.set_zero_state()
    c = qulacs.QuantumCircuit(2)
    c.add_H_gate(0)
    c.add_CNOT_gate(0, 1)
    c.update_quantum_state(s)
    return s


def test_zero_state_yields_only_z_type():
    """For |0..0>, every Pauli with non-zero x is symmetry-forbidden."""
    state = _zero_state(2)
    cfg = bell_sampling.SamplingConfig(n_samples=400, seed=0)
    out = bell_sampling.sample_characteristic_distribution(state, cfg)
    # Z-type means the x part is zero, i.e. low n bits == 0.
    n = 2
    for ww in out:
        assert (ww.op.bits & ((1 << n) - 1)) == 0


def test_plus_state_yields_only_i_or_x_type():
    """For |+>^n, every Pauli with non-zero z is forbidden."""
    state = _plus_state(2)
    cfg = bell_sampling.SamplingConfig(n_samples=400, seed=1)
    out = bell_sampling.sample_characteristic_distribution(state, cfg)
    n = 2
    for ww in out:
        assert (ww.op.bits >> n) == 0


def test_bell_state_yields_only_ii_xx_zz_yy():
    state = _bell_state()
    cfg = bell_sampling.SamplingConfig(n_samples=600, seed=2)
    out = bell_sampling.sample_characteristic_distribution(state, cfg)
    allowed = {Weyl(0b0000, 2), Weyl(0b0011, 2), Weyl(0b1100, 2), Weyl(0b1111, 2)}
    for ww in out:
        assert ww.op in allowed


def test_weights_sum_to_one_and_nonneg():
    state = _zero_state(2)
    cfg = bell_sampling.SamplingConfig(n_samples=300, seed=3)
    out = bell_sampling.sample_characteristic_distribution(state, cfg)
    total = sum(ww.weight for ww in out)
    assert all(ww.weight >= 0 for ww in out)
    assert np.isclose(total, 1.0)


def test_sorted_descending():
    state = _bell_state()
    cfg = bell_sampling.SamplingConfig(n_samples=300, seed=4)
    out = bell_sampling.sample_characteristic_distribution(state, cfg)
    weights = [ww.weight for ww in out]
    assert weights == sorted(weights, reverse=True)


def test_seeds_reproduce():
    state = _bell_state()
    cfg = bell_sampling.SamplingConfig(n_samples=200, seed=42)
    a = bell_sampling.sample_characteristic_distribution(state, cfg)
    b = bell_sampling.sample_characteristic_distribution(state, cfg)
    assert [str(ww.op) for ww in a] == [str(ww.op) for ww in b]
    assert [ww.weight for ww in a] == [ww.weight for ww in b]
