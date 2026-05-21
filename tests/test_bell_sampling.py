"""Bell-basis sampling: support, normalization, ordering, determinism."""
import qulacs

from stabilizer_sqd import sampling
from stabilizer_sqd.sampling import Weyl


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
    cfg = sampling.SamplingConfig(n_samples=400, seed=0)
    out = sampling.sample_characteristic_distribution(state, cfg)
    n = 2
    for weyl in out:
        assert (weyl.bits & ((1 << n) - 1)) == 0


def test_plus_state_yields_only_i_or_x_type():
    """For |+>^n, every Pauli with non-zero z is forbidden."""
    state = _plus_state(2)
    cfg = sampling.SamplingConfig(n_samples=400, seed=1)
    out = sampling.sample_characteristic_distribution(state, cfg)
    n = 2
    for weyl in out:
        assert (weyl.bits >> n) == 0


def test_bell_state_yields_only_ii_xx_zz_yy():
    state = _bell_state()
    cfg = sampling.SamplingConfig(n_samples=600, seed=2)
    out = sampling.sample_characteristic_distribution(state, cfg)
    allowed = {Weyl(0b0000, 2), Weyl(0b0011, 2), Weyl(0b1100, 2), Weyl(0b1111, 2)}
    for weyl in out:
        assert weyl in allowed


def test_counts_sum_to_n_samples_and_positive():
    state = _zero_state(2)
    n_samples = 300
    cfg = sampling.SamplingConfig(n_samples=n_samples, seed=3)
    out = sampling.sample_characteristic_distribution(state, cfg)
    assert all(c > 0 for c in out.values())
    assert sum(out.values()) == n_samples


def test_seeds_reproduce():
    state = _bell_state()
    cfg = sampling.SamplingConfig(n_samples=200, seed=42)
    a = sampling.sample_characteristic_distribution(state, cfg)
    b = sampling.sample_characteristic_distribution(state, cfg)
    assert a == b
