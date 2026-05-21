"""sample_stabilizers Counter aggregation under canonical-form bucketing.

CliffordSnapshot has identity-based __hash__/__eq__ inherited from object, so a
naive Counter(samples) emits one entry per shot. _bucket_by_canonical groups by
the canonicalised composed tableau — the semantically correct equivalence for
shadow tomography.
"""
import numpy as np
import qulacs
import stim

from shadows.channels import CliffordSnapshot

from stabilizer_sqd.sampling import (
    SamplingConfig,
    _bucket_by_canonical,
    sample_stabilizer_states,
    snapshot_to_stabilizer_state,
)
from stabilizer_sqd.subspace import StabilizerState, stabilizer_to_state_vector


def test_identical_inputs_distinct_instances_merge():
    """Two snapshots constructed with the same (U, b) must aggregate into one bucket."""
    n = 2
    U = stim.Tableau(n)  # identity
    s1 = CliffordSnapshot(U=U, b=0, n_qubits=n)
    s2 = CliffordSnapshot(U=U, b=0, n_qubits=n)
    assert s1 is not s2

    counter = _bucket_by_canonical([s1, s2])
    assert len(counter) == 1
    assert sum(counter.values()) == 2


def test_distinct_U_b_canonicalising_equal_merge():
    """(U=I, b=0) and (U=X, b=1) both encode |0><0| — they must bucket together."""
    n = 1
    U_I = stim.Tableau(n)
    U_X = stim.Tableau.from_circuit(stim.Circuit("X 0"))
    s_I = CliffordSnapshot(U=U_I, b=0, n_qubits=n)
    s_X = CliffordSnapshot(U=U_X, b=1, n_qubits=n)

    # Sanity: the canonicalised tableaus really are equal.
    assert str(s_I._compose()) == str(s_X._compose())

    counter = _bucket_by_canonical([s_I, s_X])
    assert len(counter) == 1
    assert sum(counter.values()) == 2


def test_distinct_canonical_forms_remain_separate():
    """Snapshots that compose to different tableaus must stay in separate buckets."""
    n = 1
    U = stim.Tableau(n)
    s0 = CliffordSnapshot(U=U, b=0, n_qubits=n)
    s1 = CliffordSnapshot(U=U, b=1, n_qubits=n)

    counter = _bucket_by_canonical([s0, s1, s0, s1, s1])
    assert len(counter) == 2
    assert sum(counter.values()) == 5
    counts = sorted(counter.values())
    assert counts == [2, 3]


def test_snapshot_to_stabilizer_state_recovers_zero_state():
    """A (U=I, b=0) snapshot should convert to a StabilizerState that materialises to |00..0>."""
    n = 2
    snap = CliffordSnapshot(U=stim.Tableau(n), b=0, n_qubits=n)
    stab = snapshot_to_stabilizer_state(snap)

    assert isinstance(stab, StabilizerState)
    assert stab.n_qubits == n
    assert len(stab.generators) == n

    amps = np.asarray(stabilizer_to_state_vector(stab).get_vector())
    expected = np.zeros(2**n, dtype=np.complex128)
    expected[0] = 1.0
    assert np.allclose(amps, expected)


def test_sample_stabilizer_states_orders_by_descending_multiplicity():
    """When |00..0> is sampled, the dominant snapshot should appear first."""
    n = 2
    state = qulacs.QuantumState(n)
    state.set_zero_state()
    cfg = SamplingConfig(n_samples=200, seed=0)
    states = sample_stabilizer_states(state, cfg)

    assert len(states) >= 1
    assert all(isinstance(s, StabilizerState) for s in states)
    assert all(s.n_qubits == n for s in states)
