"""Bell-basis sampling of the characteristic distribution of a quantum state.

Procedure: build |psi> tensor |psi> as an explicit outer product, apply
CNOT(i, n+i) and H(i) for each qubit i in [0, n), then sample a 2n-bit index
from |amplitude|^2 and decode to a length-2n symplectic vector.
"""

from dataclasses import dataclass
from collections import Counter

import numpy as np
import qulacs

from shadows.channels import CliffordChannel, CliffordSnapshot

from .subspace import StabilizerState
from stabilizer_sqd import symplectic


@dataclass(eq=False)
class Weyl(symplectic.Vector):

    def __str__(self) -> str:
        out = []
        for q in range(self.n_qubits):
            x = (self.bits >> q) & 1
            z = (self.bits >> (self.n_qubits + q)) & 1
            out.append("_XZY"[x | (z << 1)])
        return "".join(out)

@dataclass
class SamplingConfig:
    n_samples: int = 10000
    seed: int = 0


def bell_sample(state: qulacs.QuantumState, seed: int, n_samples: int) -> list[Weyl]:

    n = state.get_qubit_count()
    amps = np.asarray(state.get_vector())
    doubled = np.outer(amps, amps.conj()).reshape(-1)

    doubled_state = qulacs.QuantumState(2 * n)
    doubled_state.load(doubled.tolist())

    circuit = qulacs.QuantumCircuit(2 * n)
    for i in range(n):
        circuit.add_CNOT_gate(i, n + i)
    for i in range(n):
        circuit.add_H_gate(i)
    circuit.update_quantum_state(doubled_state)

    samples = doubled_state.sampling(n_samples, seed)
    low_mask = (1 << n) - 1
    return [Weyl(((idx >> n) & low_mask) | ((idx & low_mask) << n), n) for idx in samples]


def sample_characteristic_distribution(
    state: qulacs.QuantumState, config: SamplingConfig
) -> Counter[Weyl]:
    samples = bell_sample(state, config.seed, config.n_samples)
    return Counter(samples)


def bell_difference_sample(state: qulacs.QuantumState, seed: int, n_samples: int) -> list[Weyl]:
    samples = bell_sample(state, seed, 2 * n_samples)
    return [x ^ y for x, y in zip(samples[::2], samples[1::2])]


def sample_weyl_distribution(state: qulacs.QuantumState, config: SamplingConfig) -> Counter[Weyl]:
    samples = bell_difference_sample(state, config.seed, config.n_samples)
    return Counter(samples)


def sample_bitstring(state: qulacs.QuantumState, seed: int, n_samples: int) -> list[int]:
    return state.sampling(n_samples, seed)


def sample_distribution(state: qulacs.QuantumState, config: SamplingConfig) -> Counter[int]:
    samples = sample_bitstring(state, config.seed, config.n_samples)
    return Counter(samples)


def _bucket_by_canonical(snapshots: list[CliffordSnapshot]) -> Counter[CliffordSnapshot]:
    buckets: dict[tuple[bytes, ...], list] = {}
    for snap in snapshots:
        key = tuple(a.tobytes() for a in snap._compose().to_numpy())
        bucket = buckets.get(key)
        if bucket is None:
            buckets[key] = [snap, 1]
        else:
            bucket[1] += 1
    return Counter({snap: count for snap, count in buckets.values()})


def sample_stabilizers(
    state: qulacs.QuantumState, config: SamplingConfig
) -> Counter[CliffordSnapshot]:
    """Run the Clifford shadow channel and bucket shots by canonical tableau.

    CliffordSnapshot uses identity-based __hash__/__eq__, so a naive Counter
    over the raw shot list would emit one entry per shot. _bucket_by_canonical
    is the semantically correct aggregation: shots that compose to the same
    stabilizer state share a bucket, and the count is shot multiplicity.
    """
    n = state.get_qubit_count()
    channel = CliffordChannel(n)
    samples = channel(state, config.n_samples)
    return _bucket_by_canonical(samples)


def snapshot_to_stabilizer_state(snap: CliffordSnapshot) -> StabilizerState:
    """Convert a Clifford shadow snapshot to a StabilizerState via its canonical tableau."""
    return StabilizerState(generators=snap._compose().to_stabilizers(), n_qubits=snap.n_qubits)


def sample_stabilizer_states(
    state: qulacs.QuantumState, config: SamplingConfig
) -> list[StabilizerState]:
    """Top unique snapshots from CliffordChannel, ordered by descending shot multiplicity."""
    counter = sample_stabilizers(state, config)
    return [snapshot_to_stabilizer_state(snap) for snap, _ in counter.most_common()]