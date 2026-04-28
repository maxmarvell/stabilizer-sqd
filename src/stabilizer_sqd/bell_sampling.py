"""Bell-basis sampling of the characteristic distribution of a quantum state.

Procedure: build |psi> tensor |psi> as an explicit outer product, apply
CNOT(i, n+i) and H(i) for each qubit i in [0, n), then sample a 2n-bit index
from |amplitude|^2 and decode to a length-2n symplectic vector.
"""
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import qulacs

from .types import Weyl, WeightedWeyl


@dataclass
class SamplingConfig:
    n_samples: int = 10000
    seed: int = 0


def single_bell_sample(state: qulacs.QuantumState, rng: np.random.Generator) -> Weyl:
    """One Bell measurement on |psi> tensor |psi>; returns a length-2n Weyl."""
    n = state.get_qubit_count()
    amps = np.asarray(state.get_vector())
    doubled = np.outer(amps, amps).reshape(-1)

    doubled_state = qulacs.QuantumState(2 * n)
    doubled_state.load(doubled)

    circuit = qulacs.QuantumCircuit(2 * n)
    for i in range(n):
        circuit.add_CNOT_gate(i, n + i)
    for i in range(n):
        circuit.add_H_gate(i)
    circuit.update_quantum_state(doubled_state)

    final_amps = np.asarray(doubled_state.get_vector())
    probs = np.abs(final_amps) ** 2
    probs = probs / probs.sum()
    idx = int(rng.choice(len(probs), p=probs))

    # idx layout (little-endian after CNOT+H): low n bits = z, next n bits = x.
    bits = 0
    for i in range(n):
        if (idx >> (n + i)) & 1:
            bits |= 1 << i           # x_i
        if (idx >> i) & 1:
            bits |= 1 << (n + i)     # z_i
    return Weyl(bits, n)


def sample_characteristic_distribution(
    state: qulacs.QuantumState, config: SamplingConfig
) -> List[WeightedWeyl]:
    """Repeated single Bell samples; returns unique Weyls sorted by descending weight."""
    rng = np.random.default_rng(config.seed)
    counts: Dict[Weyl, int] = {}
    for _ in range(config.n_samples):
        w = single_bell_sample(state, rng)
        counts[w] = counts.get(w, 0) + 1
    norm = float(config.n_samples)
    items = [WeightedWeyl(op, c / norm) for op, c in counts.items()]
    items.sort(key=lambda x: x.weight, reverse=True)
    return items
