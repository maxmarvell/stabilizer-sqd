"""Computational-basis sampling: the standard SQD baseline."""
from dataclasses import dataclass
from typing import List

import numpy as np
import qulacs


@dataclass
class SamplingConfig:
    n_samples: int = 10000
    seed: int = 0


@dataclass
class WeightedBitstring:
    bits: int
    weight: float


def sample_distribution(
    state: qulacs.QuantumState, config: SamplingConfig
) -> List[WeightedBitstring]:
    """Sample p(k) = |<k|psi>|^2; dedup; return sorted by descending weight."""
    amps = np.asarray(state.get_vector())
    probs = np.abs(amps) ** 2
    probs = probs / probs.sum()

    rng = np.random.default_rng(config.seed)
    samples = rng.choice(len(probs), size=config.n_samples, p=probs)

    counts: dict[int, int] = {}
    for s in samples:
        b = int(s)
        counts[b] = counts.get(b, 0) + 1
    norm = float(config.n_samples)
    items = [WeightedBitstring(b, c / norm) for b, c in counts.items()]
    items.sort(key=lambda x: x.weight, reverse=True)
    return items
