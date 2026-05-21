"""Bitstring baseline: top-k computational-basis bitstrings as the basis."""

from dataclasses import dataclass
from typing import Optional

import qulacs

from ..sampling import SamplingConfig, sample_distribution
from ..subspace import OnAddition, bitstring_to_stabilizer
from ._common import Result, _solve


@dataclass
class BitstringConfig:
    n_qubits: int
    n_samples: int = 10000
    n_basis_states: int = 10
    seed: int = 0
    overlap_threshold: float = 1e-8


def find_ground_state_bitstring(
    hamiltonian: qulacs.Observable,
    reference_state: qulacs.QuantumState,
    config: BitstringConfig,
    *,
    on_basis_state: Optional[OnAddition] = None,
) -> Result:
    """Sample computational-basis bitstrings, take top-k, build Z-stabilizer states, GEP-solve."""
    smpl = SamplingConfig(n_samples=config.n_samples, seed=config.seed)
    samples = sample_distribution(reference_state, smpl)
    top = samples.most_common(config.n_basis_states)
    basis = [bitstring_to_stabilizer(bits, config.n_qubits) for bits, _ in top]
    return _solve(basis, hamiltonian, config.overlap_threshold, on_basis_state)
