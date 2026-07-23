"""Protocols for ground state estimation by subspace expansion."""

from .generator_subspace_sampling import find_ground_state as stab_subspace_groundstate

__all__ = [
    "stab_subspace_groundstate",
]
