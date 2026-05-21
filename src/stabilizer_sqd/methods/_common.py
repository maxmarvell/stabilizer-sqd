"""Shared Result dataclass and GEP-tail helper used by every method."""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import qulacs

from ..subspace import OnAddition, StabilizerState, build_S_and_H, solve_gep


@dataclass
class Result:
    ground_energy: float
    coefficients: np.ndarray
    basis: List[StabilizerState]


def _solve(
    basis: List[StabilizerState],
    hamiltonian: qulacs.Observable,
    overlap_threshold: float,
    on_basis_state: Optional[OnAddition] = None,
) -> Result:
    if not basis:
        raise RuntimeError("find_ground_state: failed to construct any basis state")
    S, H = build_S_and_H(basis, hamiltonian, on_add=on_basis_state)
    gep = solve_gep(H, S, overlap_threshold)
    return Result(gep.ground_energy, gep.coefficients, basis)
