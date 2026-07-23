"""Greedy protocol to find `n` unique stabilizer generator subspaces.

Given a symplectic commutation graph
"""

import warnings
from typing import List, Set, Tuple

import numpy as np
import networkx as nx

from stabilizer_sqd.scoring import sample_index
from stabilizer_sqd import symplectic

def subspace_signature(rows: List[int], width: int) -> Tuple[int, ...]:
    """Canonical hashable form: tuple of nonzero RREF rows, sorted.

    Two clique-spanning bases that span the same isotropic subspace produce the
    same signature, enabling dedup across cliques without false positives.
    """
    reduced, rank = symplectic.rref(rows, width)
    nonzero = tuple(sorted(r for r in reduced[:rank] if r != 0))
    return (rank,) + nonzero

def _build_one_subspace(
    comm_graph: nx.Graph,
    n_qubits: int,
    gen: int,
    rng: np.random.Generator,
    temp: float,
) -> List[int]:
    gens: List[int] = [gen]
    H = comm_graph.subgraph(
        b for b in comm_graph.neighbors(gen)
        if symplectic.is_independent(gens, b, n_qubits)
    )

    while len(gens) < n_qubits and H.number_of_nodes() > 0:
        candidates = list(H.nodes)
        weights = np.fromiter(
            (H.nodes[b]["weight"] for b in candidates),
            dtype=float, count=len(candidates),
        )
        chosen = candidates[sample_index(weights, temp, rng)]
        gens.append(chosen)
        H = comm_graph.subgraph(
            b for b in H.neighbors(chosen)
            if b != chosen and symplectic.is_independent(gens, b, n_qubits)
        )
    return gens


def find_n_subspaces(
    comm_graph: nx.Graph,
    n_qubits: int,
    n_subspaces: int,
    rng: np.random.Generator,
    temp: float,
    max_attempts: int,
):
    nodes_by_weight = sorted(
        comm_graph.nodes, key=lambda n: comm_graph.nodes[n]["weight"], reverse=True
    )
    generators = (
        nodes_by_weight if temp <= 0.0
        else list(rng.permutation(nodes_by_weight))
    )

    visited: Set[Tuple[int, ...]] = set()
    res: List[List[int]] = []

    attempts = 0
    for gen in generators:
        if len(res) >= n_subspaces:
            break
        if attempts >= max_attempts:
            warnings.warn(f"Failed to find {n_subspaces} subspaces in {max_attempts} attempts!")
            break
        attempts += 1
        sym_gens = _build_one_subspace(
            comm_graph, n_qubits, gen, rng, temp
        )
        if not sym_gens:
            continue
        sig = subspace_signature(sym_gens, 2 * n_qubits)
        if sig in visited:
            continue
        visited.add(sig)
        res.append(sym_gens)
    return res