"""Bell-clique: full Bron-Kerbosch enumeration on the commutation graph.

Each clique's symplectic vectors are RREF-reduced to a canonical generator
basis; the resulting subspaces are deduped by signature and ranked by total
Bell weight.
"""

import warnings
from typing import List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import qulacs

from .. import symplectic
from ..sampling import bell_sample
from ..subspace import OnAddition, StabilizerState
from ._bell_common import (
    make_signed_stabilizer,
    subspace_signature,
    warn_if_under_rank,
)
from ._common import Result, _solve


def _build_basis(
    comm_graph: nx.Graph,
    n_qubits: int,
    max_basis_states: int,
    vertex_cap: int,
    max_cliques: int,
) -> List[List[int]]:
    if comm_graph.number_of_nodes() == 0:
        return []

    top_nodes = sorted(
        comm_graph.nodes,
        key=lambda n: comm_graph.nodes[n]["weight"],
        reverse=True,
    )[:vertex_cap]
    G = comm_graph.subgraph(top_nodes)

    seen_sigs: Set[Tuple[int, ...]] = set()
    candidates: List[Tuple[List[int], int]] = []
    truncated = False
    for visited, clique in enumerate(nx.find_cliques(G), start=1):
        if visited > max_cliques:
            truncated = True
            break
        rows = list(clique)
        weight = sum(G.nodes[v]["weight"] for v in clique)
        reduced, rank = symplectic.rref(rows, 2 * n_qubits)
        sym_gens = [r for r in reduced[:rank] if r != 0][:n_qubits]
        if not sym_gens:
            continue
        sig = subspace_signature(sym_gens, 2 * n_qubits)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        candidates.append((sym_gens, weight))

    if truncated:
        warnings.warn(
            f"clique enumeration hit max_cliques={max_cliques}; "
            f"basis built from cliques discovered before the cap.",
            stacklevel=3,
        )

    candidates.sort(key=lambda x: x[1], reverse=True)
    return [g for g, _ in candidates[:max_basis_states]]


def find_ground_state(
    hamiltonian: qulacs.Observable,
    ref_state: qulacs.QuantumState,
    n_qubits: int,
    n_samples: int,
    max_basis_states: int = 10,
    seed: int = 0,
    threshold: float = 1e-8,
    vertex_cap: int = 500,
    max_cliques: int = 100_000,
    *,
    on_add_basis_state: Optional[OnAddition] = None,
) -> Result:
    weyls = bell_sample(ref_state, seed, n_samples)
    comm_graph = symplectic.build_commutation_graph(weyls, n_qubits)

    sym_subspaces = _build_basis(
        comm_graph, n_qubits, max_basis_states, vertex_cap, max_cliques,
    )
    warn_if_under_rank(sym_subspaces, n_qubits)

    basis = [
        make_signed_stabilizer(g, n_qubits, ref_state)
        for g in sym_subspaces
    ]
    return _solve(basis, hamiltonian, threshold, on_add_basis_state)
