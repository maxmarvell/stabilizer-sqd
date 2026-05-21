"""Bell-greedy: graph-aware greedy clique growth from count-sorted seeds.

At every step the builder picks the next generator only from candidates that
commute with the current partial clique and are GF(2)-independent of it.
Diversity across the n_basis_states subspaces comes from varying the seed
(the first generator). Temperature > 0 turns the per-step choice from
argmax-by-count into a softmax.
"""

from typing import List, Optional, Set, Tuple

import numpy as np
import networkx as nx
import qulacs

from ..scoring import sample_index
from ..subspace import OnAddition
from ._bell_common import (
    make_signed_stabilizer,
    subspace_signature,
    top_signed_stabilizers,
    warn_if_under_rank,
)
from ._common import _solve

from stabilizer_sqd.sampling import bell_sample
from stabilizer_sqd.subspace import StabilizerState
from stabilizer_sqd import symplectic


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


def build_basis(
    comm_graph: nx.Graph,
    n_qubits: int,
    n_subspaces: int,
    rng: np.random.Generator,
    temp: float,
    max_attempts: int,
) -> List[List[int]]:
    
    nodes_by_weight = sorted(
        comm_graph.nodes, key=lambda n: comm_graph.nodes[n]["weight"], reverse=True
    )
    generators = (
        nodes_by_weight if temp <= 0.0
        else list(rng.permutation(nodes_by_weight))
    )

    seen_sigs: Set[Tuple[int, ...]] = set()
    res: List[List[int]] = []

    attempts = 0
    for gen in generators:
        if len(res) >= n_subspaces or attempts >= max_attempts:
            break
        attempts += 1
        sym_gens = _build_one_subspace(
            comm_graph, n_qubits, gen, rng, temp
        )
        if not sym_gens:
            continue
        sig = subspace_signature(sym_gens, 2 * n_qubits)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        res.append(sym_gens)
    return res


def find_ground_state(
    hamiltonian: qulacs.Observable,
    ref_state: qulacs.QuantumState,
    n_qubits: int,
    n_samples: int,
    max_basis_states: int = 10,
    seed: int = 0,
    threshold: float = 1e-8,
    temp: float = 0.0,
    max_attempts_mult: int = 100,
    n_states_per_lagrangian: int = 1,
    *,
    on_add_basis_state: Optional[OnAddition] = None
) -> tuple[float, np.ndarray, list[StabilizerState]]:

    if n_states_per_lagrangian < 1:
        raise ValueError("n_states_per_lagrangian must be >= 1")

    weyls = bell_sample(ref_state, seed, n_samples)
    comm_graph = symplectic.build_commutation_graph(weyls, n_qubits)

    rng = np.random.default_rng(seed + 1)
    n_lagrangians = -(-max_basis_states // n_states_per_lagrangian)
    sym_subspaces = build_basis(
        comm_graph,
        n_qubits,
        n_lagrangians,
        rng,
        temp,
        n_lagrangians * max_attempts_mult,
    )
    warn_if_under_rank(sym_subspaces, n_qubits)

    basis: list[StabilizerState] = []
    for g in sym_subspaces:
        if len(basis) >= max_basis_states:
            break
        if n_states_per_lagrangian == 1:
            basis.append(make_signed_stabilizer(g, n_qubits, ref_state))
        else:
            for st in top_signed_stabilizers(
                g, n_qubits, ref_state, n_states_per_lagrangian
            ):
                basis.append(st)
                if len(basis) >= max_basis_states:
                    break
    return _solve(basis, hamiltonian, threshold, on_add_basis_state)