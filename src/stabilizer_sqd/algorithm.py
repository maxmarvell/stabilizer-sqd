"""Stabilizer-SQD: Bell sample -> graph-aware basis construction -> GEP.

The basis builder is always graph-aware: at every step it picks the next
generator only from candidates that commute with the current partial clique
and are GF(2)-independent of it. Diversity across the k subspaces comes from
varying the seed (the first generator). Temperature > 0 turns the per-step
choice from argmax-by-weight into a softmax.
"""
from dataclasses import dataclass, field
from typing import List, Set, Tuple

import numpy as np
import qulacs

from . import bell_sampling, bitstring_sampling, conversions, subspace, symplectic
from .types import StabilizerState, Weyl, WeightedWeyl


@dataclass
class Config:
    n_qubits: int
    n_bell_samples: int = 10000
    n_stabilizer_states: int = 10
    max_generators_per_state: int = 0     # 0 -> use n_qubits
    greedy_temperature: float = 0.0       # 0 = deterministic
    max_basis_attempts_multiplier: int = 10
    overlap_threshold: float = 1e-8
    seed: int = 0

    use_hamiltonian_seeding: bool = False
    hamiltonian_seed_weight_factor: float = 2.0


@dataclass
class Result:
    ground_energy: float
    coefficients: np.ndarray
    basis: List[StabilizerState]
    samples: List[WeightedWeyl] = field(default_factory=list)


def _subspace_signature(rows: List[int], width: int) -> Tuple[int, ...]:
    """Canonical hashable form: tuple of nonzero RREF rows, sorted.

    Replaces the byte-packed signature in the C++; same canonical-RREF idea.
    """
    reduced, rank = symplectic.rref(rows, width)
    nonzero = tuple(sorted(r for r in reduced[:rank] if r != 0))
    return (rank,) + nonzero


def _make_signed_stabilizer(
    sym_gens: List[int], n_qubits: int, reference: qulacs.QuantumState
) -> StabilizerState:
    """Set each generator's sign to sign(<psi|g|psi>).

    Valid because the generators commute, so the signs maximising
    <psi|Pi|psi> = <psi| Prod_i (I + s_i g_i)/2 |psi> decouple per generator.
    """
    gens = []
    for sv in sym_gens:
        unsigned = conversions.symplectic_to_pauli(sv, n_qubits, sign=False)
        probe = qulacs.Observable(n_qubits)
        probe.add_operator(1.0, conversions.pauli_to_qulacs_string(unsigned))
        ev = probe.get_expectation_value(reference)
        gens.append(conversions.symplectic_to_pauli(sv, n_qubits, sign=ev.real < 0))
    return StabilizerState(gens, n_qubits)


def _build_one_subspace(
    pool: List[WeightedWeyl],
    n_qubits: int,
    target_gens: int,
    seed_idx: int,
    rng: np.random.Generator,
    temperature: float,
) -> List[int]:
    """Grow a maximal isotropic subspace starting from pool[seed_idx].

    At each step, restrict to candidates that commute with the partial clique
    and are GF(2)-independent of it. Pick the heaviest (T=0) or softmax-sample
    over compatible weights (T>0). Empty result if seed is identity.
    """
    if seed_idx >= len(pool) or pool[seed_idx].op.bits == 0:
        return []
    gens: List[int] = [pool[seed_idx].op.bits]

    while len(gens) < target_gens:
        compat_idx: List[int] = []
        compat_w: List[float] = []
        for i, ww in enumerate(pool):
            if i == seed_idx or ww.op.bits == 0:
                continue
            v = ww.op.bits
            if any(symplectic.anticommutes(g, v, n_qubits) for g in gens):
                continue
            if not symplectic.is_independent(gens, v, n_qubits):
                continue
            compat_idx.append(i)
            compat_w.append(ww.weight)
        if not compat_idx:
            break

        if temperature <= 0.0:
            # Pool is pre-sorted by weight; first compatible == heaviest compatible.
            chosen = compat_idx[0]
        else:
            logits = np.asarray(compat_w) / temperature
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            chosen = compat_idx[int(rng.choice(len(compat_idx), p=probs))]
        gens.append(pool[chosen].op.bits)
    return gens


def build_basis(
    pool: List[WeightedWeyl],
    n_qubits: int,
    target_gens: int,
    n_subspaces: int,
    rng: np.random.Generator,
    temperature: float,
    max_attempts: int,
) -> List[List[int]]:
    """Build up to n_subspaces unique commuting-Pauli subspaces, graph-aware.

    Walks seeds in pool order (T=0) or RNG-shuffled order (T>0) and dedupes
    via the canonical RREF signature.
    """
    seen_sigs: Set[Tuple[int, ...]] = set()
    out: List[List[int]] = []

    seed_order: List[int]
    if temperature <= 0.0:
        seed_order = list(range(len(pool)))
    else:
        seed_order = list(rng.permutation(len(pool)))

    attempts = 0
    for seed_idx in seed_order:
        if len(out) >= n_subspaces or attempts >= max_attempts:
            break
        attempts += 1
        sym_gens = _build_one_subspace(
            pool, n_qubits, target_gens, seed_idx, rng, temperature
        )
        if not sym_gens:
            continue
        sig = _subspace_signature(sym_gens, 2 * n_qubits)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        out.append(sym_gens)
    return out


def _prepend_hamiltonian_seeds(
    weyls: List[WeightedWeyl],
    hamiltonian: qulacs.Observable,
    n_qubits: int,
    weight_factor: float,
) -> List[WeightedWeyl]:
    """Inject the Hamiltonian's own Pauli support at boosted weight.

    Helps when the Bell distribution is too flat (e.g. critical TFIM) to surface
    H-aligned generators on its own.
    """
    if hamiltonian.get_qubit_count() != n_qubits:
        raise ValueError("Hamiltonian qubit count does not match n_qubits")

    existing: Set[Weyl] = {ww.op for ww in weyls}
    max_w = max((ww.weight for ww in weyls), default=0.0)
    seed_w = (max_w if max_w > 0 else 1.0) * weight_factor

    seeds: List[WeightedWeyl] = []
    seen: Set[Weyl] = set()
    for term_idx in range(hamiltonian.get_term_count()):
        term = hamiltonian.get_term(term_idx)
        idx_list = term.get_index_list()
        pid_list = term.get_pauli_id_list()  # qulacs: 0=I, 1=X, 2=Y, 3=Z
        bits = 0
        for q, pid in zip(idx_list, pid_list):
            if pid == 1 or pid == 2:
                bits |= 1 << q
            if pid == 2 or pid == 3:
                bits |= 1 << (n_qubits + q)
        if bits == 0:
            continue
        w = Weyl(bits, n_qubits)
        if w in existing or w in seen:
            continue
        seen.add(w)
        seeds.append(WeightedWeyl(w, seed_w))
    return seeds + weyls


def find_ground_state(
    hamiltonian: qulacs.Observable,
    reference_state: qulacs.QuantumState,
    config: Config,
) -> Result:
    n = config.n_qubits
    target_gens = config.max_generators_per_state or n

    bell_cfg = bell_sampling.SamplingConfig(
        n_samples=config.n_bell_samples, seed=config.seed
    )
    weyls = bell_sampling.sample_characteristic_distribution(reference_state, bell_cfg)

    if config.use_hamiltonian_seeding:
        weyls = _prepend_hamiltonian_seeds(
            weyls, hamiltonian, n, config.hamiltonian_seed_weight_factor
        )

    rng = np.random.default_rng(config.seed + 1)
    max_attempts = config.n_stabilizer_states * config.max_basis_attempts_multiplier
    sym_subspaces = build_basis(
        weyls, n, target_gens, config.n_stabilizer_states,
        rng, config.greedy_temperature, max_attempts,
    )
    basis = [_make_signed_stabilizer(g, n, reference_state) for g in sym_subspaces]

    if not basis:
        raise RuntimeError("find_ground_state: failed to construct any basis state")

    S, H = subspace.build_S_and_H(basis, hamiltonian)
    gep = subspace.solve_gep(H, S, config.overlap_threshold)
    return Result(gep.ground_energy, gep.coefficients, basis, weyls)


def find_ground_state_bitstring(
    hamiltonian: qulacs.Observable,
    reference_state: qulacs.QuantumState,
    config: Config,
) -> Result:
    """SQD baseline: top-k computational-basis bitstrings as the subspace."""
    n = config.n_qubits
    bs_cfg = bitstring_sampling.SamplingConfig(
        n_samples=config.n_bell_samples, seed=config.seed
    )
    samples = bitstring_sampling.sample_distribution(reference_state, bs_cfg)
    k = min(len(samples), config.n_stabilizer_states)
    basis = [conversions.bitstring_to_stabilizer(s.bits, n) for s in samples[:k]]
    S, H = subspace.build_S_and_H(basis, hamiltonian)
    gep = subspace.solve_gep(H, S, config.overlap_threshold)
    return Result(gep.ground_energy, gep.coefficients, basis, [])
