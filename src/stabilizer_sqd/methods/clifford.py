"""Clifford-shadow method: Clifford-shadow snapshots -> stabilizer-state basis -> GEP.

Two selection strategies:

* `adaptive=None` (default): take the `n_basis_states` most-frequent snapshots
  and build the basis directly.
* `adaptive=AdaptiveConfig(T, threshold, seed_strategy)`: grow the basis one
  state at a time. The seed is picked either by shot frequency
  (`seed_strategy="frequency"`, default) or by minimum Rayleigh quotient
  `<s|H|s>` (`seed_strategy="energy"`). Every subsequent snapshot is scored
  with `davidson_score` against the current Ritz pair, parallel candidates
  (Schur residual <= threshold) are pruned, and the next state is drawn by
  temperature-softmax over the remaining scores. T -> 0 collapses to greedy
  selected-CI; T > 0 explores stochastically.

The `on_adaptive_step` callback is fired once after the seed pick and again
after each iteration. Returning a truthy value stops the grower early; the
basis built so far is returned. Returning `None` (or any falsy value) keeps
the loop running until `n_basis_states` is reached or the pool is exhausted.
"""

from warnings import warn
from dataclasses import dataclass
from collections import Counter
from typing import Callable, List, Literal, Optional

import numpy as np
import qulacs
from shadows.channels import CliffordSnapshot

from ..sampling import SamplingConfig, sample_stabilizers
from ..scoring import davidson_score, sample_from_counter, sample_index, schur_residual
from ..subspace import StabilizerState, solve_gep, stabilizer_to_state_vector
from ._common import Result, _solve


SeedStrategy = Literal["frequency", "energy"]


@dataclass
class AdaptiveConfig:
    T: float
    threshold: float
    seed_strategy: SeedStrategy = "frequency"


@dataclass
class AdaptiveStep:
    """Per-iteration diagnostics from the adaptive Clifford basis grower."""

    iteration: int            # 0 = seed pick, then 1, 2, ...
    pool_size_before: int     # |bin| at the start of this step
    pruned_parallel: int      # Schur-cut: eta <= threshold (linearly parallel to span)
    pruned_zero_score: int    # eta > threshold but davidson_score == 0 (no H coupling)
    n_scored: int             # davidson_score evaluations performed (0 for seed)
    chosen_score: float       # davidson score of the chosen snapshot (NaN for seed)
    max_score: float          # max davidson score this step (NaN for seed)
    basis_size_after: int
    ritz_energy: float        # E0 after rebuilding the GEP with the new basis


OnAdaptiveStep = Callable[[AdaptiveStep], Optional[bool]]


@dataclass
class CliffordConfig:
    n_qubits: int
    n_samples: int = 10000
    n_basis_states: int = 10
    seed: int = 0
    overlap_threshold: float = 1e-8
    adaptive: AdaptiveConfig | None = None


def snapshot_to_stabilizer_state(snap: CliffordSnapshot) -> StabilizerState:
    """Convert a Clifford shadow snapshot to a StabilizerState via its canonical tableau."""
    return StabilizerState(generators=snap._compose().to_stabilizers(), n_qubits=snap.n_qubits)


def _seed_by_energy(
    bin: Counter[CliffordSnapshot],
    hamiltonian: qulacs.Observable,
    T: float,
    rng: np.random.Generator,
) -> CliffordSnapshot:
    """Pick a seed snapshot by Boltzmann sampling over <s|H|s>.

    T <= 0 collapses to argmin (deterministic min-Rayleigh-quotient pick);
    T > 0 samples from softmax(-E/T) over the pool.
    """
    items = list(bin.keys())
    energies = np.empty(len(items))
    for i, snap in enumerate(items):
        qs = stabilizer_to_state_vector(snapshot_to_stabilizer_state(snap))
        energies[i] = float(np.real(hamiltonian.get_transition_amplitude(qs, qs)))
    if T <= 0.0:
        return items[int(np.argmin(energies))]
    logp = -energies / T
    logp -= logp.max()
    p = np.exp(logp)
    p /= p.sum()
    return items[int(rng.choice(len(items), p=p))]


def _grow_adaptive(
    bin: Counter[CliffordSnapshot],
    hamiltonian: qulacs.Observable,
    n_basis_states: int,
    overlap_threshold: float,
    adaptive: AdaptiveConfig,
    seed: int,
    on_step: Optional[OnAdaptiveStep] = None,
) -> List[StabilizerState]:
    """Iteratively grow a basis by Davidson/EN scoring of the snapshot pool.

    If ``on_step`` returns truthy, the grower stops early and returns the
    basis built so far; ``None``/falsy means continue.
    """
    rng = np.random.default_rng(seed)
    T = adaptive.T
    threshold = adaptive.threshold

    if not bin:
        return []

    pool_at_seed = len(bin)
    if adaptive.seed_strategy == "energy":
        first_snap = _seed_by_energy(bin, hamiltonian, T, rng)
    else:
        first_snap = sample_from_counter(bin, T, rng)
    del bin[first_snap]
    first_state = snapshot_to_stabilizer_state(first_snap)
    basis: List[StabilizerState] = [first_state]
    basis_qs: List[qulacs.QuantumState] = [stabilizer_to_state_vector(first_state)]
    basis_vecs: List[np.ndarray] = [np.asarray(basis_qs[0].get_vector())]

    S = np.array([[np.vdot(basis_vecs[0], basis_vecs[0])]], dtype=np.complex128)
    H = np.array(
        [[hamiltonian.get_transition_amplitude(basis_qs[0], basis_qs[0])]],
        dtype=np.complex128,
    )
    E0 = float(np.real(H[0, 0]) / np.real(S[0, 0]))
    c = np.array([1.0 / np.sqrt(np.real(S[0, 0]))], dtype=np.complex128)

    stopped_early = False
    if on_step is not None:
        stopped_early = bool(
            on_step(
                AdaptiveStep(
                    iteration=0,
                    pool_size_before=pool_at_seed,
                    pruned_parallel=0,
                    pruned_zero_score=0,
                    n_scored=0,
                    chosen_score=float("nan"),
                    max_score=float("nan"),
                    basis_size_after=1,
                    ritz_energy=E0,
                )
            )
        )

    iteration = 0
    while not stopped_early and len(basis) < n_basis_states and bin:
        iteration += 1
        pool_before = len(bin)
        items = list(bin.keys())
        n_items = len(items)
        scores = np.zeros(n_items)
        cache: List[
            tuple[qulacs.QuantumState, np.ndarray, np.ndarray, np.ndarray, complex, float] | None
        ] = [None] * n_items

        pruned_parallel = 0
        for i, snap in enumerate(items):
            st = snapshot_to_stabilizer_state(snap)
            qs = stabilizer_to_state_vector(st)
            v = np.asarray(qs.get_vector())
            s_col = np.array([np.vdot(bv, v) for bv in basis_vecs], dtype=np.complex128)
            s_phi = float(np.real(np.vdot(v, v)))
            if schur_residual(S, s_col, s_phi, threshold) <= threshold:
                pruned_parallel += 1
                continue
            h_col = np.array(
                [hamiltonian.get_transition_amplitude(bq, qs) for bq in basis_qs],
                dtype=np.complex128,
            )
            h_phi = hamiltonian.get_transition_amplitude(qs, qs)
            scores[i] = davidson_score(
                s_col, h_col, s_phi, h_phi, S, H, c, E0, threshold,
            )
            cache[i] = (qs, v, s_col, h_col, h_phi, s_phi)

        n_scored = sum(1 for entry in cache if entry is not None)
        pruned_zero_score = sum(
            1 for i, entry in enumerate(cache) if entry is not None and scores[i] <= 0.0
        )

        for i, sc in enumerate(scores):
            if sc <= 0.0:
                del bin[items[i]]

        if not np.any(scores > 0):
            warn("Adaptive Clifford: every remaining snapshot is parallel to the span.")
            break

        chosen_idx = sample_index(scores, T, rng)
        chosen_snap = items[chosen_idx]
        qs_new, v_new, s_col_new, h_col_new, h_phi_new, s_phi_new = cache[chosen_idx]
        basis.append(snapshot_to_stabilizer_state(chosen_snap))
        basis_qs.append(qs_new)
        basis_vecs.append(v_new)
        del bin[chosen_snap]

        k = len(basis)
        S_new = np.zeros((k, k), dtype=np.complex128)
        S_new[:-1, :-1] = S
        S_new[:-1, -1] = s_col_new
        S_new[-1, :-1] = s_col_new.conj()
        S_new[-1, -1] = s_phi_new
        S = S_new

        H_new = np.zeros((k, k), dtype=np.complex128)
        H_new[:-1, :-1] = H
        H_new[:-1, -1] = h_col_new
        H_new[-1, :-1] = h_col_new.conj()
        H_new[-1, -1] = h_phi_new
        H = H_new

        gep = solve_gep(H, S, overlap_threshold)
        E0 = gep.ground_energy
        c = gep.coefficients

        if on_step is not None:
            if bool(
                on_step(
                    AdaptiveStep(
                        iteration=iteration,
                        pool_size_before=pool_before,
                        pruned_parallel=pruned_parallel,
                        pruned_zero_score=pruned_zero_score,
                        n_scored=n_scored,
                        chosen_score=float(scores[chosen_idx]),
                        max_score=float(scores.max()),
                        basis_size_after=k,
                        ritz_energy=E0,
                    )
                )
            ):
                stopped_early = True
                break

    if not stopped_early and len(basis) < n_basis_states:
        warn(
            f"Adaptive Clifford: built {len(basis)} basis states "
            f"(target {n_basis_states}); pool exhausted."
        )

    return basis


def find_ground_state_clifford(
    hamiltonian: qulacs.Observable,
    reference_state: qulacs.QuantumState,
    config: CliffordConfig,
    on_adaptive_step: Optional[OnAdaptiveStep] = None,
) -> Result:
    """Run a Clifford shadow channel; either take the top-k frequent snapshots
    or grow the basis adaptively, then solve the regularised GEP."""

    smpl = SamplingConfig(n_samples=config.n_samples, seed=config.seed)
    pool = sample_stabilizers(reference_state, smpl)

    if config.adaptive is None:
        mst_cmn = pool.most_common(config.n_basis_states)
        basis = [snapshot_to_stabilizer_state(snap) for snap, _ in mst_cmn]
    else:
        basis = _grow_adaptive(
            pool.copy(),
            hamiltonian,
            config.n_basis_states,
            config.overlap_threshold,
            config.adaptive,
            config.seed,
            on_step=on_adaptive_step,
        )

    return _solve(basis, hamiltonian, config.overlap_threshold)
