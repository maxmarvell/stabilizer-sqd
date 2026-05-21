"""Helpers shared by the bell-greedy and bell-clique selectors.

Both Bell-mode methods consume Pauli counts from `sample_characteristic_distribution`
and end the pipeline with the same sign-fixup step. The dedup signature, the
symplectic↔stim conversions, and the under-rank warning are also common to both.
"""

import warnings
from typing import List, Literal, Optional, Tuple

import numpy as np
import qulacs
import stim

from .. import symplectic
from ..subspace import StabilizerState


SignMode = Literal["per_generator", "joint_argmax", "random"]


def symplectic_to_pauli(bits: int, n_qubits: int, sign: bool = False) -> stim.PauliString:
    chars = []
    for q in range(n_qubits):
        x = (bits >> q) & 1
        z = (bits >> (n_qubits + q)) & 1
        chars.append("_XZY"[x | (z << 1)])
    return stim.PauliString(("-" if sign else "+") + "".join(chars))


def pauli_to_qulacs_string(p: stim.PauliString) -> str:
    """Format a non-identity Pauli as 'X 0 Z 1 Y 3'; identity -> empty."""
    # stim.PauliString indexing: 0=I, 1=X, 2=Y, 3=Z.
    parts = []
    for q in range(len(p)):
        c = "_XYZ"[p[q]]
        if c != "_":
            parts.append(f"{c} {q}")
    return " ".join(parts)


def subspace_signature(rows: List[int], width: int) -> Tuple[int, ...]:
    """Canonical hashable form: tuple of nonzero RREF rows, sorted.

    Two clique-spanning bases that span the same isotropic subspace produce the
    same signature, enabling dedup across cliques without false positives.
    """
    reduced, rank = symplectic.rref(rows, width)
    nonzero = tuple(sorted(r for r in reduced[:rank] if r != 0))
    return (rank,) + nonzero


_SINGLE_QUBIT_GATES = {
    "H": "add_H_gate",
    "S": "add_S_gate",
    "S_DAG": "add_Sdag_gate",
    "X": "add_X_gate",
    "Y": "add_Y_gate",
    "Z": "add_Z_gate",
    "SQRT_X": "add_sqrtX_gate",
    "SQRT_X_DAG": "add_sqrtXdag_gate",
    "SQRT_Y": "add_sqrtY_gate",
    "SQRT_Y_DAG": "add_sqrtYdag_gate",
}
_TWO_QUBIT_GATES = {
    "CX": "add_CNOT_gate",
    "CNOT": "add_CNOT_gate",
    "ZCX": "add_CNOT_gate",
    "CZ": "add_CZ_gate",
    "SWAP": "add_SWAP_gate",
}


def _apply_clifford(circuit: stim.Circuit, state: qulacs.QuantumState) -> None:
    """Apply a stim Clifford circuit to a qulacs state in place.

    stim and qulacs share the same little-endian qubit convention (qubit 0 is
    the least significant bit), so qubit indices map directly. Gates outside
    the fast dispatch table fall back to a dense-matrix gate built from
    stim.Tableau.from_named_gate.
    """
    n = state.get_qubit_count()
    qcircuit = qulacs.QuantumCircuit(n)
    for inst in circuit:
        name = inst.name
        targets = [t.value for t in inst.targets_copy()]
        if name in _SINGLE_QUBIT_GATES:
            method = getattr(qcircuit, _SINGLE_QUBIT_GATES[name])
            for q in targets:
                method(q)
        elif name in _TWO_QUBIT_GATES:
            method = getattr(qcircuit, _TWO_QUBIT_GATES[name])
            for i in range(0, len(targets), 2):
                method(targets[i], targets[i + 1])
        else:
            tab = stim.Tableau.from_named_gate(name)
            mat = tab.to_unitary_matrix(endian="little")
            arity = int(np.log2(mat.shape[0]))
            for i in range(0, len(targets), arity):
                qcircuit.add_dense_matrix_gate(targets[i : i + arity], mat)
    qcircuit.update_quantum_state(state)


def _joint_argmax_signs(
    sym_gens: List[int],
    n_qubits: int,
    reference: qulacs.QuantumState,
) -> List[bool]:
    """Joint-mode signing: pick the sign function s : L -> F_2 that maximises
    <psi|Pi_{L,s}|psi>.

    Equivalently, the joint eigenstate of the Lagrangian most populated by
    the reference: if T is the Clifford with T Z_i T^dagger = g_i then the
    squared overlaps p_eps = |<psi|T|eps>|^2 are the squared amplitudes of
    T^dagger |psi> in the computational basis; argmax over eps gives the
    optimal signs.

    Generator-basis-independent: the joint eigenbasis of L is a function of
    the Lagrangian itself, not of the chosen generators.
    """
    if not sym_gens:
        return []
    unsigned = [symplectic_to_pauli(sv, n_qubits, sign=False) for sv in sym_gens]
    tab = stim.Tableau.from_stabilizers(
        unsigned, allow_redundant=True, allow_underconstrained=True
    )
    inverse_circuit = tab.inverse().to_circuit("elimination")
    state = reference.copy()
    _apply_clifford(inverse_circuit, state)
    amps = np.asarray(state.get_vector())
    eps_star = int(np.argmax(np.abs(amps) ** 2))
    return [bool((eps_star >> i) & 1) for i in range(len(sym_gens))]


def top_signed_stabilizers(
    sym_gens: List[int],
    n_qubits: int,
    reference: qulacs.QuantumState,
    n_states: int,
) -> List[StabilizerState]:
    """Top-n_states sign-eigenstates of the Lagrangian, ordered by descending
    squared overlap with the reference.

    The amplitudes of T^dagger |psi> in the computational basis are the
    coefficients of |psi> in the joint eigenbasis of L; squared amplitudes
    give the probabilities of each sign assignment. Under-rank Lagrangians
    use stim's deterministic completion — we aggregate probabilities over the
    completion-bit gauge so the top-m selection is over physical sign
    assignments on the input generators.

    When n_states == 1 this is the joint_argmax case of make_signed_stabilizer
    in the full-rank case; for n_states > 1 it adds the next-best sign
    assignments inside the same L (recovering bitstring SQD as the L = L_Z
    special case).
    """
    if n_states <= 0 or not sym_gens:
        return []
    unsigned = [symplectic_to_pauli(sv, n_qubits, sign=False) for sv in sym_gens]
    tab = stim.Tableau.from_stabilizers(
        unsigned, allow_redundant=True, allow_underconstrained=True
    )
    inverse_circuit = tab.inverse().to_circuit("elimination")
    state = reference.copy()
    _apply_clifford(inverse_circuit, state)
    amps = np.asarray(state.get_vector())
    probs = (amps.real ** 2 + amps.imag ** 2).astype(np.float64)
    n_gens = len(sym_gens)
    # Low n_gens bits of eps index our sign assignment; remaining bits are the
    # completion gauge and we sum over them.
    prefix_prob = probs.reshape(
        1 << (n_qubits - n_gens), 1 << n_gens
    ).sum(axis=0)
    n_avail = 1 << n_gens
    n_pick = min(n_states, n_avail)
    if n_pick == n_avail:
        order = np.argsort(prefix_prob)[::-1]
    else:
        idx = np.argpartition(prefix_prob, n_avail - n_pick)[-n_pick:]
        order = idx[np.argsort(prefix_prob[idx])[::-1]]
    out: List[StabilizerState] = []
    for key in order:
        if prefix_prob[int(key)] <= 0.0:
            break
        signs = [bool((int(key) >> i) & 1) for i in range(n_gens)]
        gens = [
            symplectic_to_pauli(sv, n_qubits, sign=s)
            for sv, s in zip(sym_gens, signs)
        ]
        out.append(StabilizerState(gens, n_qubits))
    return out


def make_signed_stabilizer(
    sym_gens: List[int],
    n_qubits: int,
    reference: qulacs.QuantumState,
    sign_mode: SignMode = "joint_argmax",
    sign_rng: Optional[np.random.Generator] = None,
) -> StabilizerState:
    """Pick signs for each generator, returning the signed stabilizer state.

    Three modes:

    - ``joint_argmax`` (default): pick the linear sign function on the
      Lagrangian L that maximises <psi_ref|Pi_{L,s}|psi_ref>. Provably
      optimal among linear sign functions, and depends only on L (not on
      which generators were chosen to span it).
    - ``per_generator``: legacy rule s_i = sign(<psi_ref|g_i|psi_ref>).
      Generator-basis-dependent and suboptimal for correlated references;
      retained for diagnostic comparison.
    - ``random``: uniform random signs from ``sign_rng``. Diagnostic mode
      for inspecting basis-conditioning without reference alignment.
    """
    if sign_mode == "random":
        if sign_rng is None:
            raise ValueError("sign_mode='random' requires a sign_rng")
        signs = [bool(sign_rng.integers(0, 2)) for _ in sym_gens]
    elif sign_mode == "joint_argmax":
        signs = _joint_argmax_signs(sym_gens, n_qubits, reference)
    elif sign_mode == "per_generator":
        signs = []
        for sv in sym_gens:
            unsigned = symplectic_to_pauli(sv, n_qubits, sign=False)
            probe = qulacs.Observable(n_qubits)
            probe.add_operator(1.0, pauli_to_qulacs_string(unsigned))
            ev = probe.get_expectation_value(reference)
            signs.append(ev.real < 0)
    else:
        raise ValueError(f"unknown sign_mode {sign_mode!r}")
    gens = [
        symplectic_to_pauli(sv, n_qubits, sign=s) for sv, s in zip(sym_gens, signs)
    ]
    return StabilizerState(gens, n_qubits)


def warn_if_under_rank(sym_subspaces: List[List[int]], target_gens: int) -> None:
    under_rank = sum(1 for g in sym_subspaces if len(g) < target_gens)
    if under_rank:
        # stim.Tableau.from_stabilizers(allow_underconstrained=True) picks an
        # arbitrary completion, so under-rank subspaces collapse to one
        # representative state instead of using the full stabilizer code.
        warnings.warn(
            f"{under_rank}/{len(sym_subspaces)} stabilizer subspaces have "
            f"fewer than {target_gens} generators; "
            f"stim will arbitrarily complete each to a pure state. "
            f"Consider increasing n_samples or enlarging the candidate pool.",
            stacklevel=3,
        )
