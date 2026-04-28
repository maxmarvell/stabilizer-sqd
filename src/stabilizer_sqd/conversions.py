"""PauliString <-> symplectic int <-> Qulacs string; stabilizer -> Qulacs state.

The "_XZY" lookup decodes a (x, z) pair: index = x | (z << 1) gives
0->I, 1->X, 2->Z, 3->Y.
"""
import numpy as np
import qulacs
import stim

from .types import StabilizerState, Weyl


def pauli_to_symplectic(p: stim.PauliString) -> int:
    """Pack a stim.PauliString into a 2n-bit int [x | z]. Sign is dropped."""
    n = len(p)
    bits = 0
    for q in range(n):
        pid = p[q]  # stim encoding: 0=I, 1=X, 2=Y, 3=Z
        if pid == 1 or pid == 2:
            bits |= 1 << q
        if pid == 2 or pid == 3:
            bits |= 1 << (n + q)
    return bits


def symplectic_to_pauli(bits: int, n_qubits: int, sign: bool = False) -> stim.PauliString:
    chars = []
    for q in range(n_qubits):
        x = (bits >> q) & 1
        z = (bits >> (n_qubits + q)) & 1
        chars.append("_XZY"[x | (z << 1)])
    return stim.PauliString(("-" if sign else "+") + "".join(chars))


def pauli_to_weyl(p: stim.PauliString) -> Weyl:
    return Weyl(pauli_to_symplectic(p), len(p))


def weyl_to_pauli(w: Weyl, sign: bool = False) -> stim.PauliString:
    return symplectic_to_pauli(w.bits, w.n_qubits, sign)


def bitstring_to_stabilizer(bits: int, n_qubits: int) -> StabilizerState:
    """|b> stabilized by {(-1)^{b_i} Z_i}. Little-endian: bit i <-> qubit i."""
    gens = []
    for i in range(n_qubits):
        chars = ["_"] * n_qubits
        chars[i] = "Z"
        sign = "-" if (bits >> i) & 1 else "+"
        gens.append(stim.PauliString(sign + "".join(chars)))
    return StabilizerState(gens, n_qubits)


def stabilizer_to_state_vector(stab: StabilizerState) -> qulacs.QuantumState:
    """Build the Qulacs QuantumState |psi> stabilized by the generators.

    stim.Tableau.from_stabilizers returns the Clifford T mapping Z_i -> g_i.
    Applying T to |0..0> gives a state stabilized by the input generators.
    """
    tab = stim.Tableau.from_stabilizers(
        list(stab.generators),
        allow_redundant=True,
        allow_underconstrained=True,
    )
    sim = stim.TableauSimulator()
    sim.do_tableau(tab, list(range(stab.n_qubits)))
    amps = np.asarray(sim.state_vector(endian="little"), dtype=np.complex128)
    state = qulacs.QuantumState(stab.n_qubits)
    state.load(amps)
    return state


def pauli_to_qulacs_string(p: stim.PauliString) -> str:
    """Format a non-identity Pauli as 'X 0 Z 1 Y 3'; identity -> empty."""
    parts = []
    for q in range(len(p)):
        c = "_XZY"[p[q]]
        if c != "_":
            parts.append(f"{c} {q}")
    return " ".join(parts)
