"""Core data types: Weyl (sign-less symplectic Pauli) and StabilizerState."""
from dataclasses import dataclass
from typing import List

import stim


@dataclass
class Weyl:
    """Symplectic representation of a Pauli operator up to sign.

    `bits` is a Python int of length 2*n_qubits with layout
    [x_0 ... x_{n-1} | z_0 ... z_{n-1}]: bit i is x_i, bit n+i is z_i.
    Multiplication of Paulis up to phase = XOR of these vectors.
    """

    bits: int
    n_qubits: int

    def __xor__(self, other: "Weyl") -> "Weyl":
        assert self.n_qubits == other.n_qubits
        return Weyl(self.bits ^ other.bits, self.n_qubits)

    def __ixor__(self, other: "Weyl") -> "Weyl":
        assert self.n_qubits == other.n_qubits
        self.bits ^= other.bits
        return self

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Weyl)
            and self.bits == other.bits
            and self.n_qubits == other.n_qubits
        )

    def __hash__(self) -> int:
        return hash((self.bits, self.n_qubits))

    def __str__(self) -> str:
        out = []
        for q in range(self.n_qubits):
            x = (self.bits >> q) & 1
            z = (self.bits >> (self.n_qubits + q)) & 1
            out.append("_XZY"[x | (z << 1)])
        return "".join(out)


@dataclass
class WeightedWeyl:
    op: Weyl
    weight: float


@dataclass
class StabilizerState:
    generators: List[stim.PauliString]
    n_qubits: int
