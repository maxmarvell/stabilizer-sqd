"""GF(2) / symplectic linear algebra over n-qubit Pauli operators.

Each operator is a Python int of bit width 2*n_qubits with layout [x | z].
Anticommutation = symplectic inner product (a_x * b_z + a_z * b_x) mod 2;
linear independence = GF(2) rank.
"""
from typing import List, Tuple


def anticommutes(a: int, b: int, n_qubits: int) -> bool:
    """True iff the two 2n-bit symplectic vectors anticommute."""
    mask = (1 << n_qubits) - 1
    a_x, a_z = a & mask, (a >> n_qubits) & mask
    b_x, b_z = b & mask, (b >> n_qubits) & mask
    return ((a_x & b_z) ^ (a_z & b_x)).bit_count() & 1 == 1


def all_commute(generators: List[int], n_qubits: int) -> bool:
    for i in range(len(generators)):
        for j in range(i + 1, len(generators)):
            if anticommutes(generators[i], generators[j], n_qubits):
                return False
    return True


def rref(rows: List[int], width: int) -> Tuple[List[int], int]:
    """Row-reduce in place over GF(2). Returns (reduced rows in original slot order, rank).

    Resulting rows are in pivot-row-first order with zero rows trailing; the
    rank is the count of nonzero rows after reduction.
    """
    rows = list(rows)
    rank, col = 0, 0
    while col < width and rank < len(rows):
        pivot = next((r for r in range(rank, len(rows)) if (rows[r] >> col) & 1), None)
        if pivot is None:
            col += 1
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(len(rows)):
            if r != rank and (rows[r] >> col) & 1:
                rows[r] ^= rows[rank]
        rank += 1
        col += 1
    return rows, rank


def gf2_rank(rows: List[int], width: int) -> int:
    return rref(rows, width)[1]


def is_independent(generators: List[int], candidate: int, n_qubits: int) -> bool:
    if not generators:
        return candidate != 0
    return gf2_rank(generators + [candidate], 2 * n_qubits) == len(generators) + 1


def try_add_generator(generators: List[int], candidate: int, n_qubits: int) -> bool:
    """Append candidate iff it commutes with all current generators and is GF(2)-independent."""
    if any(anticommutes(g, candidate, n_qubits) for g in generators):
        return False
    if not is_independent(generators, candidate, n_qubits):
        return False
    generators.append(candidate)
    return True


def symplectic_rank(vectors: List[int], n_qubits: int) -> int:
    return gf2_rank(vectors, 2 * n_qubits)
