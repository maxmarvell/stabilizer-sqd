"""PySCF-driven molecular Hamiltonians as qulacs.Observable + exact ground state.

PySCF builds the integrals, openfermion does the Jordan-Wigner transform, and
the resulting qubit Hamiltonian is sparse-diagonalized for the exact electronic
ground state. With no truncation in the Jordan-Wigner image, the lowest qubit
eigenpair coincides with the FCI ground state in the chosen basis. Spin-orbital
ordering is interleaved (qubit 2p = alpha spatial p, qubit 2p+1 = beta spatial p).

Two basis choices are exposed: ``build`` uses canonical RHF molecular orbitals,
matching the default openfermionpyscf path; ``build_lowdin`` symmetrically
orthogonalizes the AOs (S^{-1/2}) instead. Both span the same one-particle
space, so the FCI eigenvalue is identical — but the HF reference is a single
computational basis state only in the MO basis.
"""

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import qulacs
import scipy.sparse.linalg as spla

import openfermion as of
from openfermion.chem import MolecularData
from openfermionpyscf import run_pyscf
from pyscf import ao2mo, gto, scf as pyscf_scf


Atom = tuple[str, tuple[float, float, float]]


@dataclass
class Molecule:
    geometry: Sequence[Atom]
    basis: str = "sto-3g"
    charge: int = 0
    multiplicity: int = 1
    description: str = ""


@dataclass
class MolecularSystem:
    n_qubits: int
    hamiltonian: qulacs.Observable
    ground_energy: float
    ground_state: qulacs.QuantumState
    nuclear_repulsion: float
    n_electrons: int
    hf_energy: float
    fci_energy: float = field(default=float("nan"))


def linear_h_chain(n_atoms: int, spacing: float, basis: str = "sto-3g") -> Molecule:
    geom = [("H", (0.0, 0.0, i * spacing)) for i in range(n_atoms)]
    return Molecule(
        geometry=geom,
        basis=basis,
        description=f"H{n_atoms} linear chain, R={spacing:.3f} A, basis={basis}",
    )


def _qubit_operator_to_qulacs(qop: of.QubitOperator, n_qubits: int) -> qulacs.Observable:
    obs = qulacs.Observable(n_qubits)
    for term, coeff in qop.terms.items():
        if abs(coeff.imag) > 1e-9:
            raise ValueError(f"non-real coefficient {coeff} on term {term}")
        pauli = " ".join(f"{p} {q}" for q, p in term)
        obs.add_operator(float(coeff.real), pauli)
    return obs


def _be_to_le(psi: np.ndarray, n_qubits: int) -> np.ndarray:
    """openfermion big-endian (qubit 0 = MSB) -> qulacs little-endian (qubit 0 = LSB).

    Same physical state, reordered basis indices. Without this, the loaded qulacs
    state has its qubits silently reversed and <HF|H|HF> picks up the wrong bitstring.
    """
    return np.ascontiguousarray(
        psi.reshape((2,) * n_qubits).transpose(*range(n_qubits - 1, -1, -1)).reshape(-1)
    )


def _finalize(md: MolecularData, *, fci_energy: float) -> MolecularSystem:
    """JW-transform md's Hamiltonian, sparse-diagonalize, wrap as MolecularSystem."""
    fermion_op = of.get_fermion_operator(md.get_molecular_hamiltonian())
    qubit_op = of.jordan_wigner(fermion_op)
    n_qubits = of.count_qubits(qubit_op)

    obs = _qubit_operator_to_qulacs(qubit_op, n_qubits)

    H_sparse = of.get_sparse_operator(qubit_op, n_qubits=n_qubits)
    eigvals, eigvecs = spla.eigsh(H_sparse, k=1, which="SA")
    energy = float(eigvals[0])
    psi = _be_to_le(
        np.asarray(eigvecs[:, 0], dtype=np.complex128).ravel(), n_qubits
    )

    state = qulacs.QuantumState(n_qubits)
    state.load(psi)
    norm2 = state.get_squared_norm()
    if norm2 <= 0:
        raise RuntimeError("molecule: zero-norm ground state vector")
    state.normalize(norm2)

    return MolecularSystem(
        n_qubits=n_qubits,
        hamiltonian=obs,
        ground_energy=energy,
        ground_state=state,
        nuclear_repulsion=float(md.nuclear_repulsion),
        n_electrons=int(md.n_electrons),
        hf_energy=float(md.hf_energy) if md.hf_energy is not None else float("nan"),
        fci_energy=fci_energy,
    )


def build(mol: Molecule, run_fci: bool = True) -> MolecularSystem:
    """Canonical RHF molecular-orbital basis (default openfermionpyscf path)."""
    md = MolecularData(
        geometry=list(mol.geometry),
        basis=mol.basis,
        multiplicity=mol.multiplicity,
        charge=mol.charge,
        description=mol.description,
    )
    md = run_pyscf(md, run_scf=True, run_fci=run_fci)
    fci = float(md.fci_energy) if md.fci_energy is not None else float("nan")
    return _finalize(md, fci_energy=fci)


def build_lowdin(mol: Molecule, run_fci: bool = True) -> MolecularSystem:
    """Symmetrically-orthogonalized AO basis (Löwdin, S^{-1/2}).

    Identical FCI eigenvalue to ``build`` since both bases span the same one-particle
    space, but the HF Slater determinant is *not* a computational basis state here —
    consumers that rely on |HF> = |11..100..0> must transform the reference.
    """
    pmol = gto.M(
        atom=list(mol.geometry),
        basis=mol.basis,
        charge=mol.charge,
        spin=mol.multiplicity - 1,
        verbose=0,
    )
    mf = pyscf_scf.RHF(pmol)
    mf.verbose = 0
    mf.kernel()

    ovlp = pmol.intor("int1e_ovlp")
    s_eigvals, s_eigvecs = np.linalg.eigh(ovlp)
    if np.min(s_eigvals) <= 1e-12:
        raise RuntimeError(
            f"AO overlap is near-singular (min eig {np.min(s_eigvals):.2e}); "
            "Löwdin orthogonalization unstable — drop linearly dependent AOs first"
        )
    inv_sqrt = 1.0 / np.sqrt(s_eigvals)
    lowdin = (s_eigvecs * inv_sqrt) @ s_eigvecs.conj().T

    n_orb = lowdin.shape[1]
    h1 = lowdin.T @ mf.get_hcore() @ lowdin
    h2_chem = ao2mo.restore(1, ao2mo.kernel(pmol, lowdin), n_orb)
    # OpenFermion stores h[p,q,r,s] = (ps|qr) — same transpose openfermionpyscf uses.
    h2 = np.ascontiguousarray(h2_chem.transpose(0, 2, 3, 1))

    md = MolecularData(
        geometry=list(mol.geometry),
        basis=mol.basis,
        multiplicity=mol.multiplicity,
        charge=mol.charge,
        description=mol.description,
    )
    md.n_orbitals = n_orb
    md.n_qubits = 2 * n_orb
    md.n_electrons = int(pmol.nelectron)
    md.nuclear_repulsion = float(pmol.energy_nuc())
    md.hf_energy = float(mf.e_tot)
    md.one_body_integrals = h1
    md.two_body_integrals = h2
    md.overlap_integrals = ovlp
    md.canonical_orbitals = mf.mo_coeff.astype(float)
    md.orbital_energies = mf.mo_energy.astype(float)

    sys = _finalize(md, fci_energy=float("nan"))
    # FCI is basis-invariant on the full one-particle space, so sparse-diag energy
    # *is* FCI — only populate when caller asked for it.
    if run_fci:
        sys = MolecularSystem(
            n_qubits=sys.n_qubits,
            hamiltonian=sys.hamiltonian,
            ground_energy=sys.ground_energy,
            ground_state=sys.ground_state,
            nuclear_repulsion=sys.nuclear_repulsion,
            n_electrons=sys.n_electrons,
            hf_energy=sys.hf_energy,
            fci_energy=sys.ground_energy,
        )
    return sys
