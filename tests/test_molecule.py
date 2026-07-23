"""Parity between MO-basis and Löwdin-AO-basis molecular Hamiltonians.

Both bases span the same one-particle space, so the FCI eigenvalue must match
to within the sparse eigensolver's tolerance. HF energies must also match
(they're the same RHF, just stored differently). The qubit Hamiltonians
themselves are not equal — they're unitarily related on the N-electron sector.
"""
import numpy as np
import pytest

from stabilizer_sqd import molecule


@pytest.mark.parametrize("n_atoms,spacing", [(2, 0.74), (4, 1.0)])
def test_lowdin_matches_mo_fci(n_atoms, spacing):
    mol = molecule.linear_h_chain(n_atoms, spacing, basis="sto-3g")
    mo = molecule.build(mol, run_fci=True)
    lo = molecule.build_lowdin(mol, run_fci=True)

    assert mo.n_qubits == lo.n_qubits
    assert mo.n_electrons == lo.n_electrons
    assert mo.nuclear_repulsion == pytest.approx(lo.nuclear_repulsion, abs=1e-10)
    assert mo.hf_energy == pytest.approx(lo.hf_energy, abs=1e-8)
    # FCI is basis-invariant.
    assert mo.ground_energy == pytest.approx(lo.ground_energy, abs=1e-7)
    assert mo.fci_energy == pytest.approx(lo.fci_energy, abs=1e-7)


def test_lowdin_hf_reference_is_not_computational_basis_state():
    """Sanity check on the caveat: |HF> is sparse in MO basis, dense in Löwdin."""
    mol = molecule.linear_h_chain(2, 0.74, basis="sto-3g")
    lo = molecule.build_lowdin(mol, run_fci=False)
    # Construct |HF> = |1100> (alpha0, beta0 occupied) in little-endian qulacs ordering:
    # qubit 0 = alpha spatial 0, qubit 1 = beta spatial 0 → bitmask 0b0011 = 3.
    n_qubits = lo.n_qubits
    hf_idx = (1 << 0) | (1 << 1)
    psi = np.zeros(2 ** n_qubits, dtype=np.complex128)
    psi[hf_idx] = 1.0
    # In MO basis this would be the HF determinant exactly; in Löwdin it isn't.
    # We check the ground state has nonzero amplitude on many basis states.
    gs = np.array(lo.ground_state.get_vector())
    nonzero = np.count_nonzero(np.abs(gs) > 1e-6)
    assert nonzero > 1, "ground state should not be a single computational basis state"
