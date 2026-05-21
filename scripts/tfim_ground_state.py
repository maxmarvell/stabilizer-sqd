from stabilizer_sqd import (
    AdditionDiagnostic,
    StabilizerState,
    find_ground_state_bell_clique,
)
from stabilizer_sqd.tfim import build_hamiltonian, ground_state

N_QUBITS = 6
N_SAMPLES = 2000
N_BASIS_STATES = 15


def main():
    ham = build_hamiltonian(N_QUBITS, J=1.0, h=1.0, periodic=False)
    ref = ground_state(ham, N_QUBITS).state

    diagnostics: list[AdditionDiagnostic] = []

    def on_add(diag: AdditionDiagnostic, _state: StabilizerState) -> None:
        diagnostics.append(diag)

    result = find_ground_state_bell_clique(
        ham,
        ref,
        n_qubits=N_QUBITS,
        n_samples=N_SAMPLES,
        max_basis_states=N_BASIS_STATES,
        seed=0,
        vertex_cap=1000,
        on_add_basis_state=on_add,
    )

    print("E_SQD   =", result.ground_energy)
    print("E_exact =", ground_state(ham, N_QUBITS).energy)
    print("basis size:", len(result.basis))
    print()
    print("Per-state Schur residuals (basis order = clique-weight rank):")
    print(f"  {'k':>3}  {'eta_k':>12}  {'min_eig(S)':>12}  {'log det S':>12}")
    for d in diagnostics:
        print(
            f"  {d.index:>3d}  {d.schur_residual:>+12.4e}  "
            f"{d.min_eigenvalue:>+12.4e}  {d.cumulative_log_volume:>+12.4e}"
        )


if __name__ == "__main__":
    main()
