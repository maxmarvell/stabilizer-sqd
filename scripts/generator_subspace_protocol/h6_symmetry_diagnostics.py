"""H6 (12 qubits): generator-subspace protocol vs determinant baseline with N/Sz diagnostics.

Sweeps bond lengths of a linear H6/STO-3G chain and, per repetition, runs the
determinant-sampling baseline and the generator-subspace protocol. Records the
Ritz energy vs basis size K alongside symmetry diagnostics: exact per-basis-state
<N>, <Sz> and their variances (tableau-based, observables.stabilizer_moments),
and the same moments of the K-state GEP ansatz. Determinant bases conserve N and
Sz by construction; the generator-subspace stabilizers need not, and the variance
quantifies how far each chosen state leaves the physical symmetry sector.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scilib.io import (
    atomic_write_json,
    atomic_write_npz,
    build_metadata,
    next_run_dir,
    utc_now,
)
from scilib.plotting import (
    WONG_BLUE,
    WONG_VERMILION,
    apply_style,
    plot_band,
    save_figure,
)
from stabilizer_sqd import (
    BitstringConfig,
    find_ground_state_bitstring,
    number_operator,
    stabilizer_moments,
    state_moments,
    sz_operator,
    zmask_diagonal,
)
from stabilizer_sqd.magic import stabilizer_renyi_entropy
from stabilizer_sqd.molecule import build, linear_h_chain
from stabilizer_sqd.protocols import stab_subspace_groundstate
from stabilizer_sqd.subspace import build_S_and_H, solve_gep, stabilizer_to_state_vector

apply_style()

CHEMICAL_ACCURACY_HA = 1.6e-3
METHOD_LABELS = ("determinant", "generator subspace")
METHOD_COLORS = (WONG_BLUE, WONG_VERMILION)

DEFAULT_OUTPUT_DIR = Path("data/generator_subspace_protocol/h6_symmetry")
BOND_LENGTHS = [0.9, 1.3, 1.8, 2.5]
N_ATOMS = 6
BASIS = "sto-3g"
N_SAMPLES = 5000
N_BASIS_STATES = 15
N_REPS = 3
SRE_ALPHA = 2.0
OVERLAP_THRESHOLD = 1e-8
DEFAULT_SEED = 0

MOMENT_KEYS = ("n_mean", "n_var", "sz_mean", "sz_var")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--plot", type=Path, default=None,
                   help="Re-plot from an existing run_NNNN dir without re-running.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--bond-lengths", type=float, nargs="+", default=BOND_LENGTHS)
    p.add_argument("--n-atoms", type=int, default=N_ATOMS)
    p.add_argument("--basis", type=str, default=BASIS)
    p.add_argument("--n-samples", type=int, default=N_SAMPLES)
    p.add_argument("--n-basis-states", type=int, default=N_BASIS_STATES)
    p.add_argument("--n-reps", type=int, default=N_REPS)
    p.add_argument("--sre-alpha", type=float, default=SRE_ALPHA)
    p.add_argument("--overlap-threshold", type=float, default=OVERLAP_THRESHOLD)
    return p.parse_args()


def ritz_and_ansatz_moments(basis, hamiltonian, overlap_threshold, K, n_diag, sz_diag):
    """Ritz energy and ansatz N/Sz moments for every basis prefix of size k <= K.

    Materialises the basis state vectors once; the k-state ansatz is the
    GEP-coefficient combination of the first k vectors.
    """
    e_k = np.full(K, np.nan)
    moments = {key: np.full(K, np.nan) for key in MOMENT_KEYS}
    if not basis:
        return e_k, moments
    S, H = build_S_and_H(basis, hamiltonian, on_add=None)
    vecs = np.stack(
        [np.asarray(stabilizer_to_state_vector(st).get_vector()) for st in basis]
    )
    for k in range(1, min(len(basis), K) + 1):
        try:
            gep = solve_gep(H[:k, :k], S[:k, :k], overlap_threshold)
        except RuntimeError:
            continue
        e_k[k - 1] = gep.ground_energy
        psi = gep.coefficients @ vecs[:k]
        moments["n_mean"][k - 1], moments["n_var"][k - 1] = state_moments(psi, n_diag)
        moments["sz_mean"][k - 1], moments["sz_var"][k - 1] = state_moments(psi, sz_diag)
    return e_k, moments


def per_state_moments(basis, n_op, sz_op, K):
    """Exact tableau-based <N>, Var(N), <Sz>, Var(Sz) of each basis state."""
    moments = {key: np.full(K, np.nan) for key in MOMENT_KEYS}
    for k, st in enumerate(basis[:K]):
        moments["n_mean"][k], moments["n_var"][k] = stabilizer_moments(st, n_op)
        moments["sz_mean"][k], moments["sz_var"][k] = stabilizer_moments(st, sz_op)
    return moments


def main() -> None:
    args = parse_args()

    if args.plot is not None:
        run_dir = args.plot
        if not run_dir.exists():
            sys.exit(f"--plot: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        plot_summary(run_dir, results, meta["args"]["n_atoms"])
        return

    if args.resume is not None:
        run_dir = args.resume
        if not run_dir.exists():
            sys.exit(f"--resume: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        a = meta["args"]
        bond_lengths = list(a["bond_lengths"])
        n_atoms = a["n_atoms"]
        basis_name = a["basis"]
        n_samples = a["n_samples"]
        K = a["n_basis_states"]
        n_reps = a["n_reps"]
        alpha = a["sre_alpha"]
        overlap_threshold = a["overlap_threshold"]
        base_seed = a["seed"]
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        print(f"[resume] {run_dir}")
    else:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        bond_lengths = list(args.bond_lengths)
        n_atoms = args.n_atoms
        basis_name = args.basis
        n_samples = args.n_samples
        K = args.n_basis_states
        n_reps = args.n_reps
        alpha = args.sre_alpha
        overlap_threshold = args.overlap_threshold
        base_seed = args.seed
        N_R = len(bond_lengths)
        results = {
            "bond_lengths": np.asarray(bond_lengths, dtype=np.float64),
            "e_hf": np.full(N_R, np.nan),
            "e_fci": np.full(N_R, np.nan),
            "e_qubit": np.full(N_R, np.nan),
            "sre": np.full(N_R, np.nan),
            "ritz_energies": np.full((N_R, 2, n_reps, K), np.nan),
            "basis_sizes": np.full((N_R, 2, n_reps), -1, dtype=np.int64),
            "completed": np.zeros((N_R, 2, n_reps), dtype=np.uint8),
        }
        for key in MOMENT_KEYS:
            results[f"state_{key}"] = np.full((N_R, 2, n_reps, K), np.nan)
            results[f"ansatz_{key}"] = np.full((N_R, 2, n_reps, K), np.nan)
        meta = build_metadata(Path(__file__), args)
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint() -> None:
        atomic_write_npz(results_path, **results)

    print(
        f"h6_symmetry: n_atoms={n_atoms}, basis={basis_name}, |R|={len(bond_lengths)}, "
        f"K={K}, n_reps={n_reps}, n_samples={n_samples}"
    )

    for ri, R in enumerate(bond_lengths):
        mol = linear_h_chain(n_atoms=n_atoms, spacing=R, basis=basis_name)
        sys_ = build(mol)
        n_qubits = sys_.n_qubits
        n_op = number_operator(n_qubits)
        sz_op = sz_operator(n_qubits)
        n_diag = zmask_diagonal(n_op, n_qubits)
        sz_diag = zmask_diagonal(sz_op, n_qubits)

        results["e_hf"][ri] = sys_.hf_energy
        results["e_fci"][ri] = sys_.fci_energy
        results["e_qubit"][ri] = sys_.ground_energy
        if np.isnan(results["sre"][ri]):
            results["sre"][ri] = stabilizer_renyi_entropy(sys_.ground_state, alpha=alpha)
        checkpoint()

        print(
            f"[R={R:.3f}] E_HF={results['e_hf'][ri]:+.6f}  "
            f"E_FCI={results['e_fci'][ri]:+.6f}  "
            f"SRE_{alpha:g}={results['sre'][ri]:.4f}"
        )

        for rep in range(n_reps):
            seed = base_seed + ri * 10_000 + rep

            for mi, name in enumerate(METHOD_LABELS):
                if results["completed"][ri, mi, rep]:
                    continue
                if mi == 0:
                    cfg = BitstringConfig(
                        n_qubits=n_qubits,
                        n_samples=n_samples,
                        n_basis_states=K,
                        seed=seed,
                        overlap_threshold=overlap_threshold,
                    )
                    result = find_ground_state_bitstring(
                        sys_.hamiltonian, sys_.ground_state, cfg
                    )
                else:
                    result = stab_subspace_groundstate(
                        sys_.hamiltonian,
                        sys_.ground_state,
                        n_qubits,
                        n_samples,
                        max_basis_size=K,
                        seed=seed,
                        threshold=overlap_threshold,
                    )

                e_k, ansatz = ritz_and_ansatz_moments(
                    result.basis, sys_.hamiltonian, overlap_threshold, K, n_diag, sz_diag
                )
                state = per_state_moments(result.basis, n_op, sz_op, K)
                results["ritz_energies"][ri, mi, rep] = e_k
                results["basis_sizes"][ri, mi, rep] = len(result.basis)
                for key in MOMENT_KEYS:
                    results[f"ansatz_{key}"][ri, mi, rep] = ansatz[key]
                    results[f"state_{key}"][ri, mi, rep] = state[key]
                results["completed"][ri, mi, rep] = 1
                checkpoint()

                dE = np.nanmin(e_k) - results["e_fci"][ri]
                print(
                    f"  rep {rep} {name:>20s}: dE_K={dE:+.3e}  "
                    f"|basis|={len(result.basis)}  "
                    f"max VarN={np.nanmax(state['n_var']):.3f}  "
                    f"ansatz VarN@K={ansatz['n_var'][min(len(result.basis), K) - 1]:.3e}"
                )

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")

    try:
        plot_summary(run_dir, results, n_atoms)
    except Exception as exc:
        print(f"[plot] skipped: {exc}")


def plot_summary(run_dir: Path, results: dict, n_atoms: int) -> None:
    """Summary figure written to <run_dir>/plots/summary.{pdf,svg,png}.

    Rows x columns = 5 x N_R (one column per bond length):
      row 0 — |E_K - E_FCI| vs K (log y), chemical accuracy line;
      row 1 — ansatz |<N> - N_elec| vs K;
      row 2 — ansatz Var(N) vs K;
      row 3 — ansatz |<Sz>| vs K;
      row 4 — ansatz Var(Sz) vs K.
    Median + IQR bands over reps, both methods overlaid. Per-basis-state
    moments are in results.npz (state_*) for follow-up analysis.
    """
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    bond_lengths = results["bond_lengths"]
    ritz = results["ritz_energies"]            # (N_R, 2, n_reps, K)
    e_fci = results["e_fci"]
    n_elec = float(n_atoms)

    N_R = len(bond_lengths)
    K = ritz.shape[-1]
    k_axis = np.arange(1, K + 1)

    row_data = (
        np.abs(ritz - e_fci[:, None, None, None]),
        np.abs(results["ansatz_n_mean"] - n_elec),
        results["ansatz_n_var"],
        np.abs(results["ansatz_sz_mean"]),
        results["ansatz_sz_var"],
    )
    row_labels = (
        r"$|E_K - E_\mathrm{FCI}|$ (Ha)",
        rf"$|\langle N\rangle - {n_atoms}|$",
        r"$\mathrm{Var}(N)$",
        r"$|\langle S_z\rangle|$",
        r"$\mathrm{Var}(S_z)$",
    )
    log_rows = (True, False, False, False, False)

    n_rows = len(row_data)
    fig, axes = plt.subplots(
        n_rows, N_R,
        figsize=(max(2.4 * N_R, 7.0), 1.9 * n_rows),
        sharex=True, squeeze=False,
        gridspec_kw={"hspace": 0.12, "wspace": 0.28},
    )

    for row, (data, label, log_y) in enumerate(zip(row_data, row_labels, log_rows)):
        for ri in range(N_R):
            ax = axes[row][ri]
            for mi, (name, color) in enumerate(zip(METHOD_LABELS, METHOD_COLORS)):
                reps = data[ri, mi]  # (n_reps, K)
                with np.errstate(invalid="ignore"):
                    med = np.nanmedian(reps, axis=0)
                    lo = np.nanpercentile(reps, 25, axis=0)
                    hi = np.nanpercentile(reps, 75, axis=0)
                if np.all(np.isnan(med)):
                    continue
                band = np.stack([med - lo, hi - med])
                plot_band(
                    ax, k_axis, med, band,
                    color=color, label=name, marker="o", connect=True,
                )
            if row == 0:
                ax.axhline(
                    CHEMICAL_ACCURACY_HA,
                    color="grey", linestyle="--", linewidth=0.5, alpha=0.7, zorder=0,
                    label="chem. acc. (1.6 mHa)",
                )
                ax.set_title(rf"$R={bond_lengths[ri]:.2f}\,\mathrm{{\AA}}$", fontsize=8)
            if log_y:
                ax.set_yscale("log")
            ax.minorticks_on()
            ax.tick_params(labelsize=7)
            if ri == 0:
                ax.set_ylabel(label, fontsize=8)
            if row == n_rows - 1:
                ax.set_xlabel(r"$K$", fontsize=8)

    axes[0][0].legend(loc="upper right", frameon=True, fontsize=6)
    fig.suptitle(
        rf"$\mathrm{{H}}_{{{n_atoms}}}$ chain: energy convergence and symmetry diagnostics",
        y=0.995,
    )

    save_figure(fig, plots_dir / "summary")
    print(f"[plot] {plots_dir}/summary.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
