"""Investigate the efficacy of the generator subspace sampling protocol for simulating Hydrogen chains.

Sweep over different molecule sizes and stretched geometries, and compute the 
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
    WONG_BLACK,
    WONG_BLUE,
    WONG_GREEN,
    WONG_ORANGE,
    WONG_PINK,
    WONG_VERMILION,
    apply_style,
    plot_band,
    save_figure,
)
from stabilizer_sqd import (
    BitstringConfig,
    find_ground_state_bitstring,
)
from stabilizer_sqd.magic import stabilizer_renyi_entropy
from stabilizer_sqd.molecule import build, linear_h_chain
from stabilizer_sqd.subspace import build_S_and_H, solve_gep
from stabilizer_sqd.protocols import stab_subspace_groundstate

apply_style()

CHEMICAL_ACCURACY_HA = 1.6e-3
METHOD_LABELS = ("determinant", "generator subspace")
METHOD_COLORS = (WONG_BLUE, WONG_VERMILION)
H_PALETTE = (WONG_BLUE, WONG_VERMILION, WONG_GREEN, WONG_ORANGE, WONG_PINK, WONG_BLACK)


DEFAULT_OUTPUT_DIR = Path("data/molecule/bond_sweep")
BOND_LENGTHS = [0.5, 0.9, 1.3, 1.8, 2.5, 3.5]
N_HYDROGEN = [4, 6, 8]
BASIS = "sto-3g"
N_SAMPLES = 5000
N_BASIS_STATES = 10
N_REPS = 5
SRE_ALPHA = 2.0
OVERLAP_THRESHOLD = 1e-8
DEFAULT_SEED = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--plot", type=Path, default=None,
                   help="Re-plot from an existing run_NNNN dir without re-running.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--bond-lengths", type=float, nargs="+", default=BOND_LENGTHS)
    p.add_argument("--n-atoms", type=int, nargs="+", default=N_HYDROGEN)
    p.add_argument("--basis", type=str, default=BASIS)
    p.add_argument("--n-samples", type=int, default=N_SAMPLES)
    p.add_argument("--n-basis-states", type=int, default=N_BASIS_STATES)
    p.add_argument("--n-reps", type=int, default=N_REPS)
    p.add_argument("--sre-alpha", type=float, default=SRE_ALPHA)
    p.add_argument("--overlap-threshold", type=float, default=OVERLAP_THRESHOLD)
    return p.parse_args()


def ritz_curve(basis, hamiltonian, overlap_threshold, K):
    e_k = np.full(K, np.nan, dtype=np.float64)
    if not basis:
        return e_k
    S, H = build_S_and_H(basis, hamiltonian, on_add=None)
    K_actual = min(len(basis), K)
    for k in range(1, K_actual + 1):
        try:
            gep = solve_gep(H[:k, :k], S[:k, :k], overlap_threshold)
            e_k[k - 1] = gep.ground_energy
        except RuntimeError:
            e_k[k - 1] = np.nan
    return e_k


def main() -> None:
    args = parse_args()

    if args.plot is not None:
        run_dir = args.plot
        if not run_dir.exists():
            sys.exit(f"--plot: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        alpha = meta["args"]["sre_alpha"]
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        plot_summary(run_dir, results, alpha)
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
        N_H = len(n_atoms)
        results = {
            "bond_lengths": np.asarray(bond_lengths, dtype=np.float64),
            "n_hydrogen": np.asarray(n_atoms, dtype=np.int64),
            "e_hf": np.full((N_H, N_R), np.nan),
            "e_fci": np.full((N_H, N_R), np.nan),
            "e_qubit": np.full((N_H, N_R), np.nan),
            "sre": np.full((N_H, N_R), np.nan),
            "ritz_energies": np.full((N_H, N_R, 2, n_reps, K), np.nan),
            "basis_sizes": np.full((N_H, N_R, 2, n_reps), -1, dtype=np.int64),
            "completed": np.zeros((N_H, N_R, 2, n_reps), dtype=np.uint8),
        }
        meta = build_metadata(Path(__file__), args)
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint():
        atomic_write_npz(results_path, **results)

    print(
        f"bond_sweep: |n_atoms|={len(n_atoms)}, basis={basis_name}, "
        f"|R|={len(bond_lengths)}, K={K}, n_reps={n_reps}, n_samples={n_samples}"
    )

    for hi, H in enumerate(n_atoms):
        for ri, R in enumerate(bond_lengths):
            mol = linear_h_chain(n_atoms=H, spacing=R, basis=basis_name)
            sys_ = build(mol)
            results["e_hf"][hi, ri] = sys_.hf_energy
            results["e_fci"][hi, ri] = sys_.fci_energy
            results["e_qubit"][hi, ri] = sys_.ground_energy
            results["sre"][hi, ri] = stabilizer_renyi_entropy(sys_.ground_state, alpha=alpha)
            checkpoint()

            print(
                f"[H={int(H)} R={R:.3f}] E_HF={results['e_hf'][hi, ri]:+.6f}  "
                f"E_FCI={results['e_fci'][hi, ri]:+.6f}  "
                f"SRE_{alpha:g}={results['sre'][hi, ri]:.4f}"
            )

            for rep in range(n_reps):

                seed = base_seed + hi * 1_000_000 + ri * 10_000 + rep

                # determinant sampling
                if not results["completed"][hi, ri, 0, rep]:
                    cfg = BitstringConfig(
                        n_qubits=sys_.n_qubits,
                        n_samples=n_samples,
                        n_basis_states=K,
                        seed=seed,
                        overlap_threshold=overlap_threshold,
                    )
                    result = find_ground_state_bitstring(sys_.hamiltonian, sys_.ground_state, cfg)
                    e_k = ritz_curve(result.basis, sys_.hamiltonian, overlap_threshold, K)
                    results["ritz_energies"][hi, ri, 0, rep, :] = e_k
                    results["basis_sizes"][hi, ri, 0, rep] = len(result.basis)
                    results["completed"][hi, ri, 0, rep] = 1
                    checkpoint()

                # generator subspace sampling
                if not results["completed"][hi, ri, 1, rep]:
                    result = stab_subspace_groundstate(
                        sys_.hamiltonian,
                        sys_.ground_state,
                        sys_.n_qubits,
                        n_samples,
                        max_basis_size=K,
                        seed=seed,
                        threshold=overlap_threshold,
                    )
                    e_k = ritz_curve(result.basis, sys_.hamiltonian, overlap_threshold, K)
                    results["ritz_energies"][hi, ri, 1, rep, :] = e_k
                    results["basis_sizes"][hi, ri, 1, rep] = len(result.basis)
                    results["completed"][hi, ri, 1, rep] = 1
                    checkpoint()

            with np.errstate(invalid="ignore"):
                final = np.nanmin(results["ritz_energies"][hi, ri], axis=-1)  # (2, n_reps)
            dE = final - results["e_fci"][hi, ri]
            for mi, name in enumerate(METHOD_LABELS):
                print(
                    f"  {name:>20s}: mean dE_K = {np.nanmean(dE[mi]):+.3e}  "
                    f"std = {np.nanstd(dE[mi]):.2e}  "
                    f"|basis|_mean = {np.nanmean(results['basis_sizes'][hi, ri, mi]):.1f}"
                )

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")

    try:
        plot_summary(run_dir, results, alpha)
    except Exception as exc:
        print(f"[plot] skipped: {exc}")


def plot_summary(run_dir: Path, results: dict, alpha: float) -> None:
    """Summary figure written to <run_dir>/plots/summary.{pdf,svg,png}.

    Layout: (N_H + 1) rows x N_R columns.
      - Rows 0..N_H-1: per-(H, R) energy error |E_K - E_FCI| vs K, both methods
        overlaid (median + IQR band over reps), chemical-accuracy line at
        1.6 mHa. Shared log y-axis across the whole energy grid.
      - Row N_H: SRE of the FCI ground state vs bond length, one line per H,
        spanning all columns.
    """
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    n_atoms = results["n_hydrogen"]
    bond_lengths = results["bond_lengths"]
    ritz = results["ritz_energies"]                  # (N_H, N_R, 2, n_reps, K)
    e_fci = results["e_fci"]                         # (N_H, N_R)
    sre = results["sre"]                             # (N_H, N_R)

    N_H = len(n_atoms)
    N_R = len(bond_lengths)
    K = ritz.shape[-1]
    k_axis = np.arange(1, K + 1)

    abs_err = np.abs(ritz - e_fci[:, :, None, None, None])  # (N_H, N_R, 2, n_reps, K)

    fig = plt.figure(figsize=(max(2.0 * N_R, 8.0), 2.2 * N_H + 3.2))
    gs = fig.add_gridspec(
        N_H + 1, N_R,
        height_ratios=[1.0] * N_H + [1.4],
        hspace=0.25, wspace=0.12,
    )

    energy_axes: list[list[plt.Axes]] = []
    for hi in range(N_H):
        row: list[plt.Axes] = []
        for ri in range(N_R):
            sharex = row[0] if ri > 0 else (energy_axes[0][0] if hi > 0 else None)
            sharey = energy_axes[0][0] if energy_axes else (row[0] if row else None)
            ax = fig.add_subplot(gs[hi, ri], sharex=sharex, sharey=sharey)
            row.append(ax)
        energy_axes.append(row)

    for hi in range(N_H):
        for ri in range(N_R):
            ax = energy_axes[hi][ri]
            for mi, (name, color) in enumerate(zip(METHOD_LABELS, METHOD_COLORS)):
                reps = abs_err[hi, ri, mi]  # (n_reps, K)
                with np.errstate(invalid="ignore"):
                    med = np.nanmedian(reps, axis=0)
                    lo = np.nanpercentile(reps, 25, axis=0)
                    hi_ = np.nanpercentile(reps, 75, axis=0)
                if np.all(np.isnan(med)):
                    continue
                band = np.stack([med - lo, hi_ - med])
                plot_band(
                    ax, k_axis, med, band,
                    color=color, label=name, marker="o", connect=True,
                )
            ax.axhline(
                CHEMICAL_ACCURACY_HA,
                color="grey", linestyle="--", linewidth=0.5, alpha=0.7, zorder=0,
                label="chem. acc. (1.6 mHa)",
            )
            ax.set_yscale("log")
            ax.minorticks_on()
            ax.tick_params(labelsize=7)

            if hi == 0:
                ax.set_title(rf"$R={bond_lengths[ri]:.2f}\,\mathrm{{\AA}}$", fontsize=8)
            if ri == 0:
                ax.set_ylabel(
                    rf"$\mathrm{{H}}_{{{int(n_atoms[hi])}}}$"
                    "\n" r"$|E_K - E_\mathrm{FCI}|$ (Ha)",
                    fontsize=8,
                )
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            if hi == N_H - 1:
                ax.set_xlabel(r"$K$", fontsize=8)
            else:
                plt.setp(ax.get_xticklabels(), visible=False)

    energy_axes[0][0].legend(loc="upper right", frameon=True, fontsize=6)

    sre_ax = fig.add_subplot(gs[N_H, :])
    for hi in range(N_H):
        sre_ax.plot(
            bond_lengths, sre[hi],
            marker="s", linewidth=0.8,
            color=H_PALETTE[hi % len(H_PALETTE)],
            label=rf"$\mathrm{{H}}_{{{int(n_atoms[hi])}}}$",
        )
    sre_ax.set_xlabel(r"Bond length $R$ ($\mathrm{\AA}$)")
    sre_ax.set_ylabel(rf"$M_{{{alpha:g}}}$")
    sre_ax.set_title("Stabilizer Renyi entropy of the FCI ground state")
    sre_ax.minorticks_on()
    sre_ax.legend(loc="best", frameon=True)

    save_figure(fig, plots_dir / "summary")
    print(f"[plot] {plots_dir}/summary.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
