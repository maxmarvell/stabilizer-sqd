"""H4 rhombus (deformed square ring): sweep the interior angle and compare three
SQD basis-construction strategies on a single 4-hydrogen ring.

For each interior angle theta in [60, 120] deg the script builds an STO-3G H4
ring with fixed side length, JW-maps to a qubit Hamiltonian, and runs the same
three methods as scripts/molecule/h4_chain.py:

  - determinant sampling
        (find_ground_state_bitstring)
  - bell-greedy clique sampling: N basis states from ONE Lagrangian
        (find_ground_state_bell_greedy, n_states_per_lagrangian=K)
  - bell-greedy clique sampling: 1 state per clique x N cliques
        (find_ground_state_bell_greedy, n_states_per_lagrangian=1)

Outputs per-rep Ritz curves and a summary figure with one energy-error panel
per angle plus an SRE-vs-angle panel.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import cos, radians, sin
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
    find_ground_state_bell_greedy,
    find_ground_state_bitstring,
)
from stabilizer_sqd.magic import stabilizer_renyi_entropy
from stabilizer_sqd.molecule import Molecule, build
from stabilizer_sqd.subspace import build_S_and_H, solve_gep

apply_style()

CHEMICAL_ACCURACY_HA = 1.6e-3
METHOD_LABELS = (
    "determinant",
    "bell-greedy (N states / 1 clique)",
    "bell-greedy (1 state / N cliques)",
)
METHOD_COLORS = (WONG_BLUE, WONG_VERMILION, WONG_GREEN)
ANGLE_PALETTE = (WONG_BLUE, WONG_VERMILION, WONG_GREEN, WONG_ORANGE, WONG_PINK, WONG_BLACK)

DEFAULT_OUTPUT_DIR = Path("data/molecule/h4_ring_sweep")
ANGLES_DEG = [60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0]
SIDE_LENGTH = 1.0
BASIS = "sto-3g"
N_SAMPLES = 5000
N_BASIS_STATES = 10
N_REPS = 5
SRE_ALPHA = 2.0
OVERLAP_THRESHOLD = 1e-8
DEFAULT_SEED = 0


def h4_rhombus(angle_deg: float, side: float, basis: str = "sto-3g") -> Molecule:
    """H4 rhombus: 4 atoms with side ``side`` (A) and interior angle ``angle_deg``.

    Theta = 90 deg gives a perfect square ring. Theta -> 0 collapses to a line
    along the short diagonal; theta -> 180 collapses to a line along the long
    diagonal. Side length is preserved across the sweep.
    """
    theta = radians(angle_deg)
    sx = side * sin(theta / 2.0)
    cy = side * cos(theta / 2.0)
    geom = [
        ("H", (+sx, 0.0, 0.0)),
        ("H", (-sx, 0.0, 0.0)),
        ("H", (0.0, +cy, 0.0)),
        ("H", (0.0, -cy, 0.0)),
    ]
    return Molecule(
        geometry=geom,
        basis=basis,
        description=f"H4 rhombus, theta={angle_deg:.2f} deg, R={side:.3f} A, basis={basis}",
    )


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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--plot", type=Path, default=None,
                   help="Re-plot from an existing run_NNNN dir without re-running.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--angles-deg", type=float, nargs="+", default=ANGLES_DEG)
    p.add_argument("--side-length", type=float, default=SIDE_LENGTH)
    p.add_argument("--basis", type=str, default=BASIS)
    p.add_argument("--n-samples", type=int, default=N_SAMPLES)
    p.add_argument("--n-basis-states", type=int, default=N_BASIS_STATES)
    p.add_argument("--n-reps", type=int, default=N_REPS)
    p.add_argument("--sre-alpha", type=float, default=SRE_ALPHA)
    p.add_argument("--overlap-threshold", type=float, default=OVERLAP_THRESHOLD)
    return p.parse_args()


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
        angles_deg = list(a["angles_deg"])
        side_length = a["side_length"]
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
        angles_deg = list(args.angles_deg)
        side_length = args.side_length
        basis_name = args.basis
        n_samples = args.n_samples
        K = args.n_basis_states
        n_reps = args.n_reps
        alpha = args.sre_alpha
        overlap_threshold = args.overlap_threshold
        base_seed = args.seed
        N_A = len(angles_deg)
        N_M = len(METHOD_LABELS)
        results = {
            "angles_deg": np.asarray(angles_deg, dtype=np.float64),
            "side_length": np.float64(side_length),
            "e_hf": np.full(N_A, np.nan),
            "e_fci": np.full(N_A, np.nan),
            "e_qubit": np.full(N_A, np.nan),
            "sre": np.full(N_A, np.nan),
            "ritz_energies": np.full((N_A, N_M, n_reps, K), np.nan),
            "basis_sizes": np.full((N_A, N_M, n_reps), -1, dtype=np.int64),
            "completed": np.zeros((N_A, N_M, n_reps), dtype=np.uint8),
        }
        meta = build_metadata(Path(__file__), args)
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint():
        atomic_write_npz(results_path, **results)

    print(
        f"h4_ring_sweep: basis={basis_name}, side={side_length:.3f} A, "
        f"|angles|={len(angles_deg)}, K={K}, n_reps={n_reps}, n_samples={n_samples}"
    )

    for ai, theta in enumerate(angles_deg):
        mol = h4_rhombus(theta, side_length, basis=basis_name)
        sys_ = build(mol)
        results["e_hf"][ai] = sys_.hf_energy
        results["e_fci"][ai] = sys_.fci_energy
        results["e_qubit"][ai] = sys_.ground_energy
        results["sre"][ai] = stabilizer_renyi_entropy(sys_.ground_state, alpha=alpha)
        checkpoint()

        print(
            f"[theta={theta:6.2f}] E_HF={results['e_hf'][ai]:+.6f}  "
            f"E_FCI={results['e_fci'][ai]:+.6f}  "
            f"SRE_{alpha:g}={results['sre'][ai]:.4f}"
        )

        for rep in range(n_reps):
            seed = base_seed + ai * 10_000 + rep

            # method 0: determinant (bitstring) sampling
            if not results["completed"][ai, 0, rep]:
                cfg = BitstringConfig(
                    n_qubits=sys_.n_qubits,
                    n_samples=n_samples,
                    n_basis_states=K,
                    seed=seed,
                    overlap_threshold=overlap_threshold,
                )
                result = find_ground_state_bitstring(sys_.hamiltonian, sys_.ground_state, cfg)
                e_k = ritz_curve(result.basis, sys_.hamiltonian, overlap_threshold, K)
                results["ritz_energies"][ai, 0, rep, :] = e_k
                results["basis_sizes"][ai, 0, rep] = len(result.basis)
                results["completed"][ai, 0, rep] = 1
                checkpoint()

            # method 1: N states from a single clique (bell-greedy, m = K)
            if not results["completed"][ai, 1, rep]:
                result = find_ground_state_bell_greedy(
                    sys_.hamiltonian,
                    sys_.ground_state,
                    n_qubits=sys_.n_qubits,
                    n_samples=n_samples,
                    max_basis_states=K,
                    seed=seed,
                    threshold=overlap_threshold,
                    n_states_per_lagrangian=K,
                )
                e_k = ritz_curve(result.basis, sys_.hamiltonian, overlap_threshold, K)
                results["ritz_energies"][ai, 1, rep, :] = e_k
                results["basis_sizes"][ai, 1, rep] = len(result.basis)
                results["completed"][ai, 1, rep] = 1
                checkpoint()

            # method 2: 1 state per clique x N cliques (bell-greedy)
            if not results["completed"][ai, 2, rep]:
                result = find_ground_state_bell_greedy(
                    sys_.hamiltonian,
                    sys_.ground_state,
                    n_qubits=sys_.n_qubits,
                    n_samples=n_samples,
                    max_basis_states=K,
                    seed=seed,
                    threshold=overlap_threshold,
                    n_states_per_lagrangian=1,
                )
                e_k = ritz_curve(result.basis, sys_.hamiltonian, overlap_threshold, K)
                results["ritz_energies"][ai, 2, rep, :] = e_k
                results["basis_sizes"][ai, 2, rep] = len(result.basis)
                results["completed"][ai, 2, rep] = 1
                checkpoint()

        with np.errstate(invalid="ignore"):
            final = np.nanmin(results["ritz_energies"][ai], axis=-1)  # (N_M, n_reps)
        dE = final - results["e_fci"][ai]
        for mi, name in enumerate(METHOD_LABELS):
            print(
                f"  {name:>30s}: mean dE_K = {np.nanmean(dE[mi]):+.3e}  "
                f"std = {np.nanstd(dE[mi]):.2e}  "
                f"|basis|_mean = {np.nanmean(results['basis_sizes'][ai, mi]):.1f}"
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

    Layout: 2 rows x N_A columns.
      - Row 0: per-angle energy error |E_K - E_FCI| vs K with all three methods
        overlaid (median + IQR band over reps); chemical-accuracy hline.
      - Row 1: SRE of the FCI ground state vs angle, spanning all columns.
    """
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    angles_deg = results["angles_deg"]
    ritz = results["ritz_energies"]                  # (N_A, N_M, n_reps, K)
    e_fci = results["e_fci"]                         # (N_A,)
    sre = results["sre"]                             # (N_A,)

    N_A = len(angles_deg)
    K = ritz.shape[-1]
    k_axis = np.arange(1, K + 1)

    abs_err = np.abs(ritz - e_fci[:, None, None, None])  # (N_A, N_M, n_reps, K)

    fig = plt.figure(figsize=(max(2.4 * N_A, 8.0), 6.0))
    gs = fig.add_gridspec(2, N_A, height_ratios=[1.0, 1.0], hspace=0.35, wspace=0.12)

    energy_axes: list[plt.Axes] = []
    for ai in range(N_A):
        sharex = energy_axes[0] if energy_axes else None
        sharey = energy_axes[0] if energy_axes else None
        ax = fig.add_subplot(gs[0, ai], sharex=sharex, sharey=sharey)
        energy_axes.append(ax)

    for ai in range(N_A):
        ax = energy_axes[ai]
        for mi, (name, color) in enumerate(zip(METHOD_LABELS, METHOD_COLORS)):
            reps = abs_err[ai, mi]  # (n_reps, K)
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
        ax.set_title(rf"$\theta={float(angles_deg[ai]):.1f}^{{\circ}}$", fontsize=9)
        if ai == 0:
            ax.set_ylabel(r"$|E_K - E_\mathrm{FCI}|$ (Ha)", fontsize=9)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_xlabel(r"$K$", fontsize=9)
        ax.minorticks_on()
        ax.tick_params(labelsize=7)

    energy_axes[0].legend(loc="upper right", frameon=True, fontsize=6)

    sre_ax = fig.add_subplot(gs[1, :])
    sre_ax.plot(
        angles_deg, sre,
        marker="s", linewidth=0.8, color=ANGLE_PALETTE[0],
    )
    sre_ax.set_xlabel(r"Interior angle $\theta$ (deg)")
    sre_ax.set_ylabel(rf"$M_{{{alpha:g}}}$")
    sre_ax.set_title("Stabilizer Renyi entropy of the FCI ground state")
    sre_ax.minorticks_on()

    save_figure(fig, plots_dir / "summary")
    print(f"[plot] {plots_dir}/summary.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
