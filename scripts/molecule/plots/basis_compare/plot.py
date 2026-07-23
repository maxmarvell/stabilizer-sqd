"""ΔE_k vs basis size k for MO vs Löwdin orbital bases, with M_α annotated.

Reads `h4_basis_compare` results.npz. One panel: four greedy-Bell Ritz curves
(MO/Löwdin × m=1/m=K), log-y, with the stabilizer Rényi entropy M_2 of each
ground state shown in the title — the punchline is "more magic → slower
stabilizer expansion."
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scilib.io import atomic_write_json, build_metadata, next_run_dir, utc_now
from scilib.plotting import (
    apply_style,
    plot_band,
    save_figure,
    WONG_BLACK,
    WONG_BLUE,
    WONG_GREEN,
    WONG_ORANGE,
    WONG_VERMILION,
)

apply_style()


_FIG_STEM = Path(__file__).stem
_CHEM_ACCURACY_HA = 1.6e-3
_BASIS_DISPLAY = {"MO": "MO", "Lowdin": r"L\"owdin"}
# (color, marker, linestyle) keyed by (basis_label, m_index_role)
_STYLE = {
    ("MO", "m1"): (WONG_BLUE, "o", "-"),
    ("MO", "mK"): (WONG_GREEN, "^", "--"),
    ("Lowdin", "m1"): (WONG_VERMILION, "o", "-"),
    ("Lowdin", "mK"): (WONG_ORANGE, "^", "--"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Path to results.npz")
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="Explicit output stem (no extension). Overrides --output-dir/--tag.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.output is None:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        output_stem = run_dir / _FIG_STEM
        meta = build_metadata(Path(__file__), args, input=str(args.input.resolve()))
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")
    else:
        run_dir = None
        output_stem = args.output

    data = np.load(args.input, allow_pickle=False)
    basis_labels = [str(b) for b in data["basis_labels"]]
    m_values = data["m_values"].tolist()
    basis_sizes = data["basis_sizes"]
    ritz = data["ritz_curves"]              # (n_basis, n_m, K)
    sre_alphas = data["sre_alphas"]
    sre_values = data["sre_values"]         # (n_basis, n_alphas)
    e_exact = float(data["e_exact"][0])
    K = ritz.shape[-1]

    # Find α=2 column for the headline annotation (fall back to first α).
    a2_idx = int(np.argmin(np.abs(sre_alphas - 2.0)))
    m2 = {basis_labels[i]: float(sre_values[i, a2_idx]) for i in range(len(basis_labels))}

    fig, ax = plt.subplots(figsize=(6.8, 4.6))

    abs_err = np.abs(ritz - e_exact)
    for b_idx, b_label in enumerate(basis_labels):
        for m_idx, m in enumerate(m_values):
            role = "m1" if m_idx == 0 else "mK"
            color, marker, linestyle = _STYLE[(b_label, role)]
            y = abs_err[b_idx, m_idx]
            mask = np.isfinite(y) & (y > 0)
            if not mask.any():
                continue
            label = (
                rf"{_BASIS_DISPLAY[b_label]}, $m={m}$"
                + (rf"  ($M_2={m2[b_label]:.2f}$)" if m_idx == 0 else "")
            )
            ax.plot(
                basis_sizes[mask], y[mask],
                color=color, marker=marker, linestyle=linestyle,
                linewidth=0.8, markersize=4, label=label,
            )

    ax.axhline(
        _CHEM_ACCURACY_HA, color=WONG_BLACK, linestyle=":",
        linewidth=0.7, alpha=0.7, zorder=0, label="chemical accuracy",
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"basis size $k$")
    ax.set_ylabel(r"$|E_k - E_\mathrm{FCI}|$ (Ha)")
    n_q = int(data["n_qubits"][0])
    n_e = int(data["n_electrons"][0])
    ax.set_title(
        rf"H$_n$ greedy Bell SQD: MO vs L\"owdin  "
        rf"($n_q={n_q}$, $n_e={n_e}$)"
    )
    ax.minorticks_on()
    ax.legend(loc="lower left", frameon=True, fontsize=8)

    save_figure(fig, output_stem)
    if run_dir is not None:
        meta["finished"] = utc_now()
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
