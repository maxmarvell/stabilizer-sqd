"""Side-by-side commutation graphs for three Lagrangian-relationship scenarios.

Builds ψ = (|s₁⟩ + |s₂⟩) / norm at θ = π/4 for three structurally distinct
pairs of stabilizer endpoints:

  - Same       : |0…0⟩, |1…1⟩                — identical Z-Lagrangian, different sign sectors
  - Overlapping: |0…0⟩, |0…0⟩⊗|+…+⟩          — share Z on first half, Z vs X on second half
  - Disjoint   : |0…0⟩, |+…+⟩                 — Z-Lagrangian vs X-Lagrangian, intersection = {I}

For each, draws the commutation graph of the bell-sampled Pauli pool, with
nodes coloured by which stabilizer subgroup they live in
(L₁ only / L₂ only / L₁ ∩ L₂ / neither — i.e. cross-term Paulis driven by
the off-diagonal ⟨s₁|P|s₂⟩ of the mixture). Title annotations carry
|V|, density, L_head, SRE so the structural progression is legible
at a glance.

Defaults are N=4, n_samples=5000 — gives 15-40 nodes per panel, suitable
for spring layout.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import qulacs

from scilib.io import atomic_write_json, build_metadata, next_run_dir, utc_now
from scilib.plotting import (
    WONG_BLACK,
    WONG_BLUE,
    WONG_GREEN,
    WONG_VERMILION,
    apply_style,
    save_figure,
)

# Sibling import: helpers + state constructors live in synthetic_mixtures.py
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthetic_mixtures import (  # noqa: E402
    build_pair,
    graph_diagnostics,
    lagrangian_count_full_rank,
    mix,
    vec_to_qulacs,
)

from stabilizer_sqd import symplectic  # noqa: E402
from stabilizer_sqd.magic import stabilizer_renyi_entropy  # noqa: E402
from stabilizer_sqd.methods._bell_common import (  # noqa: E402
    pauli_to_qulacs_string,
    symplectic_to_pauli,
)
from stabilizer_sqd.sampling import bell_difference_sample, bell_sample  # noqa: E402


apply_style()


SCENARIOS = [
    {"name": "Same Lagrangian", "family": "bitstrings"},
    {"name": "Overlapping", "family": "overlapping"},
    {"name": "Disjoint", "family": "comp-x"},
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-qubits", type=int, default=4)
    p.add_argument("--n-samples", type=int, default=5000)
    p.add_argument("--theta", type=float, default=float(np.pi / 4))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--sampler",
        choices=["bell", "bell-difference"],
        default="bell",
        help="bell: samples Ξ_P. bell-difference: samples the auto-convolution"
        " W = Ξ * Ξ (Weyl difference of two Bell shots).",
    )
    p.add_argument("--max-lagrangian-attempts", type=int, default=500)
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--tag", type=str, default=None)
    return p.parse_args()


_SAMPLER_FN = {
    "bell": bell_sample,
    "bell-difference": bell_difference_sample,
}

_SAMPLER_TITLE = {
    "bell": r"$\Xi_P = |\langle\psi|P|\psi\rangle|^2/d$",
    "bell-difference": r"$W = \Xi * \Xi$",
}


def membership(
    bits: int,
    n_qubits: int,
    s1: qulacs.QuantumState,
    s2: qulacs.QuantumState,
    threshold: float = 0.5,
) -> str:
    """Return one of {"both", "s1", "s2", "neither"} for Pauli with given bits."""
    P_stim = symplectic_to_pauli(bits, n_qubits, sign=False)
    P_str = pauli_to_qulacs_string(P_stim)
    obs = qulacs.Observable(n_qubits)
    obs.add_operator(1.0, P_str)
    e1 = abs(float(obs.get_expectation_value(s1).real))
    e2 = abs(float(obs.get_expectation_value(s2).real))
    in1 = e1 > threshold
    in2 = e2 > threshold
    if in1 and in2:
        return "both"
    if in1:
        return "s1"
    if in2:
        return "s2"
    return "neither"


_NODE_COLOR = {
    "both": WONG_GREEN,
    "s1": WONG_BLUE,
    "s2": WONG_VERMILION,
    "neither": WONG_BLACK,
}


def build_scenario_panel(
    scenario: dict,
    n_qubits: int,
    theta: float,
    n_samples: int,
    seed: int,
    max_lagrangian_attempts: int,
    sampler: str,
):
    """Return (G, node_colors, node_sizes, V, density, L, SRE, ⟨s₁|s₂⟩²) for a scenario."""
    args_for_pair = argparse.Namespace(
        bitstring_1=0, bitstring_2=-1, pair_seed=seed
    )
    v1, v2 = build_pair(scenario["family"], n_qubits, args_for_pair)
    s1 = vec_to_qulacs(v1, n_qubits)
    s2 = vec_to_qulacs(v2, n_qubits)
    psi_vec = mix(v1, v2, theta)
    psi = vec_to_qulacs(psi_vec, n_qubits)

    weyls = _SAMPLER_FN[sampler](psi, seed, n_samples)
    G = symplectic.build_commutation_graph(weyls, n_qubits)
    V, density = graph_diagnostics(G)
    L = lagrangian_count_full_rank(G, n_qubits, max_lagrangian_attempts, seed)
    sre = float(stabilizer_renyi_entropy(psi, alpha=2.0))
    s12_sq = float(np.abs(np.vdot(v1, v2)) ** 2)

    weights = np.array(
        [float(G.nodes[n]["weight"]) for n in G.nodes],
        dtype=np.float64,
    )
    if weights.size > 0:
        sizes = 40.0 + 250.0 * (weights / weights.max())
    else:
        sizes = np.array([])

    node_colors = [
        _NODE_COLOR[membership(n, n_qubits, s1, s2)] for n in G.nodes
    ]

    return {
        "G": G,
        "node_colors": node_colors,
        "node_sizes": sizes,
        "V": V,
        "density": density,
        "L": L,
        "sre": sre,
        "s12_sq": s12_sq,
    }


def main() -> None:
    args = parse_args()
    run_dir = next_run_dir(args.output_dir, tag=args.tag)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    panels = []
    for ax, scenario in zip(axes, SCENARIOS):
        panel = build_scenario_panel(
            scenario,
            args.n_qubits,
            args.theta,
            args.n_samples,
            args.seed,
            args.max_lagrangian_attempts,
            args.sampler,
        )
        panels.append((scenario, panel))
        G = panel["G"]
        pos = nx.spring_layout(G, seed=args.seed, k=1.2 / np.sqrt(max(G.number_of_nodes(), 1)))
        nx.draw_networkx_edges(
            G, pos, ax=ax, alpha=0.15, width=0.6, edge_color="0.4"
        )
        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax,
            node_color=panel["node_colors"],
            node_size=panel["node_sizes"],
            linewidths=0.6,
            edgecolors="white",
        )
        ax.set_title(
            rf"{scenario['name']}"
            "\n"
            rf"$|V|={panel['V']},\ d={panel['density']:.3f},\ "
            rf"L_\mathrm{{head}}={panel['L']},\ M_2={panel['sre']:.2f}$"
            "\n"
            rf"$|\langle s_1|s_2\rangle|^2={panel['s12_sq']:.3f}$",
            fontsize=10,
        )
        ax.axis("off")

    legend_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=WONG_BLUE,
                   markersize=8, markeredgecolor="white",
                   label=r"$P \in \mathcal{S}(s_1)$ only"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=WONG_VERMILION,
                   markersize=8, markeredgecolor="white",
                   label=r"$P \in \mathcal{S}(s_2)$ only"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=WONG_GREEN,
                   markersize=8, markeredgecolor="white",
                   label=r"$P \in \mathcal{S}(s_1) \cap \mathcal{S}(s_2)$"),
        plt.Line2D([0], [0], marker="o", linestyle="", color=WONG_BLACK,
                   markersize=8, markeredgecolor="white",
                   label=r"$P \notin \mathcal{S}(s_1) \cup \mathcal{S}(s_2)$"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=9,
    )
    fig.suptitle(
        rf"Commutation graph of $\psi = (\cos\theta\,|s_1\rangle + "
        rf"\sin\theta\,|s_2\rangle)/\|\cdot\|$, "
        rf"$N={args.n_qubits}$, $\theta=\pi/4$, "
        rf"$n_\mathrm{{samples}}={args.n_samples}$, "
        rf"sampler: {args.sampler} ({_SAMPLER_TITLE[args.sampler]})",
        y=1.02,
    )
    plt.tight_layout()

    out_stem = run_dir / "lagrangian_scenarios"
    save_figure(fig, out_stem)
    plt.close(fig)

    meta = build_metadata(
        Path(__file__),
        args,
        finished=utc_now(),
        scenario_summary=[
            {
                "name": s["name"],
                "family": s["family"],
                "V": int(p["V"]),
                "density": float(p["density"]),
                "L_head": int(p["L"]),
                "SRE_alpha2": float(p["sre"]),
                "overlap_s1_s2_sq": float(p["s12_sq"]),
            }
            for s, p in panels
        ],
    )
    atomic_write_json(run_dir / "metadata.json", meta)

    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
