"""Saturation sweep: bell-sampled commutation-graph density vs sample budget.

For each (N, h) point on the TFIM phase line we compute the exact ground
state, its stabilizer Rényi entropy, and the commutation graph of the
characteristic distribution sampled at a geometric schedule of
``n_samples``. As ``n_samples`` grows the sampled Weyl support saturates
toward the full support of the distribution, and the graph density on
that support converges to the true (state-dependent) value. Plotting
density vs sample budget reveals when each phase point has saturated and
lets us read off the magic-vs-density relationship in the saturated
regime.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scilib.io import (
    atomic_write_json,
    atomic_write_npz,
    build_metadata,
    next_run_dir,
    utc_now,
)
from stabilizer_sqd import symplectic
from stabilizer_sqd.magic import stabilizer_renyi_entropy
from stabilizer_sqd.methods.greedy import build_basis as greedy_build_basis
from stabilizer_sqd.sampling import bell_sample
from stabilizer_sqd.tfim import build_hamiltonian, ground_state


DEFAULT_OUTPUT_DIR = Path("data/magic_vs_density/saturation")
DEFAULT_N_QUBITS_LIST = [4, 6, 8]
DEFAULT_H_VALUES = [0.01, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
DEFAULT_SAMPLE_SCHEDULE = [500, 1000, 2000, 4000, 8000, 16000, 32000, 65536]
DEFAULT_N_REPS = 5
DEFAULT_J = 1.0
DEFAULT_SRE_ALPHA = 2.0
DEFAULT_SEED = 0
DEFAULT_PRINT_EVERY = 1
DEFAULT_MAX_LAGRANGIAN_ATTEMPTS = 500


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument(
        "--n-qubits-list", type=int, nargs="+", default=DEFAULT_N_QUBITS_LIST
    )
    p.add_argument("--h-values", type=float, nargs="+", default=DEFAULT_H_VALUES)
    p.add_argument(
        "--sample-schedule",
        type=int,
        nargs="+",
        default=DEFAULT_SAMPLE_SCHEDULE,
        help="Geometric n_samples ladder; density is recorded at each entry.",
    )
    p.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    p.add_argument("--J", type=float, default=DEFAULT_J)
    p.add_argument("--periodic", action="store_true")
    p.add_argument("--sre-alpha", type=float, default=DEFAULT_SRE_ALPHA)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--print-every", type=int, default=DEFAULT_PRINT_EVERY)
    p.add_argument(
        "--max-lagrangian-attempts",
        type=int,
        default=DEFAULT_MAX_LAGRANGIAN_ATTEMPTS,
        help=(
            "Per-prefix cap on bell-greedy seeds when enumerating L_head. "
            "Larger = tighter lower bound on the true Lagrangian count, "
            "more compute."
        ),
    )
    return p.parse_args()


def graph_diagnostics(G) -> tuple[int, float]:
    """(|V|, density) of an already-built commutation graph."""
    V = G.number_of_nodes()
    if V < 2:
        return V, float("nan")
    E = G.number_of_edges()
    return V, 2.0 * E / (V * (V - 1))


def lagrangian_count(
    G, n_qubits: int, max_attempts: int, seed: int
) -> int:
    """Number of distinct *full-rank* Lagrangian subspaces bell-greedy
    (T=0, argmax seed order) extracts from this commutation graph,
    capped at ``max_attempts`` seeds. Under-rank generator sets (the
    greedy walk dies before reaching ``n_qubits`` independent
    generators) are dropped — only true Lagrangians count, since those
    are what populate bell-greedy's basis.
    """
    V = G.number_of_nodes()
    if V == 0:
        return 0
    rng = np.random.default_rng(seed)
    subspaces = greedy_build_basis(
        G,
        n_qubits,
        10 ** 9,
        rng,
        0.0,
        min(V, max_attempts),
    )
    return sum(1 for s in subspaces if len(s) == n_qubits)


def main() -> None:
    args = parse_args()

    if args.resume is not None:
        run_dir = args.resume
        if not run_dir.exists():
            sys.exit(f"--resume: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        a = meta["args"]
        n_qubits_list = list(a["n_qubits_list"])
        h_values = list(a["h_values"])
        sample_schedule = list(a["sample_schedule"])
        n_reps = a["n_reps"]
        J = a["J"]
        periodic = a["periodic"]
        sre_alpha = a["sre_alpha"]
        base_seed = a["seed"]
        print_every = args.print_every
        max_lagrangian_attempts = args.max_lagrangian_attempts
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        if "lagrangian_count" not in results:
            results["lagrangian_count"] = np.full(
                results["pool_size"].shape, -1, dtype=np.int64
            )
        print(f"[resume] {run_dir}")
    else:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        n_qubits_list = list(args.n_qubits_list)
        h_values = list(args.h_values)
        sample_schedule = list(args.sample_schedule)
        n_reps = args.n_reps
        J = args.J
        periodic = args.periodic
        sre_alpha = args.sre_alpha
        base_seed = args.seed
        print_every = args.print_every
        max_lagrangian_attempts = args.max_lagrangian_attempts

        N_n = len(n_qubits_list)
        N_h = len(h_values)
        S = len(sample_schedule)
        results = {
            "n_qubits_list": np.asarray(n_qubits_list, dtype=np.int64),
            "h_values": np.asarray(h_values, dtype=np.float64),
            "sample_schedule": np.asarray(sample_schedule, dtype=np.int64),
            "exact_energy": np.full((N_n, N_h), np.nan),
            "stabilizer_renyi_entropy": np.full((N_n, N_h), np.nan),
            "pool_size": np.full((N_n, N_h, S, n_reps), -1, dtype=np.int64),
            "graph_density": np.full((N_n, N_h, S, n_reps), np.nan),
            "lagrangian_count": np.full((N_n, N_h, S, n_reps), -1, dtype=np.int64),
            "completed": np.zeros((N_n, N_h, n_reps), dtype=np.uint8),
        }
        meta = build_metadata(Path(__file__), args)
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint() -> None:
        atomic_write_npz(results_path, **results)

    N_n = len(n_qubits_list)
    N_h = len(h_values)
    S = len(sample_schedule)

    print(
        f"magic_vs_density_saturation: N={n_qubits_list}, h={h_values}, "
        f"schedule={sample_schedule}, n_reps={n_reps}, J={J}, "
        f"periodic={periodic}, sre_alpha={sre_alpha}"
    )

    def rep_complete(Ni: int, hi: int, rep: int) -> bool:
        return bool(results["completed"][Ni, hi, rep]) and bool(
            (results["lagrangian_count"][Ni, hi, :, rep] >= 0).all()
        )

    for Ni, N in enumerate(n_qubits_list):
        for hi, h in enumerate(h_values):
            if all(rep_complete(Ni, hi, r) for r in range(n_reps)):
                print(f"[N={N} h={h:+.3f}] complete, skipping")
                continue

            ham = build_hamiltonian(N, J=J, h=h, periodic=periodic)
            gs = ground_state(ham, N)
            results["exact_energy"][Ni, hi] = gs.energy
            if np.isnan(results["stabilizer_renyi_entropy"][Ni, hi]):
                results["stabilizer_renyi_entropy"][Ni, hi] = stabilizer_renyi_entropy(
                    gs.state, alpha=sre_alpha
                )
            sre = float(results["stabilizer_renyi_entropy"][Ni, hi])

            print(
                f"[N={N} h={h:+.3f}] E_exact={gs.energy:+.6f}  "
                f"SRE_α={sre_alpha:g}={sre:+.4f}"
            )

            phase_idx = Ni * N_h + hi
            n_max = int(max(sample_schedule))
            for rep in range(n_reps):
                if rep_complete(Ni, hi, rep):
                    continue
                seed = base_seed + phase_idx * n_reps + rep
                weyls = bell_sample(gs.state, seed, n_max)
                for si, n_s in enumerate(sample_schedule):
                    G = symplectic.build_commutation_graph(
                        weyls[: int(n_s)], N
                    )
                    V, dens = graph_diagnostics(G)
                    L = lagrangian_count(
                        G, N, max_lagrangian_attempts, seed + 12345 + si
                    )
                    results["pool_size"][Ni, hi, si, rep] = V
                    results["graph_density"][Ni, hi, si, rep] = dens
                    results["lagrangian_count"][Ni, hi, si, rep] = L
                results["completed"][Ni, hi, rep] = 1
                checkpoint()
                if rep % print_every == 0 or rep == n_reps - 1:
                    Vs = results["pool_size"][Ni, hi, :, rep]
                    ds = results["graph_density"][Ni, hi, :, rep]
                    Ls = results["lagrangian_count"][Ni, hi, :, rep]
                    rows = "  ".join(
                        f"{int(n_s):>6d}:|V|={int(V):>5d} d={float(d):.4f} L={int(L):>4d}"
                        for n_s, V, d, L in zip(sample_schedule, Vs, ds, Ls)
                    )
                    print(f"  rep={rep:>2d}  {rows}")

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
