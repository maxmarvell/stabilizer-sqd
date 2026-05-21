"""Controlled two-stabilizer mixture experiment.

Build ψ(θ) = cos θ · |s₁⟩ + sin θ · |s₂⟩ (renormalised) for two stabilizer
states |s₁⟩, |s₂⟩ chosen from one of three families, sweep θ ∈ [0, π/2],
and measure sampling + method diagnostics at a geometric ladder of Bell
sample budgets.

Endpoints (θ = 0, π/2) are pure stabilizers and serve as sanity checks. At
intermediate θ ψ is a deliberately-constructed non-stabilizer whose
two-stabilizer structure is known exactly, so we can ask: does bell-greedy
recover |s₁⟩ and |s₂⟩ as members of its basis? What's L_head doing?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import qulacs
import stim

from scilib.io import (
    atomic_write_json,
    atomic_write_npz,
    build_metadata,
    next_run_dir,
    utc_now,
)
from stabilizer_sqd import symplectic
from stabilizer_sqd.magic import stabilizer_renyi_entropy
from stabilizer_sqd.methods._bell_common import make_signed_stabilizer
from stabilizer_sqd.methods.greedy import build_basis as greedy_build_basis
from stabilizer_sqd.sampling import bell_difference_sample, bell_sample
from stabilizer_sqd.subspace import (
    StabilizerState,
    bitstring_to_stabilizer,
    stabilizer_to_state_vector,
)


DEFAULT_OUTPUT_DIR = Path("data/synthetic_mixtures")
DEFAULT_N_QUBITS_LIST = [4, 6]
DEFAULT_N_THETA = 9
DEFAULT_SAMPLE_SCHEDULE = [500, 1000, 2000, 4000, 8000, 16000, 32000, 65536]
DEFAULT_N_REPS = 5
DEFAULT_K = 64
DEFAULT_MAX_LAGRANGIAN_ATTEMPTS = 500
DEFAULT_OVERLAP_THRESHOLD = 1e-8
DEFAULT_SRE_ALPHA = 2.0
DEFAULT_SEED = 0
DEFAULT_PRINT_EVERY = 1
DEFAULT_BITSTRING_1 = 0
DEFAULT_BITSTRING_2 = -1   # interpreted as 2^n - 1 (all ones) per qubit count
DEFAULT_PAIR_SEED = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument(
        "--pair-family",
        choices=["bitstrings", "comp-x", "random-clifford", "overlapping"],
        required=True,
    )
    p.add_argument("--bitstring-1", type=int, default=DEFAULT_BITSTRING_1)
    p.add_argument("--bitstring-2", type=int, default=DEFAULT_BITSTRING_2)
    p.add_argument("--pair-seed", type=int, default=DEFAULT_PAIR_SEED)
    p.add_argument(
        "--n-qubits-list", type=int, nargs="+", default=DEFAULT_N_QUBITS_LIST
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--theta-values",
        type=float,
        nargs="+",
        default=None,
        help="Explicit list of θ values (radians). Mutually exclusive with --n-theta.",
    )
    group.add_argument(
        "--n-theta",
        type=int,
        default=DEFAULT_N_THETA,
        help="Number of regularly-spaced θ in [0, π/2] (endpoints included).",
    )
    p.add_argument(
        "--sample-schedule",
        type=int,
        nargs="+",
        default=DEFAULT_SAMPLE_SCHEDULE,
    )
    p.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    p.add_argument(
        "--K",
        type=int,
        default=DEFAULT_K,
        help="n_subspaces cap for bell-greedy basis recovery.",
    )
    p.add_argument(
        "--max-lagrangian-attempts",
        type=int,
        default=DEFAULT_MAX_LAGRANGIAN_ATTEMPTS,
    )
    p.add_argument(
        "--overlap-threshold", type=float, default=DEFAULT_OVERLAP_THRESHOLD
    )
    p.add_argument("--sre-alpha", type=float, default=DEFAULT_SRE_ALPHA)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--print-every", type=int, default=DEFAULT_PRINT_EVERY)
    p.add_argument(
        "--sampler",
        choices=["bell", "bell-difference"],
        default="bell",
        help="bell: greedy sees Ξ_P. bell-difference: greedy sees W = Ξ * Ξ.",
    )
    return p.parse_args()


_SAMPLER_FN = {
    "bell": bell_sample,
    "bell-difference": bell_difference_sample,
}


# ---------- endpoint state construction ----------


def _random_clifford_state(n_qubits: int, seed: int) -> qulacs.QuantumState:
    """U|0⟩^N where U is a random Clifford built from a numpy-seeded chain of
    {H, S, CNOT}. ``stim.Tableau.random`` doesn't take a seed, so we build the
    Clifford ourselves to keep ``--pair-seed`` reproducible. Depth 20·N is
    well past the mixing time for 1-qubit + CNOT random circuits on N qubits.
    """
    rng = np.random.default_rng(seed)
    sim = stim.TableauSimulator()
    for _ in range(20 * n_qubits):
        op = int(rng.integers(0, 3))
        if op == 0:
            sim.h(int(rng.integers(0, n_qubits)))
        elif op == 1:
            sim.s(int(rng.integers(0, n_qubits)))
        else:
            a, b = (int(x) for x in rng.choice(n_qubits, size=2, replace=False))
            sim.cnot(a, b)
    amps = np.asarray(sim.state_vector(endian="little"), dtype=np.complex128)
    state = qulacs.QuantumState(n_qubits)
    state.load(amps.tolist())
    return state


def _plus_state_vector(n_qubits: int) -> np.ndarray:
    return np.ones(1 << n_qubits, dtype=np.complex128) / np.sqrt(1 << n_qubits)


def _half_z_half_x_state_vector(n_qubits: int) -> np.ndarray:
    """|0⟩^(n_qubits // 2) ⊗ |+⟩^(n_qubits - n_qubits // 2). Z-stab on the
    low-index half, X-stab on the high-index half. Stabilizer subgroup
    intersects |0⟩^N at ⟨Z_0, …, Z_{half_z-1}⟩ — partial Lagrangian overlap.

    Little-endian qubit convention (qubit i ↔ bit i): non-zero amplitudes
    only on bitstrings whose low `half_z` bits are 0.
    """
    half_z = n_qubits // 2
    half_x = n_qubits - half_z
    dim = 1 << n_qubits
    vec = np.zeros(dim, dtype=np.complex128)
    mask = (1 << half_z) - 1
    amp = 1.0 / np.sqrt(1 << half_x)
    for b in range(dim):
        if (b & mask) == 0:
            vec[b] = amp
    return vec


def build_pair(
    family: str, n_qubits: int, args: argparse.Namespace
) -> tuple[np.ndarray, np.ndarray]:
    """Return (v1, v2) — state vectors of the two stabilizer endpoints."""
    if family == "bitstrings":
        b1 = args.bitstring_1
        b2 = args.bitstring_2
        if b2 < 0:
            b2 = (1 << n_qubits) - 1
        if not (0 <= b1 < (1 << n_qubits)):
            sys.exit(f"--bitstring-1={b1} out of range for n_qubits={n_qubits}")
        if not (0 <= b2 < (1 << n_qubits)):
            sys.exit(f"--bitstring-2={b2} out of range for n_qubits={n_qubits}")
        s1 = stabilizer_to_state_vector(bitstring_to_stabilizer(b1, n_qubits))
        s2 = stabilizer_to_state_vector(bitstring_to_stabilizer(b2, n_qubits))
        return (
            np.asarray(s1.get_vector(), dtype=np.complex128),
            np.asarray(s2.get_vector(), dtype=np.complex128),
        )
    if family == "comp-x":
        s1 = stabilizer_to_state_vector(bitstring_to_stabilizer(0, n_qubits))
        v1 = np.asarray(s1.get_vector(), dtype=np.complex128)
        v2 = _plus_state_vector(n_qubits)
        return v1, v2
    if family == "overlapping":
        s1 = stabilizer_to_state_vector(bitstring_to_stabilizer(0, n_qubits))
        v1 = np.asarray(s1.get_vector(), dtype=np.complex128)
        v2 = _half_z_half_x_state_vector(n_qubits)
        return v1, v2
    if family == "random-clifford":
        seed = args.pair_seed
        s1 = _random_clifford_state(n_qubits, seed)
        s2 = _random_clifford_state(n_qubits, seed + 1)
        return (
            np.asarray(s1.get_vector(), dtype=np.complex128),
            np.asarray(s2.get_vector(), dtype=np.complex128),
        )
    sys.exit(f"unknown pair-family {family!r}")


def mix(v1: np.ndarray, v2: np.ndarray, theta: float) -> np.ndarray:
    psi = np.cos(theta) * v1 + np.sin(theta) * v2
    norm = float(np.linalg.norm(psi))
    if norm < 1e-12:
        raise RuntimeError(
            f"mix: cos θ v₁ + sin θ v₂ has zero norm at θ={theta}; v₁, v₂ may be anti-aligned"
        )
    return psi / norm


def vec_to_qulacs(v: np.ndarray, n_qubits: int) -> qulacs.QuantumState:
    state = qulacs.QuantumState(n_qubits)
    state.load(v.astype(np.complex128).tolist())
    return state


# ---------- diagnostics ----------


def computational_basis_entropy_from_vec(psi_vec: np.ndarray) -> float:
    p = psi_vec.real ** 2 + psi_vec.imag ** 2
    p = p[p > 0.0]
    return float(-(p * np.log2(p)).sum())


def graph_diagnostics(G) -> tuple[int, float]:
    V = G.number_of_nodes()
    if V < 2:
        return V, float("nan")
    E = G.number_of_edges()
    return V, 2.0 * E / (V * (V - 1))


def lagrangian_count_full_rank(
    G, n_qubits: int, max_attempts: int, seed: int
) -> int:
    V = G.number_of_nodes()
    if V == 0:
        return 0
    rng = np.random.default_rng(seed)
    subspaces = greedy_build_basis(
        G, n_qubits, 10 ** 9, rng, 0.0, min(V, max_attempts)
    )
    return sum(1 for s in subspaces if len(s) == n_qubits)


def recover_basis_overlaps(
    G,
    psi: qulacs.QuantumState,
    psi_vec: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    n_qubits: int,
    K: int,
    overlap_threshold: float,
    seed: int,
) -> dict[str, float]:
    """Run bell-greedy basis recovery on G, then compute overlaps with ψ, s₁, s₂."""
    rng = np.random.default_rng(seed)
    sym_subspaces = greedy_build_basis(G, n_qubits, K, rng, 0.0, K * 100)
    full = [s for s in sym_subspaces if len(s) == n_qubits]
    if not full:
        return {
            "max_overlap_psi": float("nan"),
            "max_overlap_s1": float("nan"),
            "max_overlap_s2": float("nan"),
            "cumulative_overlap_psi": float("nan"),
            "basis_size": 0,
        }
    basis_vecs = []
    for sym_gens in full:
        stab = make_signed_stabilizer(sym_gens, n_qubits, psi)
        bv = np.asarray(
            stabilizer_to_state_vector(stab).get_vector(), dtype=np.complex128
        )
        basis_vecs.append(bv)
    B = np.stack(basis_vecs, axis=0)            # (K_eff, dim)
    M = B.conj() @ psi_vec                       # (K_eff,)  ⟨ψ_i|ψ⟩
    overlaps_psi = np.abs(M) ** 2
    overlaps_s1 = np.abs(B.conj() @ v1) ** 2
    overlaps_s2 = np.abs(B.conj() @ v2) ** 2
    S = B.conj() @ B.T                           # (K_eff, K_eff) Gram matrix
    try:
        c = np.linalg.solve(
            S + overlap_threshold * np.eye(S.shape[0]), M
        )
        cumulative = float(np.real(c.conj() @ M))
    except np.linalg.LinAlgError:
        cumulative = float("nan")
    return {
        "max_overlap_psi": float(np.max(overlaps_psi)),
        "max_overlap_s1": float(np.max(overlaps_s1)),
        "max_overlap_s2": float(np.max(overlaps_s2)),
        "cumulative_overlap_psi": cumulative,
        "basis_size": len(full),
    }


# ---------- main ----------


def main() -> None:
    args = parse_args()

    if args.theta_values is not None:
        theta_values = list(args.theta_values)
    else:
        theta_values = list(np.linspace(0.0, np.pi / 2.0, args.n_theta).tolist())

    if args.resume is not None:
        run_dir = args.resume
        if not run_dir.exists():
            sys.exit(f"--resume: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        a = meta["args"]
        pair_family = a["pair_family"]
        bitstring_1 = a["bitstring_1"]
        bitstring_2 = a["bitstring_2"]
        pair_seed = a["pair_seed"]
        n_qubits_list = list(a["n_qubits_list"])
        theta_values = list(a.get("theta_values") or [])
        if not theta_values:
            theta_values = list(
                np.linspace(0.0, np.pi / 2.0, a["n_theta"]).tolist()
            )
        sample_schedule = list(a["sample_schedule"])
        n_reps = a["n_reps"]
        K = a["K"]
        max_lagrangian_attempts = a["max_lagrangian_attempts"]
        overlap_threshold = a["overlap_threshold"]
        sre_alpha = a["sre_alpha"]
        base_seed = a["seed"]
        sampler = a.get("sampler", "bell")
        print_every = args.print_every
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        print(f"[resume] {run_dir}")
    else:
        run_dir = next_run_dir(
            args.output_dir / args.pair_family, tag=args.tag
        )
        pair_family = args.pair_family
        bitstring_1 = args.bitstring_1
        bitstring_2 = args.bitstring_2
        pair_seed = args.pair_seed
        n_qubits_list = list(args.n_qubits_list)
        sample_schedule = list(args.sample_schedule)
        n_reps = args.n_reps
        K = args.K
        max_lagrangian_attempts = args.max_lagrangian_attempts
        overlap_threshold = args.overlap_threshold
        sre_alpha = args.sre_alpha
        base_seed = args.seed
        sampler = args.sampler
        print_every = args.print_every

        N_n = len(n_qubits_list)
        N_t = len(theta_values)
        S = len(sample_schedule)
        results = {
            "n_qubits_list": np.asarray(n_qubits_list, dtype=np.int64),
            "theta_values": np.asarray(theta_values, dtype=np.float64),
            "sample_schedule": np.asarray(sample_schedule, dtype=np.int64),
            "exact_overlap_s1_s2": np.full((N_n,), np.nan),
            "exact_overlap_psi_s1": np.full((N_n, N_t), np.nan),
            "exact_overlap_psi_s2": np.full((N_n, N_t), np.nan),
            "stabilizer_renyi_entropy": np.full((N_n, N_t), np.nan),
            "bitstring_basis_entropy": np.full((N_n, N_t), np.nan),
            "pool_size": np.full((N_n, N_t, S, n_reps), -1, dtype=np.int64),
            "graph_density": np.full((N_n, N_t, S, n_reps), np.nan),
            "lagrangian_count": np.full((N_n, N_t, S, n_reps), -1, dtype=np.int64),
            "max_overlap_psi": np.full((N_n, N_t, S, n_reps), np.nan),
            "max_overlap_s1": np.full((N_n, N_t, S, n_reps), np.nan),
            "max_overlap_s2": np.full((N_n, N_t, S, n_reps), np.nan),
            "cumulative_overlap_psi": np.full((N_n, N_t, S, n_reps), np.nan),
            "completed": np.zeros((N_n, N_t, n_reps), dtype=np.uint8),
        }
        meta = build_metadata(Path(__file__), args, n_theta=len(theta_values))
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint() -> None:
        atomic_write_npz(results_path, **results)

    print(
        f"synthetic_mixtures: sampler={sampler}, family={pair_family}, N={n_qubits_list}, "
        f"n_θ={len(theta_values)}, schedule={sample_schedule}, n_reps={n_reps}, "
        f"K={K}, max_L_attempts={max_lagrangian_attempts}"
    )

    N_t = len(theta_values)
    S = len(sample_schedule)

    args_for_pair = argparse.Namespace(
        bitstring_1=bitstring_1, bitstring_2=bitstring_2, pair_seed=pair_seed
    )

    for Ni, N in enumerate(n_qubits_list):
        v1, v2 = build_pair(pair_family, N, args_for_pair)
        results["exact_overlap_s1_s2"][Ni] = float(np.abs(np.vdot(v1, v2)) ** 2)

        for ti, theta in enumerate(theta_values):
            if bool(results["completed"][Ni, ti].all()):
                Ls_last = results["lagrangian_count"][Ni, ti, -1, :]
                if (Ls_last >= 0).all():
                    print(
                        f"[N={N} θ={theta:.4f}] complete, skipping"
                    )
                    continue

            psi_vec = mix(v1, v2, float(theta))
            psi = vec_to_qulacs(psi_vec, N)

            results["exact_overlap_psi_s1"][Ni, ti] = float(
                np.abs(np.vdot(v1, psi_vec)) ** 2
            )
            results["exact_overlap_psi_s2"][Ni, ti] = float(
                np.abs(np.vdot(v2, psi_vec)) ** 2
            )
            if np.isnan(results["stabilizer_renyi_entropy"][Ni, ti]):
                if abs(theta) < 1e-12 or abs(theta - np.pi / 2.0) < 1e-12:
                    results["stabilizer_renyi_entropy"][Ni, ti] = 0.0
                else:
                    results["stabilizer_renyi_entropy"][Ni, ti] = (
                        stabilizer_renyi_entropy(psi, alpha=sre_alpha)
                    )
            if np.isnan(results["bitstring_basis_entropy"][Ni, ti]):
                results["bitstring_basis_entropy"][Ni, ti] = (
                    computational_basis_entropy_from_vec(psi_vec)
                )
            sre = float(results["stabilizer_renyi_entropy"][Ni, ti])
            bbe = float(results["bitstring_basis_entropy"][Ni, ti])
            o1 = float(results["exact_overlap_psi_s1"][Ni, ti])
            o2 = float(results["exact_overlap_psi_s2"][Ni, ti])

            print(
                f"[N={N} θ={theta:.4f}] SRE_α={sre_alpha:g}={sre:+.4f}  "
                f"H_b={bbe:+.4f}  |⟨ψ|s₁⟩|²={o1:.4f}  |⟨ψ|s₂⟩|²={o2:.4f}"
            )

            phase_idx = Ni * N_t + ti
            n_max = int(max(sample_schedule))
            for rep in range(n_reps):
                if (
                    results["completed"][Ni, ti, rep]
                    and (results["lagrangian_count"][Ni, ti, :, rep] >= 0).all()
                ):
                    continue
                seed = base_seed + phase_idx * n_reps + rep
                weyls = _SAMPLER_FN[sampler](psi, seed, n_max)
                for si, n_s in enumerate(sample_schedule):
                    G = symplectic.build_commutation_graph(
                        weyls[: int(n_s)], N
                    )
                    V, dens = graph_diagnostics(G)
                    L = lagrangian_count_full_rank(
                        G, N, max_lagrangian_attempts, seed + 12345 + si
                    )
                    rec = recover_basis_overlaps(
                        G, psi, psi_vec, v1, v2, N, K, overlap_threshold,
                        seed + 67890 + si,
                    )
                    results["pool_size"][Ni, ti, si, rep] = V
                    results["graph_density"][Ni, ti, si, rep] = dens
                    results["lagrangian_count"][Ni, ti, si, rep] = L
                    results["max_overlap_psi"][Ni, ti, si, rep] = rec[
                        "max_overlap_psi"
                    ]
                    results["max_overlap_s1"][Ni, ti, si, rep] = rec[
                        "max_overlap_s1"
                    ]
                    results["max_overlap_s2"][Ni, ti, si, rep] = rec[
                        "max_overlap_s2"
                    ]
                    results["cumulative_overlap_psi"][Ni, ti, si, rep] = rec[
                        "cumulative_overlap_psi"
                    ]
                results["completed"][Ni, ti, rep] = 1
                checkpoint()
                if rep % print_every == 0 or rep == n_reps - 1:
                    Vs = results["pool_size"][Ni, ti, :, rep]
                    ds = results["graph_density"][Ni, ti, :, rep]
                    Ls = results["lagrangian_count"][Ni, ti, :, rep]
                    ops = results["max_overlap_psi"][Ni, ti, :, rep]
                    cps = results["cumulative_overlap_psi"][Ni, ti, :, rep]
                    rows = "  ".join(
                        f"{int(n_s):>6d}:|V|={int(V):>5d} d={float(d):.4f} "
                        f"L={int(L):>4d} oψ={float(op):.3f} cψ={float(cp):.3f}"
                        for n_s, V, d, L, op, cp in zip(
                            sample_schedule, Vs, ds, Ls, ops, cps
                        )
                    )
                    print(f"  rep={rep:>2d}  {rows}")

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
