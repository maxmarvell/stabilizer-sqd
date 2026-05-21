"""Local TFIM sweep across stabilizer (bell-greedy) and bitstring expansion.

Cartesian product over (n_qubits, h, temperature, rep). Each phase point gets
the exact ground state, the stabilizer Rényi entropy of that state, and per-rep
runs of both ``find_ground_state_bell_greedy`` and ``find_ground_state_bitstring``.
For every rep we record the full Ritz curve E_k on prefixes of the returned
basis (via ``build_S_and_H`` + ``solve_gep``) and the first k where the
energy is within ``--conv-tol`` of the exact value and stationary across
``--conv-window`` consecutive steps.

For bell-greedy we also record the size of the sampled Weyl pool and the
density of its commutation graph at each (N, h, T, rep) — both
re-sampled with the same seed the method consumes, so the diagnostic refers
to exactly the pool the method built its basis from.

Constraint: pick ``n_qubits_list`` so that ``2 ** min(N) >= n_basis_states``;
otherwise the method returns a smaller basis and trailing entries of the
Ritz curve stay NaN.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import qulacs

from scilib.io import (
    atomic_write_json,
    atomic_write_npz,
    build_metadata,
    next_run_dir,
    utc_now,
)
from stabilizer_sqd import (
    BitstringConfig,
    find_ground_state_bell_greedy,
    find_ground_state_bitstring,
    symplectic,
)
from stabilizer_sqd.magic import stabilizer_renyi_entropy
from stabilizer_sqd.sampling import SamplingConfig, sample_characteristic_distribution
from stabilizer_sqd.subspace import build_S_and_H, solve_gep
from stabilizer_sqd.tfim import GroundState, build_hamiltonian, ground_state


DEFAULT_OUTPUT_DIR = Path("data/tfim/tfim_sweep")
DEFAULT_N_QUBITS_LIST = [4, 6]
DEFAULT_H_VALUES = [0.0, 0.25, 0.5, 0.75, 1.0, 2.0]
DEFAULT_TEMPS = [0.0, 0.5, 1.0]
DEFAULT_N_SAMPLES = 10_000
DEFAULT_N_BASIS_STATES = 64
DEFAULT_N_REPS = 10
DEFAULT_J = 1.0
DEFAULT_OVERLAP_THRESHOLD = 1e-8
DEFAULT_CONV_TOL = 1e-4
DEFAULT_CONV_WINDOW = 3
DEFAULT_SRE_ALPHA = 2.0
DEFAULT_PRINT_EVERY = 1
DEFAULT_SEED = 0

# Seed offsets: keep bell-greedy and bitstring streams disjoint.
BITSTRING_SEED_OFFSET = 1_000_000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--n-qubits-list", type=int, nargs="+", default=DEFAULT_N_QUBITS_LIST
    )
    p.add_argument("--h-values", type=float, nargs="+", default=DEFAULT_H_VALUES)
    p.add_argument("--temps", type=float, nargs="+", default=DEFAULT_TEMPS)
    p.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    p.add_argument("--n-basis-states", type=int, default=DEFAULT_N_BASIS_STATES)
    p.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    p.add_argument("--J", type=float, default=DEFAULT_J)
    p.add_argument("--periodic", action="store_true")
    p.add_argument(
        "--overlap-threshold", type=float, default=DEFAULT_OVERLAP_THRESHOLD
    )
    p.add_argument("--conv-tol", type=float, default=DEFAULT_CONV_TOL)
    p.add_argument("--conv-window", type=int, default=DEFAULT_CONV_WINDOW)
    p.add_argument("--sre-alpha", type=float, default=DEFAULT_SRE_ALPHA)
    p.add_argument("--print-every", type=int, default=DEFAULT_PRINT_EVERY)
    return p.parse_args()


def first_converged(
    e_k: np.ndarray, e_exact: float, tol: float, window: int
) -> int:
    """First k (1-indexed) ending a run of `window` consecutive steps for which
    BOTH |E_k - e_exact| < tol AND |E_k - E_{k-1}| < tol hold. -1 if never.

    k=1 has no predecessor, so only the distance criterion is checked there.
    """
    K = len(e_k)
    if window <= 0 or K < window:
        return -1
    streak = 0
    for idx in range(K):
        e = e_k[idx]
        if np.isnan(e) or abs(e - e_exact) >= tol:
            streak = 0
            continue
        if idx == 0:
            streak = 1
        else:
            e_prev = e_k[idx - 1]
            if np.isnan(e_prev) or abs(e - e_prev) >= tol:
                streak = 0
                continue
            streak += 1
        if streak >= window:
            return idx + 1
    return -1


def post_hoc_ritz(
    basis,
    ham,
    overlap_threshold: float,
    K: int,
    e_exact: float,
    tol: float,
    window: int,
) -> tuple[np.ndarray, int]:
    e_k = np.full(K, np.nan, dtype=np.float64)
    K_actual = min(len(basis), K)
    if K_actual < 1:
        return e_k, -1
    S, H_eff = build_S_and_H(basis[:K_actual], ham, on_add=None)
    for k in range(1, K_actual + 1):
        try:
            gep = solve_gep(H_eff[:k, :k], S[:k, :k], overlap_threshold)
            e_k[k - 1] = gep.ground_energy
        except Exception:
            e_k[k - 1] = np.nan
    return e_k, first_converged(e_k, e_exact, tol, window)


def computational_basis_entropy(state: qulacs.QuantumState) -> float:
    """Shannon entropy (in bits) of |<b|psi>|^2 over computational-basis b.

    Complement to ``stabilizer_renyi_entropy``: SRE measures spread in the
    Pauli basis (governs bell-greedy's pool quality), this measures spread in
    the computational basis (governs how many bitstrings bitstring-expansion
    needs to span ψ).  Max log2(d) = n_qubits for |+>^n (uniform paramagnet),
    0 for any computational-basis stabilizer.
    """
    psi = np.asarray(state.get_vector(), dtype=np.complex128)
    p = (psi.real ** 2 + psi.imag ** 2)
    p = p[p > 0.0]
    return float(-(p * np.log2(p)).sum())


def ising_h0_ground_state(
    n_qubits: int, J: float, periodic: bool
) -> GroundState:
    """Canonical symmetric-sector GS at h=0 with J>0: (|0..0> + |1..1>)/sqrt(2).

    Lanczos otherwise lands on an arbitrary linear combination of the two
    degenerate Z2 sectors |0..0> and |1..1>, which is generically not a
    stabilizer state — the reference state then has non-zero magic and the
    SRE measurement at h=0 spuriously deviates from its analytic value of 0.
    We substitute the canonical symmetric GHZ-like stabilizer instead.

    Energy: each Z_i Z_{i+1} = +1 on |0..0> and |1..1> alike, so the FM Ising
    ground energy is -J * (number of bonds).
    """
    dim = 1 << n_qubits
    vec = np.zeros(dim, dtype=np.complex128)
    vec[0] = 1.0 / np.sqrt(2)
    vec[dim - 1] = 1.0 / np.sqrt(2)
    state = qulacs.QuantumState(n_qubits)
    state.load(vec.tolist())
    n_bonds = n_qubits if (periodic and n_qubits > 2) else n_qubits - 1
    return GroundState(energy=-J * n_bonds, state=state)


def bell_greedy_graph_diag(
    reference_state, n_qubits: int, n_samples: int, seed: int
) -> tuple[int, float]:
    """Re-sample the Weyl pool with the same seed bell-greedy will consume,
    then return (|pool| over non-identity Weyls, commutation-graph density).
    """
    smpl = SamplingConfig(n_samples=n_samples, seed=seed)
    pool = sample_characteristic_distribution(reference_state, smpl)
    bits = [w.bits for w in pool.keys() if w.bits != 0]
    V = len(bits)
    if V < 2:
        return V, float("nan")
    edges = 0
    for i in range(V):
        a = bits[i]
        for j in range(i + 1, V):
            if not symplectic.anticommutes(a, bits[j], n_qubits):
                edges += 1
    return V, edges / (V * (V - 1) // 2)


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
        temps = list(a["temps"])
        n_samples = a["n_samples"]
        K = a["n_basis_states"]
        n_reps = a["n_reps"]
        J = a["J"]
        periodic = a["periodic"]
        overlap_threshold = a["overlap_threshold"]
        conv_tol = a["conv_tol"]
        conv_window = a["conv_window"]
        sre_alpha = a["sre_alpha"]
        base_seed = a["seed"]
        print_every = args.print_every
        data = np.load(run_dir / "results.npz")
        results = {k: data[k].copy() for k in data.files}
        if "bitstring_basis_entropy" not in results:
            results["bitstring_basis_entropy"] = np.full(
                results["exact_energy"].shape, np.nan
            )
        print(f"[resume] {run_dir}")
    else:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        n_qubits_list = list(args.n_qubits_list)
        h_values = list(args.h_values)
        temps = list(args.temps)
        n_samples = args.n_samples
        K = args.n_basis_states
        n_reps = args.n_reps
        J = args.J
        periodic = args.periodic
        overlap_threshold = args.overlap_threshold
        conv_tol = args.conv_tol
        conv_window = args.conv_window
        sre_alpha = args.sre_alpha
        base_seed = args.seed
        print_every = args.print_every

        N_n = len(n_qubits_list)
        N_h = len(h_values)
        N_T = len(temps)
        results = {
            "n_qubits_list": np.asarray(n_qubits_list, dtype=np.int64),
            "h_values": np.asarray(h_values, dtype=np.float64),
            "temps": np.asarray(temps, dtype=np.float64),
            "exact_energy": np.full((N_n, N_h), np.nan),
            "stabilizer_renyi_entropy": np.full((N_n, N_h), np.nan),
            "bitstring_basis_entropy": np.full((N_n, N_h), np.nan),
            "bell_greedy_ritz_energy": np.full((N_n, N_h, N_T, n_reps, K), np.nan),
            "bell_greedy_converged_k": np.full((N_n, N_h, N_T, n_reps), -1, dtype=np.int64),
            "bell_greedy_pool_size": np.full((N_n, N_h, N_T, n_reps), -1, dtype=np.int64),
            "bell_greedy_graph_density": np.full((N_n, N_h, N_T, n_reps), np.nan),
            "bell_greedy_completed": np.zeros((N_n, N_h, N_T, n_reps), dtype=np.uint8),
            "bitstring_ritz_energy": np.full((N_n, N_h, n_reps, K), np.nan),
            "bitstring_converged_k": np.full((N_n, N_h, n_reps), -1, dtype=np.int64),
            "bitstring_completed": np.zeros((N_n, N_h, n_reps), dtype=np.uint8),
        }
        meta = build_metadata(Path(__file__), args)
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint() -> None:
        atomic_write_npz(results_path, **results)

    print(
        f"tfim_sweep: N={n_qubits_list}, h={h_values}, T={temps}, "
        f"K={K}, n_reps={n_reps}, J={J}, periodic={periodic}, "
        f"conv_tol={conv_tol}, conv_window={conv_window}, "
        f"sre_alpha={sre_alpha}, n_samples={n_samples}"
    )

    N_h = len(h_values)
    N_T = len(temps)

    for Ni, N in enumerate(n_qubits_list):
        if (1 << N) < K:
            print(
                f"[warn] N={N}: 2^N={1 << N} < K={K}; basis will cap at 2^N "
                f"and trailing Ritz entries will be NaN."
            )
        for hi, h in enumerate(h_values):
            bg_done = bool(results["bell_greedy_completed"][Ni, hi].all())
            bs_done = bool(results["bitstring_completed"][Ni, hi].all())
            sre_done = not np.isnan(results["stabilizer_renyi_entropy"][Ni, hi])
            bbe_done = not np.isnan(results["bitstring_basis_entropy"][Ni, hi])
            if bg_done and bs_done and sre_done and bbe_done:
                print(f"[N={N} h={h:+.3f}] already complete, skipping")
                continue

            ham = build_hamiltonian(N, J=J, h=h, periodic=periodic)
            if h == 0.0 and J > 0.0:
                gs = ising_h0_ground_state(N, J, periodic)
            else:
                gs = ground_state(ham, N)
            results["exact_energy"][Ni, hi] = gs.energy
            if np.isnan(results["stabilizer_renyi_entropy"][Ni, hi]):
                results["stabilizer_renyi_entropy"][Ni, hi] = stabilizer_renyi_entropy(
                    gs.state, alpha=sre_alpha
                )
            if np.isnan(results["bitstring_basis_entropy"][Ni, hi]):
                results["bitstring_basis_entropy"][Ni, hi] = computational_basis_entropy(
                    gs.state
                )
            sre = float(results["stabilizer_renyi_entropy"][Ni, hi])
            bbe = float(results["bitstring_basis_entropy"][Ni, hi])

            print(
                f"[N={N} h={h:+.3f}] E_exact={gs.energy:+.6f}  "
                f"SRE_α={sre_alpha:g}={sre:+.4f}  H_b={bbe:+.4f}"
            )

            for rep in range(n_reps):
                if results["bitstring_completed"][Ni, hi, rep]:
                    continue
                bs_idx = (Ni * N_h + hi) * n_reps + rep
                cfg = BitstringConfig(
                    n_qubits=N,
                    n_samples=n_samples,
                    n_basis_states=K,
                    seed=base_seed + BITSTRING_SEED_OFFSET + bs_idx,
                    overlap_threshold=overlap_threshold,
                )
                result = find_ground_state_bitstring(ham, gs.state, cfg)
                e_k, conv_k = post_hoc_ritz(
                    result.basis, ham, overlap_threshold, K,
                    gs.energy, conv_tol, conv_window,
                )
                results["bitstring_ritz_energy"][Ni, hi, rep, :] = e_k
                results["bitstring_converged_k"][Ni, hi, rep] = conv_k
                results["bitstring_completed"][Ni, hi, rep] = 1
                if rep % print_every == 0 or rep == n_reps - 1:
                    conv_str = f"k*={conv_k}" if conv_k > 0 else "k*=—"
                    print(
                        f"  bitstring rep={rep:>2d}: |basis|={len(result.basis):>3d}  "
                        f"E_K={result.ground_energy:+.6f}  "
                        f"ΔE={result.ground_energy - gs.energy:+.3e}  {conv_str}"
                    )

            for Ti, T in enumerate(temps):
                for rep in range(n_reps):
                    if results["bell_greedy_completed"][Ni, hi, Ti, rep]:
                        continue
                    bg_idx = ((Ni * N_h + hi) * N_T + Ti) * n_reps + rep
                    bg_seed = base_seed + bg_idx
                    pool_size, density = bell_greedy_graph_diag(
                        gs.state, N, n_samples, bg_seed
                    )
                    result = find_ground_state_bell_greedy(
                        ham,
                        gs.state,
                        n_qubits=N,
                        n_samples=n_samples,
                        max_basis_states=K,
                        seed=bg_seed,
                        threshold=overlap_threshold,
                        temp=T,
                    )
                    e_k, conv_k = post_hoc_ritz(
                        result.basis, ham, overlap_threshold, K,
                        gs.energy, conv_tol, conv_window,
                    )
                    results["bell_greedy_ritz_energy"][Ni, hi, Ti, rep, :] = e_k
                    results["bell_greedy_converged_k"][Ni, hi, Ti, rep] = conv_k
                    results["bell_greedy_pool_size"][Ni, hi, Ti, rep] = pool_size
                    results["bell_greedy_graph_density"][Ni, hi, Ti, rep] = density
                    results["bell_greedy_completed"][Ni, hi, Ti, rep] = 1
                    if rep % print_every == 0 or rep == n_reps - 1:
                        conv_str = f"k*={conv_k}" if conv_k > 0 else "k*=—"
                        density_str = (
                            f"{density:.3f}" if not np.isnan(density) else "—"
                        )
                        print(
                            f"  bell_greedy T={T:.3f} rep={rep:>2d}: "
                            f"|basis|={len(result.basis):>3d}  |pool|={pool_size}  "
                            f"density={density_str}  "
                            f"E_K={result.ground_energy:+.6f}  "
                            f"ΔE={result.ground_energy - gs.energy:+.3e}  {conv_str}"
                        )

            checkpoint()

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
