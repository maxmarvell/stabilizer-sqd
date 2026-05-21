"""Bell-greedy TFIM sweep over (N, h, T) for SLURM array jobs.

The sweep over (n_qubits, h, temperature) is flattened into a deterministic
manifest. Each array task consumes one row and runs ``n_reps`` repetitions
of ``find_ground_state_bell_greedy`` at that point. Results land in
``<sweep-dir>/task_NNNN/results.npz`` with atomic checkpoints after every
rep, so failed array tasks can be re-queued by ID without losing progress.

Workflow
--------
1. Plan once on the login node:

       python scripts/bell_sampling/greedy/tfim.py --plan --tag run1 \
           --n-qubits-list 6 8 10 --h-values 0.5 1.0 1.5 --temps 0.0 0.5 1.0

   prints the sweep dir and ``n_tasks``.

2. Submit a SLURM array (one task per manifest row, ``%K`` controls
   concurrency):

       sbatch --array=0-$((n_tasks - 1))%32 submit.sh <sweep-dir>

   where ``submit.sh`` invokes

       python scripts/bell_sampling/greedy/tfim.py \
           --sweep-dir <sweep-dir> --task-id $SLURM_ARRAY_TASK_ID

3. Re-queue failed IDs: ``sbatch --array=12,47 submit.sh <sweep-dir>``.
   Completed reps are skipped on resume.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scilib.io import (
    atomic_write_json,
    atomic_write_npz,
    build_metadata,
    next_run_dir,
    utc_now,
)
from stabilizer_sqd import find_ground_state_bell_greedy
from stabilizer_sqd.tfim import build_hamiltonian, ground_state


DEFAULT_OUTPUT_DIR = Path("data/tfim/bell_greedy/tfim_sweep")
DEFAULT_N_QUBITS_LIST = [6, 8, 10]
DEFAULT_H_VALUES = [0.5, 1.0, 1.5]
DEFAULT_TEMPS = [0.0, 0.5, 1.0]
DEFAULT_N_SAMPLES = 10_000
DEFAULT_N_BASIS_STATES = 32
DEFAULT_N_REPS = 8
DEFAULT_J = 1.0
DEFAULT_OVERLAP_THRESHOLD = 1e-8
DEFAULT_SEED = 0


@dataclass(frozen=True)
class Task:
    task_id: int
    n_qubits: int
    h: float
    temp: float


def build_manifest(
    n_qubits_list: list[int],
    h_values: list[float],
    temps: list[float],
) -> list[Task]:
    rows = itertools.product(n_qubits_list, h_values, temps)
    return [Task(i, N, float(h), float(T)) for i, (N, h, T) in enumerate(rows)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None)

    p.add_argument(
        "--plan",
        action="store_true",
        help="Create sweep root + manifest and exit. Prints n_tasks.",
    )
    p.add_argument(
        "--sweep-dir",
        type=Path,
        default=None,
        help="Existing sweep root (from --plan). Required for task execution.",
    )
    p.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Manifest row to run. Falls back to $SLURM_ARRAY_TASK_ID.",
    )
    p.add_argument(
        "--list-tasks",
        action="store_true",
        help="Print the manifest derived from current sweep args and exit.",
    )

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
    return p.parse_args()


def resolve_task_id(args: argparse.Namespace) -> int:
    if args.task_id is not None:
        return args.task_id
    env = os.environ.get("SLURM_ARRAY_TASK_ID")
    if env is None:
        sys.exit("--task-id required (or set SLURM_ARRAY_TASK_ID)")
    return int(env)


def plan(args: argparse.Namespace) -> Path:
    sweep_dir = next_run_dir(args.output_dir, tag=args.tag)
    manifest = build_manifest(args.n_qubits_list, args.h_values, args.temps)
    atomic_write_json(
        sweep_dir / "manifest.json",
        {"tasks": [t.__dict__ for t in manifest]},
    )
    meta = build_metadata(Path(__file__), args, n_tasks=len(manifest))
    atomic_write_json(sweep_dir / "metadata.json", meta)
    print(f"[plan] sweep_dir={sweep_dir}  n_tasks={len(manifest)}")
    print(f"[plan] submit:  sbatch --array=0-{len(manifest) - 1} submit.sh {sweep_dir}")
    return sweep_dir


def run_task(sweep_dir: Path, task: Task, args: argparse.Namespace) -> None:
    task_dir = sweep_dir / f"task_{task.task_id:04d}"
    task_dir.mkdir(exist_ok=True)
    results_path = task_dir / "results.npz"

    if results_path.exists():
        data = np.load(results_path)
        results = {k: data[k].copy() for k in data.files}
        print(f"[task {task.task_id:04d}] resume from {results_path}")
    else:
        results = {
            "final_energy": np.full(args.n_reps, np.nan),
            "final_basis_size": np.full(args.n_reps, np.nan, dtype=np.float64),
            "exact_energy": np.float64(np.nan),
        }
        meta = build_metadata(
            Path(__file__),
            args,
            task_id=task.task_id,
            n_qubits=task.n_qubits,
            h=task.h,
            temp=task.temp,
        )
        atomic_write_json(task_dir / "metadata.json", meta)
        print(f"[task {task.task_id:04d}] new  {task_dir}")

    ham = build_hamiltonian(
        task.n_qubits, J=args.J, h=task.h, periodic=args.periodic
    )
    gs = ground_state(ham, task.n_qubits)
    results["exact_energy"] = np.float64(gs.energy)
    ref = gs.state

    print(
        f"[task {task.task_id:04d}] N={task.n_qubits} h={task.h:+.3f} "
        f"T={task.temp:.3f}  E_exact={gs.energy:+.6f}  n_reps={args.n_reps}"
    )

    for rep in range(args.n_reps):
        if not np.isnan(results["final_energy"][rep]):
            continue
        result = find_ground_state_bell_greedy(
            ham,
            ref,
            n_qubits=task.n_qubits,
            n_samples=args.n_samples,
            max_basis_states=args.n_basis_states,
            seed=args.seed + rep + task.task_id * args.n_reps,
            threshold=args.overlap_threshold,
            temp=task.temp,
        )
        results["final_energy"][rep] = result.ground_energy
        results["final_basis_size"][rep] = len(result.basis)
        atomic_write_npz(results_path, **results)
        print(
            f"    rep={rep:>2d}  |basis|={len(result.basis):>3d}  "
            f"E={result.ground_energy:+.6f}  "
            f"ΔE={result.ground_energy - gs.energy:+.3e}"
        )

    meta_path = task_dir / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["finished"] = utc_now()
    atomic_write_json(meta_path, meta)
    print(f"[task {task.task_id:04d}] done")


def main() -> None:
    args = parse_args()

    if args.list_tasks:
        manifest = build_manifest(args.n_qubits_list, args.h_values, args.temps)
        print(json.dumps([t.__dict__ for t in manifest], indent=2))
        return

    if args.plan:
        plan(args)
        return

    if args.sweep_dir is None:
        sys.exit("--sweep-dir required for task execution (run --plan first)")

    manifest_data = json.loads((args.sweep_dir / "manifest.json").read_text())
    manifest = [Task(**row) for row in manifest_data["tasks"]]

    tid = resolve_task_id(args)
    if not 0 <= tid < len(manifest):
        sys.exit(f"task-id {tid} out of range [0,{len(manifest)})")

    run_task(args.sweep_dir, manifest[tid], args)


if __name__ == "__main__":
    main()
