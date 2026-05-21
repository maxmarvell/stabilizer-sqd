"""<one-line experiment description>.

<2-4 lines on what this script computes, what it sweeps over, and what
ends up in results.npz.>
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


DEFAULT_OUTPUT_DIR = Path("data/<group>/<script-name>")
DEFAULT_N_REPS = 100
DEFAULT_SEED = 0
# TODO: add experiment-specific DEFAULT_* constants here.


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--tag", type=str, default=None,
                   help="Optional human-readable tag appended to run dir name.")
    p.add_argument("--resume", type=Path, default=None,
                   help="Existing run_NNNN dir to resume from.")
    p.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    # TODO: add experiment-specific flags here.
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.resume is not None:
        run_dir = args.resume
        if not run_dir.exists():
            sys.exit(f"--resume: {run_dir} does not exist")
        meta = json.loads((run_dir / "metadata.json").read_text())
        n_reps = meta["args"]["n_reps"]
        data = np.load(run_dir / "results.npz")
        # TODO: load each array you need, e.g.
        # estimates = data["estimates"].copy()
        results = {k: data[k].copy() for k in data.files}
        print(f"[resume] {run_dir}")
    else:
        run_dir = next_run_dir(args.output_dir, tag=args.tag)
        n_reps = args.n_reps
        # TODO: pre-allocate result arrays with np.full(..., np.nan) so
        # partial runs are detectable and resumable.
        results = {
            "estimates": np.full(n_reps, np.nan),
        }
        meta = build_metadata(Path(__file__), args)
        atomic_write_json(run_dir / "metadata.json", meta)
        print(f"[new run] {run_dir}")

    results_path = run_dir / "results.npz"

    def checkpoint() -> None:
        atomic_write_npz(results_path, **results)

    # ---- experiment body ----
    rng = np.random.default_rng(args.seed)
    for rep in range(n_reps):
        if not np.isnan(results["estimates"][rep]):
            continue
        # TODO: replace with the actual computation.
        results["estimates"][rep] = rng.standard_normal()
        checkpoint()
        if rep % 10 == 0 or rep == n_reps - 1:
            print(f"    rep {rep:4d}: est={results['estimates'][rep]:+.6f}")

    meta["finished"] = utc_now()
    atomic_write_json(run_dir / "metadata.json", meta)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
