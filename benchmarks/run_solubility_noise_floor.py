"""Measure solubility model error against the cross-source label noise floor (#26).

Writes benchmarks/solubility_noise_floor.json: ECFP4 + ridge test RMSE/MAE per split method
(mean and std over the seeds), the AqSolDB vs BigSolDB 2.0 noise-floor RMSE on the shared water
keys, the conflict-filtered scaffold arm, and the unit mix-up diagnostics for the largest gaps.

Usage:
    python benchmarks/run_solubility_noise_floor.py \
        --aqsoldb data/raw/aqsoldb/curated-solubility-dataset.csv \
        --bigsoldb data/raw/bigsoldb2/BigSolDBv2.0.csv

Needs rdkit + numpy (extra "noise-floor"). CPU only; raw files are gitignored. Keep OMP threads
low on shared machines (OMP_NUM_THREADS=2).
"""

import argparse
import json
from pathlib import Path

from assayfold.noise_floor import DEFAULT_ALPHA, DEFAULT_N_BITS, DEFAULT_SEEDS, run_noise_floor_benchmark

OUT = Path(__file__).resolve().parent / "solubility_noise_floor.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aqsoldb", required=True)
    ap.add_argument("--bigsoldb", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--n-bits", type=int, default=DEFAULT_N_BITS)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    result = run_noise_floor_benchmark(
        a.aqsoldb, a.bigsoldb, seeds=tuple(a.seeds), alpha=a.alpha, n_bits=a.n_bits
    )
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {a.out}")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
