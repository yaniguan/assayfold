"""Build the four solubility splits and write benchmarks/split_leakage_solubility.json (#17).

Usage:
    python benchmarks/run_solubility_splits.py \
        --aqsoldb data/raw/aqsoldb/curated-solubility-dataset.csv \
        --bigsoldb data/raw/bigsoldb2/BigSolDBv2.0.csv

Needs rdkit + scikit-learn (extra "splits"); DataSAIL is optional ("splits-datasail").
CPU only. AqSolDB + BigSolDB 2.0 raw files are fetched locally and are gitignored.
"""

import argparse
import json
from pathlib import Path

from assayfold.splits import benchmark_solubility_splits

OUT = Path(__file__).resolve().parent / "split_leakage_solubility.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aqsoldb", required=True)
    ap.add_argument("--bigsoldb", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-datasail", action="store_true")
    ap.add_argument("--datasail-max-sec", type=int, default=600)
    ap.add_argument("--out", default=str(OUT), help="receipt path (default: the committed receipt)")
    a = ap.parse_args()
    result = benchmark_solubility_splits(
        a.aqsoldb, a.bigsoldb, seed=a.seed,
        include_datasail=not a.no_datasail, datasail_max_sec=a.datasail_max_sec,
    )
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {a.out}")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
