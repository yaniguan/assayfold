"""Run the cross-source solubility consistency audit, writing consistency_solubility.json (#18).

Usage:
    python benchmarks/run_consistency_audit.py \
        --aqsoldb data/raw/aqsoldb/curated-solubility-dataset.csv \
        --bigsoldb data/raw/bigsoldb2/BigSolDBv2.0.csv

Equivalent to: assayfold audit-consistency --aqsoldb ... --bigsoldb ... --out <this receipt>
Needs rdkit (extra "chem"). CPU only; raw files are gitignored.
"""

import argparse
import json
from pathlib import Path

from assayfold.consistency import audit_water_solubility

OUT = Path(__file__).resolve().parent / "consistency_solubility.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aqsoldb", required=True)
    ap.add_argument("--bigsoldb", required=True)
    a = ap.parse_args()
    receipt = audit_water_solubility(a.aqsoldb, a.bigsoldb)
    OUT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"wrote {OUT}")
    print(json.dumps({k: receipt[k] for k in ("shared_keys", "conflict_rate", "median_abs_gap",
                                              "max_abs_gap", "kill_triggered")}, indent=2))


if __name__ == "__main__":
    main()
