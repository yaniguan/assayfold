"""Recompute the committed solubility receipts from the raw files and fail on drift (#25).

The offline tests can only check the shape of benchmarks/consistency_solubility.json and
benchmarks/split_leakage_solubility.json, because the raw AqSolDB and BigSolDB 2.0 files are
gitignored. This script is what the scheduled workflow runs: it recomputes both receipts from
freshly fetched raw files and compares them with the committed ones, so a change to the
InChIKey derivation, the temperature window, the median reduction or either connector is caught.

Usage:
    python benchmarks/check_solubility_drift.py \
        --aqsoldb data/raw/aqsoldb/curated-solubility-dataset.csv \
        --bigsoldb data/raw/bigsoldb2/BigSolDBv2.0.csv

Exits 1 when the conflict rate moves by more than --conflict-margin (default 0.05) or the
scaffold mean max test-to-train Tanimoto moves by more than --tanimoto-margin (default 0.02).
Needs rdkit (extra "splits"). CPU only.
"""

import argparse
import json
import sys
from pathlib import Path

from assayfold.consistency import DRIFT_MARGIN, audit_water_solubility, conflict_rate_drift
from assayfold.splits import LEAKAGE_DRIFT_MARGIN, benchmark_solubility_splits, leakage_drift

BENCH = Path(__file__).resolve().parent
CONSISTENCY_RECEIPT = BENCH / "consistency_solubility.json"
SPLIT_RECEIPT = BENCH / "split_leakage_solubility.json"


def check(
    aqsoldb: str,
    bigsoldb: str,
    *,
    conflict_margin: float = DRIFT_MARGIN,
    tanimoto_margin: float = LEAKAGE_DRIFT_MARGIN,
    include_datasail: bool = False,
    write_dir: Path | None = None,
) -> dict:
    """Recompute both receipts and compare them with the committed ones."""
    committed_consistency = json.loads(CONSISTENCY_RECEIPT.read_text())
    committed_splits = json.loads(SPLIT_RECEIPT.read_text())

    fresh_consistency = audit_water_solubility(aqsoldb, bigsoldb)
    fresh_splits = benchmark_solubility_splits(
        aqsoldb, bigsoldb, seed=committed_splits["summary"]["seed"], include_datasail=include_datasail
    )
    if write_dir is not None:
        (write_dir / "consistency_solubility.fresh.json").write_text(
            json.dumps(fresh_consistency, indent=2) + "\n"
        )
        (write_dir / "split_leakage_solubility.fresh.json").write_text(
            json.dumps(fresh_splits, indent=2) + "\n"
        )

    checks = {
        "conflict_rate": conflict_rate_drift(
            fresh_consistency, committed_consistency["conflict_rate"], conflict_margin
        ),
        "scaffold_tanimoto": leakage_drift(
            fresh_splits, committed_splits, method="scaffold", margin=tanimoto_margin
        ),
        "shared_keys": {
            "ok": fresh_consistency["shared_keys"] >= committed_consistency["shared_keys"] // 2,
            "value": fresh_consistency["shared_keys"],
            "baseline": committed_consistency["shared_keys"],
            "rule": "at least half the committed shared keys still join",
        },
    }
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aqsoldb", required=True)
    ap.add_argument("--bigsoldb", required=True)
    ap.add_argument("--conflict-margin", type=float, default=DRIFT_MARGIN)
    ap.add_argument("--tanimoto-margin", type=float, default=LEAKAGE_DRIFT_MARGIN)
    ap.add_argument("--datasail", action="store_true", help="also run the optional DataSAIL split")
    ap.add_argument("--write-dir", help="directory for the freshly computed receipts")
    a = ap.parse_args()
    report = check(
        a.aqsoldb,
        a.bigsoldb,
        conflict_margin=a.conflict_margin,
        tanimoto_margin=a.tanimoto_margin,
        include_datasail=a.datasail,
        write_dir=Path(a.write_dir) if a.write_dir else None,
    )
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
