"""Offline shape checks on the committed solubility receipts (#17, #18); no RDKit needed.

These only reread what is committed: `BASELINE_CONFLICT_RATE` is a copy of the conflict rate
inside `benchmarks/consistency_solubility.json`, so comparing the two cannot catch a change in
how either number is computed. The guards that recompute from inputs live in
`tests/test_solubility_drift.py` (committed fixtures, every PR) and in
`benchmarks/check_solubility_drift.py` (raw files, scheduled workflow).
"""

import json
from pathlib import Path

from assayfold.consistency import BASELINE_CONFLICT_RATE, KILL_MIN_SHARED_KEYS, conflict_rate_drift

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def test_consistency_receipt_shape_and_drift():
    receipt = json.loads((BENCH / "consistency_solubility.json").read_text())
    assert receipt["shared_keys"] >= KILL_MIN_SHARED_KEYS
    assert receipt["conflict_rate"] is not None
    assert receipt["median_abs_gap"] is not None
    assert receipt["source_pairs"]
    assert conflict_rate_drift(receipt, BASELINE_CONFLICT_RATE)["ok"]
    # A move beyond the 5-point margin fails the regression guard.
    assert not conflict_rate_drift({"conflict_rate": BASELINE_CONFLICT_RATE + 0.06}, BASELINE_CONFLICT_RATE)["ok"]


def test_split_leakage_receipt_shape():
    d = json.loads((BENCH / "split_leakage_solubility.json").read_text())
    s = d["splits"]
    assert s["random_rows"]["test_solute_in_train_rate"] > 0.5
    assert s["group_solute"]["test_solute_in_train_rate"] == 0.0
    assert s["scaffold"]["test_solute_in_train_rate"] == 0.0
    assert s["scaffold"]["mean_max_tanimoto_test_to_train"] < s["random_rows"]["mean_max_tanimoto_test_to_train"]
    assert d["summary"]["verdict"]["scaffold_holds_80_10_10_within_5pp"] is True
