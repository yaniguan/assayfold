"""The solubility receipts are recomputed, not just reread (#25).

`tests/test_receipts.py` can only check the committed receipts for shape, and the pinned
`BASELINE_CONFLICT_RATE` is a copy of the number inside `benchmarks/consistency_solubility.json`,
so comparing the two can never fail on its own. These tests recompute the audit from committed
fixture CSVs, which is what actually catches a change to the InChIKey derivation, the
temperature window, the solvent filter or the median reduction.
"""

import json
from pathlib import Path

import pytest

from assayfold.consistency import audit_water_solubility, load_bigsoldb_water
from assayfold.splits import leakage_drift, load_solubility_export

DATA = Path(__file__).resolve().parent / "data" / "solubility"
AQ = DATA / "aqsoldb_fixture.csv"
BIG = DATA / "bigsoldb2_fixture.csv"
BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def test_bigsoldb_water_filter_counts_without_rdkit():
    """The solvent and temperature filters are pure Python and must hold with no toolkit."""
    _, counts = load_bigsoldb_water(BIG)
    assert counts["rows"] == 10
    assert counts["water_rows"] == 8  # two rows use ethanol as the solvent
    assert counts["water_rows_in_t_range"] == 7  # one water row sits at 310.15 K
    assert counts["with_logS"] == 7


def test_temperature_window_is_exclusive_of_out_of_range_rows():
    """Widening the window pulls the 310.15 K phenol row in, which is the drift this guards."""
    narrow, narrow_counts = load_bigsoldb_water(BIG)
    wide, wide_counts = load_bigsoldb_water(BIG, t_range_k=(293.0, 313.0))
    assert wide_counts["water_rows_in_t_range"] == narrow_counts["water_rows_in_t_range"] + 1
    if narrow:  # needs RDKit to key the rows; the counts above do not
        phenol = "ISWSIDIOOBJBQZ-UHFFFAOYSA-N"
        assert narrow[phenol]["n_rows"] == 1
        assert wide[phenol]["n_rows"] == 2
        assert wide[phenol]["logS"] != narrow[phenol]["logS"]


def test_audit_recomputed_from_fixtures():
    """Exact audit numbers for the committed fixtures: the real regression guard."""
    pytest.importorskip("rdkit")
    r = audit_water_solubility(AQ, BIG)
    assert r["aqsoldb_unique_keys"] == 7
    assert r["bigsoldb"]["unique_keys"] == 6
    assert r["shared_keys"] == 5
    assert r["conflicts"] == 2
    assert r["conflict_rate"] == 0.4
    # Gaps are [0.02, 0.02, 0.1, 0.64, 5.62]; the median proves the per-key median reduction
    # over the two in-window ethanol rows, not a first-row-wins shortcut.
    assert r["median_abs_gap"] == 0.1
    assert r["max_abs_gap"] == 5.62
    assert r["largest_gaps"][0]["aqsoldb_id"] == "F-6"
    assert r["aqsoldb_internal_sd"]["n_multi_occurrence"] == 4
    worst = r["bigsoldb_sources_by_conflicts"][0]
    assert worst["bigsoldb_source"] == "10.1000/fixture.b" and worst["conflicts"] == 2


def test_audit_median_reduction_uses_all_in_window_rows():
    """Ethanol has two in-window water rows (-0.18, -0.22); the median -0.20 is what joins."""
    pytest.importorskip("rdkit")
    big, _ = load_bigsoldb_water(BIG)
    ethanol = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    assert big[ethanol]["n_rows"] == 2
    assert big[ethanol]["logS"] == pytest.approx(-0.20)


def test_solubility_export_rows_follow_their_solute():
    pytest.importorskip("rdkit")
    rows, smiles = load_solubility_export(AQ, BIG)
    assert len(rows) == 7 + 10  # every AqSolDB compound, every BigSolDB row
    assert {r.source for r in rows} == {"aqsoldb", "bigsoldb2"}
    ethanol = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    assert smiles[ethanol] == "CCO"
    assert sum(1 for r in rows if r.key == ethanol) == 3  # one AqSolDB row, two BigSolDB rows


def test_leakage_drift_flags_a_moved_metric():
    base = json.loads((BENCH / "split_leakage_solubility.json").read_text())
    same = leakage_drift(base, base)
    assert same["ok"] and same["delta"] == 0.0
    moved = {"splits": {"scaffold": {"mean_max_tanimoto_test_to_train": 0.45}}}
    drift = leakage_drift(moved, base)
    assert not drift["ok"] and drift["delta"] == pytest.approx(0.0608, abs=1e-4)
    assert not leakage_drift({"splits": {}}, base)["ok"]
    assert leakage_drift(moved, base, margin=0.1)["ok"]


def test_drift_check_compares_fresh_numbers_with_the_committed_receipts(tmp_path):
    """The drift script recomputes both receipts; fixtures must read as drift against them."""
    pytest.importorskip("rdkit")
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_solubility_drift", BENCH / "check_solubility_drift.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    report = mod.check(str(AQ), str(BIG), write_dir=tmp_path)
    assert report["ok"] is False
    assert report["checks"]["conflict_rate"]["conflict_rate"] == 0.4
    assert report["checks"]["conflict_rate"]["baseline"] == 0.2205
    assert report["checks"]["shared_keys"]["ok"] is False  # 5 fixture keys vs 254 committed
    assert (tmp_path / "consistency_solubility.fresh.json").is_file()
    assert (tmp_path / "split_leakage_solubility.fresh.json").is_file()
