"""Solubility error against the cross-source label noise floor (#26)."""

import math
from pathlib import Path

import pytest

from assayfold.noise_floor import (
    diagnose_unit_mixup,
    fit_and_score,
    load_labeled_water_rows,
    logs_self_consistency,
    noise_floor_stats,
    ridge_fit,
    run_noise_floor_benchmark,
    worst_conflict_sources,
)

DATA = Path(__file__).resolve().parent / "data" / "solubility"
AQ = DATA / "aqsoldb_fixture.csv"
BIG = DATA / "bigsoldb2_fixture.csv"


def _ridge_rows(X, y, alpha):
    """Reference ridge with an unpenalized intercept, fitted on plain unweighted rows."""
    import numpy as np

    Xd = np.asarray(X, dtype=np.float64)
    yd = np.asarray(y, dtype=np.float64)
    Xc = Xd - Xd.mean(axis=0)
    yc = yd - yd.mean()
    gram = Xc.T @ Xc + alpha * np.eye(Xd.shape[1])
    coef = np.linalg.solve(gram, Xc.T @ yc)
    return coef, yd.mean() - Xd.mean(axis=0) @ coef


def test_weighted_ridge_equals_ridge_on_the_expanded_rows():
    """The per-solute weighted fit is the row-level fit: the module's core claim."""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    X_keys = rng.integers(0, 2, size=(3, 5)).astype(np.float64)
    per_key_targets = [[1.0, 2.0], [0.5], [-1.0, -2.0, 0.0]]
    weights = [float(len(t)) for t in per_key_targets]
    means = [sum(t) / len(t) for t in per_key_targets]

    X_rows = np.repeat(X_keys, [len(t) for t in per_key_targets], axis=0)
    y_rows = [v for t in per_key_targets for v in t]

    coef_w, b_w = ridge_fit(X_keys, means, weights, alpha=0.7)
    coef_r, b_r = _ridge_rows(X_rows, y_rows, 0.7)
    assert np.allclose(coef_w, coef_r, atol=1e-9)
    assert b_w == pytest.approx(b_r, abs=1e-9)


def test_ridge_fit_recovers_a_linear_target_at_small_alpha():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, size=(40, 4)).astype(np.float64)
    true_coef = np.array([1.0, -2.0, 0.5, 3.0])
    y = X @ true_coef + 0.25
    coef, intercept = ridge_fit(X, y, [1.0] * len(X), alpha=1e-8)
    assert np.allclose(coef, true_coef, atol=1e-4)
    assert intercept == pytest.approx(0.25, abs=1e-4)


def test_ridge_fit_on_no_rows_is_a_zero_model():
    np = pytest.importorskip("numpy")
    coef, intercept = ridge_fit(np.zeros((0, 3)), [], [])
    assert coef.shape == (3,) and not coef.any() and intercept == 0.0


def test_noise_floor_stats_counts_conflicts_and_squares_gaps():
    pairs = [
        {"abs_gap": 0.0}, {"abs_gap": 0.2}, {"abs_gap": 0.4}, {"abs_gap": 1.0}, {"abs_gap": 3.0},
    ]
    out = noise_floor_stats(pairs, gap_threshold=0.5)
    assert out["n_shared_keys"] == 5
    assert out["rmse"] == round(math.sqrt((0.0 + 0.04 + 0.16 + 1.0 + 9.0) / 5), 4)
    assert out["mae"] == 0.92
    assert out["median_abs_gap"] == 0.4
    assert out["n_conflict_keys"] == 2 and out["conflict_rate"] == 0.4
    # Dropping the two conflicts leaves a far tighter floor.
    assert out["rmse_excluding_conflicts"] < out["rmse"]
    assert noise_floor_stats([])["rmse"] is None


def test_noise_floor_rmse_is_dominated_by_the_largest_gap():
    """RMSE, unlike the committed median gap, is what a reporting error inflates."""
    tight = [{"abs_gap": 0.1}] * 10
    with_outlier = tight + [{"abs_gap": 5.0}]
    assert noise_floor_stats(tight)["rmse"] == pytest.approx(0.1, abs=1e-4)
    assert noise_floor_stats(with_outlier)["rmse"] > 1.4
    assert noise_floor_stats(with_outlier)["median_abs_gap"] == pytest.approx(0.1)


def test_diagnose_unit_mixup_names_the_candidate_confusions():
    log_w = math.log10(55.35)
    pairs = [
        # BigSolDB reporting a mole fraction as mol/L sits log10(55.35) below AqSolDB.
        {"inchikey": "MOLEFRAC", "aqsoldb_logS": -1.0, "bigsoldb_logS": -1.0 - log_w,
         "abs_gap": log_w, "bigsoldb_rows": 1, "bigsoldb_sources": ["10.1/a"]},
        # Grams per litre read as mol/L sits log10(MW) above it.
        {"inchikey": "GRAMS", "aqsoldb_logS": -3.0, "bigsoldb_logS": -3.0 + math.log10(180.0),
         "abs_gap": math.log10(180.0), "bigsoldb_rows": 1, "bigsoldb_sources": ["10.1/b"]},
        {"inchikey": "SIGN", "aqsoldb_logS": -2.5, "bigsoldb_logS": 2.5,
         "abs_gap": 5.0, "bigsoldb_rows": 1, "bigsoldb_sources": ["10.1/c"]},
        {"inchikey": "ODD", "aqsoldb_logS": -4.0, "bigsoldb_logS": 1.0,
         "abs_gap": 5.0, "bigsoldb_rows": 1, "bigsoldb_sources": ["10.1/d"]},
        # Below the gap threshold: not a reporting error, so it is not diagnosed at all.
        {"inchikey": "FINE", "aqsoldb_logS": -1.0, "bigsoldb_logS": -1.1,
         "abs_gap": 0.1, "bigsoldb_rows": 1, "bigsoldb_sources": ["10.1/a"]},
    ]
    out = diagnose_unit_mixup(pairs, {"GRAMS": 180.0})
    causes = {r["inchikey"]: r["candidate_causes"] for r in out["largest_gaps"]}
    assert "FINE" not in causes
    assert causes["MOLEFRAC"] == ["bigsoldb_mole_fraction_read_as_molar"]
    assert "bigsoldb_grams_per_litre_read_as_molar" in causes["GRAMS"]
    assert "sign_flip" in causes["SIGN"]
    assert causes["ODD"] == ["unexplained"]
    assert out["systematic_cause"] is None


def test_diagnose_unit_mixup_reports_a_systematic_cause_when_most_gaps_share_one():
    log_w = math.log10(55.35)
    pairs = [
        {"inchikey": f"K{i}", "aqsoldb_logS": -float(i), "bigsoldb_logS": -float(i) - log_w,
         "abs_gap": log_w, "bigsoldb_rows": 1, "bigsoldb_sources": ["10.1/a"]}
        for i in range(4)
    ]
    out = diagnose_unit_mixup(pairs)
    assert out["systematic_cause"] == "bigsoldb_mole_fraction_read_as_molar"


def test_logs_self_consistency_flags_the_fixture_row():
    """LogS(mol/L) must equal log10(Solubility(mol/L)); the fixture plants one row that does not."""
    out = logs_self_consistency(BIG)
    assert out["n_rows"] == 10 and out["n_checked"] == 10
    assert out["n_inconsistent"] == 1
    assert out["examples"][0]["solute_smiles"] == "c1ccccc1O"
    assert out["examples"][0]["offset_log_units"] == 96.0


def test_load_labeled_water_rows_applies_the_solvent_and_temperature_filters():
    pytest.importorskip("rdkit")
    rows, smiles = load_labeled_water_rows(AQ, BIG)
    assert sum(1 for r in rows if r.source == "aqsoldb") == 7
    # Of the ten BigSolDB rows: two use ethanol, one water row is at 310.15 K.
    assert sum(1 for r in rows if r.source == "bigsoldb2") == 7
    assert all(math.isfinite(r.logS) for r in rows)
    ethanol = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    assert smiles[ethanol] == "CCO"
    unfiltered, _ = load_labeled_water_rows(AQ, BIG, t_range_k=None)
    assert sum(1 for r in unfiltered if r.source == "bigsoldb2") == 8


def test_worst_conflict_sources_ranks_by_conflict_rate():
    pairs = [
        {"inchikey": "a", "abs_gap": 2.0, "bigsoldb_sources": ["10.1/bad"]},
        {"inchikey": "b", "abs_gap": 1.0, "bigsoldb_sources": ["10.1/bad"]},
        {"inchikey": "c", "abs_gap": 0.1, "bigsoldb_sources": ["10.1/ok"]},
        {"inchikey": "d", "abs_gap": 0.9, "bigsoldb_sources": ["10.1/ok"]},
    ]
    assert worst_conflict_sources(pairs) == ["10.1/bad", "10.1/ok"]
    assert worst_conflict_sources(pairs, gap_threshold=5.0) == []


def test_fit_and_score_drops_requested_train_keys():
    pytest.importorskip("rdkit")
    rows, smiles = load_labeled_water_rows(AQ, BIG)
    train = [r for r in rows if r.source == "aqsoldb"]
    parts = {"train": train, "val": [], "test": [r for r in rows if r.source == "bigsoldb2"]}
    full = fit_and_score(parts, smiles)
    dropped = fit_and_score(parts, smiles, drop_train_keys=[train[0].key])
    assert full["n_train_rows"] - dropped["n_train_rows"] == 1
    assert dropped["n_train_keys_dropped"] == 1
    assert full["rmse"] is not None and dropped["rmse"] is not None


def test_run_noise_floor_benchmark_reports_floor_splits_and_verdict():
    pytest.importorskip("rdkit")
    r = run_noise_floor_benchmark(AQ, BIG, seeds=(0, 1), ratios=(0.6, 0.2, 0.2))
    assert r["benchmark"] == "solubility_noise_floor"
    # The floor is the audit's own join: five shared keys, two of them conflicting.
    assert r["noise_floor"]["n_shared_keys"] == 5
    assert r["noise_floor"]["n_conflict_keys"] == 2
    assert r["noise_floor"]["rmse"] == 2.53
    for method in ("random_rows", "group_solute", "scaffold"):
        assert r["splits"][method]["rmse"]["n"] == 2
        assert len(r["splits"][method]["per_seed"]) == 2
    assert r["conflict_filtered"]["method"] == "scaffold"
    assert r["conflict_filtered"]["n_conflict_keys"] == 2
    s = r["summary"]
    assert s["noise_floor_rmse"] == 2.53
    assert set(s) >= {
        "random_to_scaffold_rmse_gap",
        "max_seed_std",
        "conflict_filter_rmse_delta",
        "kill_criterion_triggered",
        "decision",
    }
    assert isinstance(s["kill_criterion_triggered"], bool)
    assert r["bigsoldb_logs_self_consistency"]["n_inconsistent"] == 1
