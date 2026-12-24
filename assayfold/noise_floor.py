"""Solubility model error measured against the cross-source label noise floor (#26).

This ties `assayfold.splits` (how much a split leaks) to `assayfold.consistency` (how much the
two sources disagree) with one deliberately cheap model, so that a split's test error can be
read next to the disagreement between AqSolDB and BigSolDB 2.0 on the keys they share.

Model: ECFP4 (Morgan radius 2, 2048 bits) plus ridge regression solved in closed form with
numpy. No new dependency beyond rdkit (extra "splits") and numpy. Rows that point at the same
solute share one feature vector, so the row-level ridge problem is solved on unique solutes with
row-count weights and per-solute mean LogS, which is algebraically the same solution; the
residual within-solute spread only shifts the objective by a constant.

Reported per split method (``random_rows``, ``group_solute``, ``scaffold``), over several seeds:
test RMSE and MAE in log units, mean and std. Next to them:

- ``noise_floor``: RMSE/MAE between AqSolDB and BigSolDB 2.0 LogS on the shared water keys of
  the consistency audit, that is the error a perfect model would still show against either
  source taken as ground truth;
- ``conflict_filtered``: the same scaffold split with the conflicting keys (absolute gap above
  the threshold) and the worst BigSolDB DOIs by conflict rate dropped from train;
- ``unit_mixup_check``: for the largest gaps, whether the gap matches a g/L vs mol/L or a mole
  fraction vs mol/L confusion, and whether the raw BigSolDB rows are internally consistent
  (``LogS(mol/L)`` against ``log10(Solubility(mol/L))``).

`verdict` records the success and kill criteria of the issue: the experiment is informative if
the random-to-scaffold RMSE gap exceeds one seed std and conflict filtering moves scaffold RMSE
by at least 0.05 log units; it is a null result below 1 seed std / 0.02 log units.
"""

from __future__ import annotations

import csv
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .consistency import DEFAULT_GAP_LOG_UNITS, DEFAULT_T_RANGE_K, inchikey_from_smiles, shared_key_gaps
from .splits import (
    DEFAULT_RATIOS,
    SplitRow,
    ecfp4_fingerprints,
    rows_by_split,
    split_group_solute,
    split_random_rows,
    split_scaffold,
)

DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_ALPHA = 1.0
DEFAULT_N_BITS = 2048
MODEL_SPLIT_METHODS = ("random_rows", "group_solute", "scaffold")
# Water molarity at 298 K (55.35 mol/L): a mole fraction read as mol/L is off by this factor.
WATER_MOLARITY = 55.35
LOG10_WATER_MOLARITY = math.log10(WATER_MOLARITY)
# Issue #26 decision thresholds, in log units of RMSE.
SUCCESS_CONFLICT_DELTA = 0.05
KILL_CONFLICT_DELTA = 0.02


@dataclass(frozen=True)
class LabeledRow(SplitRow):
    """A split row carrying its LogS label (S in mol/L)."""

    logS: float = 0.0


def load_labeled_water_rows(
    aqsoldb_csv: str | Path,
    bigsoldb_csv: str | Path,
    *,
    t_range_k: tuple[float, float] | None = DEFAULT_T_RANGE_K,
) -> tuple[list[LabeledRow], dict[str, str]]:
    """Water-only LogS rows (AqSolDB + BigSolDB 2.0 solvent ``O``) and solute SMILES by InChIKey.

    `t_range_k` filters the BigSolDB rows by temperature; pass None to keep every water row.
    AqSolDB rows carry no temperature and are kept as is. Rows whose InChIKey cannot be derived
    are dropped, so every returned row has a usable solute key.
    """
    rows: list[LabeledRow] = []
    smiles: dict[str, str] = {}
    with open(aqsoldb_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = inchikey_from_smiles(r["SMILES"]) or r["InChIKey"].strip()
            if not key:
                continue
            smiles.setdefault(key, r["SMILES"])
            rows.append(LabeledRow(f"aqsoldb:{r['ID']}", "aqsoldb", key, logS=float(r["Solubility"])))
    cache: dict[str, str | None] = {}
    with open(bigsoldb_csv, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if (r.get("SMILES_Solvent") or "").strip() != "O":
                continue
            if t_range_k is not None:
                t = float(r["Temperature_K"])
                if not (t_range_k[0] <= t <= t_range_k[1]):
                    continue
            logs = (r.get("LogS(mol/L)") or "").strip()
            if not logs:
                continue
            smi = r["SMILES_Solute"].strip()
            if smi not in cache:
                cache[smi] = inchikey_from_smiles(smi)
            key = cache[smi]
            if key is None:
                continue
            smiles.setdefault(key, smi)
            rows.append(LabeledRow(f"bigsoldb2:row_{i}", "bigsoldb2", key, logS=float(logs)))
    return rows, smiles


def ecfp4_matrix(keys: Sequence[str], smiles: dict[str, str], *, n_bits: int = DEFAULT_N_BITS):
    """Dense float32 ECFP4 matrix for `keys`, and the subset of keys RDKit could featurize."""
    import numpy as np

    fps = ecfp4_fingerprints({k: smiles[k] for k in keys if k in smiles}, n_bits)
    usable = [k for k in keys if k in fps]
    X = np.zeros((len(usable), n_bits), dtype=np.float32)
    for i, k in enumerate(usable):
        for bit in fps[k].GetOnBits():
            X[i, bit] = 1.0
    return X, usable


def _group_rows_by_key(rows: Iterable[LabeledRow]) -> tuple[list[str], list[float], list[float]]:
    """Unique solute keys with their row counts and mean LogS."""
    acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        acc[r.key].append(r.logS)
    keys = sorted(acc)
    return keys, [float(len(acc[k])) for k in keys], [statistics.fmean(acc[k]) for k in keys]


def ridge_fit(X, y, weights, *, alpha: float = DEFAULT_ALPHA):
    """Weighted ridge with an unpenalized intercept; returns ``(coef, intercept)``.

    Solves ``min_w sum_i v_i (x_i w + b - y_i)^2 + alpha ||w||^2`` in closed form on the
    normal equations, so cost is set by the 2048x2048 Gram matrix rather than the row count.
    """
    import numpy as np

    v = np.asarray(weights, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    Xd = np.asarray(X, dtype=np.float64)
    w_sum = float(v.sum())
    if w_sum <= 0 or Xd.shape[0] == 0:
        return np.zeros(Xd.shape[1]), 0.0
    x_mean = (v @ Xd) / w_sum
    y_mean = float(v @ y / w_sum)
    Xc = Xd - x_mean
    yc = y - y_mean
    gram = Xc.T @ (Xc * v[:, None])
    gram.flat[:: gram.shape[0] + 1] += alpha
    coef = np.linalg.solve(gram, Xc.T @ (v * yc))
    return coef, y_mean - float(x_mean @ coef)


def _metrics(pred_by_key: dict[str, float], rows: Sequence[LabeledRow]) -> dict[str, Any]:
    scored = [(pred_by_key[r.key], r.logS) for r in rows if r.key in pred_by_key]
    if not scored:
        return {"n_rows": len(rows), "n_scored": 0, "rmse": None, "mae": None}
    errs = [p - y for p, y in scored]
    return {
        "n_rows": len(rows),
        "n_scored": len(scored),
        "rmse": round(math.sqrt(statistics.fmean(e * e for e in errs)), 4),
        "mae": round(statistics.fmean(abs(e) for e in errs), 4),
    }


def fit_and_score(
    parts: dict[str, list[LabeledRow]],
    smiles: dict[str, str],
    *,
    alpha: float = DEFAULT_ALPHA,
    n_bits: int = DEFAULT_N_BITS,
    drop_train_keys: Iterable[str] = (),
) -> dict[str, Any]:
    """Fit ECFP4 + ridge on the train rows of a split and score its test rows."""
    import numpy as np

    dropped = set(drop_train_keys)
    train_rows = [r for r in parts["train"] if r.key not in dropped]
    keys, weights, means = _group_rows_by_key(train_rows)
    X, usable = ecfp4_matrix(keys, smiles, n_bits=n_bits)
    index = {k: i for i, k in enumerate(keys)}
    w_use = [weights[index[k]] for k in usable]
    y_use = [means[index[k]] for k in usable]
    coef, intercept = ridge_fit(X, y_use, w_use, alpha=alpha)

    test_keys = sorted({r.key for r in parts["test"]})
    Xt, usable_test = ecfp4_matrix(test_keys, smiles, n_bits=n_bits)
    preds = Xt @ coef + intercept if len(usable_test) else np.zeros(0)
    pred_by_key = {k: float(p) for k, p in zip(usable_test, preds)}
    out = _metrics(pred_by_key, parts["test"])
    out["n_train_rows"] = len(train_rows)
    out["n_train_solutes"] = len(usable)
    out["n_train_keys_dropped"] = len({r.key for r in parts["train"]} - {r.key for r in train_rows})
    return out


def _assign(method: str, rows: Sequence[LabeledRow], smiles: dict[str, str], seed: int, ratios):
    if method == "random_rows":
        return split_random_rows(rows, seed, ratios), "row"
    if method == "group_solute":
        return split_group_solute(rows, seed, ratios), "key"
    if method == "scaffold":
        return split_scaffold(rows, smiles, ratios), "key"
    raise ValueError(f"unsupported split method for the noise-floor benchmark: {method!r}")


def _mean_std(values: Sequence[float | None], digits: int = 4) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": round(statistics.fmean(vals), digits),
        "std": round(statistics.pstdev(vals), digits) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def noise_floor_stats(
    pairs: Sequence[dict[str, Any]], *, gap_threshold: float = DEFAULT_GAP_LOG_UNITS
) -> dict[str, Any]:
    """RMSE/MAE between the two sources on the shared water keys: the label noise floor."""
    gaps = [p["abs_gap"] for p in pairs]
    if not gaps:
        return {"n_shared_keys": 0, "rmse": None, "mae": None, "median_abs_gap": None,
                "max_abs_gap": None, "conflict_rate": None, "n_conflict_keys": 0}
    n_conf = sum(1 for g in gaps if g > gap_threshold)
    return {
        "n_shared_keys": len(gaps),
        "rmse": round(math.sqrt(statistics.fmean(g * g for g in gaps)), 4),
        "mae": round(statistics.fmean(gaps), 4),
        "median_abs_gap": round(statistics.median(gaps), 4),
        "max_abs_gap": round(max(gaps), 4),
        "gap_threshold_log_units": gap_threshold,
        "n_conflict_keys": n_conf,
        "conflict_rate": round(n_conf / len(gaps), 4),
        "rmse_excluding_conflicts": round(
            math.sqrt(statistics.fmean([g * g for g in gaps if g <= gap_threshold])), 4
        )
        if any(g <= gap_threshold for g in gaps)
        else None,
    }


def logs_self_consistency(bigsoldb_csv: str | Path, *, tol: float = 0.01) -> dict[str, Any]:
    """Check BigSolDB rows for ``LogS(mol/L) == log10(Solubility(mol/L))`` within `tol`.

    A systematic g/L vs mol/L or mole-fraction mix-up inside the published file shows up here as
    a constant offset between the two columns, which is why the offsets are summarized rather
    than only counted.
    """
    n_rows = n_checked = n_bad = 0
    offsets: list[float] = []
    examples: list[dict[str, Any]] = []
    with open(bigsoldb_csv, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            n_rows += 1
            logs_raw = (r.get("LogS(mol/L)") or "").strip()
            molar_raw = (r.get("Solubility(mol/L)") or "").strip()
            if not logs_raw or not molar_raw:
                continue
            molar = float(molar_raw)
            if molar <= 0:
                continue
            n_checked += 1
            offset = float(logs_raw) - math.log10(molar)
            if abs(offset) > tol:
                n_bad += 1
                offsets.append(offset)
                if len(examples) < 10:
                    examples.append({"row": i, "solute_smiles": r["SMILES_Solute"].strip(),
                                     "logS": float(logs_raw), "molarity": molar,
                                     "offset_log_units": round(offset, 4)})
    return {
        "n_rows": n_rows,
        "n_checked": n_checked,
        "n_inconsistent": n_bad,
        "inconsistent_rate": round(n_bad / n_checked, 6) if n_checked else None,
        "tolerance_log_units": tol,
        "median_offset_log_units": round(statistics.median(offsets), 4) if offsets else None,
        "examples": examples,
    }


def diagnose_unit_mixup(
    pairs: Sequence[dict[str, Any]],
    mol_weight_by_key: dict[str, float] | None = None,
    *,
    top_k: int = 10,
    tol: float = 0.15,
    min_gap: float = DEFAULT_GAP_LOG_UNITS,
) -> dict[str, Any]:
    """Label the largest gaps with the unit confusion, if any, that would explain their size.

    For a signed gap ``d = bigsoldb_logS - aqsoldb_logS``: a mole fraction reported as mol/L
    understates LogS by ``log10(55.35)``, grams per litre read as mol/L overstates it by
    ``log10(MW)``, and a dropped minus sign shows up as ``bigsoldb_logS == -aqsoldb_logS``.
    Anything else is left as ``unexplained``, which is the honest answer for a reporting error.
    """
    mw = mol_weight_by_key or {}
    worst = sorted((p for p in pairs if p["abs_gap"] >= min_gap), key=lambda p: -p["abs_gap"])[:top_k]
    rows = []
    for p in worst:
        d = p["bigsoldb_logS"] - p["aqsoldb_logS"]
        causes = []
        if abs(d + LOG10_WATER_MOLARITY) <= tol:
            causes.append("bigsoldb_mole_fraction_read_as_molar")
        if abs(d - LOG10_WATER_MOLARITY) <= tol:
            causes.append("aqsoldb_mole_fraction_read_as_molar")
        key_mw = mw.get(p["inchikey"])
        if key_mw and key_mw > 0 and abs(d - math.log10(key_mw)) <= tol:
            causes.append("bigsoldb_grams_per_litre_read_as_molar")
        if key_mw and key_mw > 0 and abs(d + math.log10(key_mw)) <= tol:
            causes.append("aqsoldb_grams_per_litre_read_as_molar")
        if abs(p["bigsoldb_logS"] + p["aqsoldb_logS"]) <= tol and p["abs_gap"] > tol:
            causes.append("sign_flip")
        rows.append({
            "inchikey": p["inchikey"],
            "aqsoldb_logS": round(p["aqsoldb_logS"], 4),
            "bigsoldb_logS": round(p["bigsoldb_logS"], 4),
            "signed_gap": round(d, 4),
            "mol_weight": key_mw,
            "candidate_causes": causes or ["unexplained"],
        })
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        for c in r["candidate_causes"]:
            counts[c] += 1
    return {
        "tolerance_log_units": tol,
        "min_gap_log_units": min_gap,
        "log10_water_molarity": round(LOG10_WATER_MOLARITY, 4),
        "largest_gaps": rows,
        "cause_counts": dict(sorted(counts.items())),
        "systematic_cause": next(
            (c for c, n in counts.items() if c != "unexplained" and rows and n >= max(2, len(rows) // 2)),
            None,
        ),
    }


def _mol_weights(aqsoldb_csv: str | Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(aqsoldb_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw = (r.get("MolWt") or "").strip()
            if not raw:
                continue
            key = inchikey_from_smiles(r["SMILES"]) or r["InChIKey"].strip()
            if key:
                out.setdefault(key, float(raw))
    return out


def worst_conflict_sources(
    pairs: Sequence[dict[str, Any]], *, gap_threshold: float = DEFAULT_GAP_LOG_UNITS, top_k: int = 5
) -> list[str]:
    """BigSolDB DOIs with the highest conflict rate, most conflicting rows first."""
    per_source: dict[str, list[float]] = defaultdict(list)
    for p in pairs:
        for s in p["bigsoldb_sources"]:
            per_source[s].append(p["abs_gap"])
    ranked = sorted(
        ((s, sum(1 for g in gaps if g > gap_threshold), len(gaps)) for s, gaps in per_source.items()),
        key=lambda t: (-(t[1] / t[2]), -t[1], t[0]),
    )
    return [s for s, n_conf, _ in ranked[:top_k] if n_conf]


def run_noise_floor_benchmark(
    aqsoldb_csv: str | Path,
    bigsoldb_csv: str | Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    ratios=DEFAULT_RATIOS,
    alpha: float = DEFAULT_ALPHA,
    n_bits: int = DEFAULT_N_BITS,
    t_range_k: tuple[float, float] | None = DEFAULT_T_RANGE_K,
    gap_threshold: float = DEFAULT_GAP_LOG_UNITS,
    methods: Sequence[str] = MODEL_SPLIT_METHODS,
    conflict_filter_method: str = "scaffold",
) -> dict[str, Any]:
    """Full #26 experiment: per-split RMSE over seeds, the noise floor, and conflict filtering."""
    t0 = time.time()
    rows, smiles = load_labeled_water_rows(aqsoldb_csv, bigsoldb_csv, t_range_k=t_range_k)
    pairs, _, _, _ = shared_key_gaps(aqsoldb_csv, bigsoldb_csv, t_range_k=t_range_k or DEFAULT_T_RANGE_K)
    floor = noise_floor_stats(pairs, gap_threshold=gap_threshold)
    conflict_keys = sorted(p["inchikey"] for p in pairs if p["abs_gap"] > gap_threshold)
    bad_sources = worst_conflict_sources(pairs, gap_threshold=gap_threshold)
    source_keys = sorted(
        p["inchikey"] for p in pairs if set(p["bigsoldb_sources"]) & set(bad_sources)
    )
    drop_keys = sorted(set(conflict_keys) | set(source_keys))

    splits_out: dict[str, Any] = {}
    conflict_arm: dict[str, Any] = {}
    for method in methods:
        per_seed = []
        per_seed_filtered = []
        for seed in seeds:
            assign, by = _assign(method, rows, smiles, seed, ratios)
            parts = rows_by_split(rows, assign, by=by)
            res = fit_and_score(parts, smiles, alpha=alpha, n_bits=n_bits)
            res["seed"] = seed
            per_seed.append(res)
            if method == conflict_filter_method:
                f = fit_and_score(parts, smiles, alpha=alpha, n_bits=n_bits, drop_train_keys=drop_keys)
                f["seed"] = seed
                per_seed_filtered.append(f)
        splits_out[method] = {
            "rmse": _mean_std([r["rmse"] for r in per_seed]),
            "mae": _mean_std([r["mae"] for r in per_seed]),
            "per_seed": per_seed,
        }
        if per_seed_filtered:
            conflict_arm = {
                "method": conflict_filter_method,
                "n_conflict_keys": len(conflict_keys),
                "bigsoldb_sources_dropped": bad_sources,
                "n_keys_dropped_from_train": len(drop_keys),
                "rmse": _mean_std([r["rmse"] for r in per_seed_filtered]),
                "mae": _mean_std([r["mae"] for r in per_seed_filtered]),
                "per_seed": per_seed_filtered,
            }

    mixup = diagnose_unit_mixup(pairs, _mol_weights(aqsoldb_csv))
    summary = _verdict(splits_out, conflict_arm, floor, conflict_filter_method)
    summary.update({
        "n_rows_total": len(rows),
        "n_solutes_total": len({r.key for r in rows}),
        "seeds": list(seeds),
        "ratios": list(ratios),
        "alpha": alpha,
        "n_bits": n_bits,
        "water_only": True,
        "bigsoldb_temperature_k": list(t_range_k) if t_range_k else None,
        "wall_sec": round(time.time() - t0, 1),
    })
    return {
        "benchmark": "solubility_noise_floor",
        "model": "ECFP4 (Morgan r=2, 2048 bit) + ridge regression (closed form, numpy)",
        "summary": summary,
        "noise_floor": floor,
        "splits": splits_out,
        "conflict_filtered": conflict_arm,
        "unit_mixup_check": mixup,
        "bigsoldb_logs_self_consistency": logs_self_consistency(bigsoldb_csv),
    }


def _verdict(
    splits_out: dict[str, Any], conflict_arm: dict[str, Any], floor: dict[str, Any], method: str
) -> dict[str, Any]:
    """Apply the success and kill criteria of #26 to the measured numbers."""
    rnd = splits_out.get("random_rows", {}).get("rmse", {})
    scaf = splits_out.get("scaffold", {}).get("rmse", {})
    gap = None
    if rnd.get("mean") is not None and scaf.get("mean") is not None:
        gap = round(scaf["mean"] - rnd["mean"], 4)
    seed_std = max(v for v in (rnd.get("std"), scaf.get("std")) if v is not None) if (
        rnd.get("std") is not None or scaf.get("std") is not None
    ) else None
    base = splits_out.get(method, {}).get("rmse", {}).get("mean")
    filtered = conflict_arm.get("rmse", {}).get("mean")
    conflict_delta = round(filtered - base, 4) if (base is not None and filtered is not None) else None
    gap_beats_seed_noise = bool(gap is not None and seed_std is not None and abs(gap) > seed_std)
    conflict_matters = bool(conflict_delta is not None and abs(conflict_delta) >= SUCCESS_CONFLICT_DELTA)
    kill = bool(
        (gap is not None and seed_std is not None and abs(gap) <= seed_std)
        or (conflict_delta is not None and abs(conflict_delta) < KILL_CONFLICT_DELTA)
    )
    return {
        "noise_floor_rmse": floor.get("rmse"),
        "random_to_scaffold_rmse_gap": gap,
        "max_seed_std": seed_std,
        "random_to_scaffold_gap_exceeds_seed_std": gap_beats_seed_noise,
        "conflict_filter_rmse_delta": conflict_delta,
        "conflict_filter_changes_rmse_by_0.05": conflict_matters,
        "kill_criterion_triggered": kill,
        "decision": (
            "null result: leakage difference is within seed noise or conflict filtering does not "
            "move RMSE; do not add conflict filtering to the export path"
            if kill
            else "leakage difference and conflict filtering both move RMSE beyond seed noise"
        ),
    }


__all__ = [
    "DEFAULT_SEEDS",
    "LabeledRow",
    "diagnose_unit_mixup",
    "ecfp4_matrix",
    "fit_and_score",
    "load_labeled_water_rows",
    "logs_self_consistency",
    "noise_floor_stats",
    "ridge_fit",
    "run_noise_floor_benchmark",
    "worst_conflict_sources",
]
