"""Cross-source property consistency audit (AqSolDB vs BigSolDB 2.0 aqueous solubility).

`audit_water_solubility` joins AqSolDB to BigSolDB 2.0 rows measured in water (solvent SMILES
``O``) within a temperature window (default 293-303 K) on the standard InChIKey of the solute,
derived with RDKit for BigSolDB (AqSolDB ships its own InChIKey column; it is recomputed from
SMILES when RDKit is available so both sides use the same toolkit). Several BigSolDB rows for
one solute are reduced to their median LogS. The receipt reports:

- ``shared_keys``: InChIKeys present on both sides;
- ``conflict_rate``: fraction of shared keys whose absolute LogS gap exceeds ``gap_threshold``;
- median and max absolute gap, and per-BigSolDB-source (DOI) conflict counts;
- AqSolDB's own SD column as a within-source reference (median SD, share of SD above the
  threshold, over compounds with more than one merged occurrence).

`audit_property_conflicts` is the generic version over assayfold records: it groups
molecule-keyed numeric properties by (InChIKey or canonical SMILES, property name) and flags
cross-source pairs whose values differ by more than an absolute or relative tolerance.

No value is imputed or resolved: the audit only reports.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

DEFAULT_T_RANGE_K = (293.0, 303.0)
DEFAULT_GAP_LOG_UNITS = 0.5
KILL_MIN_SHARED_KEYS = 50
DRIFT_MARGIN = 0.05
# Committed conflict_rate of benchmarks/consistency_solubility.json (AqSolDB vs BigSolDB 2.0 water join).
BASELINE_CONFLICT_RATE = 0.2205


def inchikey_from_smiles(smiles: str) -> str | None:
    """Standard InChIKey from SMILES with RDKit, or None when RDKit fails or is missing."""
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        key = Chem.MolToInchiKey(mol)
        return key or None
    except Exception:  # noqa: BLE001 - RDKit raises several error types on odd inputs
        return None


def _gap_stats(gaps: list[float], threshold: float) -> dict[str, Any]:
    n = len(gaps)
    n_conf = sum(1 for g in gaps if g > threshold)
    return {
        "n": n,
        "conflicts": n_conf,
        "conflict_rate": round(n_conf / n, 4) if n else None,
        "median_abs_gap": round(statistics.median(gaps), 4) if n else None,
        "mean_abs_gap": round(statistics.fmean(gaps), 4) if n else None,
        "max_abs_gap": round(max(gaps), 4) if n else None,
    }


def load_aqsoldb(path: str | Path, *, recompute_inchikey: bool = True) -> dict[str, dict[str, Any]]:
    """InChIKey -> {logS, sd, occurrences, id} from the AqSolDB curated CSV (first row per key)."""
    out: dict[str, dict[str, Any]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (inchikey_from_smiles(row["SMILES"]) if recompute_inchikey else None) or row["InChIKey"].strip()
            if not key or key in out:
                continue
            out[key] = {
                "logS": float(row["Solubility"]),
                "sd": float(row["SD"]),
                "occurrences": int(float(row["Ocurrences"])),
                "id": row["ID"],
            }
    return out


def load_bigsoldb_water(
    path: str | Path, *, t_range_k: tuple[float, float] = DEFAULT_T_RANGE_K
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """InChIKey -> {logS (median), n_rows, sources} for water rows within `t_range_k`."""
    by_key: dict[str, list[tuple[float, str]]] = defaultdict(list)
    smi_cache: dict[str, str | None] = {}
    counts = {"rows": 0, "water_rows": 0, "water_rows_in_t_range": 0, "with_logS": 0, "inchikey_failures": 0}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            counts["rows"] += 1
            if (row.get("SMILES_Solvent") or "").strip() != "O":
                continue
            counts["water_rows"] += 1
            t = float(row["Temperature_K"])
            if not (t_range_k[0] <= t <= t_range_k[1]):
                continue
            counts["water_rows_in_t_range"] += 1
            logs = (row.get("LogS(mol/L)") or "").strip()
            if not logs:
                continue
            counts["with_logS"] += 1
            smi = row["SMILES_Solute"].strip()
            if smi not in smi_cache:
                smi_cache[smi] = inchikey_from_smiles(smi)
            key = smi_cache[smi]
            if key is None:
                counts["inchikey_failures"] += 1
                continue
            by_key[key].append((float(logs), (row.get("Source") or "").strip()))
    out = {
        k: {
            "logS": statistics.median(v for v, _ in vals),
            "n_rows": len(vals),
            "sources": sorted({s for _, s in vals if s}),
        }
        for k, vals in by_key.items()
    }
    counts["unique_keys"] = len(out)
    return out, counts


def shared_key_gaps(
    aqsoldb_csv: str | Path,
    bigsoldb_csv: str | Path,
    *,
    t_range_k: tuple[float, float] = DEFAULT_T_RANGE_K,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, int]]:
    """Per-InChIKey AqSolDB/BigSolDB LogS pairs for the water join, plus both loaded sides.

    Returns ``(pairs, aqsoldb_by_key, bigsoldb_by_key, bigsoldb_counts)`` where each pair is
    ``{inchikey, aqsoldb_logS, bigsoldb_logS, abs_gap, bigsoldb_rows, bigsoldb_sources}``,
    sorted by InChIKey. This is the join `audit_water_solubility` reduces to a receipt; it is
    exposed so that downstream analyses (such as the noise-floor benchmark) reuse exactly the
    same keys, temperature window and median reduction.
    """
    aq = load_aqsoldb(aqsoldb_csv)
    big, big_counts = load_bigsoldb_water(bigsoldb_csv, t_range_k=t_range_k)
    pairs = [
        {
            "inchikey": k,
            "aqsoldb_logS": aq[k]["logS"],
            "bigsoldb_logS": big[k]["logS"],
            "abs_gap": abs(aq[k]["logS"] - big[k]["logS"]),
            "bigsoldb_rows": big[k]["n_rows"],
            "bigsoldb_sources": big[k]["sources"],
        }
        for k in sorted(set(aq) & set(big))
    ]
    return pairs, aq, big, big_counts


def audit_water_solubility(
    aqsoldb_csv: str | Path,
    bigsoldb_csv: str | Path,
    *,
    t_range_k: tuple[float, float] = DEFAULT_T_RANGE_K,
    gap_threshold: float = DEFAULT_GAP_LOG_UNITS,
    top_k_sources: int = 10,
) -> dict[str, Any]:
    """Join AqSolDB with BigSolDB 2.0 water rows on InChIKey and report LogS conflicts."""
    pairs, aq, big, big_counts = shared_key_gaps(aqsoldb_csv, bigsoldb_csv, t_range_k=t_range_k)
    shared = [p["inchikey"] for p in pairs]
    gaps = [p["abs_gap"] for p in pairs]
    stats = _gap_stats(gaps, gap_threshold)

    # Skeleton (first 14 chars) match as a looser, stereo/charge-agnostic check
    aq_sk = {k[:14] for k in aq}
    big_sk = {k[:14] for k in big}

    per_source: dict[str, list[float]] = defaultdict(list)
    for k, g in zip(shared, gaps):
        for s in big[k]["sources"] or ["(none)"]:
            per_source[s].append(g)
    src_rows = sorted(
        ({"bigsoldb_source": s, **_gap_stats(v, gap_threshold)} for s, v in per_source.items()),
        key=lambda r: (-r["conflicts"], -r["n"], r["bigsoldb_source"]),
    )

    multi = [v["sd"] for v in aq.values() if v["occurrences"] > 1]
    shared_multi = [aq[k]["sd"] for k in shared if aq[k]["occurrences"] > 1]
    receipt = {
        "audit": "cross_source_water_solubility",
        "property": "log_solubility (LogS, mol/L)",
        "sources": {"a": "aqsoldb", "b": "bigsoldb2"},
        "join": {
            "key": "standard InChIKey (RDKit) of the solute",
            "bigsoldb_filter": {"solvent_smiles": "O", "temperature_k": list(t_range_k)},
            "bigsoldb_reduction": "median LogS per InChIKey",
        },
        "gap_threshold_log_units": gap_threshold,
        "aqsoldb_unique_keys": len(aq),
        "bigsoldb": big_counts,
        "shared_keys": len(shared),
        "shared_skeleton_keys": len(aq_sk & big_sk),
        "conflicts": stats["conflicts"],
        "conflict_rate": stats["conflict_rate"],
        "median_abs_gap": stats["median_abs_gap"],
        "mean_abs_gap": stats["mean_abs_gap"],
        "max_abs_gap": stats["max_abs_gap"],
        "source_pairs": [{"pair": "aqsoldb|bigsoldb2", **stats}],
        "bigsoldb_sources_by_conflicts": src_rows[:top_k_sources],
        "aqsoldb_internal_sd": {
            "n_multi_occurrence": len(multi),
            "median_sd": round(statistics.median(multi), 4) if multi else None,
            "share_sd_above_threshold": round(sum(1 for s in multi if s > gap_threshold) / len(multi), 4)
            if multi
            else None,
            "n_multi_occurrence_shared": len(shared_multi),
            "median_sd_shared": round(statistics.median(shared_multi), 4) if shared_multi else None,
        },
        "kill_min_shared_keys": KILL_MIN_SHARED_KEYS,
        "kill_triggered": len(shared) < KILL_MIN_SHARED_KEYS,
        "largest_gaps": [
            {"inchikey": k, "aqsoldb_id": aq[k]["id"], "aqsoldb_logS": round(aq[k]["logS"], 4),
             "bigsoldb_logS": round(big[k]["logS"], 4), "abs_gap": round(g, 4), "bigsoldb_rows": big[k]["n_rows"]}
            for g, k in sorted(zip(gaps, shared), reverse=True)[:10]
        ],
    }
    return receipt


def conflict_rate_drift(receipt: dict[str, Any], baseline_rate: float, margin: float = DRIFT_MARGIN) -> dict[str, Any]:
    """Compare a receipt's conflict_rate with a pinned baseline; `ok` is False beyond `margin`."""
    rate = receipt.get("conflict_rate")
    if rate is None:
        return {"ok": False, "reason": "receipt has no conflict_rate", "baseline": baseline_rate}
    delta = float(rate) - float(baseline_rate)
    return {"ok": abs(delta) <= margin, "conflict_rate": rate, "baseline": baseline_rate, "delta": round(delta, 4),
            "margin": margin}


def _num(q: Any) -> float | None:
    v = getattr(q, "value", None) if not isinstance(q, dict) else q.get("value")
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return None


def audit_property_conflicts(
    records: Iterable[Any], *, abs_tol: float = DEFAULT_GAP_LOG_UNITS, rel_tol: float | None = None
) -> dict[str, Any]:
    """Group molecule records by (InChIKey or canonical SMILES, property) and flag cross-source conflicts.

    A pair conflicts when `|a - b| > abs_tol` or, with `rel_tol`, when
    `|a - b| / max(|a|, |b|) > rel_tol`. Values within one source are not compared.
    """
    from .quality import _smiles_key

    groups: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        p = rec.payload
        if getattr(p, "kind", None) != "molecule":
            continue
        key = p.inchikey or _smiles_key(p.smiles)
        for name, q in (rec.properties or {}).items():
            v = _num(q)
            if v is not None:
                groups[(key, name)][rec.source_id].append(v)
    n_shared = 0
    n_conf = 0
    max_rel = 0.0
    pairs: dict[str, int] = defaultdict(int)
    conflicts = []
    for (key, name), by_src in sorted(groups.items()):
        if len(by_src) < 2:
            continue
        n_shared += 1
        hit = False
        for (sa, va), (sb, vb) in combinations(sorted(by_src.items()), 2):
            a, b = statistics.median(va), statistics.median(vb)
            gap = abs(a - b)
            rel = gap / max(abs(a), abs(b)) if max(abs(a), abs(b)) > 0 else 0.0
            max_rel = max(max_rel, rel)
            if gap > abs_tol or (rel_tol is not None and rel > rel_tol):
                hit = True
                pairs[f"{sa}|{sb}"] += 1
                conflicts.append({"key": key, "property": name, "sources": [sa, sb], "values": [a, b],
                                  "abs_gap": round(gap, 6)})
        n_conf += int(hit)
    return {
        "shared_keys": n_shared,
        "conflicts": n_conf,
        "conflict_rate": round(n_conf / n_shared, 4) if n_shared else None,
        "max_relative_gap": round(max_rel, 6),
        "source_pairs": dict(sorted(pairs.items())),
        "conflict_examples": conflicts[:20],
    }


__all__ = [
    "audit_property_conflicts",
    "audit_water_solubility",
    "conflict_rate_drift",
    "inchikey_from_smiles",
    "load_aqsoldb",
    "load_bigsoldb_water",
    "shared_key_gaps",
]
