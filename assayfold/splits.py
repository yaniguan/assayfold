"""Similarity-aware train/val/test splits and split-leakage metrics for molecule exports (#17).

Entities are solutes keyed by standard InChIKey; rows are property records that point at a solute
(one AqSolDB row per compound, many BigSolDB rows per solute across solvents and temperatures).
Split methods:

- ``random_rows``: rows assigned at random (the same solute can sit in train and test);
- ``group_solute``: solutes shuffled, rows follow their solute, cut by cumulative row share;
- ``scaffold``: Bemis-Murcko scaffold groups, largest (by rows) first into train, then val, test;
- ``datasail``: DataSAIL cluster-based 1D split (``C1e``) on solutes with ECFP4 Tanimoto similarity
  and row-count weights (optional dependency ``datasail``).

``split_leakage`` reports, for the test rows: the fraction whose solute also appears in train, the
mean over test rows of the max ECFP4 Tanimoto to any train solute, the fraction with a train
neighbor at or above 0.7, and the realized row shares. ``eval_only`` rows are never put in train.
"""

from __future__ import annotations

import csv
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

SPLIT_NAMES = ("train", "val", "test")
DEFAULT_RATIOS = (0.8, 0.1, 0.1)
NEIGHBOR_THRESHOLD = 0.7
SPLIT_METHODS = ("random_rows", "group_solute", "scaffold", "datasail")
# Tolerance for the scheduled drift job on benchmarks/split_leakage_solubility.json (#25).
LEAKAGE_DRIFT_MARGIN = 0.02
LEAKAGE_DRIFT_METRIC = "mean_max_tanimoto_test_to_train"


@dataclass(frozen=True)
class SplitRow:
    row_id: str
    source: str
    key: str  # solute InChIKey
    eval_only: bool = False


def _rdkit():
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    return Chem, DataStructs, rdFingerprintGenerator, MurckoScaffold


def ecfp4_fingerprints(smiles_by_key: dict[str, str], n_bits: int = 2048) -> dict[str, Any]:
    """ECFP4 (Morgan radius 2) bit vectors; keys whose SMILES RDKit cannot parse are skipped."""
    Chem, _, gen_mod, _ = _rdkit()
    gen = gen_mod.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = {}
    for k, smi in smiles_by_key.items():
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            out[k] = gen.GetFingerprint(m)
    return out


def murcko_scaffold(smiles: str) -> str:
    Chem, _, _, MurckoScaffold = _rdkit()
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return f"invalid:{smiles}"
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:  # noqa: BLE001
        return f"invalid:{smiles}"


def load_solubility_export(aqsoldb_csv: str | Path, bigsoldb_csv: str | Path) -> tuple[list[SplitRow], dict[str, str]]:
    """Rows and solute SMILES (by InChIKey) for an AqSolDB + BigSolDB 2.0 solubility export."""
    from .consistency import inchikey_from_smiles

    rows: list[SplitRow] = []
    smiles: dict[str, str] = {}
    with open(aqsoldb_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = inchikey_from_smiles(r["SMILES"]) or r["InChIKey"].strip()
            smiles.setdefault(k, r["SMILES"])
            rows.append(SplitRow(f"aqsoldb:{r['ID']}", "aqsoldb", k))
    cache: dict[str, str | None] = {}
    with open(bigsoldb_csv, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            smi = r["SMILES_Solute"].strip()
            if smi not in cache:
                cache[smi] = inchikey_from_smiles(smi)
            k = cache[smi]
            if k is None:
                continue
            smiles.setdefault(k, smi)
            rows.append(SplitRow(f"bigsoldb2:row_{i}", "bigsoldb2", k))
    return rows, smiles


def _row_weights(rows: Iterable[SplitRow]) -> dict[str, int]:
    w: dict[str, int] = defaultdict(int)
    for r in rows:
        w[r.key] += 1
    return dict(w)


def _fill_groups(groups: Sequence[tuple[str, list[str]]], weights: dict[str, int], ratios) -> dict[str, str]:
    """Assign ordered groups of keys to train/val/test by cumulative row share."""
    total = sum(weights.values())
    cuts = (ratios[0] * total, (ratios[0] + ratios[1]) * total)
    out: dict[str, str] = {}
    acc = 0
    for _, keys in groups:
        g_w = sum(weights[k] for k in keys)
        split = "train" if acc + g_w / 2 <= cuts[0] else ("val" if acc + g_w / 2 <= cuts[1] else "test")
        for k in keys:
            out[k] = split
        acc += g_w
    return out


def split_random_rows(rows: Sequence[SplitRow], seed: int = 0, ratios=DEFAULT_RATIOS) -> dict[str, str]:
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n = len(rows)
    a, b = round(ratios[0] * n), round((ratios[0] + ratios[1]) * n)
    out = {}
    for pos, i in enumerate(idx):
        out[rows[i].row_id] = "train" if pos < a else ("val" if pos < b else "test")
    return out


def split_group_solute(rows: Sequence[SplitRow], seed: int = 0, ratios=DEFAULT_RATIOS) -> dict[str, str]:
    w = _row_weights(rows)
    keys = sorted(w)
    random.Random(seed).shuffle(keys)
    return _fill_groups([(k, [k]) for k in keys], w, ratios)


def split_scaffold(rows: Sequence[SplitRow], smiles: dict[str, str], ratios=DEFAULT_RATIOS) -> dict[str, str]:
    w = _row_weights(rows)
    groups: dict[str, list[str]] = defaultdict(list)
    for k in sorted(w):
        groups[murcko_scaffold(smiles[k])].append(k)
    ordered = sorted(groups.items(), key=lambda kv: (-sum(w[k] for k in kv[1]), kv[0]))
    return _fill_groups(ordered, w, ratios)


def split_datasail(
    rows: Sequence[SplitRow],
    smiles: dict[str, str],
    ratios=DEFAULT_RATIOS,
    *,
    max_sec: int = 600,
    clusters: int = 50,
    epsilon: float = 0.05,
    solver: str = "SCIP",
) -> dict[str, str]:
    """DataSAIL ``C1e`` split of solutes (ECFP4 similarity, row-count weights)."""
    from datasail.sail import datasail

    w = _row_weights(rows)
    keys = sorted(k for k in w if k in smiles)
    e_splits, _, _ = datasail(
        techniques=["C1e"],
        splits=list(ratios),
        names=list(SPLIT_NAMES),
        e_type="M",
        e_data={k: smiles[k] for k in keys},
        e_weights={k: float(w[k]) for k in keys},
        e_sim="ecfp",
        e_clusters=clusters,
        max_sec=max_sec,
        epsilon=epsilon,
        solver=solver,
        runs=1,
        verbose="E",
    )
    assign = e_splits["C1e"][0]
    return {k: str(assign[k]) for k in keys if k in assign}


def rows_by_split(rows: Sequence[SplitRow], assignment: dict[str, str], *, by: str) -> dict[str, list[SplitRow]]:
    """Group rows by split; `by` is "row" (assignment keyed by row_id) or "key" (by solute)."""
    out: dict[str, list[SplitRow]] = {s: [] for s in SPLIT_NAMES}
    for r in rows:
        s = assignment.get(r.row_id if by == "row" else r.key)
        if s is None:
            continue
        if r.eval_only and s == "train":
            s = "test"
        out[s].append(r)
    return out


def split_leakage(
    parts: dict[str, list[SplitRow]],
    smiles: dict[str, str],
    *,
    n_bits: int = 2048,
    threshold: float = NEIGHBOR_THRESHOLD,
) -> dict[str, Any]:
    """Leakage of a split: test solute overlap and ECFP4 Tanimoto from test solutes to train solutes."""
    try:
        _, DataStructs, _, _ = _rdkit()
        has_rdkit = True
    except ImportError:
        DataStructs = None
        has_rdkit = False
    train_keys = sorted({r.key for r in parts["train"]})
    test_keys = sorted({r.key for r in parts["test"]})
    fps = ecfp4_fingerprints({k: smiles[k] for k in set(train_keys) | set(test_keys) if k in smiles}, n_bits) if has_rdkit else {}
    train_fps = [fps[k] for k in train_keys if k in fps]
    n_rows = {s: len(v) for s, v in parts.items()}
    total = sum(n_rows.values()) or 1

    test_rows = parts["test"]
    train_key_set = set(train_keys)
    rows_overlap = sum(1 for r in test_rows if r.key in train_key_set)
    max_sims = []
    neigh = 0
    per_key_max: dict[str, float] = {}
    for k in test_keys:
        if k not in fps or not train_fps:
            continue
        m = max(DataStructs.BulkTanimotoSimilarity(fps[k], train_fps))
        per_key_max[k] = m
    for r in test_rows:
        m = per_key_max.get(r.key)
        if m is None:
            continue
        max_sims.append(m)
        neigh += int(m >= threshold)
    n_scored = len(max_sims)
    return {
        "n_rows": n_rows,
        "row_ratios": {s: round(n_rows[s] / total, 4) for s in SPLIT_NAMES},
        "n_solutes": {s: len({r.key for r in parts[s]}) for s in SPLIT_NAMES},
        "test_rows": len(test_rows),
        "test_solute_in_train_rate": round(rows_overlap / len(test_rows), 4) if test_rows else None,
        "mean_max_tanimoto_test_to_train": round(sum(max_sims) / n_scored, 4) if n_scored else None,
        "test_rows_with_train_neighbor_ge_thr_rate": round(neigh / n_scored, 4) if n_scored else None,
        "neighbor_threshold": threshold,
        "n_test_rows_scored": n_scored,
    }


def leakage_drift(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    method: str = "scaffold",
    metric: str = LEAKAGE_DRIFT_METRIC,
    margin: float = LEAKAGE_DRIFT_MARGIN,
) -> dict[str, Any]:
    """Compare one leakage metric of a fresh split benchmark with a committed receipt.

    `current` and `baseline` are both ``benchmark_solubility_splits`` results (or anything with
    the same ``{"splits": {method: {metric: value}}}`` shape). ``ok`` is False when the metric
    moved by more than `margin`, or when either side is missing it.
    """
    cur = (current.get("splits") or {}).get(method, {}).get(metric)
    base = (baseline.get("splits") or {}).get(method, {}).get(metric)
    out: dict[str, Any] = {"method": method, "metric": metric, "margin": margin,
                           "value": cur, "baseline": base}
    if cur is None or base is None:
        out["ok"] = False
        out["reason"] = f"missing splits.{method}.{metric} in " + ("current" if cur is None else "baseline")
        return out
    out["delta"] = round(float(cur) - float(base), 4)
    out["ok"] = abs(out["delta"]) <= margin
    return out


def benchmark_solubility_splits(
    aqsoldb_csv: str | Path,
    bigsoldb_csv: str | Path,
    *,
    seed: int = 0,
    ratios=DEFAULT_RATIOS,
    include_datasail: bool = True,
    datasail_max_sec: int = 600,
) -> dict[str, Any]:
    """Build the four splits on one solubility export and report leakage for each."""
    rows, smiles = load_solubility_export(aqsoldb_csv, bigsoldb_csv)
    results: dict[str, Any] = {}
    t0 = time.time()
    results["random_rows"] = split_leakage(
        rows_by_split(rows, split_random_rows(rows, seed, ratios), by="row"), smiles
    )
    results["group_solute"] = split_leakage(
        rows_by_split(rows, split_group_solute(rows, seed, ratios), by="key"), smiles
    )
    results["scaffold"] = split_leakage(
        rows_by_split(rows, split_scaffold(rows, smiles, ratios), by="key"), smiles
    )
    if include_datasail:
        try:
            ds_t0 = time.time()
            assign = split_datasail(rows, smiles, ratios, max_sec=datasail_max_sec)
            results["datasail"] = split_leakage(rows_by_split(rows, assign, by="key"), smiles)
            results["datasail"]["wall_sec"] = round(time.time() - ds_t0, 1)
        except Exception as exc:  # noqa: BLE001 - optional dependency / solver may be absent
            results["datasail"] = {"error": f"{type(exc).__name__}: {exc}"}
    scaf = results["scaffold"].get("mean_max_tanimoto_test_to_train")
    ds = results.get("datasail", {}).get("mean_max_tanimoto_test_to_train")
    summary = {
        "n_rows_total": len(rows),
        "n_solutes_total": len({r.key for r in rows}),
        "seed": seed,
        "ratios": list(ratios),
        "datasail_vs_scaffold_tanimoto_drop": round(scaf - ds, 4) if (scaf is not None and ds is not None) else None,
        "wall_sec": round(time.time() - t0, 1),
    }
    return {"benchmark": "solubility_split_leakage", "summary": summary, "splits": results}


__all__ = [
    "DEFAULT_RATIOS",
    "LEAKAGE_DRIFT_MARGIN",
    "LEAKAGE_DRIFT_METRIC",
    "SPLIT_METHODS",
    "SPLIT_NAMES",
    "SplitRow",
    "benchmark_solubility_splits",
    "ecfp4_fingerprints",
    "leakage_drift",
    "load_solubility_export",
    "murcko_scaffold",
    "rows_by_split",
    "split_datasail",
    "split_group_solute",
    "split_leakage",
    "split_random_rows",
    "split_scaffold",
]


def _extract_smiles_from_record(rec: Any) -> str | None:
    """Extract a canonical solute/molecule SMILES from payload or tags (e.g. BigSolDB solute_smiles:)."""
    payload = getattr(rec, "payload", None)
    if isinstance(rec, dict):
        payload = rec.get("payload")
    smi = (
        getattr(payload, "smiles", None)
        if payload is not None and not isinstance(payload, dict)
        else (payload.get("smiles") if isinstance(payload, dict) else None)
    )
    if smi:
        return str(smi)
    tags = getattr(rec, "tags", None)
    if tags is None and isinstance(rec, dict):
        tags = rec.get("tags")
    if tags:
        for tag in tags:
            if isinstance(tag, str) and tag.startswith("solute_smiles:"):
                val = tag.split(":", 1)[1].strip()
                if val:
                    return val
    return None


def split_records(
    records: Iterable[Any],
    method: str = "scaffold",
    *,
    seed: int = 0,
    ratios=DEFAULT_RATIOS,
    datasail_max_sec: int = 600,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Partition molecule- and solute-keyed records and return (record_id -> split, leakage summary).

    Supports both molecule (via payload.smiles) and observation records carrying a
    solute_smiles:<smi> tag (such as BigSolDB 2.0). Records without a usable SMILES are
    passed through to train, except eval_only records which ALWAYS land in test.
    """
    from .consistency import inchikey_from_smiles
    from .licenses import EVAL_ONLY_TAG

    rows: list[SplitRow] = []
    smiles: dict[str, str] = {}
    passthrough: list[tuple[str, bool]] = []
    for rec in records:
        rid = getattr(rec, "record_id", None) or (rec.get("record_id") if isinstance(rec, dict) else None)
        tags = getattr(rec, "tags", None)
        if tags is None and isinstance(rec, dict):
            tags = rec.get("tags")
        eval_only = bool(tags) and EVAL_ONLY_TAG in tags
        smi = _extract_smiles_from_record(rec)
        src = getattr(rec, "source_id", None) or (rec.get("source_id") if isinstance(rec, dict) else "unknown")
        if not smi:
            passthrough.append((rid, eval_only))
            continue
        key = inchikey_from_smiles(smi) or smi
        smiles.setdefault(key, smi)
        rows.append(SplitRow(rid, src, key, eval_only=eval_only))

    if method in ("random", "random_rows"):
        assign = split_random_rows(rows, seed, ratios)
        by = "row"
    elif method in ("group", "group_solute"):
        assign = split_group_solute(rows, seed, ratios)
        by = "key"
    elif method == "scaffold":
        assign = split_scaffold(rows, smiles, ratios)
        by = "key"
    elif method == "datasail":
        assign = split_datasail(rows, smiles, ratios, max_sec=datasail_max_sec)
        by = "key"
    else:
        raise ValueError(f"unknown split method: {method!r}")

    parts = rows_by_split(rows, assign, by=by)
    out: dict[str, str] = {}
    for split_name, split_rows in parts.items():
        for r in split_rows:
            out[r.row_id] = split_name
    n_pass_train = 0
    n_pass_test_eval = 0
    for rid, is_eval in passthrough:
        if is_eval:
            out[rid] = "test"
            n_pass_test_eval += 1
        else:
            out[rid] = "train"
            n_pass_train += 1
    summary = {
        "method": method,
        "seed": seed,
        "ratios": list(ratios),
        "n_passthrough_to_train": n_pass_train,
        "n_passthrough_eval_only_to_test": n_pass_test_eval,
        **split_leakage(parts, smiles),
    }
    return out, summary
