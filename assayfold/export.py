"""Export unified records for training (JSONL, Parquet) and retrieval (RAG chunks).

Every export runs the same checks as `assayfold check` and `sample` (quality.run_all:
sealing, integrity, schema, units, SMILES, periodic-table/force checks, license + eval_only
gate for its purpose, and content-level dedup) and writes a dataset card next to the output:
sources, licenses, counts, cross-source duplicate pairs, eval-item flags, quality summary,
and the sha256 of the output file.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import licenses, quality
from .batch_engine import build_parquet_columns_from_dicts, process_assay_batch
from .canonical import file_sha256
from .schema import Record, utc_now

_SCAN_WS_RE = re.compile(r"\s+")


def check_records(
    records,
    purpose: str,
    scope: str = "source",
    *,
    allow_eval_in_rag: bool = False,
    allow_unsealed: bool = False,
):
    """Run quality.run_all for `purpose`. Returns (kept, QualityReport, blocked-by-license)."""
    kept, report = quality.run_all(
        records,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval_in_rag,
        allow_unsealed=allow_unsealed,
    )
    blocked = Counter(reason for _, check, reason in report.failures if check == "license")
    return kept, report, blocked


def _license_notes(records, purpose: str) -> dict:
    """source_id -> gate note (share-alike, non-commercial research use) for kept records."""
    notes = {}
    seen_sources = set()
    for r in records:
        sid = r["source_id"] if type(r) is dict else r.source_id
        if sid not in seen_sources:
            seen_sources.add(sid)
            lic = r["license"] if type(r) is dict else r.license
            why = licenses.gate(lic, purpose)[1]
            if why != "ok":
                notes[sid] = why
    return notes


def _card(
    path: Path,
    records,
    purpose: str,
    report,
    blocked: Counter,
    fmt: str,
    scope: str = "source",
) -> dict:
    eval_tag = licenses.EVAL_ONLY_TAG
    by_source: Counter = Counter()
    by_lic: Counter = Counter()
    by_kind: Counter = Counter()
    n_eval = 0
    for r in records:
        if type(r) is dict:
            by_source[r["source_id"]] += 1
            by_lic[r["license"]] += 1
            by_kind[r["kind"]] += 1
            tgs = r.get("tags")
            if tgs and eval_tag in tgs:
                n_eval += 1
        else:
            by_source[r.source_id] += 1
            by_lic[r.license] += 1
            by_kind[r.kind] += 1
            if r.tags and eval_tag in r.tags:
                n_eval += 1

    card = {
        "file": path.name,
        "format": fmt,
        "purpose": purpose,
        "dedup_scope": scope,
        "created_utc": utc_now(),
        "sha256": file_sha256(path),
        "n_records": len(records),
        "contains_eval_items": bool(n_eval > 0),
        "n_eval_items": n_eval,
        "by_source": dict(by_source),
        "licenses": dict(by_lic),
        "license_notes": _license_notes(records, purpose),
        "by_kind": dict(by_kind),
        "duplicates_by_source_pair": dict(report.duplicates_by_source_pair),
        "quality": report.summary(),
        "blocked": dict(blocked),
        "note": "Each record keeps its source license. Share-alike sources require the "
                "same license on derived data. Attribution text is in sources/<id>.yaml.",
    }
    Path(str(path) + ".card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def export_jsonl(
    records,
    path,
    purpose: str = "train_research",
    *,
    scope: str = "source",
    allow_eval_in_rag: bool = False,
    allow_unsealed: bool = False,
) -> dict:
    res = process_assay_batch(
        records,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval_in_rag,
        allow_unsealed=allow_unsealed,
        output_format="jsonl",
    )
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        if res.jsonl_bytes:
            f.write(res.jsonl_bytes.decode("utf-8"))
    return _card(out_p, res.kept_dicts, purpose, res.report, res.blocked, "jsonl", scope=scope)


def _flat_row(r: Record) -> dict:
    p = r.payload
    return {
        "record_id": r.record_id,
        "source_id": r.source_id,
        "dataset_id": r.dataset_id,
        "native_id": r.native_id,
        "kind": r.kind,
        "parent_id": r.parent_id,
        "license": r.license,
        "origin": r.origin,
        "text": r.text,
        "smiles": getattr(p, "smiles", None),
        "canary": r.canary,
        "payload_json": p.model_dump_json(exclude_none=True),
        "properties_json": json.dumps({k: v.model_dump(exclude_none=True)
                                       for k, v in r.properties.items()}),
        "record_hash": r.record_hash,
        "schema_version": r.schema_version,
    }


def export_parquet(
    records,
    path,
    purpose: str = "train_research",
    *,
    scope: str = "source",
    allow_eval_in_rag: bool = False,
    allow_unsealed: bool = False,
) -> dict:
    res = process_assay_batch(
        records,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval_in_rag,
        allow_unsealed=allow_unsealed,
        output_format="dicts",
    )
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if res.kept_dicts:
        cols = build_parquet_columns_from_dicts(res.kept_dicts)
        pq.write_table(pa.Table.from_pydict(cols), out_p)
    else:
        pd.DataFrame([]).to_parquet(out_p, index=False)
    return _card(out_p, res.kept_dicts, purpose, res.report, res.blocked, "parquet", scope=scope)


def chunk_text(r: Record, homepage: str = "") -> str:
    """Deterministic text for one record, ending with a citation line."""
    p = r.payload
    lines = [f"[{r.kind}] {r.text}" if r.text else f"[{r.kind}]"]
    if p.kind == "molecule":
        lines.append(f"SMILES: {p.smiles}" + (f" ({p.name})" if p.name else ""))
    elif p.kind == "reaction":
        lines.append(f"Reaction: {'.'.join(p.reactants)} >> {'.'.join(p.products)}")
    elif p.kind == "structure":
        counts = Counter(p.elements)
        formula = "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(counts.items()))
        lines.append(f"Structure: {formula}, {len(p.elements)} atoms (xyz in Angstrom in payload)")
    elif p.kind == "protocol_step":
        lines.append(f"Step {p.index}: {p.text}")
    elif p.kind == "protocol":
        lines.append(f"Protocol: {p.title}")
    elif p.kind == "qa_item":
        lines.append(f"Q: {p.question}")
        if p.choices:
            lines.append("Choices: " + " | ".join(p.choices))
    elif p.kind == "observation":
        lines.append(f"{p.property} = {p.value.value} {p.value.unit}")
    elif p.kind == "spectrum":
        lines.append(f"Spectrum ({p.technique}): {len(p.x)} points, x in {p.x_unit}, y in {p.y_unit}")
    for k, q in sorted(r.properties.items()):
        lines.append(f"{k} = {q.value} {q.unit}")
    if r.canary:
        lines.append(f"Canary: {r.canary}")
    lines.append(f"Source: {r.source_id} | License: {r.license} | id: {r.record_id}"
                 + (f" | {homepage}" if homepage else ""))
    return "\n".join(lines)


def export_rag_chunks(
    records,
    path,
    purpose: str = "rag",
    homepages: dict | None = None,
    *,
    scope: str = "source",
    allow_eval_in_rag: bool = False,
    allow_unsealed: bool = False,
) -> dict:
    res = process_assay_batch(
        records,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval_in_rag,
        allow_unsealed=allow_unsealed,
        output_format="rag",
        homepages=homepages,
    )
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        if res.rag_jsonl_bytes:
            f.write(res.rag_jsonl_bytes.decode("utf-8"))
    return _card(out_p, res.kept_dicts, purpose, res.report, res.blocked, "rag-jsonl", scope=scope)


def _norm_scan(text: str) -> str:
    return _SCAN_WS_RE.sub(" ", (text or "").strip()).lower()


def _load_export_entries(export_path: Path) -> list[tuple[str, str, set[str]]]:
    """Return [(entry_id, normalized_blob, explicit_canaries)] from a JSONL, Parquet, or text export."""
    entries = []
    if export_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(export_path)
        for idx, d in enumerate(df.to_dict(orient="records")):
            eid = str(d.get("record_id") or d.get("id") or f"row_{idx}")
            canaries = set()
            if d.get("canary") and pd.notna(d.get("canary")):
                canaries.add(_norm_scan(str(d["canary"])))
            pj = d.get("payload_json")
            if isinstance(pj, str) and pj.strip():
                try:
                    pobj = json.loads(pj)
                    if isinstance(pobj, dict) and pobj.get("canary"):
                        canaries.add(_norm_scan(str(pobj["canary"])))
                except json.JSONDecodeError:
                    pass
            parts = [str(v) for v in d.values() if v is not None and pd.notna(v)]
            entries.append((eid, _norm_scan(" ".join(parts)), canaries))
        return entries

    with open(export_path, encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            canaries = set()
            eid = f"line_{idx}"
            parts = [s]
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                eid = str(obj.get("record_id") or obj.get("id") or eid)
                if obj.get("canary"):
                    canaries.add(_norm_scan(str(obj["canary"])))
                if obj.get("text"):
                    parts.append(str(obj["text"]))
                pl = obj.get("payload")
                if isinstance(pl, dict):
                    if pl.get("canary"):
                        canaries.add(_norm_scan(str(pl["canary"])))
                    if pl.get("question"):
                        parts.append(str(pl["question"]))
            entries.append((eid, _norm_scan(" ".join(parts)), canaries))
    return entries


def _iter_eval_items(eval_paths) -> list[tuple[str, str, str]]:
    """Yield (eval_id, norm_question, norm_canary) from one or more JSONL files."""
    if isinstance(eval_paths, (str, Path)):
        eval_paths = [eval_paths]
    items = []
    for ep in eval_paths:
        with open(ep, encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                d = json.loads(line)
                pl = d.get("payload") if isinstance(d.get("payload"), dict) else {}
                eid = str(d.get("record_id") or d.get("native_id") or d.get("id") or f"{Path(ep).name}:{idx}")
                question = pl.get("question") or d.get("question") or d.get("text") or ""
                canary = d.get("canary") or pl.get("canary") or ""
                items.append((eid, _norm_scan(str(question)), _norm_scan(str(canary))))
    return items


def scan_contamination(export_path, eval_paths) -> dict:
    """Check whether any eval item's normalized question or canary appears in `export_path`."""
    export_p = Path(export_path)
    entries = _load_export_entries(export_p)
    eval_items = _iter_eval_items(eval_paths)
    hits = []
    for eval_id, norm_q, norm_c in eval_items:
        matched_in = None
        reason = None
        for entry_id, blob, explicit_canaries in entries:
            if norm_c and (
                norm_c in explicit_canaries
                or f"canary: {norm_c}" in blob
                or (len(norm_c) >= 8 and norm_c in blob)
            ):
                matched_in, reason = entry_id, "canary"
                break
            if norm_q and norm_q in blob:
                matched_in, reason = entry_id, "question"
                break
        if matched_in is not None:
            hits.append({"eval_id": eval_id, "export_entry": matched_in, "reason": reason})
    return {
        "export": str(export_p),
        "n_eval_checked": len(eval_items),
        "n_hits": len(hits),
        "contaminated": len(hits) > 0,
        "hits": hits,
    }
