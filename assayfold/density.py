"""Physical-action density reports for protocol records.

Groups ``protocol`` / ``protocol_step`` records by ``parent_id`` and, per protocol, reports:

* per-1k-token densities of actions, exact quantities, state-transition conditions, waits and
  filler (``assayfold.protocol_density.analyze_protocol``) with low-density / filler flags;
* serial robot duty cycle (hands-on vs passive time) and the time-padding class
  (tight window / ramp / flexible hold) the protocol needs when interleaved with others;
* quantity-preserving cleaning and implicit-action enrichment, with missing-parameter flags;
* when steps carry annotated entities (e.g. WLP ``Action`` / ``Amount`` / ``Time`` spans), the
  same densities computed from those gold spans, so the text analyzer can be audited.

``trajectory_inputs`` emits ``{protocol_id, steps, ...}`` rows with the license and source
carried over; these feed multi-protocol trajectory synthesis and ``cu_seqlens`` packing in
downstream training pipelines.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from . import protocol_density as pdens

QUANTITY_ENTITY_TYPES = frozenset({
    "Amount", "Concentration", "Time", "Temperature", "Speed", "pH", "Size", "Generic-Measure",
    "Numerical",
})
ACTION_ENTITY_TYPES = frozenset({"Action"})


def _as_dict(rec: Any) -> dict:
    if isinstance(rec, dict):
        return rec
    if hasattr(rec, "model_dump"):
        return rec.model_dump(mode="json")
    raise TypeError(f"unsupported record type {type(rec)!r}")


def group_protocols(records: Iterable[Any]) -> list[dict]:
    """Return one dict per protocol with its steps sorted by ``index``.

    Steps whose parent protocol record is missing are grouped under their ``parent_id``.
    """
    heads: dict[str, dict] = {}
    steps: dict[str, list[dict]] = defaultdict(list)
    for raw in records:
        rec = _as_dict(raw)
        if rec.get("kind") == "protocol":
            heads[rec["record_id"]] = rec
        elif rec.get("kind") == "protocol_step" and rec.get("parent_id"):
            steps[rec["parent_id"]].append(rec)
    out = []
    for pid in list(heads) + [p for p in steps if p not in heads]:
        head = heads.get(pid, {})
        items = sorted(steps.get(pid, []), key=lambda r: r["payload"].get("index", 0))
        out.append({
            "protocol_id": pid,
            "title": (head.get("payload") or {}).get("title") or head.get("text") or pid,
            "source_id": head.get("source_id") or (items[0]["source_id"] if items else None),
            "license": head.get("license") or (items[0]["license"] if items else None),
            "url": (head.get("payload") or {}).get("url"),
            "steps": [r["payload"].get("text") or r.get("text") or "" for r in items],
            "step_records": items,
        })
    return out


def entity_density(step_records: list[dict]) -> dict | None:
    """Per-1k-token action / quantity rates from annotated entity spans (None if unannotated)."""
    ents = [e for r in step_records for e in (r["payload"].get("entities") or [])]
    if not ents:
        return None
    text = "\n".join(r["payload"].get("text") or "" for r in step_records)
    tokens = pdens.approx_token_count(text)
    types = Counter(e.get("type") for e in ents)
    n_act = sum(v for k, v in types.items() if k in ACTION_ENTITY_TYPES)
    n_q = sum(v for k, v in types.items() if k in QUANTITY_ENTITY_TYPES)
    return {
        "n_tokens": tokens,
        "n_actions": n_act,
        "n_quantities": n_q,
        "actions_per_1k": round(1000.0 * n_act / tokens, 3) if tokens else 0.0,
        "quantities_per_1k": round(1000.0 * n_q / tokens, 3) if tokens else 0.0,
        "entity_types": dict(types),
    }


def protocol_report(protocol: dict, *, active_step_seconds: float = 20.0) -> dict:
    steps = [s for s in protocol["steps"] if s.strip()]
    dens = pdens.analyze_protocol(steps)
    duty = pdens.estimate_duty_cycle(steps, active_step_seconds=active_step_seconds)
    pad = pdens.classify_time_padding(steps)
    clean = pdens.clean_protocol(steps)
    enrich = pdens.enrich_implicit_actions(clean.steps)
    out = {
        "protocol_id": protocol["protocol_id"],
        "title": protocol["title"],
        "source_id": protocol["source_id"],
        "license": protocol["license"],
        "n_steps": len(steps),
        "density": dens.to_dict(),
        "duty_cycle": duty.to_dict(),
        "time_padding": pad.to_dict(),
        "cleaning": {
            "token_reduction": round(clean.token_reduction, 4),
            "dropped_segments": clean.dropped_segments,
            "implicit_added": enrich.n_implicit_added,
            "missing_parameters": enrich.missing_parameters,
        },
    }
    gold = entity_density(protocol.get("step_records") or [])
    if gold is not None:
        out["entity_density"] = gold
    return out


def trajectory_inputs(protocol: dict, report: dict | None = None) -> dict:
    """Row for multi-protocol trajectory synthesis (license and source carried along)."""
    rep = report or protocol_report(protocol)
    return {
        "protocol_id": protocol["protocol_id"],
        "title": protocol["title"],
        "source_id": protocol["source_id"],
        "license": protocol["license"],
        "url": protocol.get("url"),
        "steps": [s for s in protocol["steps"] if s.strip()],
        "density": rep["density"],
        "time_padding": rep["time_padding"],
    }


def summarize(reports: list[dict]) -> dict:
    if not reports:
        return {"n_protocols": 0}
    tok = sum(r["density"]["n_tokens"] for r in reports)

    def per_1k(key: str) -> float:
        return round(1000.0 * sum(r["density"][key] for r in reports) / tok, 2) if tok else 0.0

    duties = sorted(
        r["duty_cycle"]["active_duty_cycle"] for r in reports
        if r["duty_cycle"]["passive_seconds"] > 0 and r["duty_cycle"]["active_duty_cycle"] is not None
    )
    flags = Counter(f for r in reports for f in r["density"]["flags"])
    tiers = Counter(r["time_padding"]["tier"] for r in reports)
    out: dict[str, Any] = {
        "n_protocols": len(reports),
        "n_tokens": tok,
        "actions_per_1k": per_1k("n_actions"),
        "quantities_per_1k": per_1k("n_quantities"),
        "transitions_per_1k": per_1k("n_transitions"),
        "waits_per_1k": per_1k("n_wait_mentions"),
        "median_duty_cycle_with_waits": duties[len(duties) // 2] if duties else None,
        "n_with_parsed_waits": len(duties),
        "flags": dict(flags),
        "padding_tiers": dict(tiers),
        "implicit_actions_added": sum(r["cleaning"]["implicit_added"] for r in reports),
    }
    gold = [r for r in reports if "entity_density" in r]
    if gold:
        ga = sum(r["entity_density"]["n_actions"] for r in gold)
        gq = sum(r["entity_density"]["n_quantities"] for r in gold)
        ta = sum(r["density"]["n_actions"] for r in gold)
        tq = sum(r["density"]["n_quantities"] for r in gold)
        out["entity_audit"] = {
            "n_protocols": len(gold),
            "gold_actions": ga, "text_actions": ta,
            "gold_quantities": gq, "text_quantities": tq,
            "action_count_ratio": round(ta / ga, 3) if ga else None,
            "quantity_count_ratio": round(tq / gq, 3) if gq else None,
        }
    return out


def density_files(paths: Iterable[str | Path]) -> tuple[list[dict], list[dict], dict]:
    from .io import read_jsonl

    records: list[dict] = []
    for p in paths:
        records.extend(read_jsonl(p, as_dict=True))
    protocols = [p for p in group_protocols(records) if any(s.strip() for s in p["steps"])]
    reports = [protocol_report(p) for p in protocols]
    rows = [trajectory_inputs(p, r) for p, r in zip(protocols, reports)]
    return reports, rows, summarize(reports)


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
