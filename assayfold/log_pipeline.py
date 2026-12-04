"""Cross-source laboratory operation-log pipeline: SHA-256 & SPDX gate -> timeline -> leak-free split.

Normalizes heterogeneous ELN revision histories (`chemotion_files`), modular synthesis XDL
workcell procedures (`chemputer_xdl`), gantry/pump electrodeposition logs (`sdl_thinfilm_logs`),
and autonomous robot-arm + UV-Vis synthesis logs (`sdl_aunp_logs`) into a unified chronological
`LogTimelineRecord` stream and partitions runs/campaigns without train/val/test leakage.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable, Literal, Mapping, Optional, Sequence, Union

from pydantic import Field

from . import catalog, licenses, units
from .canonical import canonical_json, file_sha256, sha256_hex
from .io import read_jsonl
from .schema import (
    Experiment,
    Observation,
    Protocol,
    ProtocolStep,
    Provenance,
    Quantity,
    Record,
    Source,
    Spectrum,
    _Model,
)

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_LAB_LOG_SOURCES: tuple[str, ...] = (
    "chemotion_files",
    "chemputer_xdl",
    "sdl_thinfilm_logs",
    "sdl_aunp_logs",
)

OUTCOME_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "polarization_resistance",
        "open_circuit_potential",
        "avg_deposition_potential",
        "plasmon_lambda_max",
        "peak_absorbance",
        "purity",
        "molecular_weight",
        "yield_percent",
    }
)


class LicenseGateBlockedError(PermissionError):
    """Raised fail-closed when a source or record violates SPDX commercial/redistribution policy."""


class ChecksumVerificationError(ValueError):
    """Raised fail-closed when a raw file SHA-256 or sealed Record content_hash mismatches."""


ParameterValue = Union[Quantity, float, int, str, bool]


class LogTimelineRecord(_Model):
    """Canonical chronological laboratory step/event record normalized across log sources."""

    timeline_id: str
    source_id: str
    record_id: str
    run_id: str
    campaign_id: str
    sequence_index: int = 0
    timestamp_utc: str
    event_kind: str
    actor_device: str
    parameters: dict[str, ParameterValue] = Field(default_factory=dict)
    outcome_metrics: dict[str, Quantity] = Field(default_factory=dict)
    license: str
    provenance: Provenance = Field(default_factory=Provenance)

    def content_hash(self) -> str:
        """Deterministic SHA-256 over the canonical JSON representation of this timeline event."""
        payload = self.model_dump(mode="json")
        raw = canonical_json(payload)
        return sha256_hex(raw if isinstance(raw, bytes) else raw.encode("utf-8"))


def verify_sha256_manifest(
    files_root: Path,
    expected_sha256: Mapping[str, str],
) -> dict[str, str]:
    """Verify every relative path in `expected_sha256` exists under `files_root` and matches SHA-256."""
    root = Path(files_root)
    verified: dict[str, str] = {}
    for rel_path, expected in sorted(expected_sha256.items()):
        expected_norm = expected.strip().lower()
        target = root / rel_path
        if not target.is_file():
            raise ChecksumVerificationError(
                f"Missing raw file {rel_path!r} under {root}"
            )
        actual = file_sha256(target)
        if actual != expected_norm:
            raise ChecksumVerificationError(
                f"SHA-256 mismatch for {rel_path!r}: expected {expected_norm}, got {actual}"
            )
        verified[rel_path] = actual
    return verified


def parse_timestamp_utc(raw_ts: str | None, *, fallback: str = "1970-01-01T00:00:00Z") -> tuple[str, float]:
    """Normalize ISO-8601 or controller timestamp strings into `(canonical_utc_str, epoch_seconds)`."""
    text = (raw_ts or "").strip()
    if not text:
        text = fallback

    # Standard ISO-8601 with Z or explicit timezone offset
    iso_cand = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_cand)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        if dt.microsecond:
            ms = f"{dt.microsecond // 1000:03d}"
            return dt.strftime(f"%Y-%m-%dT%H:%M:%S.{ms}Z"), dt.timestamp()
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), dt.timestamp()
    except ValueError:
        pass

    for fmt in ("%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), dt.timestamp()
        except ValueError:
            continue

    raise ValueError(f"Cannot parse timestamp {raw_ts!r} as UTC datetime")


def _normalize_quantity(q: Quantity) -> Quantity:
    code = units.to_code(q.unit, strict=True)
    if code == q.unit:
        return q
    return q.model_copy(update={"unit": code, "raw_unit_str": q.raw_unit_str or q.unit})


def _extract_tag_map(tags: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for tag in tags:
        if ":" in tag:
            k, v = tag.split(":", 1)
            if k and v:
                out.setdefault(k.strip(), v.strip())
    return out


def enforce_source_license_gate(
    source_id: str,
    *,
    record_license: str | None = None,
    tags: Sequence[str] = (),
    commercial_only: bool = True,
    require_redistribution: bool = False,
    disallow_share_alike: bool = False,
    allow_eval_only: bool = False,
    sources_map: Mapping[str, Source] | None = None,
) -> tuple[Source, str]:
    """Fail-closed SPDX and `sources/<id>.yaml` gate for lab-log ingestion and export.

    Explicitly blocks non-commercial (`finebio` `LicenseRef-FineBio-NC`, `bioprobench`
    `CC-BY-NC-4.0`, `dcase2025_task2` `CC-BY-NC-SA-4.0`), non-redistributable, unknown-SPDX,
    and held-out `eval_only` records according to the requested policy flags.
    """
    src_lookup = (
        sources_map
        if sources_map is not None
        else {s.id: s for s in catalog.load_sources(ROOT)}
    )
    src = src_lookup.get(source_id)
    if src is None:
        raise LicenseGateBlockedError(
            f"Unknown source_id {source_id!r}: missing sources/{source_id}.yaml declaration"
        )

    spdx = record_license if record_license is not None else src.license
    if spdx != src.license:
        raise LicenseGateBlockedError(
            f"Source {source_id!r} license mismatch: record declares {spdx!r} vs source YAML {src.license!r}"
        )

    lic_info = licenses.info(spdx)
    if not lic_info.get("known"):
        raise LicenseGateBlockedError(
            f"Source {source_id!r} carries unrecognized SPDX license {spdx!r}"
        )

    has_nc_tag = licenses.NON_COMMERCIAL_TAG in tags
    has_eval_tag = licenses.EVAL_ONLY_TAG in tags

    if has_eval_tag and not allow_eval_only:
        raise LicenseGateBlockedError(
            f"Record from {source_id!r} carries 'eval_only' tag and is blocked from training timelines"
        )

    if commercial_only:
        ok, reason = licenses.gate(spdx, "train_commercial")
        if not ok or not src.commercial_use_ok or has_nc_tag:
            raise LicenseGateBlockedError(
                f"Blocked non-commercial source {source_id!r} ({spdx}): {reason}"
            )

    if require_redistribution:
        ok_red, reason_red = licenses.gate(spdx, "redistribute_sample")
        if not ok_red or not src.redistribution_ok:
            raise LicenseGateBlockedError(
                f"Blocked non-redistributable source {source_id!r} ({spdx}): {reason_red}"
            )

    if disallow_share_alike and lic_info.get("share_alike"):
        raise LicenseGateBlockedError(
            f"Blocked share-alike source {source_id!r} ({spdx}) under disallow_share_alike=True"
        )

    purpose = "train_commercial" if commercial_only else "train_research"
    ok_purpose, note = licenses.gate(spdx, purpose)
    if not ok_purpose:
        raise LicenseGateBlockedError(
            f"Blocked source {source_id!r} ({spdx}) for {purpose}: {note}"
        )
    return src, note


def record_to_timeline_event(
    rec_or_dict: Record | dict,
    *,
    commercial_only: bool = True,
    require_redistribution: bool = False,
    disallow_share_alike: bool = False,
    allow_eval_only: bool = False,
    verify_record_hash: bool = True,
    sources_map: Mapping[str, Source] | None = None,
) -> LogTimelineRecord:
    """Validate, license-gate, and normalize one `Record` into a `LogTimelineRecord`."""
    rec = (
        rec_or_dict
        if isinstance(rec_or_dict, Record)
        else Record.model_validate(rec_or_dict)
    )

    if verify_record_hash:
        if not rec.record_hash:
            raise ChecksumVerificationError(
                f"Unsealed record {rec.record_id!r} from {rec.source_id!r} lacks record_hash"
            )
        expected_hash = rec.content_hash()
        if rec.record_hash != expected_hash:
            raise ChecksumVerificationError(
                f"Tampered record_hash on {rec.record_id!r}: stored {rec.record_hash} != computed {expected_hash}"
            )

    enforce_source_license_gate(
        rec.source_id,
        record_license=rec.license,
        tags=rec.tags,
        commercial_only=commercial_only,
        require_redistribution=require_redistribution,
        disallow_share_alike=disallow_share_alike,
        allow_eval_only=allow_eval_only,
        sources_map=sources_map,
    )

    tag_map = _extract_tag_map(rec.tags)
    campaign_id = tag_map.get("campaign") or f"{rec.source_id}_{rec.dataset_id}"
    run_id = (
        tag_map.get("run")
        or (rec.parent_id if rec.parent_id else rec.record_id)
    )
    raw_ts = tag_map.get("timestamp_utc") or rec.provenance.recorded_utc
    norm_ts, _ = parse_timestamp_utc(raw_ts)

    actor_device = (
        tag_map.get("actor")
        or rec.provenance.agent.id
        or f"{rec.source_id}_instrument"
    )

    parameters: dict[str, ParameterValue] = {}
    outcome_metrics: dict[str, Quantity] = {}

    # Partition Record.properties into operational parameters vs outcome_metrics
    for prop_name, qty in rec.properties.items():
        nq = _normalize_quantity(qty)
        if prop_name in OUTCOME_METRIC_KEYS:
            outcome_metrics[prop_name] = nq
        else:
            parameters[prop_name] = nq

    payload = rec.payload
    seq_hint = 0
    if isinstance(payload, ProtocolStep):
        event_kind = tag_map.get("event_kind") or (
            f"step_{payload.action}" if payload.action else "protocol_step"
        )
        seq_hint = payload.index
        if payload.action:
            parameters["action"] = payload.action
        for pk, pv in payload.params.items():
            if isinstance(pv, Quantity):
                parameters[pk] = _normalize_quantity(pv)
            else:
                parameters[pk] = pv
    elif isinstance(payload, Protocol):
        event_kind = tag_map.get("event_kind") or "protocol_header"
        parameters["title"] = payload.title
        if payload.n_steps is not None:
            parameters["n_steps"] = payload.n_steps
        if payload.domain:
            parameters["domain"] = payload.domain
    elif isinstance(payload, Experiment):
        event_kind = tag_map.get("event_kind") or "experiment_run"
        parameters["title"] = payload.title
    elif isinstance(payload, Observation):
        event_kind = tag_map.get("event_kind") or f"observation_{payload.property}"
        seq_hint = 10_000
        outcome_metrics[payload.property] = _normalize_quantity(payload.value)
        if payload.method:
            parameters["method"] = payload.method
    elif isinstance(payload, Spectrum):
        event_kind = tag_map.get("event_kind") or f"spectrum_{payload.technique.lower()}"
        seq_hint = 10_000
        ux = units.to_code(payload.x_unit, strict=True)
        uy = units.to_code(payload.y_unit, strict=True)
        parameters["technique"] = payload.technique
        parameters["n_points"] = len(payload.x)
        parameters["x_unit"] = ux
        parameters["y_unit"] = uy
        if payload.y and "spectrum_max_intensity" not in outcome_metrics:
            outcome_metrics["spectrum_max_intensity"] = Quantity(
                value=round(max(payload.y), 6), unit=uy, raw_unit_str=payload.y_unit
            )
    else:
        event_kind = tag_map.get("event_kind") or rec.kind

    tl_id = "tl:" + sha256_hex(
        f"{rec.source_id}|{campaign_id}|{run_id}|{rec.record_id}".encode("utf-8")
    )[:24]

    return LogTimelineRecord(
        timeline_id=tl_id,
        source_id=rec.source_id,
        record_id=rec.record_id,
        run_id=run_id,
        campaign_id=campaign_id,
        sequence_index=seq_hint,
        timestamp_utc=norm_ts,
        event_kind=event_kind,
        actor_device=actor_device,
        parameters=parameters,
        outcome_metrics=outcome_metrics,
        license=rec.license,
        provenance=rec.provenance,
    )


def normalize_to_timeline(
    records: Iterable[Record | dict],
    *,
    commercial_only: bool = True,
    require_redistribution: bool = False,
    disallow_share_alike: bool = False,
    allow_eval_only: bool = False,
    verify_record_hash: bool = True,
    files_root: Path | None = None,
    expected_file_sha256: Mapping[str, str] | None = None,
    sources_map: Mapping[str, Source] | None = None,
) -> list[LogTimelineRecord]:
    """Convert heterogeneous `Record`s into a chronologically ordered `LogTimelineRecord` list."""
    if files_root is not None and expected_file_sha256:
        verify_sha256_manifest(files_root, expected_file_sha256)

    src_lookup = (
        sources_map
        if sources_map is not None
        else {s.id: s for s in catalog.load_sources(ROOT)}
    )

    raw_events: list[tuple[float, int, LogTimelineRecord]] = []
    for idx, item in enumerate(records):
        ev = record_to_timeline_event(
            item,
            commercial_only=commercial_only,
            require_redistribution=require_redistribution,
            disallow_share_alike=disallow_share_alike,
            allow_eval_only=allow_eval_only,
            verify_record_hash=verify_record_hash,
            sources_map=src_lookup,
        )
        _, epoch_s = parse_timestamp_utc(ev.timestamp_utc)
        raw_events.append((epoch_s, idx, ev))

    # Group by (source_id, campaign_id, run_id) to assign monotonically ordered sequence_index 0..k-1
    by_run: dict[tuple[str, str, str], list[tuple[float, int, int, LogTimelineRecord]]] = {}
    for epoch_s, orig_idx, ev in raw_events:
        key = (ev.source_id, ev.campaign_id, ev.run_id)
        by_run.setdefault(key, []).append((epoch_s, ev.sequence_index, orig_idx, ev))

    normalized: list[tuple[float, str, str, int, LogTimelineRecord]] = []
    for (src_id, camp_id, run_id), items in sorted(by_run.items()):
        items.sort(key=lambda t: (t[0], t[1], t[2], t[3].timeline_id))
        for seq_i, (epoch_s, _, _, ev) in enumerate(items):
            upd_ev = ev.model_copy(update={"sequence_index": seq_i})
            normalized.append((epoch_s, src_id, run_id, seq_i, upd_ev))

    normalized.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4].timeline_id))
    return [t[4] for t in normalized]


def _group_key_for_record(
    rec: LogTimelineRecord,
    group_by: Literal["campaign_or_run", "campaign", "run"],
    campaigns_per_source: Mapping[str, int],
) -> tuple[str, str]:
    if group_by == "campaign":
        return (rec.source_id, f"campaign:{rec.campaign_id}")
    if group_by == "run":
        return (rec.source_id, f"run:{rec.run_id}")
    # "campaign_or_run": keep whole campaigns disjoint when a source spans >=3 campaigns;
    # otherwise keep whole runs (including all steps, observations, and spectra) strictly together.
    if campaigns_per_source.get(rec.source_id, 0) >= 3:
        return (rec.source_id, f"campaign:{rec.campaign_id}")
    return (rec.source_id, f"run:{rec.run_id}")


def verify_zero_group_leakage(
    splits: Mapping[str, Sequence[LogTimelineRecord]],
    *,
    check_campaign: bool = False,
) -> None:
    """Raise `ValueError` if any `(source_id, run_id)` (or `campaign_id`) spans multiple splits."""
    seen_runs: dict[tuple[str, str], str] = {}
    seen_campaigns: dict[tuple[str, str], str] = {}
    for split_name, recs in splits.items():
        for rec in recs:
            rk = (rec.source_id, rec.run_id)
            prev_split = seen_runs.get(rk)
            if prev_split is not None and prev_split != split_name:
                raise ValueError(
                    f"Run leakage detected for {rk}: present in both {prev_split!r} and {split_name!r}"
                )
            seen_runs[rk] = split_name

            if check_campaign:
                ck = (rec.source_id, rec.campaign_id)
                prev_c = seen_campaigns.get(ck)
                if prev_c is not None and prev_c != split_name:
                    raise ValueError(
                        f"Campaign leakage detected for {ck}: present in both {prev_c!r} and {split_name!r}"
                    )
                seen_campaigns[ck] = split_name


def split_by_campaign_or_run(
    records: Sequence[LogTimelineRecord],
    *,
    group_by: Literal["campaign_or_run", "campaign", "run"] = "campaign_or_run",
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    chronological: bool = False,
) -> dict[str, list[LogTimelineRecord]]:
    """Partition `LogTimelineRecord`s into `{'train', 'val', 'test'}` with zero group leakage.

    All timeline events sharing a `run_id` (and `campaign_id` when `group_by='campaign'` or when
    a source spans >=3 campaigns under `group_by='campaign_or_run'`) are guaranteed to land in
    the exact same split.
    """
    if len(ratios) != 3 or any(r < 0.0 for r in ratios) or sum(ratios) <= 0.0:
        raise ValueError(f"ratios must be 3 non-negative numbers with positive sum, got {ratios!r}")
    total_r = sum(ratios)
    r_train, r_val, r_test = (ratios[0] / total_r, ratios[1] / total_r, ratios[2] / total_r)

    splits: dict[str, list[LogTimelineRecord]] = {"train": [], "val": [], "test": []}
    if not records:
        return splits

    campaigns_by_src: dict[str, set[str]] = {}
    for rec in records:
        campaigns_by_src.setdefault(rec.source_id, set()).add(rec.campaign_id)
    campaigns_count = {sid: len(cs) for sid, cs in campaigns_by_src.items()}

    groups: dict[tuple[str, str], list[LogTimelineRecord]] = {}
    group_min_epoch: dict[tuple[str, str], float] = {}
    for rec in records:
        gkey = _group_key_for_record(rec, group_by, campaigns_count)
        groups.setdefault(gkey, []).append(rec)
        _, ep = parse_timestamp_utc(rec.timestamp_utc)
        if gkey not in group_min_epoch or ep < group_min_epoch[gkey]:
            group_min_epoch[gkey] = ep

    ordered_keys = sorted(groups.keys(), key=lambda k: (group_min_epoch[k], k[0], k[1]))
    if not chronological:
        rng = random.Random(seed)
        # Deterministic hash-seeded shuffle independent of Python hash randomization
        ordered_keys = sorted(
            ordered_keys,
            key=lambda k: hashlib.sha256(f"{seed}:{k[0]}:{k[1]}".encode("utf-8")).hexdigest(),
        )
        _ = rng

    n_groups = len(ordered_keys)
    if n_groups == 1:
        assign = ["train"]
    elif n_groups == 2:
        assign = ["train", "test" if r_test >= r_val else "val"]
    else:
        n_test = max(1 if r_test > 0 else 0, round(n_groups * r_test))
        n_val = max(1 if r_val > 0 else 0, round(n_groups * r_val))
        while (n_groups - n_val - n_test) < 1:
            if n_val >= n_test and n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                break
        n_train = max(0, n_groups - n_val - n_test)
        assign = (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)

    for gkey, split_name in zip(ordered_keys, assign):
        splits[split_name].extend(groups[gkey])

    # Sort each split chronologically
    for split_name in ("train", "val", "test"):
        splits[split_name].sort(
            key=lambda ev: (
                parse_timestamp_utc(ev.timestamp_utc)[1],
                ev.source_id,
                ev.run_id,
                ev.sequence_index,
                ev.timeline_id,
            )
        )

    verify_zero_group_leakage(splits, check_campaign=(group_by == "campaign"))
    return splits


class CrossSourceLabLogPipeline:
    """End-to-end cross-source lab operation-log pipeline with license & checksum gates."""

    def __init__(
        self,
        *,
        commercial_only: bool = True,
        require_redistribution: bool = False,
        disallow_share_alike: bool = False,
        allow_eval_only: bool = False,
        group_by: Literal["campaign_or_run", "campaign", "run"] = "campaign_or_run",
        ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
        seed: int = 42,
        chronological: bool = False,
    ) -> None:
        self.commercial_only = commercial_only
        self.require_redistribution = require_redistribution
        self.disallow_share_alike = disallow_share_alike
        self.allow_eval_only = allow_eval_only
        self.group_by = group_by
        self.ratios = ratios
        self.seed = seed
        self.chronological = chronological

    def run_records(
        self,
        records: Iterable[Record | dict],
        *,
        files_root: Path | None = None,
        expected_file_sha256: Mapping[str, str] | None = None,
        sources_map: Mapping[str, Source] | None = None,
    ) -> dict[str, list[LogTimelineRecord]]:
        timeline = normalize_to_timeline(
            records,
            commercial_only=self.commercial_only,
            require_redistribution=self.require_redistribution,
            disallow_share_alike=self.disallow_share_alike,
            allow_eval_only=self.allow_eval_only,
            files_root=files_root,
            expected_file_sha256=expected_file_sha256,
            sources_map=sources_map,
        )
        return split_by_campaign_or_run(
            timeline,
            group_by=self.group_by,
            ratios=self.ratios,
            seed=self.seed,
            chronological=self.chronological,
        )

    def run_files(
        self,
        jsonl_paths: Sequence[Path | str],
        out_dir: Path | str,
    ) -> dict:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        input_hashes: dict[str, str] = {}
        all_raw_records: list[dict] = []
        for p_raw in jsonl_paths:
            p = Path(p_raw)
            input_hashes[p.as_posix()] = file_sha256(p)
            all_raw_records.extend(read_jsonl(p, as_dict=True))

        splits = self.run_records(all_raw_records)

        output_files: dict[str, dict] = {}
        by_source_counts: dict[str, int] = {}
        licenses_seen: dict[str, str] = {}

        for split_name in ("train", "val", "test"):
            dest = out_p / f"{split_name}.jsonl"
            lines = [
                canonical_json(ev.model_dump(mode="json"))
                for ev in splits[split_name]
            ]
            byte_lines = [
                ln if isinstance(ln, bytes) else ln.encode("utf-8")
                for ln in lines
            ]
            dest.write_bytes((b"\n".join(byte_lines) + b"\n") if byte_lines else b"")
            for ev in splits[split_name]:
                by_source_counts[ev.source_id] = by_source_counts.get(ev.source_id, 0) + 1
                licenses_seen[ev.source_id] = ev.license
            output_files[split_name] = {
                "path": dest.name,
                "n_events": len(splits[split_name]),
                "n_runs": len({(e.source_id, e.run_id) for e in splits[split_name]}),
                "sha256": file_sha256(dest),
            }

        manifest = {
            "pipeline": "assayfold.log_pipeline",
            "commercial_only": self.commercial_only,
            "require_redistribution": self.require_redistribution,
            "disallow_share_alike": self.disallow_share_alike,
            "group_by": self.group_by,
            "chronological": self.chronological,
            "seed": self.seed,
            "n_total_events": sum(len(v) for v in splits.values()),
            "counts_by_source": dict(sorted(by_source_counts.items())),
            "licenses_by_source": dict(sorted(licenses_seen.items())),
            "input_files_sha256": input_hashes,
            "splits": output_files,
            "zero_run_leakage_verified": True,
        }
        (out_p / "pipeline_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest


def default_sample_jsonl_paths(root: Path = ROOT) -> list[Path]:
    """Return committed `records.jsonl` paths for the 4 permissive lab-log connectors."""
    return [
        root / "samples" / sid / "records.jsonl"
        for sid in DEFAULT_LAB_LOG_SOURCES
        if (root / "samples" / sid / "records.jsonl").is_file()
    ]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m assayfold.log_pipeline",
        description="Run the cross-source laboratory operation-log normalization & leak-free split pipeline.",
    )
    ap.add_argument(
        "--inputs",
        nargs="*",
        default=None,
        help="Input assayfold JSONL files (defaults to committed samples for the 4 lab-log sources).",
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for train.jsonl, val.jsonl, test.jsonl, and pipeline_manifest.json.",
    )
    ap.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Allow non-commercial research datasets (default: commercial_only=True).",
    )
    ap.add_argument(
        "--require-redistribution",
        action="store_true",
        help="Require redistribution_ok=True on all ingested sources.",
    )
    ap.add_argument(
        "--disallow-share-alike",
        action="store_true",
        help="Reject share-alike (CC-BY-SA, ODbL) records in addition to non-commercial ones.",
    )
    ap.add_argument(
        "--group-by",
        choices=("campaign_or_run", "campaign", "run"),
        default="campaign_or_run",
    )
    ap.add_argument(
        "--chronological",
        action="store_true",
        help="Assign groups in chronological order instead of deterministic hash-seeded order.",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    in_paths = [Path(p) for p in args.inputs] if args.inputs else default_sample_jsonl_paths(ROOT)
    if not in_paths:
        raise SystemExit("No input JSONL files found.")

    pipe = CrossSourceLabLogPipeline(
        commercial_only=not args.allow_non_commercial,
        require_redistribution=args.require_redistribution,
        disallow_share_alike=args.disallow_share_alike,
        group_by=args.group_by,
        seed=args.seed,
        chronological=args.chronological,
    )
    manifest = pipe.run_files(in_paths, Path(args.out_dir))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
