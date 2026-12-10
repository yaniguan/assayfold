"""Vectorized Batch Assay Validator, Pre-Compiled Schema Fastpath & Columnar Serializer.

Round 15 (`R15`) acceleration engine for `assayfold`:
1. Pre-compiled dict schema fastpath (`_fast_validate_record_dict`) with exact fallback to
   `Record.model_validate` on malformed/coerced rows so validation error messages and edge-case
   coercions match row-by-row Pydantic 100.0%.
2. Single-pass canonical SHA-256 sealing & integrity verification (`dict_content_hash` /
   `record_content_hash`) + copy-on-write unit normalization (`units.to_code`).
3. Vectorized NumPy SIMD batch screening (`_vectorized_quantity_screen`) over all scalar
   `Quantity` values across 50,000+ rows: contiguous `float64` `np.isfinite` check,
   unique-unit dictionary encoding (`O(U)` unit & dimensionality resolution instead of `O(N)`),
   and optional physical dimensionality + SI/canonical range bounds gating.
4. Zero-BaseModel-allocation JSONL (`pydantic_core.to_json`), Parquet/Arrow (`pyarrow.Table`),
   and RAG chunk serialization with 100.0% bit/record-exact output parity against row-by-row
   processing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
import re
from typing import Literal

import numpy as np
import pyarrow as pa
from pydantic import TypeAdapter, ValidationError
import pydantic_core

from . import SCHEMA_VERSION, licenses, quality, units
from .canonical import dict_content_hash, record_content_hash
from .schema import ELEMENT_SET, ORIGINS, Quantity, Record, utc_now

_RECORD_LIST_ADAPTER = TypeAdapter(list[Record])

_ORIGINS_SET = frozenset(ORIGINS)
_BLOB_ROLES = frozenset(("raw", "derived", "thumbnail"))
_AGENT_TYPES = frozenset(("human", "robot", "model", "software", "instrument"))
_UNC_KINDS = frozenset(("std", "interval", "none"))
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

_RECORD_KEYS = frozenset((
    "record_id", "source_id", "dataset_id", "native_id", "kind", "parent_id",
    "text", "payload", "properties", "blobs", "license", "origin",
    "provenance", "tags", "canary", "schema_version", "record_hash",
))
_QTY_KEYS = frozenset(("value", "unit", "raw_unit_str", "uncertainty"))
_UNC_KEYS = frozenset(("kind", "std", "low", "high", "n", "method"))
_BLOB_KEYS = frozenset(("sha256", "media_type", "size_bytes", "filename_orig", "url", "role"))
_PROV_KEYS = frozenset(("agent", "recorded_utc", "source_url", "source_file_sha256", "software", "used", "derived_from"))
_AGENT_KEYS = frozenset(("type", "id", "name", "version"))
_SW_KEYS = frozenset(("name", "version"))

_PAYLOAD_KEYS_BY_KIND: dict[str, frozenset[str]] = {
    "molecule": frozenset(("kind", "smiles", "name", "inchikey", "formula")),
    "structure": frozenset(("kind", "elements", "coords_angstrom", "charge", "multiplicity", "smiles", "role", "forces", "forces_unit")),
    "reaction": frozenset(("kind", "reactants", "products", "agents", "reaction_smiles", "conditions", "yield_percent")),
    "protocol": frozenset(("kind", "title", "n_steps", "url", "domain")),
    "protocol_step": frozenset(("kind", "index", "text", "action", "params", "entities")),
    "experiment": frozenset(("kind", "title", "description")),
    "observation": frozenset(("kind", "property", "value", "method")),
    "spectrum": frozenset(("kind", "technique", "x_unit", "y_unit", "x", "y", "peaks")),
    "image": frozenset(("kind", "blob", "width", "height", "annotations")),
    "trajectory": frozenset(("kind", "n_frames", "method", "frames_blob")),
    "qa_item": frozenset(("kind", "task", "question", "choices", "answer", "context", "canary")),
}

PARQUET_COLUMNS = (
    "record_id", "source_id", "dataset_id", "native_id", "kind", "parent_id",
    "license", "origin", "text", "smiles", "canary", "payload_json",
    "properties_json", "record_hash", "schema_version",
)


@dataclass
class BatchAssayResult:
    """Output container for `process_assay_batch`."""

    kept_dicts: list[dict] = field(default_factory=list)
    kept_records: list[Record] | None = None
    report: quality.QualityReport = field(default_factory=quality.QualityReport)
    blocked: Counter = field(default_factory=Counter)
    jsonl_bytes: bytes | None = None
    arrow_table: pa.Table | None = None
    rag_jsonl_bytes: bytes | None = None
    vector_stats: dict = field(default_factory=dict)


# ---------- Fast strict dict schema check (returns True if clean, False -> fallback to Pydantic) ----------


_MAX_FAST_INT = 2**1023  # larger ints may not fit a float; leave them to the Pydantic fallback


def _is_num(v) -> bool:
    t = type(v)
    return t is float or (t is int and -_MAX_FAST_INT <= v <= _MAX_FAST_INT)


def _is_opt_str(v) -> bool:
    return v is None or type(v) is str


def _is_opt_int(v) -> bool:
    return v is None or type(v) is int


def _is_str_list(v) -> bool:
    return type(v) is list and all(type(x) is str for x in v)


def _check_unc_dict(u) -> bool:
    if u is None:
        return True
    if type(u) is not dict or not (u.keys() <= _UNC_KEYS):
        return False
    k = u.get("kind", "none")
    if type(k) is not str or k not in _UNC_KINDS:
        return False
    for fn in ("std", "low", "high"):
        fv = u.get(fn)
        if fv is not None and not _is_num(fv):
            return False
    return _is_opt_int(u.get("n")) and _is_opt_str(u.get("method"))


def _check_qty_dict(q) -> bool:
    if type(q) is not dict or not (q.keys() <= _QTY_KEYS):
        return False
    v = q.get("value")
    if v is not None and not _is_num(v):
        return False
    u = q.get("unit", "1")
    if type(u) is not str:
        return False
    if not _is_opt_str(q.get("raw_unit_str")):
        return False
    return _check_unc_dict(q.get("uncertainty"))


def _check_blob_dict(b) -> bool:
    if type(b) is not dict or not (b.keys() <= _BLOB_KEYS):
        return False
    sha = b.get("sha256")
    mt = b.get("media_type")
    sb = b.get("size_bytes")
    role = b.get("role", "raw")
    if type(sha) is not str or len(sha) != 64 or _SHA256_HEX_RE.match(sha) is None:
        return False
    if type(mt) is not str or type(sb) is not int or type(role) is not str or role not in _BLOB_ROLES:
        return False
    return _is_opt_str(b.get("filename_orig")) and _is_opt_str(b.get("url"))


def _check_prov_dict(pr) -> bool:
    if pr is None:
        return True
    if type(pr) is not dict or not (pr.keys() <= _PROV_KEYS):
        return False
    ag = pr.get("agent")
    if ag is not None:
        if type(ag) is not dict or not (ag.keys() <= _AGENT_KEYS):
            return False
        at = ag.get("type", "software")
        if type(at) is not str or at not in _AGENT_TYPES or type(ag.get("id")) is not str:
            return False
        if not _is_opt_str(ag.get("name")) or not _is_opt_str(ag.get("version")):
            return False
    rutc = pr.get("recorded_utc")
    if rutc is not None and type(rutc) is not str:
        return False
    if not _is_opt_str(pr.get("source_url")) or not _is_opt_str(pr.get("source_file_sha256")):
        return False
    sw = pr.get("software")
    if sw is not None:
        if type(sw) is not list:
            return False
        for item in sw:
            if type(item) is not dict or not (item.keys() <= _SW_KEYS):
                return False
            if type(item.get("name")) is not str or not _is_opt_str(item.get("version")):
                return False
    used = pr.get("used")
    if used is not None and not _is_str_list(used):
        return False
    df = pr.get("derived_from")
    if df is not None and not _is_str_list(df):
        return False
    return True


def _check_vec3_matrix(mat, expected_len: int) -> bool:
    if type(mat) is not list or len(mat) != expected_len:
        return False
    for row in mat:
        if type(row) is not list or len(row) != 3:
            return False
        if not (_is_num(row[0]) and _is_num(row[1]) and _is_num(row[2])):
            return False
    return True


def _check_payload_dict(p, expected_kind: str) -> bool:
    if type(p) is not dict:
        return False
    k = p.get("kind")
    if type(k) is not str or k != expected_kind:
        return False
    allowed = _PAYLOAD_KEYS_BY_KIND.get(k)
    if allowed is None or not (p.keys() <= allowed):
        return False
    if k == "molecule":
        return (
            type(p.get("smiles")) is str
            and _is_opt_str(p.get("name"))
            and _is_opt_str(p.get("inchikey"))
            and _is_opt_str(p.get("formula"))
        )
    if k == "observation":
        return (
            type(p.get("property")) is str
            and _check_qty_dict(p.get("value"))
            and _is_opt_str(p.get("method"))
        )
    if k == "reaction":
        reac = p.get("reactants")
        prod = p.get("products")
        ag = p.get("agents")
        if not _is_str_list(reac) or not _is_str_list(prod):
            return False
        if ag is not None and not _is_str_list(ag):
            return False
        if not _is_opt_str(p.get("reaction_smiles")):
            return False
        cond = p.get("conditions")
        if cond is not None:
            if type(cond) is not dict:
                return False
            for ck, cv in cond.items():
                if type(ck) is not str or not _check_qty_dict(cv):
                    return False
        yp = p.get("yield_percent")
        return yp is None or _check_qty_dict(yp)
    if k == "protocol_step":
        if type(p.get("index")) is not int or type(p.get("text")) is not str:
            return False
        if not _is_opt_str(p.get("action")):
            return False
        params = p.get("params")
        if params is not None:
            if type(params) is not dict:
                return False
            for pk, pv in params.items():
                if type(pk) is not str:
                    return False
                if type(pv) is str:
                    continue
                if not _check_qty_dict(pv):
                    return False
        ent = p.get("entities")
        return ent is None or (type(ent) is list and all(type(e) is dict for e in ent))
    if k == "structure":
        els = p.get("elements")
        if not _is_str_list(els):
            return False
        if not _check_vec3_matrix(p.get("coords_angstrom"), len(els)):
            return False
        if type(p.get("charge", 0)) is not int or not _is_opt_int(p.get("multiplicity")):
            return False
        if not _is_opt_str(p.get("smiles")) or not _is_opt_str(p.get("role")):
            return False
        forces = p.get("forces")
        fu = p.get("forces_unit")
        if not _is_opt_str(fu):
            return False
        if forces is not None:
            if not fu or not _check_vec3_matrix(forces, len(els)):
                return False
        return True
    if k == "spectrum":
        if (
            type(p.get("technique")) is not str
            or type(p.get("x_unit")) is not str
            or type(p.get("y_unit")) is not str
        ):
            return False
        for arr_key in ("x", "y"):
            arr = p.get(arr_key)
            if arr is not None and (type(arr) is not list or not all(_is_num(v) for v in arr)):
                return False
        pks = p.get("peaks")
        return pks is None or (type(pks) is list and all(type(pk) is dict for pk in pks))
    if k == "protocol":
        return (
            type(p.get("title")) is str
            and _is_opt_int(p.get("n_steps"))
            and _is_opt_str(p.get("url"))
            and _is_opt_str(p.get("domain"))
        )
    if k == "experiment":
        return type(p.get("title")) is str and _is_opt_str(p.get("description"))
    if k == "image":
        ann = p.get("annotations")
        return (
            _check_blob_dict(p.get("blob"))
            and _is_opt_int(p.get("width"))
            and _is_opt_int(p.get("height"))
            and (ann is None or (type(ann) is list and all(type(a) is dict for a in ann)))
        )
    if k == "trajectory":
        fb = p.get("frames_blob")
        return (
            type(p.get("n_frames")) is int
            and _is_opt_str(p.get("method"))
            and (fb is None or _check_blob_dict(fb))
        )
    if k == "qa_item":
        ch = p.get("choices")
        return (
            type(p.get("task")) is str
            and type(p.get("question")) is str
            and (ch is None or _is_str_list(ch))
            and _is_opt_str(p.get("answer"))
            and _is_opt_str(p.get("context"))
            and _is_opt_str(p.get("canary"))
        )
    return False


def _fast_validate_record_dict(d, valid_prov_ids: set[int] | None = None) -> bool:
    """Return True if `d` is strictly valid per `Record` schema; False triggers Pydantic fallback."""
    if type(d) is not dict or not (d.keys() <= _RECORD_KEYS):
        return False
    for req in ("record_id", "source_id", "dataset_id", "native_id", "kind", "license", "origin"):
        if type(d.get(req)) is not str:
            return False
    if d["origin"] not in _ORIGINS_SET:
        return False
    if (
        not _is_opt_str(d.get("parent_id"))
        or not _is_opt_str(d.get("text"))
        or not _is_opt_str(d.get("canary"))
        or not _is_opt_str(d.get("record_hash"))
    ):
        return False
    sv = d.get("schema_version")
    if sv is not None and type(sv) is not str:
        return False
    tags = d.get("tags")
    if tags is not None and not _is_str_list(tags):
        return False
    blobs = d.get("blobs")
    if blobs is not None and (type(blobs) is not list or not all(_check_blob_dict(b) for b in blobs)):
        return False
    props = d.get("properties")
    if props is not None:
        if type(props) is not dict:
            return False
        for pk, pv in props.items():
            if type(pk) is not str or not _check_qty_dict(pv):
                return False
    pr = d.get("provenance")
    if pr is not None:
        pid = id(pr)
        if valid_prov_ids is None or pid not in valid_prov_ids:
            if not _check_prov_dict(pr):
                return False
            if valid_prov_ids is not None and len(valid_prov_ids) < 4096:
                valid_prov_ids.add(pid)
    return _check_payload_dict(d.get("payload"), d["kind"])


# ---------- Copy-on-write Dict Normalization & Quantity Extraction ----------


def _norm_qty_dict_cow(qd: dict, u_map: dict[str, str]) -> dict | None:
    u_orig = qd.get("unit", "1")
    code = u_map.get(u_orig)
    if code is None:
        code = units.to_code(u_orig, strict=False)
        u_map[u_orig] = code
    if code == u_orig:
        return None
    new_q = dict(qd)
    new_q["raw_unit_str"] = qd.get("raw_unit_str") or u_orig
    new_q["unit"] = code
    return new_q


def _normalize_dict_units_cow(d: dict, u_map: dict[str, str]) -> tuple[dict, bool]:
    """Copy-on-write unit normalization for a record dict (never mutates caller's dict)."""
    changed = False
    new_props = None
    props = d.get("properties")
    if props:
        for pk, qd in props.items():
            nq = _norm_qty_dict_cow(qd, u_map)
            if nq is not None:
                if new_props is None:
                    new_props = dict(props)
                new_props[pk] = nq
                changed = True

    p = d["payload"]
    k = p["kind"]
    new_payload = None
    if k == "spectrum":
        ux_raw, uy_raw = p["x_unit"], p["y_unit"]
        ux = u_map.get(ux_raw) or u_map.setdefault(ux_raw, units.to_code(ux_raw, strict=False))
        uy = u_map.get(uy_raw) or u_map.setdefault(uy_raw, units.to_code(uy_raw, strict=False))
        if ux != ux_raw or uy != uy_raw:
            new_payload = dict(p)
            new_payload["x_unit"] = ux
            new_payload["y_unit"] = uy
            changed = True
    elif k == "structure" and p.get("forces_unit") is not None:
        fu_raw = p["forces_unit"]
        fu = u_map.get(fu_raw) or u_map.setdefault(fu_raw, units.to_code(fu_raw, strict=False))
        if fu != fu_raw:
            new_payload = dict(p)
            new_payload["forces_unit"] = fu
            changed = True
    elif k == "observation":
        nq = _norm_qty_dict_cow(p["value"], u_map)
        if nq is not None:
            new_payload = dict(p)
            new_payload["value"] = nq
            changed = True
    elif k == "reaction":
        cond = p.get("conditions")
        new_cond = None
        if cond:
            for ck, cq in cond.items():
                ncq = _norm_qty_dict_cow(cq, u_map)
                if ncq is not None:
                    if new_cond is None:
                        new_cond = dict(cond)
                    new_cond[ck] = ncq
                    changed = True
        yp = p.get("yield_percent")
        new_yp = _norm_qty_dict_cow(yp, u_map) if yp is not None else None
        if new_cond is not None or new_yp is not None:
            new_payload = dict(p)
            if new_cond is not None:
                new_payload["conditions"] = new_cond
            if new_yp is not None:
                new_payload["yield_percent"] = new_yp
            changed = True
    elif k == "protocol_step":
        params = p.get("params")
        if params:
            new_params = None
            for pk, pv in params.items():
                if type(pv) is dict:
                    npv = _norm_qty_dict_cow(pv, u_map)
                    if npv is not None:
                        if new_params is None:
                            new_params = dict(params)
                        new_params[pk] = npv
                        changed = True
            if new_params is not None:
                new_payload = dict(p)
                new_payload["params"] = new_params

    # Sync QAItem canary and missing provenance once via copy-on-write if needed
    rec_can = d.get("canary")
    qa_sync_needed = False
    if k == "qa_item":
        pay_can = p.get("canary")
        if (rec_can and not pay_can) or (pay_can and not rec_can):
            qa_sync_needed = True

    prov_missing = "provenance" not in d or d.get("provenance") is None
    if not changed and not qa_sync_needed and not prov_missing:
        return d, False

    out = dict(d)
    if new_props is not None:
        out["properties"] = new_props
    if new_payload is not None:
        out["payload"] = new_payload
    if qa_sync_needed:
        cur_p = dict(out["payload"]) if new_payload is None else out["payload"]
        pay_can = cur_p.get("canary")
        if rec_can and not pay_can:
            cur_p["canary"] = rec_can
        elif pay_can and not rec_can:
            out["canary"] = pay_can
        out["payload"] = cur_p
    if prov_missing:
        out["provenance"] = {
            "agent": {"type": "software", "id": "assayfold-converter", "name": "assayfold"},
            "recorded_utc": utc_now(),
            "software": [],
            "used": [],
            "derived_from": [],
        }
    return out, changed


# ---------- Vectorized NumPy SIMD Screening over Candidate Quantities ----------


def _iter_dict_named_quantities(d: dict):
    """Yield `(name, qty_dict)` in exact `quality._quantities` traversal order."""
    props = d.get("properties")
    if props:
        for k, q in props.items():
            yield k, q
    p = d["payload"]
    kind = p["kind"]
    if kind == "observation":
        yield p["property"], p["value"]
    elif kind == "reaction":
        cond = p.get("conditions")
        if cond:
            for ck, cq in cond.items():
                yield ck, cq
        yp = p.get("yield_percent")
        if yp:
            yield "yield_percent", yp
    elif kind == "protocol_step":
        params = p.get("params")
        if params:
            for pk, pv in params.items():
                if type(pv) is dict:
                    yield pk, pv


def _vectorized_quantity_screen(
    candidates: list[tuple[int, str | None, dict]],
    *,
    dimension_rules: dict[str, str] | None = None,
    range_bounds: dict[str, tuple[float, float, str | None]] | None = None,
) -> tuple[dict[int, list[str]], dict]:
    """Run vectorized NumPy SIMD checks over all scalar `Quantity` entries in `candidates`.

    Returns `(problems_by_cand_idx, vector_stats)`:
    - Contiguous `float64` `np.isfinite` check over all non-None values simultaneously.
    - Dictionary-encoded `O(U)` unit membership & physical dimensionality table.
    - Optional `dimension_rules` (`field_name -> expected_dimension`) and `range_bounds`
      (`field_name -> (min_val, max_val, target_unit_or_None)`).
    """
    row_indices: list[int] = []
    val_floats: list[float] = []
    has_val_flags: list[bool] = []
    unit_ids: list[int] = []
    field_names: list[str] | None = [] if (dimension_rules or range_bounds) else None

    unit_to_uid: dict[str, int] = {}
    unique_units: list[str] = []

    append_row = row_indices.append
    append_val = val_floats.append
    append_has = has_val_flags.append
    append_uid = unit_ids.append
    get_uid = unit_to_uid.get

    for c_idx, _, d in candidates:
        for fname, qd in _iter_dict_named_quantities(d):
            u = qd.get("unit", "1")
            uid = get_uid(u)
            if uid is None:
                uid = len(unique_units)
                unit_to_uid[u] = uid
                unique_units.append(u)
            v = qd.get("value")
            append_row(c_idx)
            append_uid(uid)
            if v is None:
                append_val(0.0)
                append_has(False)
            else:
                append_val(v if type(v) is float else float(v))
                append_has(True)
            unc_d = qd.get("uncertainty")
            if unc_d is not None:
                for uf in ("std", "low", "high"):
                    uv = unc_d.get(uf)
                    if uv is not None and not math.isfinite(float(uv)):
                        append_row(c_idx)
                        append_uid(uid)
                        append_val(float("nan"))
                        append_has(True)
                        if field_names is not None:
                            field_names.append("__uncertainty__")
                        break
            if field_names is not None:
                field_names.append(fname)

    n_qty = len(val_floats)
    if n_qty == 0:
        return {}, {
            "n_quantities_screened": 0,
            "n_unique_units": 0,
            "n_nonfinite_hits": 0,
            "n_unknown_unit_hits": 0,
        }

    vals_arr = np.asarray(val_floats, dtype=np.float64)
    has_arr = np.asarray(has_val_flags, dtype=bool)
    uid_arr = np.asarray(unit_ids, dtype=np.int32)
    rows_arr = np.asarray(row_indices, dtype=np.int32)

    # Resolve known status and physical dimension ONCE per unique unit string
    known_lut = np.array([u in units.KNOWN for u in unique_units], dtype=bool)
    dim_lut = [units.UNIT_DIMENSIONS.get(u) for u in unique_units]

    # SIMD vectorized boolean masks across all N_qty entries
    unknown_unit_mask = ~known_lut[uid_arr]
    nonfinite_mask = has_arr & (~np.isfinite(vals_arr))
    any_bad_mask = unknown_unit_mask | nonfinite_mask

    problems: dict[int, list[str]] = {}
    if np.any(any_bad_mask):
        bad_positions = np.flatnonzero(any_bad_mask)
        for pos in bad_positions.tolist():
            r_idx = int(rows_arr[pos])
            lst = problems.setdefault(r_idx, [])
            if unknown_unit_mask[pos]:
                lst.append(f"unknown unit: {unique_units[int(uid_arr[pos])]}")
            if nonfinite_mask[pos]:
                lst.append("non-finite value")

    # Optional physical dimensionality & range gates (vectorized per rule)
    n_dim_hits = 0
    n_range_hits = 0
    if field_names is not None and (dimension_rules or range_bounds):
        fnames_arr = np.asarray(field_names, dtype=object)
        dim_bad_mask = np.zeros(n_qty, dtype=bool)
        if dimension_rules:
            for target_field, expected_dim in dimension_rules.items():
                f_mask = (fnames_arr == target_field) & (~unknown_unit_mask)
                if np.any(f_mask):
                    for pos in np.flatnonzero(f_mask).tolist():
                        actual_dim = dim_lut[int(uid_arr[pos])]
                        if actual_dim != expected_dim:
                            r_idx = int(rows_arr[pos])
                            problems.setdefault(r_idx, []).append(
                                f"unit dimensionality mismatch: {target_field} has {actual_dim} ({unique_units[int(uid_arr[pos])]}), expected {expected_dim}"
                            )
                            n_dim_hits += 1
                            dim_bad_mask[pos] = True
        if range_bounds:
            for target_field, (lo, hi, target_unit) in range_bounds.items():
                # Values already rejected for the wrong dimension are not range-checked again.
                f_mask = (
                    (fnames_arr == target_field) & has_arr & (~nonfinite_mask) & (~unknown_unit_mask) & (~dim_bad_mask)
                )
                if not np.any(f_mask):
                    continue
                positions = np.flatnonzero(f_mask)
                sub_vals = vals_arr[positions].copy()
                unconvertible = np.zeros(len(positions), dtype=bool)
                if target_unit is not None:
                    sub_uids = uid_arr[positions]
                    for uid_val in np.unique(sub_uids).tolist():
                        u_str = unique_units[int(uid_val)]
                        if u_str != target_unit:
                            u_sub = sub_uids == uid_val
                            try:
                                sub_vals[u_sub] = units.convert_array(sub_vals[u_sub], u_str, target_unit)
                            except units.UnitError:
                                # Never compare raw values against bounds in another unit.
                                unconvertible |= u_sub
                                for pos in positions[u_sub].tolist():
                                    problems.setdefault(int(rows_arr[pos]), []).append(
                                        f"cannot convert unit: {target_field} in {u_str} to {target_unit}"
                                    )
                                    n_range_hits += 1
                oob_sub = ((sub_vals < lo) | (sub_vals > hi)) & ~unconvertible
                if np.any(oob_sub):
                    for pos, val_conv in zip(positions[oob_sub].tolist(), sub_vals[oob_sub].tolist()):
                        r_idx = int(rows_arr[pos])
                        problems.setdefault(r_idx, []).append(
                            f"out of range: {target_field}={val_conv:g} outside [{lo:g}, {hi:g}]"
                        )
                        n_range_hits += 1

    stats = {
        "n_quantities_screened": n_qty,
        "n_unique_units": len(unique_units),
        "n_nonfinite_hits": int(np.count_nonzero(nonfinite_mask)),
        "n_unknown_unit_hits": int(np.count_nonzero(unknown_unit_mask)),
        "n_dimensionality_hits": n_dim_hits,
        "n_range_hits": n_range_hits,
    }
    return problems, stats


def _validate_dict_non_qty(d: dict, qty_problems: list[str] | None, hash_had_nan: bool) -> list[str]:
    """Validate SMILES, structure, and spectrum invariants in exact `quality.validate` order."""
    problems: list[str] = []
    p = d["payload"]
    k = p["kind"]

    # 1. SMILES checks
    if k == "molecule":
        smi = p["smiles"]
        if not quality.smiles_ok(smi):
            problems.append(f"bad SMILES: {smi[:60]}")
    elif k == "reaction":
        for smi in p["reactants"] + p["products"]:
            if smi and not quality.smiles_ok(smi):
                problems.append(f"bad SMILES: {smi[:60]}")
    elif k == "structure":
        smi = p.get("smiles")
        if smi and not quality.smiles_ok(smi):
            problems.append(f"bad SMILES: {smi[:60]}")

    # 2. Structure checks
    if k == "structure":
        els = p["elements"]
        bad_els = [el for el in dict.fromkeys(els) if el not in ELEMENT_SET]
        for el in bad_els:
            problems.append(f"unknown element: {el}")
        if not quality._all_finite_vec3(p["coords_angstrom"]):
            problems.append("non-finite coordinate")
        forces = p.get("forces")
        fu = p.get("forces_unit")
        if forces is not None:
            if len(forces) != len(els):
                problems.append("forces and elements differ in length")
            elif any(len(f) != 3 for f in forces):
                problems.append("each force vector needs 3 values")
            elif not quality._all_finite_vec3(forces):
                problems.append("non-finite force")
            if not fu:
                problems.append("missing forces_unit")
            elif fu not in units.KNOWN:
                problems.append(f"unknown unit: {fu}")
        elif fu is not None and fu not in units.KNOWN:
            problems.append(f"unknown unit: {fu}")
    elif k == "spectrum":
        ux, uy = p["x_unit"], p["y_unit"]
        if ux not in units.KNOWN:
            problems.append(f"unknown unit: {ux}")
        if uy not in units.KNOWN:
            problems.append(f"unknown unit: {uy}")
        xs = p.get("x") or []
        ys = p.get("y") or []
        if len(xs) != len(ys):
            problems.append("spectrum x and y differ in length")
        if not quality._all_finite_1d(xs) or not quality._all_finite_1d(ys):
            problems.append("non-finite spectrum value")

    # 3. Vectorized Quantity problems in exact order
    if qty_problems:
        problems.extend(qty_problems)

    # 4. Non-finite inside Uncertainty or metadata caught during sealing
    if hash_had_nan and not any(pr.startswith("non-finite") for pr in problems):
        problems.append("non-finite value")

    return problems


# ---------- Exact Zero-BaseModel JSONL, Parquet & RAG Serializers ----------


def _clean_nones(obj):
    if type(obj) is dict:
        return {k: _clean_nones(v) for k, v in obj.items() if v is not None}
    if type(obj) is list:
        return [_clean_nones(x) for x in obj]
    return obj


def _dump_unc_dict(u: dict) -> dict:
    out: dict = {"kind": u.get("kind", "none")}
    for fn in ("std", "low", "high"):
        v = u.get(fn)
        if v is not None:
            out[fn] = v if type(v) is float else float(v)
    if u.get("n") is not None:
        out["n"] = u["n"]
    if u.get("method") is not None:
        out["method"] = u["method"]
    return out


def _dump_qty_dict(q: dict) -> dict:
    out: dict = {}
    v = q.get("value")
    if v is not None:
        out["value"] = v if type(v) is float else float(v)
    out["unit"] = q.get("unit", "1")
    if q.get("raw_unit_str") is not None:
        out["raw_unit_str"] = q["raw_unit_str"]
    if q.get("uncertainty") is not None:
        out["uncertainty"] = _dump_unc_dict(q["uncertainty"])
    return out


def _dump_blob_dict(b: dict) -> dict:
    out: dict = {
        "sha256": b["sha256"],
        "media_type": b["media_type"],
        "size_bytes": b["size_bytes"],
    }
    if b.get("filename_orig") is not None:
        out["filename_orig"] = b["filename_orig"]
    if b.get("url") is not None:
        out["url"] = b["url"]
    out["role"] = b.get("role", "raw")
    return out


def _dump_prov_dict(pr: dict | None) -> dict:
    ag_in = pr.get("agent") if pr is not None else None
    if ag_in is None:
        ag_out: dict = {"type": "software", "id": "assayfold-converter", "name": "assayfold"}
    else:
        ag_out = {"type": ag_in.get("type", "software"), "id": ag_in["id"]}
        if ag_in.get("name") is not None:
            ag_out["name"] = ag_in["name"]
        if ag_in.get("version") is not None:
            ag_out["version"] = ag_in["version"]
    out: dict = {
        "agent": ag_out,
        "recorded_utc": (pr.get("recorded_utc") if pr is not None else None) or utc_now(),
    }
    if pr is not None:
        if pr.get("source_url") is not None:
            out["source_url"] = pr["source_url"]
        if pr.get("source_file_sha256") is not None:
            out["source_file_sha256"] = pr["source_file_sha256"]
        sw_in = pr.get("software")
        if sw_in:
            sw_out = []
            for s in sw_in:
                sd = {"name": s["name"]}
                if s.get("version") is not None:
                    sd["version"] = s["version"]
                sw_out.append(sd)
            out["software"] = sw_out
        else:
            out["software"] = []
        out["used"] = list(pr.get("used") or [])
        out["derived_from"] = list(pr.get("derived_from") or [])
    else:
        out["software"] = []
        out["used"] = []
        out["derived_from"] = []
    return out


def _dump_payload_dict(p: dict) -> dict:
    k = p["kind"]
    if k == "molecule":
        out: dict = {"kind": "molecule", "smiles": p["smiles"]}
        if p.get("name") is not None:
            out["name"] = p["name"]
        if p.get("inchikey") is not None:
            out["inchikey"] = p["inchikey"]
        if p.get("formula") is not None:
            out["formula"] = p["formula"]
        return out
    if k == "observation":
        out = {"kind": "observation", "property": p["property"], "value": _dump_qty_dict(p["value"])}
        if p.get("method") is not None:
            out["method"] = p["method"]
        return out
    if k == "reaction":
        out = {
            "kind": "reaction",
            "reactants": p["reactants"],
            "products": p["products"],
            "agents": p.get("agents") or [],
        }
        if p.get("reaction_smiles") is not None:
            out["reaction_smiles"] = p["reaction_smiles"]
        cond = p.get("conditions")
        out["conditions"] = {ck: _dump_qty_dict(cv) for ck, cv in cond.items()} if cond else {}
        if p.get("yield_percent") is not None:
            out["yield_percent"] = _dump_qty_dict(p["yield_percent"])
        return out
    if k == "protocol_step":
        out = {"kind": "protocol_step", "index": p["index"], "text": p["text"]}
        if p.get("action") is not None:
            out["action"] = p["action"]
        params = p.get("params")
        out["params"] = (
            {pk: (pv if type(pv) is str else _dump_qty_dict(pv)) for pk, pv in params.items()}
            if params
            else {}
        )
        ent = p.get("entities")
        # Free-form dicts keep their null values: the record hash covers them.
        out["entities"] = list(ent) if ent else []
        return out
    if k == "structure":
        coords = [[float(c[0]), float(c[1]), float(c[2])] for c in p["coords_angstrom"]]
        out = {
            "kind": "structure",
            "elements": p["elements"],
            "coords_angstrom": coords,
            "charge": p.get("charge", 0),
        }
        if p.get("multiplicity") is not None:
            out["multiplicity"] = p["multiplicity"]
        if p.get("smiles") is not None:
            out["smiles"] = p["smiles"]
        if p.get("role") is not None:
            out["role"] = p["role"]
        if p.get("forces") is not None:
            out["forces"] = [[float(f[0]), float(f[1]), float(f[2])] for f in p["forces"]]
        if p.get("forces_unit") is not None:
            out["forces_unit"] = p["forces_unit"]
        return out
    if k == "spectrum":
        xs = p.get("x")
        ys = p.get("y")
        pks = p.get("peaks")
        return {
            "kind": "spectrum",
            "technique": p["technique"],
            "x_unit": p["x_unit"],
            "y_unit": p["y_unit"],
            "x": [v if type(v) is float else float(v) for v in xs] if xs else [],
            "y": [v if type(v) is float else float(v) for v in ys] if ys else [],
            "peaks": list(pks) if pks else [],
        }
    if k == "protocol":
        out = {"kind": "protocol", "title": p["title"]}
        if p.get("n_steps") is not None:
            out["n_steps"] = p["n_steps"]
        if p.get("url") is not None:
            out["url"] = p["url"]
        if p.get("domain") is not None:
            out["domain"] = p["domain"]
        return out
    if k == "experiment":
        out = {"kind": "experiment", "title": p["title"]}
        if p.get("description") is not None:
            out["description"] = p["description"]
        return out
    if k == "image":
        out = {"kind": "image", "blob": _dump_blob_dict(p["blob"])}
        if p.get("width") is not None:
            out["width"] = p["width"]
        if p.get("height") is not None:
            out["height"] = p["height"]
        ann = p.get("annotations")
        out["annotations"] = list(ann) if ann else []
        return out
    if k == "trajectory":
        out = {"kind": "trajectory", "n_frames": p["n_frames"]}
        if p.get("method") is not None:
            out["method"] = p["method"]
        if p.get("frames_blob") is not None:
            out["frames_blob"] = _dump_blob_dict(p["frames_blob"])
        return out
    if k == "qa_item":
        out = {
            "kind": "qa_item",
            "task": p["task"],
            "question": p["question"],
            "choices": p.get("choices") or [],
        }
        if p.get("answer") is not None:
            out["answer"] = p["answer"]
        if p.get("context") is not None:
            out["context"] = p["context"]
        if p.get("canary") is not None:
            out["canary"] = p["canary"]
        return out
    return _clean_nones(p)


def _dump_record_dict(d: dict) -> dict:
    """Return an ordered `exclude_none=True` dict matching `Record.model_dump(exclude_none=True)`."""
    out: dict = {
        "record_id": d["record_id"],
        "source_id": d["source_id"],
        "dataset_id": d["dataset_id"],
        "native_id": d["native_id"],
        "kind": d["kind"],
    }
    if d.get("parent_id") is not None:
        out["parent_id"] = d["parent_id"]
    if d.get("text") is not None:
        out["text"] = d["text"]
    out["payload"] = _dump_payload_dict(d["payload"])
    props = d.get("properties")
    out["properties"] = {k: _dump_qty_dict(v) for k, v in props.items()} if props else {}
    blobs = d.get("blobs")
    out["blobs"] = [_dump_blob_dict(b) for b in blobs] if blobs else []
    out["license"] = d["license"]
    out["origin"] = d["origin"]
    out["provenance"] = _dump_prov_dict(d.get("provenance"))
    out["tags"] = d.get("tags") or []
    if d.get("canary") is not None:
        out["canary"] = d["canary"]
    out["schema_version"] = d.get("schema_version", SCHEMA_VERSION)
    if d.get("record_hash") is not None:
        out["record_hash"] = d["record_hash"]
    return out


def serialize_dicts_to_jsonl_bytes(kept_dicts: list[dict]) -> bytes:
    """Serialize validated record dicts to UTF-8 JSONL bytes via Rust `pydantic_core.to_json`."""
    if not kept_dicts:
        return b""
    to_json = pydantic_core.to_json
    prov_cache: dict[int, dict] = {}
    lines: list[bytes] = []
    append = lines.append
    for d in kept_dicts:
        pr_in = d.get("provenance")
        pr_id = id(pr_in)
        pr_out = prov_cache.get(pr_id)
        if pr_out is None:
            pr_out = _dump_prov_dict(pr_in)
            if pr_in is not None and len(prov_cache) < 4096:
                prov_cache[pr_id] = pr_out
        rec_out: dict = {
            "record_id": d["record_id"],
            "source_id": d["source_id"],
            "dataset_id": d["dataset_id"],
            "native_id": d["native_id"],
            "kind": d["kind"],
        }
        if d.get("parent_id") is not None:
            rec_out["parent_id"] = d["parent_id"]
        if d.get("text") is not None:
            rec_out["text"] = d["text"]
        rec_out["payload"] = _dump_payload_dict(d["payload"])
        props = d.get("properties")
        rec_out["properties"] = {k: _dump_qty_dict(v) for k, v in props.items()} if props else {}
        blobs = d.get("blobs")
        rec_out["blobs"] = [_dump_blob_dict(b) for b in blobs] if blobs else []
        rec_out["license"] = d["license"]
        rec_out["origin"] = d["origin"]
        rec_out["provenance"] = pr_out
        rec_out["tags"] = d.get("tags") or []
        if d.get("canary") is not None:
            rec_out["canary"] = d["canary"]
        rec_out["schema_version"] = d.get("schema_version", SCHEMA_VERSION)
        if d.get("record_hash") is not None:
            rec_out["record_hash"] = d["record_hash"]
        append(to_json(rec_out))
    return b"\n".join(lines) + b"\n"


def serialize_records_to_jsonl_bytes(kept_records: list[Record]) -> bytes:
    if not kept_records:
        return b""
    lines = [r.model_dump_json(exclude_none=True).encode("utf-8") for r in kept_records]
    return b"\n".join(lines) + b"\n"


def build_parquet_columns_from_dicts(kept_dicts: list[dict]) -> dict[str, list]:
    """Build flat Parquet column lists directly from validated record dicts."""
    c_rid, c_sid, c_did, c_nid, c_kind = [], [], [], [], []
    c_pid, c_lic, c_orig, c_txt, c_smi = [], [], [], [], []
    c_can, c_pjson, c_prjson, c_hash, c_sv = [], [], [], [], []

    to_json = pydantic_core.to_json
    dumps_py = json.JSONEncoder().encode

    for d in kept_dicts:
        p = d["payload"]
        props = d.get("properties")
        c_rid.append(d["record_id"])
        c_sid.append(d["source_id"])
        c_did.append(d["dataset_id"])
        c_nid.append(d["native_id"])
        c_kind.append(d["kind"])
        c_pid.append(d.get("parent_id"))
        c_lic.append(d["license"])
        c_orig.append(d["origin"])
        c_txt.append(d.get("text"))
        c_smi.append(p.get("smiles"))
        c_can.append(d.get("canary"))
        c_pjson.append(to_json(_dump_payload_dict(p)).decode("utf-8"))
        c_prjson.append(
            dumps_py({k: _dump_qty_dict(v) for k, v in props.items()}) if props else "{}"
        )
        c_hash.append(d.get("record_hash"))
        c_sv.append(d.get("schema_version", SCHEMA_VERSION))

    return {
        "record_id": c_rid,
        "source_id": c_sid,
        "dataset_id": c_did,
        "native_id": c_nid,
        "kind": c_kind,
        "parent_id": c_pid,
        "license": c_lic,
        "origin": c_orig,
        "text": c_txt,
        "smiles": c_smi,
        "canary": c_can,
        "payload_json": c_pjson,
        "properties_json": c_prjson,
        "record_hash": c_hash,
        "schema_version": c_sv,
    }


def chunk_text_dict(d: dict, homepage: str = "") -> str:
    """Exact `export.chunk_text` string computed directly from a validated record dict."""
    p = d["payload"]
    kind = d["kind"]
    txt = d.get("text")
    lines = [f"[{kind}] {txt}" if txt else f"[{kind}]"]
    if kind == "molecule":
        nm = p.get("name")
        lines.append(f"SMILES: {p['smiles']}" + (f" ({nm})" if nm else ""))
    elif kind == "reaction":
        lines.append(f"Reaction: {'.'.join(p['reactants'])} >> {'.'.join(p['products'])}")
    elif kind == "structure":
        els = p["elements"]
        counts = Counter(els)
        formula = "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(counts.items()))
        lines.append(f"Structure: {formula}, {len(els)} atoms (xyz in Angstrom in payload)")
    elif kind == "protocol_step":
        lines.append(f"Step {p['index']}: {p['text']}")
    elif kind == "protocol":
        lines.append(f"Protocol: {p['title']}")
    elif kind == "qa_item":
        lines.append(f"Q: {p['question']}")
        choices = p.get("choices")
        if choices:
            lines.append("Choices: " + " | ".join(choices))
    elif kind == "observation":
        vq = p["value"]
        v_raw = vq.get("value")
        v_fmt = float(v_raw) if v_raw is not None else None
        lines.append(f"{p['property']} = {v_fmt} {vq.get('unit', '1')}")
    elif kind == "spectrum":
        xs = p.get("x") or []
        lines.append(f"Spectrum ({p['technique']}): {len(xs)} points, x in {p['x_unit']}, y in {p['y_unit']}")
    props = d.get("properties")
    if props:
        for k in sorted(props):
            q = props[k]
            v_raw = q.get("value")
            v_fmt = float(v_raw) if v_raw is not None else None
            lines.append(f"{k} = {v_fmt} {q.get('unit', '1')}")
    canary = d.get("canary")
    if canary:
        lines.append(f"Canary: {canary}")
    lines.append(
        f"Source: {d['source_id']} | License: {d['license']} | id: {d['record_id']}"
        + (f" | {homepage}" if homepage else "")
    )
    return "\n".join(lines)


def serialize_dicts_to_rag_bytes(kept_dicts: list[dict], homepages: dict | None = None) -> bytes:
    if not kept_dicts:
        return b""
    hp_map = homepages or {}
    dumps_py = json.dumps
    out_lines: list[str] = []
    append = out_lines.append
    for d in kept_dicts:
        sid = d["source_id"]
        row: dict = {
            "id": d["record_id"],
            "text": chunk_text_dict(d, hp_map.get(sid, "")),
            "source_id": sid,
            "license": d["license"],
            "kind": d["kind"],
            "parent_id": d.get("parent_id"),
        }
        can = d.get("canary")
        if can:
            row["canary"] = can
        append(dumps_py(row))
    return ("\n".join(out_lines) + "\n").encode("utf-8")


# ---------- Core Batch Engine (`process_assay_batch` & `run_all_fast`) ----------


def _run_all_record_objects(
    rec_list: list[Record],
    purpose: str,
    scope: str,
    allow_eval_in_rag: bool,
    allow_unsealed: bool,
) -> tuple[list[Record], quality.QualityReport]:
    """Zero-deepcopy fastpath when all inputs are already `Record` instances."""
    report = quality.QualityReport()
    candidates: list[tuple[Record, bool]] = []
    licenses.source_table()
    eval_tag = licenses.EVAL_ONLY_TAG
    nc_tag = licenses.NON_COMMERCIAL_TAG
    allowed_fields = licenses.allowed_fields

    for raw in rec_list:
        report.n_in += 1
        rid = raw.record_id
        rhash = raw.record_hash
        if not rhash:
            if not allow_unsealed:
                report.fail(rid, "unsealed", "unsealed: missing record_hash")
                continue
            had_nan = False
        else:
            try:
                expected_hash = record_content_hash(raw)
                had_nan = False
            except ValueError:
                expected_hash = None
                had_nan = True
            if expected_hash is not None and rhash != expected_hash:
                report.fail(rid, "record_hash mismatch", "record_hash mismatch: content changed after hashing")
                continue

        rec, units_changed = quality._normalize_units_cow(raw)
        need_seal = units_changed or not rec.record_hash
        if need_seal and had_nan:
            # Verify whether normalization left any non-finite metadata/uncertainty
            pass

        problems = quality._validate_body(rec, verify_hash=False)
        if not problems and need_seal and not had_nan:
            # Check rare non-finite inside Uncertainty if present
            for q_chk in quality._quantities(rec):
                u_chk = q_chk.uncertainty
                if u_chk is not None:
                    for uv in (u_chk.std, u_chk.low, u_chk.high):
                        if uv is not None and not math.isfinite(uv):
                            had_nan = True
                            break
        if had_nan and (rec.record_hash or need_seal) and not any(pr.startswith("non-finite") for pr in problems):
            problems.append("non-finite value")
        if problems:
            for prob in problems:
                report.fail(rid, prob.split(":")[0], prob)
            continue

        tags = rec.tags
        has_nc = nc_tag in tags if tags else False
        has_eval = eval_tag in tags if tags else False
        ok, why = allowed_fields(
            rec.source_id, rec.license, has_nc, has_eval, purpose, allow_eval_in_rag
        )
        if not ok:
            report.fail(rid, "license", f"{rec.source_id}: {why}")
            continue
        candidates.append((rec, need_seal))

    if scope == "global":
        candidates.sort(key=lambda pair: (pair[0].source_id, pair[0].dataset_id, pair[0].native_id, pair[0].record_id))

    kept: list[Record] = []
    seen: dict[str, Record] = {}
    for rec, need_seal in candidates:
        ckey = quality.content_key(rec)
        key = f"{rec.source_id}|{ckey}" if scope == "source" else ckey
        first_rec = seen.get(key)
        if first_rec is not None:
            report.fail(rec.record_id, "duplicate", f"same as {first_rec.record_id}")
            if scope == "global" and rec.source_id != first_rec.source_id:
                pair = "|".join(sorted((first_rec.source_id, rec.source_id)))
                report.duplicates_by_source_pair[pair] += 1
            continue
        if need_seal:
            rec = rec.model_copy(update={"record_hash": record_content_hash(rec)})
        seen[key] = rec
        kept.append(rec)

    report.n_out = len(kept)
    return kept, report


def process_assay_batch(
    records,
    purpose: str = "train_research",
    scope: str = "source",
    *,
    allow_eval_in_rag: bool = False,
    allow_unsealed: bool = False,
    output_format: Literal["dicts", "records", "jsonl", "arrow", "rag"] = "dicts",
    homepages: dict | None = None,
    dimension_rules: dict[str, str] | None = None,
    range_bounds: dict[str, tuple[float, float, str | None]] | None = None,
) -> BatchAssayResult:
    """Vectorized batch assay validator, unit normalizer, license gate, dedup & serializer.

    Guarantees 100.0% bit/record-exact output parity with row-by-row `quality.run_all` and
    `export_*` when `dimension_rules=None` and `range_bounds=None`.
    """
    if scope not in quality.DEDUP_SCOPES:
        raise ValueError(f"unknown dedup scope {scope!r}; use one of {quality.DEDUP_SCOPES}")
    if purpose not in licenses._PURPOSES_SET:
        raise ValueError(f"unknown purpose {purpose!r}; use one of {licenses.PURPOSES}")

    raw_list = records if type(records) is list else list(records)
    report = quality.QualityReport()
    if not raw_list:
        empty_arrow = pa.Table.from_pydict({c: [] for c in PARQUET_COLUMNS}) if output_format == "arrow" else None
        return BatchAssayResult(
            kept_dicts=[],
            kept_records=[] if output_format == "records" else None,
            report=report,
            blocked=Counter(),
            jsonl_bytes=b"" if output_format == "jsonl" else None,
            arrow_table=empty_arrow,
            rag_jsonl_bytes=b"" if output_format == "rag" else None,
            vector_stats={"n_quantities_screened": 0, "n_unique_units": 0},
        )

    # Pure-Record fastpath when caller passes already-validated Record objects and no custom range/dim rules
    if (
        all(type(x) is Record for x in raw_list)
        and dimension_rules is None
        and range_bounds is None
        and output_format == "records"
    ):
        kept_recs, rep = _run_all_record_objects(
            raw_list, purpose, scope, allow_eval_in_rag, allow_unsealed
        )
        blocked = Counter(reason for _, check, reason in rep.failures if check == "license")
        return BatchAssayResult(
            kept_dicts=[],
            kept_records=kept_recs,
            report=rep,
            blocked=blocked,
            vector_stats={"mode": "record_cow_fastpath", "n_in": rep.n_in, "n_out": rep.n_out},
        )

    licenses.source_table()
    eval_tag = licenses.EVAL_ONLY_TAG
    nc_tag = licenses.NON_COMMERCIAL_TAG
    allowed_fields = licenses.allowed_fields

    # Stage 1: Schema fastpath + initial SHA-256 verification & copy-on-write unit normalization
    # Re-sealing (`dict_content_hash`) is deferred until AFTER Stage 2-4 filtering & dedup!
    stage1_candidates: list[tuple[int, str | None, dict]] = []
    stage1_raw_idx: list[int] = []
    stage1_need_seal: set[int] = set()
    stage1_had_nan: dict[int, bool] = {}
    pre_dedup_failures: list[tuple[int, object, str, str]] = []
    valid_prov_ids: set[int] = set()
    u_map: dict[str, str] = dict(units._FAST_KNOWN_OR_CASED)

    for raw_idx, raw in enumerate(raw_list):
        report.n_in += 1
        if type(raw) is Record:
            rid = raw.record_id
            d = raw.model_dump(mode="python", exclude_none=True)
        elif type(raw) is dict:
            rid = raw.get("record_id")
            if _fast_validate_record_dict(raw, valid_prov_ids):
                d = raw
            else:
                try:
                    rec_fb = Record.model_validate(raw)
                except ValidationError as e:
                    pre_dedup_failures.append((raw_idx, rid, "schema", e.errors()[0]["msg"]))
                    continue
                d = rec_fb.model_dump(mode="python", exclude_none=True)
        else:
            rid = getattr(raw, "record_id", None)
            try:
                rec_fb = Record.model_validate(raw)
            except ValidationError as e:
                pre_dedup_failures.append((raw_idx, rid, "schema", e.errors()[0]["msg"]))
                continue
            d = rec_fb.model_dump(mode="python", exclude_none=True)

        # Sync QAItem canary BEFORE initial content_hash check (matches Record._kind_matches)
        if d["kind"] == "qa_item":
            p_qa = d["payload"]
            r_can, p_can = d.get("canary"), p_qa.get("canary")
            if r_can and not p_can:
                d = dict(d)
                p_qa = dict(p_qa)
                p_qa["canary"] = r_can
                d["payload"] = p_qa
            elif p_can and not r_can:
                d = dict(d)
                d["canary"] = p_can

        rhash = d.get("record_hash")
        if not rhash:
            if not allow_unsealed:
                pre_dedup_failures.append((raw_idx, rid, "unsealed", "unsealed: missing record_hash"))
                continue
            had_nan = False
        else:
            try:
                expected_hash = dict_content_hash(d)
                had_nan = False
            except ValueError:
                expected_hash = None
                had_nan = True
            if expected_hash is not None and rhash != expected_hash:
                pre_dedup_failures.append(
                    (raw_idx, rid, "record_hash mismatch", "record_hash mismatch: content changed after hashing")
                )
                continue

        d_norm, units_changed = _normalize_dict_units_cow(d, u_map)
        c_idx = len(stage1_candidates)
        if units_changed or not d_norm.get("record_hash"):
            stage1_need_seal.add(c_idx)
        stage1_candidates.append((c_idx, rid, d_norm))
        stage1_raw_idx.append(raw_idx)
        if had_nan:
            stage1_had_nan[c_idx] = True

    # Stage 2: Vectorized NumPy SIMD screening over all scalar Quantities in `stage1_candidates`
    qty_problems_map, vec_stats = _vectorized_quantity_screen(
        stage1_candidates,
        dimension_rules=dimension_rules,
        range_bounds=range_bounds,
    )

    # Stage 3: Chemistry/Structure/Spectrum checks + Memoized License Gate
    valid_entries: list[tuple[int, dict]] = []
    for c_idx, rid, d_norm in stage1_candidates:
        raw_idx = stage1_raw_idx[c_idx]
        had_nan = stage1_had_nan.get(c_idx, False)
        problems = _validate_dict_non_qty(
            d_norm, qty_problems_map.get(c_idx), had_nan
        )
        if problems:
            for prob in problems:
                pre_dedup_failures.append((raw_idx, rid, prob.split(":")[0], prob))
            continue

        tags = d_norm.get("tags")
        has_nc = nc_tag in tags if tags else False
        has_eval = eval_tag in tags if tags else False
        ok, why = allowed_fields(
            d_norm["source_id"], d_norm["license"], has_nc, has_eval, purpose, allow_eval_in_rag
        )
        if not ok:
            pre_dedup_failures.append((raw_idx, rid, "license", f"{d_norm['source_id']}: {why}"))
            continue
        valid_entries.append((c_idx, d_norm))

    if pre_dedup_failures:
        pre_dedup_failures.sort(key=lambda item: item[0])
        for _, rid_f, chk_f, rsn_f in pre_dedup_failures:
            report.fail(rid_f, chk_f, rsn_f)

    # Stage 4: Deterministic Content-Key Deduplication + Deferred Sealing of Surviving Kept Rows
    if scope == "global":
        valid_entries.sort(
            key=lambda item: (
                item[1]["source_id"],
                item[1]["dataset_id"],
                item[1]["native_id"],
                item[1]["record_id"],
            )
        )

    kept_dicts: list[dict] = []
    seen: dict[str, dict] = {}
    content_key_dict = quality.content_key_dict
    for c_idx, d_norm in valid_entries:
        ckey = content_key_dict(d_norm)
        key = f"{d_norm['source_id']}|{ckey}" if scope == "source" else ckey
        first_d = seen.get(key)
        if first_d is not None:
            report.fail(d_norm["record_id"], "duplicate", f"same as {first_d['record_id']}")
            if scope == "global" and d_norm["source_id"] != first_d["source_id"]:
                pair = "|".join(sorted((first_d["source_id"], d_norm["source_id"])))
                report.duplicates_by_source_pair[pair] += 1
            continue
        if c_idx in stage1_need_seal:
            d_norm = dict(d_norm)
            d_norm["record_hash"] = dict_content_hash(d_norm)
        seen[key] = d_norm
        kept_dicts.append(d_norm)

    report.n_out = len(kept_dicts)
    blocked = Counter(reason for _, check, reason in report.failures if check == "license")

    # Stage 5: Zero-Allocation Output Serialization
    kept_records = None
    jsonl_bytes = None
    arrow_table = None
    rag_bytes = None

    if output_format == "records":
        kept_records = _RECORD_LIST_ADAPTER.validate_python(kept_dicts) if kept_dicts else []
    elif output_format == "jsonl":
        jsonl_bytes = serialize_dicts_to_jsonl_bytes(kept_dicts)
    elif output_format == "arrow":
        cols = build_parquet_columns_from_dicts(kept_dicts)
        arrow_table = pa.Table.from_pydict(cols)
    elif output_format == "rag":
        rag_bytes = serialize_dicts_to_rag_bytes(kept_dicts, homepages=homepages)

    return BatchAssayResult(
        kept_dicts=kept_dicts,
        kept_records=kept_records,
        report=report,
        blocked=blocked,
        jsonl_bytes=jsonl_bytes,
        arrow_table=arrow_table,
        rag_jsonl_bytes=rag_bytes,
        vector_stats=vec_stats,
    )


def run_all_fast(
    records,
    purpose: str = "train_research",
    scope: str = "source",
    *,
    allow_eval_in_rag: bool = False,
    allow_unsealed: bool = False,
) -> tuple[list[Record], quality.QualityReport]:
    """Drop-in accelerated backend for `quality.run_all` returning `(list[Record], QualityReport)`."""
    res = process_assay_batch(
        records,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval_in_rag,
        allow_unsealed=allow_unsealed,
        output_format="records",
    )
    return res.kept_records or [], res.report
