"""Quality checks: schema validation, unit normalization, dedup, license gate.

Failures are reported with record ids and reasons. Nothing is dropped silently.

Round 15 optimizations:
- Pre-compiled regexes (`_ATOM_MAP_RE`, `_WS_RUN_RE`, `_SMILES_INVALID_ASCII_RE`).
- Separate `@lru_cache` pools for RDKit vs non-RDKit SMILES validation and canonicalization
  (`smiles_ok`, `canonical_smiles`, `_smiles_key`) plus normalized text (`_norm_text`),
  eliminating redundant chemistry parsing across repeated substrates, reagents, and solvents
  while remaining 100% compatible with runtime `Chem` monkeypatching.
- Copy-on-write unit normalization (`_normalize_units_cow`) and single-pass canonical hashing,
  eliminating `copy.deepcopy` and triple `content_hash()` recomputation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import math
import re

from pydantic import ValidationError

from . import licenses, units
from .canonical import _ENCODE_CANONICAL, canonical_json, record_content_hash, sha256_hex
from .schema import ELEMENT_SET, Quantity, Record

try:  # optional
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
except ImportError:  # pragma: no cover
    Chem = None

DEDUP_SCOPES = ("source", "global")
_ATOM_MAP_RE = re.compile(r":\d+(?=\])")
_WS_RUN_RE = re.compile(r"\s+")
_SMILES_PUNCT = "()[]=#@+-\\/%.:*$~"
_SMILES_INVALID_ASCII_RE = re.compile(r"[^A-Za-z0-9()\[\]=#@+\-\/%.:*$~\\]")
_TIME_CANON_UNITS = frozenset(("ms", "us", "min", "h", "d"))


@dataclass
class QualityReport:
    n_in: int = 0
    n_out: int = 0
    counts: Counter = field(default_factory=Counter)
    failures: list = field(default_factory=list)   # (record_id, check, reason)
    duplicates_by_source_pair: Counter = field(default_factory=Counter)

    def fail(self, rid, check, reason):
        self.counts[check] += 1
        self.failures.append((rid, check, reason))

    def summary(self) -> dict:
        out = {
            "n_in": self.n_in,
            "n_out": self.n_out,
            "failed_checks": dict(self.counts),
            "n_failures": len(self.failures),
        }
        if self.duplicates_by_source_pair:
            out["duplicates_by_source_pair"] = dict(self.duplicates_by_source_pair)
        return out


@lru_cache(maxsize=65536)
def _smiles_ok_rdkit(smiles: str) -> bool:
    return Chem.MolFromSmiles(smiles) is not None


@lru_cache(maxsize=65536)
def _smiles_ok_fallback(smiles: str) -> bool:
    if smiles.count("(") != smiles.count(")") or smiles.count("[") != smiles.count("]"):
        return False
    if smiles.isascii():
        return _SMILES_INVALID_ASCII_RE.search(smiles) is None
    return all(ch.isalnum() or ch in _SMILES_PUNCT for ch in smiles)


def smiles_ok(smiles: str) -> bool:
    """RDKit parse when available; otherwise a fast bracket and charset check."""
    if not smiles:
        return False
    if Chem is not None:
        return _smiles_ok_rdkit(smiles)
    return _smiles_ok_fallback(smiles)


@lru_cache(maxsize=65536)
def _canonical_smiles_rdkit(smiles: str, strip_atom_map: bool) -> str | None:
    clean = smiles.strip().split(" ")[0]
    if strip_atom_map and ":" in clean:
        clean = _ATOM_MAP_RE.sub("", clean)
    m = Chem.MolFromSmiles(clean)
    if m is None:
        return None
    if strip_atom_map:
        for atom in m.GetAtoms():
            atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


@lru_cache(maxsize=65536)
def _canonical_smiles_fallback(smiles: str, strip_atom_map: bool) -> str:
    clean = smiles.strip().split(" ")[0]
    if strip_atom_map and ":" in clean:
        clean = _ATOM_MAP_RE.sub("", clean)
    return clean


def canonical_smiles(smiles: str, *, strip_atom_map: bool = False):
    s = smiles if type(smiles) is str else str(smiles)
    if Chem is None:
        return _canonical_smiles_fallback(s, strip_atom_map)
    return _canonical_smiles_rdkit(s, strip_atom_map)


@lru_cache(maxsize=65536)
def _smiles_key_rdkit(smiles: str, strip_atom_map: bool) -> str:
    c = _canonical_smiles_rdkit(smiles, strip_atom_map)
    if c is not None:
        return c
    return _canonical_smiles_fallback(smiles, strip_atom_map)


def _smiles_key(smiles: str, *, strip_atom_map: bool = False) -> str:
    s = smiles if type(smiles) is str else str(smiles)
    if Chem is None:
        return _canonical_smiles_fallback(s, strip_atom_map)
    return _smiles_key_rdkit(s, strip_atom_map)


@lru_cache(maxsize=65536)
def _norm_text_cached(text: str) -> str:
    if (
        text.isascii()
        and "  " not in text
        and "\n" not in text
        and "\t" not in text
        and "\r" not in text
        and "\x0b" not in text
        and "\x0c" not in text
    ):
        return text.strip().lower()
    return _WS_RUN_RE.sub(" ", text.strip()).lower()


def _norm_text(text: str) -> str:
    if not text:
        return ""
    return _norm_text_cached(text)


def _round_float(v: float, ndigits: int = 4) -> float:
    return round(float(v), ndigits) + 0.0


@lru_cache(maxsize=65536)
def _canon_qty_finite_cached(v: float, u_raw: str) -> tuple[float, str]:
    u = units.to_code(u_raw, strict=False)
    if u == "Cel":
        v, u = v + 273.15, "K"
    elif u in _TIME_CANON_UNITS:
        v, u = units.convert(v, u, "s"), "s"
    return round(v, 4) + 0.0, u


def _canon_quantity(q: Quantity) -> list:
    v = q.value
    if v is not None:
        fv = v if type(v) is float else float(v)
        if math.isfinite(fv):
            rv, ru = _canon_qty_finite_cached(fv, q.unit)
            return [rv, ru]
    return [v, units.to_code(q.unit, strict=False)]


def _canon_quantity_dict(qd: dict) -> list:
    v = qd.get("value")
    u_raw = qd.get("unit", "1")
    if v is not None:
        fv = v if type(v) is float else float(v)
        if math.isfinite(fv):
            rv, ru = _canon_qty_finite_cached(fv, u_raw)
            return [rv, ru]
    return [v, units.to_code(u_raw, strict=False)]


def _canon_quantity_map(qmap: dict[str, Quantity]) -> list:
    if not qmap:
        return []
    if len(qmap) == 1:
        k, q = next(iter(qmap.items()))
        cq = _canon_quantity(q)
        return [[k, cq[0], cq[1]]]
    return [[k, *_canon_quantity(qmap[k])] for k in sorted(qmap)]


def _canon_quantity_dict_map(qmap: dict | None) -> list:
    if not qmap:
        return []
    if len(qmap) == 1:
        k, qd = next(iter(qmap.items()))
        cq = _canon_quantity_dict(qd)
        return [[k, cq[0], cq[1]]]
    return [[k, *_canon_quantity_dict(qmap[k])] for k in sorted(qmap)]


def _quantities(rec: Record):
    yield from rec.properties.values()
    p = rec.payload
    k = p.kind
    if k == "observation":
        yield p.value
    elif k == "reaction":
        yield from p.conditions.values()
        if p.yield_percent:
            yield p.yield_percent
    elif k == "protocol_step":
        yield from (v for v in p.params.values() if isinstance(v, Quantity))


def _all_finite_1d(xs: list) -> bool:
    if not xs:
        return True
    if math.isfinite(sum(xs)):
        return True
    return all(math.isfinite(v) for v in xs)


def _all_finite_vec3(vecs: list) -> bool:
    if not vecs:
        return True
    acc = 0.0
    for c in vecs:
        acc += c[0] + c[1] + c[2]
    if math.isfinite(acc):
        return True
    return all(math.isfinite(v) for c in vecs for v in c)


def _validate_body(rec: Record, *, verify_hash: bool = True) -> list[str]:
    problems = []
    p = rec.payload
    k = p.kind
    for smi in _smiles_of(rec):
        if not smiles_ok(smi):
            problems.append(f"bad SMILES: {smi[:60]}")
    if k == "structure":
        bad_els = [el for el in dict.fromkeys(p.elements) if el not in ELEMENT_SET]
        for el in bad_els:
            problems.append(f"unknown element: {el}")
        if not _all_finite_vec3(p.coords_angstrom):
            problems.append("non-finite coordinate")
        if p.forces is not None:
            if len(p.forces) != len(p.elements):
                problems.append("forces and elements differ in length")
            elif any(len(f) != 3 for f in p.forces):
                problems.append("each force vector needs 3 values")
            elif not _all_finite_vec3(p.forces):
                problems.append("non-finite force")
            if not p.forces_unit:
                problems.append("missing forces_unit")
            elif p.forces_unit not in units.KNOWN:
                problems.append(f"unknown unit: {p.forces_unit}")
        elif p.forces_unit is not None and p.forces_unit not in units.KNOWN:
            problems.append(f"unknown unit: {p.forces_unit}")
    elif k == "spectrum":
        if p.x_unit not in units.KNOWN:
            problems.append(f"unknown unit: {p.x_unit}")
        if p.y_unit not in units.KNOWN:
            problems.append(f"unknown unit: {p.y_unit}")
        if len(p.x) != len(p.y):
            problems.append("spectrum x and y differ in length")
        if not _all_finite_1d(p.x) or not _all_finite_1d(p.y):
            problems.append("non-finite spectrum value")

    for q in _quantities(rec):
        if q.unit not in units.KNOWN:
            problems.append(f"unknown unit: {q.unit}")
        if q.value is not None and not math.isfinite(q.value):
            problems.append("non-finite value")

    if verify_hash and rec.record_hash:
        try:
            ch = record_content_hash(rec)
        except ValueError:
            if not any(pr.startswith("non-finite") for pr in problems):
                problems.append("non-finite value")
        else:
            if rec.record_hash != ch:
                problems.append("record_hash mismatch")
    return problems


def validate(rec) -> list[str]:
    """Return a list of problems (empty means ok). Accepts a Record or a dict."""
    if isinstance(rec, dict):
        try:
            rec = Record.model_validate(rec)
        except ValidationError as e:
            return [f"schema: {e.errors()[0]['msg']}"]
    return _validate_body(rec, verify_hash=True)


def _smiles_of(rec: Record):
    p = rec.payload
    k = p.kind
    if k == "molecule":
        yield p.smiles
    elif k == "reaction":
        yield from (s for s in p.reactants + p.products if s)
    elif k == "structure" and p.smiles:
        yield p.smiles


def normalize_units(rec: Record) -> Record:
    """Map raw unit strings to canonical codes in place (lenient: unknown stays as is)."""
    p = rec.payload
    k = p.kind
    if k == "spectrum":
        p.x_unit = units.to_code(p.x_unit, strict=False)
        p.y_unit = units.to_code(p.y_unit, strict=False)
    elif k == "structure" and p.forces_unit is not None:
        p.forces_unit = units.to_code(p.forces_unit, strict=False)
    for q in _quantities(rec):
        code = units.to_code(q.unit, strict=False)
        if code != q.unit:
            q.raw_unit_str = q.raw_unit_str or q.unit
            q.unit = code
    try:
        return rec.sealed()
    except ValueError:
        return rec


def _norm_qty_cow(q: Quantity) -> Quantity | None:
    code = units.to_code(q.unit, strict=False)
    if code == q.unit:
        return None
    return Quantity.model_construct(
        value=q.value,
        unit=code,
        raw_unit_str=q.raw_unit_str or q.unit,
        uncertainty=q.uncertainty,
    )


def _normalize_units_cow(rec: Record) -> tuple[Record, bool]:
    """Copy-on-write unit normalization: never mutates `rec`, zero deepcopy."""
    changed = False
    new_props = None
    if rec.properties:
        for pk, q in rec.properties.items():
            nq = _norm_qty_cow(q)
            if nq is not None:
                if new_props is None:
                    new_props = dict(rec.properties)
                new_props[pk] = nq
                changed = True

    p = rec.payload
    k = p.kind
    new_payload = None
    if k == "spectrum":
        ux = units.to_code(p.x_unit, strict=False)
        uy = units.to_code(p.y_unit, strict=False)
        if ux != p.x_unit or uy != p.y_unit:
            new_payload = p.model_copy(update={"x_unit": ux, "y_unit": uy})
            changed = True
    elif k == "structure" and p.forces_unit is not None:
        fu = units.to_code(p.forces_unit, strict=False)
        if fu != p.forces_unit:
            new_payload = p.model_copy(update={"forces_unit": fu})
            changed = True
    elif k == "observation":
        nq = _norm_qty_cow(p.value)
        if nq is not None:
            new_payload = p.model_copy(update={"value": nq})
            changed = True
    elif k == "reaction":
        new_cond = None
        if p.conditions:
            for ck, cq in p.conditions.items():
                ncq = _norm_qty_cow(cq)
                if ncq is not None:
                    if new_cond is None:
                        new_cond = dict(p.conditions)
                    new_cond[ck] = ncq
                    changed = True
        new_yp = _norm_qty_cow(p.yield_percent) if p.yield_percent is not None else None
        if new_yp is not None:
            changed = True
        if new_cond is not None or new_yp is not None:
            upd = {}
            if new_cond is not None:
                upd["conditions"] = new_cond
            if new_yp is not None:
                upd["yield_percent"] = new_yp
            new_payload = p.model_copy(update=upd)
    elif k == "protocol_step" and p.params:
        new_params = None
        for pk, pv in p.params.items():
            if isinstance(pv, Quantity):
                npv = _norm_qty_cow(pv)
                if npv is not None:
                    if new_params is None:
                        new_params = dict(p.params)
                    new_params[pk] = npv
                    changed = True
        if new_params is not None:
            new_payload = p.model_copy(update={"params": new_params})

    if not changed:
        return rec, False
    rec_upd = {}
    if new_props is not None:
        rec_upd["properties"] = new_props
    if new_payload is not None:
        rec_upd["payload"] = new_payload
    return rec.model_copy(update=rec_upd), True


def _sha256_canonical_obj(obj) -> str:
    return sha256_hex(_ENCODE_CANONICAL(obj).encode("utf-8"))


@lru_cache(maxsize=32768)
def _qmap1_hash16(k: str, v: float | None, u_raw: str) -> str:
    if v is not None and math.isfinite(v):
        rv, ru = _canon_qty_finite_cached(v, u_raw)
        return _sha256_canonical_obj([[k, rv, ru]])[:16]
    return _sha256_canonical_obj([[k, v, units.to_code(u_raw, strict=False)]])[:16]


@lru_cache(maxsize=32768)
def _qmap2_hash16(
    k1: str, v1: float | None, u1: str, k2: str, v2: float | None, u2: str
) -> str:
    c1 = list(_canon_qty_finite_cached(v1, u1)) if (v1 is not None and math.isfinite(v1)) else [v1, units.to_code(u1, strict=False)]
    c2 = list(_canon_qty_finite_cached(v2, u2)) if (v2 is not None and math.isfinite(v2)) else [v2, units.to_code(u2, strict=False)]
    return _sha256_canonical_obj([[k1, c1[0], c1[1]], [k2, c2[0], c2[1]]])[:16]


def _fast_qmap_model_hash16(qmap: dict[str, Quantity]) -> str:
    n = len(qmap)
    if n == 1:
        k, q = next(iter(qmap.items()))
        fv = float(q.value) if q.value is not None else None
        if fv is None or math.isfinite(fv):
            return _qmap1_hash16(k, fv, q.unit)
    elif n == 2:
        it = iter(qmap.items())
        (k1, q1), (k2, q2) = next(it), next(it)
        if k1 > k2:
            k1, q1, k2, q2 = k2, q2, k1, q1
        v1 = float(q1.value) if q1.value is not None else None
        v2 = float(q2.value) if q2.value is not None else None
        if (v1 is None or math.isfinite(v1)) and (v2 is None or math.isfinite(v2)):
            return _qmap2_hash16(k1, v1, q1.unit, k2, v2, q2.unit)
    return _sha256_canonical_obj(_canon_quantity_map(qmap))[:16]


def _fast_qmap_dict_hash16(qmap: dict) -> str:
    n = len(qmap)
    if n == 1:
        k, q = next(iter(qmap.items()))
        vr = q.get("value")
        fv = float(vr) if vr is not None else None
        if fv is None or math.isfinite(fv):
            return _qmap1_hash16(k, fv, q.get("unit", "1"))
    elif n == 2:
        it = iter(qmap.items())
        (k1, q1), (k2, q2) = next(it), next(it)
        if k1 > k2:
            k1, q1, k2, q2 = k2, q2, k1, q1
        vr1, vr2 = q1.get("value"), q2.get("value")
        v1 = float(vr1) if vr1 is not None else None
        v2 = float(vr2) if vr2 is not None else None
        if (v1 is None or math.isfinite(v1)) and (v2 is None or math.isfinite(v2)):
            return _qmap2_hash16(k1, v1, q1.get("unit", "1"), k2, v2, q2.get("unit", "1"))
    return _sha256_canonical_obj(_canon_quantity_dict_map(qmap))[:16]


def content_key(rec: Record) -> str:
    """Content-level identity per kind, independent of record_id, native_id, and provenance."""
    p = rec.payload
    k = p.kind
    if k == "molecule":
        # Property names are part of the key so `--dedup global` never merges, say, an AqSolDB
        # log_solubility record and a FreeSolv hydration free energy record for one SMILES (#18).
        key = f"mol|{_smiles_key(p.smiles)}"
        if rec.properties:
            key += "|props:" + ",".join(sorted(rec.properties))
        return key
    if k == "reaction":
        reac = ".".join(sorted(_smiles_key(s, strip_atom_map=True) for s in p.reactants if s))
        ag = ".".join(sorted(_smiles_key(s, strip_atom_map=True) for s in p.agents if s))
        prod = ".".join(sorted(_smiles_key(s, strip_atom_map=True) for s in p.products if s))
        key = f"rxn|{reac}>{ag}>{prod}"
        if p.conditions:
            key += "|cond:" + _fast_qmap_model_hash16(p.conditions)
        if rec.properties:
            key += "|prop:" + _fast_qmap_model_hash16(rec.properties)
        return key
    if k == "observation":
        obs_hash = _sha256_canonical_obj(
            [
                _norm_text(p.property),
                _canon_quantity(p.value),
                _norm_text(p.method or ""),
                _canon_quantity_map(rec.properties),
                _norm_text(rec.text or ""),
                sorted(rec.tags) if len(rec.tags) > 1 else list(rec.tags),
            ]
        )
        return f"observation|{obs_hash}"
    if k == "protocol_step":
        if rec.parent_id is not None:
            return f"protocol_step|{p.index}|{_norm_text(p.text)}"
        return f"protocol_step|{_norm_text(p.text)}"
    if k == "structure":
        coords = [[round(float(v), 4) + 0.0 for v in c] for c in p.coords_angstrom]
        geom_hash = _sha256_canonical_obj([p.elements, coords])
        return f"structure|{geom_hash}"
    if k == "spectrum":
        ux = units.to_code(p.x_unit, strict=False)
        uy = units.to_code(p.y_unit, strict=False)
        xs = [round(float(v), 4) + 0.0 for v in p.x]
        ys = [round(float(v), 4) + 0.0 for v in p.y]
        xy_hash = _sha256_canonical_obj([xs, ys])
        return f"spectrum|{_norm_text(p.technique)}|{ux}|{uy}|{xy_hash}"
    if k == "qa_item":
        choices = sorted(_norm_text(c) for c in p.choices)
        qa_hash = _sha256_canonical_obj([_norm_text(p.question), choices])
        return f"qa_item|{qa_hash}"
    if k == "protocol":
        return f"protocol|{_norm_text(p.title)}|{p.n_steps}"
    if k == "experiment":
        return f"experiment|{_norm_text(p.title)}|{_norm_text(p.description or '')}"
    if k == "image":
        return f"image|{p.blob.sha256}"
    if k == "trajectory":
        blob_sha = p.frames_blob.sha256 if p.frames_blob is not None else ""
        return f"trajectory|{blob_sha}|{p.n_frames}|{_norm_text(p.method or '')}"
    return rec.content_hash()


def content_key_dict(d: dict) -> str:
    """Exact `content_key` computed directly from a validated record `dict`."""
    p = d["payload"]
    k = p["kind"]
    if k == "molecule":
        key = f"mol|{_smiles_key(p['smiles'])}"
        props = d.get("properties")
        if props:
            key += "|props:" + ",".join(sorted(props))
        return key
    if k == "reaction":
        reac = ".".join(sorted(_smiles_key(s, strip_atom_map=True) for s in p["reactants"] if s))
        ag_l = p.get("agents")
        ag = ".".join(sorted(_smiles_key(s, strip_atom_map=True) for s in ag_l if s)) if ag_l else ""
        prod = ".".join(sorted(_smiles_key(s, strip_atom_map=True) for s in p["products"] if s))
        key = f"rxn|{reac}>{ag}>{prod}"
        cond = p.get("conditions")
        if cond:
            key += "|cond:" + _fast_qmap_dict_hash16(cond)
        props = d.get("properties")
        if props:
            key += "|prop:" + _fast_qmap_dict_hash16(props)
        return key
    if k == "observation":
        tags = d.get("tags") or []
        obs_hash = _sha256_canonical_obj(
            [
                _norm_text(p["property"]),
                _canon_quantity_dict(p["value"]),
                _norm_text(p.get("method") or ""),
                _canon_quantity_dict_map(d.get("properties")),
                _norm_text(d.get("text") or ""),
                sorted(tags) if len(tags) > 1 else list(tags),
            ]
        )
        return f"observation|{obs_hash}"
    if k == "protocol_step":
        if d.get("parent_id") is not None:
            return f"protocol_step|{p['index']}|{_norm_text(p['text'])}"
        return f"protocol_step|{_norm_text(p['text'])}"
    if k == "structure":
        coords = [[round(float(v), 4) + 0.0 for v in c] for c in p["coords_angstrom"]]
        geom_hash = _sha256_canonical_obj([p["elements"], coords])
        return f"structure|{geom_hash}"
    if k == "spectrum":
        ux = units.to_code(p["x_unit"], strict=False)
        uy = units.to_code(p["y_unit"], strict=False)
        xs = [round(float(v), 4) + 0.0 for v in (p.get("x") or ())]
        ys = [round(float(v), 4) + 0.0 for v in (p.get("y") or ())]
        xy_hash = _sha256_canonical_obj([xs, ys])
        return f"spectrum|{_norm_text(p['technique'])}|{ux}|{uy}|{xy_hash}"
    if k == "qa_item":
        choices = sorted(_norm_text(c) for c in (p.get("choices") or ()))
        qa_hash = _sha256_canonical_obj([_norm_text(p["question"]), choices])
        return f"qa_item|{qa_hash}"
    if k == "protocol":
        return f"protocol|{_norm_text(p['title'])}|{p.get('n_steps')}"
    if k == "experiment":
        return f"experiment|{_norm_text(p['title'])}|{_norm_text(p.get('description') or '')}"
    if k == "image":
        return f"image|{p['blob']['sha256']}"
    if k == "trajectory":
        fb = p.get("frames_blob")
        blob_sha = fb["sha256"] if fb is not None else ""
        return f"trajectory|{blob_sha}|{p['n_frames']}|{_norm_text(p.get('method') or '')}"
    from .canonical import dict_content_hash
    return dict_content_hash(d)


def dedup_key(rec: Record, scope: str = "source") -> str:
    """Per-kind content dedup key, scoped to `source` (default) or `global` across sources."""
    if scope not in DEDUP_SCOPES:
        raise ValueError(f"unknown dedup scope {scope!r}; use one of {DEDUP_SCOPES}")
    ckey = content_key(rec)
    return f"{rec.source_id}|{ckey}" if scope == "source" else ckey


def run_all(
    records,
    purpose: str = "train_research",
    scope: str = "source",
    *,
    allow_eval_in_rag: bool = False,
    allow_unsealed: bool = False,
):
    """Check sealing/integrity, validate, normalize, gate, and dedup.

    In `global` scope, valid records are ordered deterministically by
    `(source_id, dataset_id, native_id, record_id)` before deduplication so the kept
    record is independent of input file ordering, and cross-source duplicates are counted
    in `report.duplicates_by_source_pair`.
    """
    from .batch_engine import run_all_fast

    return run_all_fast(
        records,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval_in_rag,
        allow_unsealed=allow_unsealed,
    )


def quality_cache_info() -> dict[str, dict]:
    """Return LRU cache statistics for SMILES and text canonicalization."""
    out = {}
    for name, fn in (
        ("smiles_ok_rdkit", _smiles_ok_rdkit),
        ("smiles_ok_fallback", _smiles_ok_fallback),
        ("canonical_smiles_rdkit", _canonical_smiles_rdkit),
        ("canonical_smiles_fallback", _canonical_smiles_fallback),
        ("smiles_key_rdkit", _smiles_key_rdkit),
        ("norm_text", _norm_text_cached),
        ("canon_qty_finite", _canon_qty_finite_cached),
    ):
        ci = fn.cache_info()
        out[name] = {
            "hits": ci.hits,
            "misses": ci.misses,
            "currsize": ci.currsize,
            "maxsize": ci.maxsize,
        }
    return out


def clear_quality_caches() -> None:
    """Clear all SMILES, text, and quantity canonicalization LRU caches."""
    _smiles_ok_rdkit.cache_clear()
    _smiles_ok_fallback.cache_clear()
    _canonical_smiles_rdkit.cache_clear()
    _canonical_smiles_fallback.cache_clear()
    _smiles_key_rdkit.cache_clear()
    _norm_text_cached.cache_clear()
    _canon_qty_finite_cached.cache_clear()
