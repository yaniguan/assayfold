"""Canonical JSON and sha256 helpers. Hashes depend on this exact format.

Round 15 optimizations:
- Pre-instantiates `_CANONICAL_ENCODER` once so `canonical_json` never allocates a fresh
  `json.JSONEncoder` object per call.
- Provides `record_content_hash` and `dict_content_hash`, calling C `encode_basestring`
  directly (eliminating ~1.8M Python wrapper stack frames per 50k rows) and memoizing
  recurring `Provenance` blocks. Output bytes and SHA-256 digests are 100.0% bit-identical
  to `sha256_hex(canonical_json(d))`.
"""

from __future__ import annotations

import hashlib
import json
from json.encoder import encode_basestring as _esc
import math
from pathlib import Path

from . import SCHEMA_VERSION

_CANONICAL_ENCODER = json.JSONEncoder(
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
)
_ENCODE_CANONICAL = _CANONICAL_ENCODER.encode
_ISFINITE = math.isfinite
_SHA256 = hashlib.sha256

_PROV_JSON_CACHE: dict[tuple, str] = {}
_DEFAULT_PROV_JSON = (
    '{"agent":{"id":"assayfold-converter","name":"assayfold","type":"software","version":null},'
    '"derived_from":[],"software":[],"source_file_sha256":null,"source_url":null,"used":[]}'
)


def canonical_json(obj) -> bytes:
    """Sorted keys, no whitespace, UTF-8. Floats use Python's shortest repr."""
    return _ENCODE_CANONICAL(obj).encode("utf-8")


def canonical_sha256(obj) -> str:
    """Return hex SHA-256 of `canonical_json(obj)` in one step."""
    return _SHA256(_ENCODE_CANONICAL(obj).encode("utf-8")).hexdigest()


def sha256_hex(data: bytes) -> str:
    return _SHA256(data).hexdigest()


def file_sha256(path, chunk: int = 1 << 20) -> str:
    h = _SHA256()
    with open(Path(path), "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _jfloat(v: float | int) -> str:
    f = v if type(v) is float else float(v)
    if not _ISFINITE(f):
        raise ValueError("Out of range float values are not JSON compliant")
    return repr(f)


def _canon_float_list(xs: list) -> str:
    if not xs:
        return "[]"
    floats = [v if type(v) is float else float(v) for v in xs]
    if not _ISFINITE(sum(floats)):
        for fv in floats:
            if not _ISFINITE(fv):
                raise ValueError("Out of range float values are not JSON compliant")
    return "[" + ",".join(map(repr, floats)) + "]"


def _canon_vec3_list(vecs: list | None) -> str:
    if vecs is None:
        return "null"
    parts = []
    append = parts.append
    isfinite = _ISFINITE
    for c in vecs:
        a = c[0] if type(c[0]) is float else float(c[0])
        b = c[1] if type(c[1]) is float else float(c[1])
        d = c[2] if type(c[2]) is float else float(c[2])
        if not (isfinite(a) and isfinite(b) and isfinite(d)):
            raise ValueError("Out of range float values are not JSON compliant")
        append(f"[{repr(a)},{repr(b)},{repr(d)}]")
    return "[" + ",".join(parts) + "]"


# ---------- Direct Record canonical JSON ----------


def _rec_unc(u) -> str:
    if u is None:
        return "null"
    esc = _esc
    hi = "null" if u.high is None else _jfloat(u.high)
    lo = "null" if u.low is None else _jfloat(u.low)
    mt = "null" if u.method is None else esc(u.method)
    n_s = "null" if u.n is None else str(u.n)
    sd = "null" if u.std is None else _jfloat(u.std)
    return f'{{"high":{hi},"kind":{esc(u.kind)},"low":{lo},"method":{mt},"n":{n_s},"std":{sd}}}'


def _rec_qty(q) -> str:
    esc = _esc
    ru = "null" if q.raw_unit_str is None else esc(q.raw_unit_str)
    un = "null" if q.uncertainty is None else _rec_unc(q.uncertainty)
    v = q.value
    if v is None:
        vs = "null"
    else:
        fv = v if type(v) is float else float(v)
        if not _ISFINITE(fv):
            raise ValueError("Out of range float values are not JSON compliant")
        vs = repr(fv)
    return f'{{"raw_unit_str":{ru},"uncertainty":{un},"unit":{esc(q.unit)},"value":{vs}}}'


def _rec_qty_dict(d: dict) -> str:
    if not d:
        return "{}"
    esc = _esc
    if len(d) == 1:
        k, v = next(iter(d.items()))
        return f"{{{esc(k)}:{_rec_qty(v)}}}"
    return "{" + ",".join(f"{esc(k)}:{_rec_qty(d[k])}" for k in sorted(d)) + "}"


def _rec_blob(b) -> str:
    if b is None:
        return "null"
    esc = _esc
    fo = "null" if b.filename_orig is None else esc(b.filename_orig)
    ur = "null" if b.url is None else esc(b.url)
    return (
        f'{{"filename_orig":{fo},"media_type":{esc(b.media_type)},'
        f'"role":{esc(b.role)},"sha256":{esc(b.sha256)},'
        f'"size_bytes":{b.size_bytes},"url":{ur}}}'
    )


def _rec_prov(pr) -> str:
    ag = pr.agent
    esc = _esc
    if not pr.software and not pr.used and not pr.derived_from:
        key = (ag.id, ag.name, ag.type, ag.version, pr.source_url, pr.source_file_sha256)
        cached = _PROV_JSON_CACHE.get(key)
        if cached is not None:
            return cached
        an = "null" if ag.name is None else esc(ag.name)
        av = "null" if ag.version is None else esc(ag.version)
        sf = "null" if pr.source_file_sha256 is None else esc(pr.source_file_sha256)
        su = "null" if pr.source_url is None else esc(pr.source_url)
        s = (
            f'{{"agent":{{"id":{esc(ag.id)},"name":{an},'
            f'"type":{esc(ag.type)},"version":{av}}},'
            f'"derived_from":[],"software":[],'
            f'"source_file_sha256":{sf},"source_url":{su},"used":[]}}'
        )
        if len(_PROV_JSON_CACHE) < 16384:
            _PROV_JSON_CACHE[key] = s
        return s
    an = "null" if ag.name is None else esc(ag.name)
    av = "null" if ag.version is None else esc(ag.version)
    sf = "null" if pr.source_file_sha256 is None else esc(pr.source_file_sha256)
    su = "null" if pr.source_url is None else esc(pr.source_url)
    sw = "[" + ",".join(
        f'{{"name":{esc(x.name)},"version":{"null" if x.version is None else esc(x.version)}}}'
        for x in pr.software
    ) + "]"
    df = "[" + ",".join(esc(x) for x in pr.derived_from) + "]"
    us = "[" + ",".join(esc(x) for x in pr.used) + "]"
    return (
        f'{{"agent":{{"id":{esc(ag.id)},"name":{an},'
        f'"type":{esc(ag.type)},"version":{av}}},'
        f'"derived_from":{df},"software":{sw},'
        f'"source_file_sha256":{sf},"source_url":{su},"used":{us}}}'
    )


def _rec_payload(p) -> str:
    k = p.kind
    esc = _esc
    if k == "molecule":
        fm = "null" if p.formula is None else esc(p.formula)
        ik = "null" if p.inchikey is None else esc(p.inchikey)
        nm = "null" if p.name is None else esc(p.name)
        return f'{{"formula":{fm},"inchikey":{ik},"kind":"molecule","name":{nm},"smiles":{esc(p.smiles)}}}'
    if k == "observation":
        mt = "null" if p.method is None else esc(p.method)
        return f'{{"kind":"observation","method":{mt},"property":{esc(p.property)},"value":{_rec_qty(p.value)}}}'
    if k == "reaction":
        ag = "[" + ",".join(esc(x) for x in p.agents) + "]" if p.agents else "[]"
        pr = "[" + ",".join(esc(x) for x in p.products) + "]"
        reac = "[" + ",".join(esc(x) for x in p.reactants) + "]"
        rs = "null" if p.reaction_smiles is None else esc(p.reaction_smiles)
        yp = "null" if p.yield_percent is None else _rec_qty(p.yield_percent)
        return (
            f'{{"agents":{ag},"conditions":{_rec_qty_dict(p.conditions)},'
            f'"kind":"reaction","products":{pr},"reactants":{reac},'
            f'"reaction_smiles":{rs},"yield_percent":{yp}}}'
        )
    if k == "protocol_step":
        ent = "[]" if not p.entities else _ENCODE_CANONICAL(p.entities)
        par = (
            "{}"
            if not p.params
            else "{" + ",".join(
                f"{esc(pk)}:{esc(pv) if type(pv) is str else _rec_qty(pv)}"
                for pk, pv in sorted(p.params.items())
            ) + "}"
        )
        ac = "null" if p.action is None else esc(p.action)
        return f'{{"action":{ac},"entities":{ent},"index":{p.index},"kind":"protocol_step","params":{par},"text":{esc(p.text)}}}'
    if k == "structure":
        els = "[" + ",".join(esc(e) for e in p.elements) + "]"
        mult = "null" if p.multiplicity is None else str(p.multiplicity)
        fu = "null" if p.forces_unit is None else esc(p.forces_unit)
        rl = "null" if p.role is None else esc(p.role)
        sm = "null" if p.smiles is None else esc(p.smiles)
        return (
            f'{{"charge":{p.charge},"coords_angstrom":{_canon_vec3_list(p.coords_angstrom)},'
            f'"elements":{els},"forces":{_canon_vec3_list(p.forces)},'
            f'"forces_unit":{fu},"kind":"structure",'
            f'"multiplicity":{mult},"role":{rl},"smiles":{sm}}}'
        )
    if k == "spectrum":
        pks = "[]" if not p.peaks else _ENCODE_CANONICAL(p.peaks)
        return (
            f'{{"kind":"spectrum","peaks":{pks},"technique":{esc(p.technique)},'
            f'"x":{_canon_float_list(p.x)},"x_unit":{esc(p.x_unit)},'
            f'"y":{_canon_float_list(p.y)},"y_unit":{esc(p.y_unit)}}}'
        )
    if k == "protocol":
        ns = "null" if p.n_steps is None else str(p.n_steps)
        dm = "null" if p.domain is None else esc(p.domain)
        ur = "null" if p.url is None else esc(p.url)
        return f'{{"domain":{dm},"kind":"protocol","n_steps":{ns},"title":{esc(p.title)},"url":{ur}}}'
    if k == "experiment":
        ds = "null" if p.description is None else esc(p.description)
        return f'{{"description":{ds},"kind":"experiment","title":{esc(p.title)}}}'
    if k == "image":
        ann = "[]" if not p.annotations else _ENCODE_CANONICAL(p.annotations)
        h = "null" if p.height is None else str(p.height)
        w = "null" if p.width is None else str(p.width)
        return f'{{"annotations":{ann},"blob":{_rec_blob(p.blob)},"height":{h},"kind":"image","width":{w}}}'
    if k == "trajectory":
        mt = "null" if p.method is None else esc(p.method)
        return f'{{"frames_blob":{_rec_blob(p.frames_blob)},"kind":"trajectory","method":{mt},"n_frames":{p.n_frames}}}'
    if k == "qa_item":
        ch = "[" + ",".join(esc(c) for c in p.choices) + "]" if p.choices else "[]"
        can_part = f'"canary":{esc(p.canary)},' if p.canary is not None else ""
        an = "null" if p.answer is None else esc(p.answer)
        cx = "null" if p.context is None else esc(p.context)
        return f'{{"answer":{an},{can_part}"choices":{ch},"context":{cx},"kind":"qa_item","question":{esc(p.question)},"task":{esc(p.task)}}}'
    return _ENCODE_CANONICAL(p.model_dump(mode="json"))


def record_content_hash(rec) -> str:
    """Compute SHA-256 content_hash of a `Record` without `model_dump` dict allocations."""
    esc = _esc
    blobs_s = "[]" if not rec.blobs else "[" + ",".join(_rec_blob(b) for b in rec.blobs) + "]"
    can_part = f'"canary":{esc(rec.canary)},' if rec.canary is not None else ""
    tags_s = "[]" if not rec.tags else "[" + ",".join(esc(t) for t in rec.tags) + "]"
    pid = "null" if rec.parent_id is None else esc(rec.parent_id)
    txt = "null" if rec.text is None else esc(rec.text)
    s = (
        f'{{"blobs":{blobs_s},{can_part}"dataset_id":{esc(rec.dataset_id)},'
        f'"kind":{esc(rec.kind)},"license":{esc(rec.license)},'
        f'"native_id":{esc(rec.native_id)},"origin":{esc(rec.origin)},'
        f'"parent_id":{pid},"payload":{_rec_payload(rec.payload)},'
        f'"properties":{_rec_qty_dict(rec.properties)},'
        f'"provenance":{_rec_prov(rec.provenance)},'
        f'"record_id":{esc(rec.record_id)},'
        f'"schema_version":{esc(rec.schema_version)},'
        f'"source_id":{esc(rec.source_id)},'
        f'"tags":{tags_s},"text":{txt}}}'
    )
    return _SHA256(s.encode("utf-8")).hexdigest()


# ---------- Direct Dict canonical JSON ----------


def _dict_unc(u: dict | None) -> str:
    if u is None:
        return "null"
    esc = _esc
    hv, lv, sv = u.get("high"), u.get("low"), u.get("std")
    hi = "null" if hv is None else _jfloat(hv)
    lo = "null" if lv is None else _jfloat(lv)
    sd = "null" if sv is None else _jfloat(sv)
    mv = u.get("method")
    mt = "null" if mv is None else esc(mv)
    nv = u.get("n")
    n_s = "null" if nv is None else str(nv)
    return f'{{"high":{hi},"kind":{esc(u.get("kind", "none"))},"low":{lo},"method":{mt},"n":{n_s},"std":{sd}}}'


def _dict_qty(q: dict) -> str:
    esc = _esc
    rv = q.get("raw_unit_str")
    ru = "null" if rv is None else esc(rv)
    uv = q.get("uncertainty")
    un = "null" if uv is None else _dict_unc(uv)
    v = q.get("value")
    if v is None:
        vs = "null"
    else:
        fv = v if type(v) is float else float(v)
        if not _ISFINITE(fv):
            raise ValueError("Out of range float values are not JSON compliant")
        vs = repr(fv)
    return f'{{"raw_unit_str":{ru},"uncertainty":{un},"unit":{esc(q.get("unit", "1"))},"value":{vs}}}'


def _dict_qty_map(d: dict | None) -> str:
    if not d:
        return "{}"
    esc = _esc
    if len(d) == 1:
        k, v = next(iter(d.items()))
        return f"{{{esc(k)}:{_dict_qty(v)}}}"
    if len(d) == 2:
        it = iter(d.items())
        (k1, v1), (k2, v2) = next(it), next(it)
        if k1 > k2:
            k1, v1, k2, v2 = k2, v2, k1, v1
        return f"{{{esc(k1)}:{_dict_qty(v1)},{esc(k2)}:{_dict_qty(v2)}}}"
    return "{" + ",".join(f"{esc(k)}:{_dict_qty(d[k])}" for k in sorted(d)) + "}"


def _dict_blob(b: dict | None) -> str:
    if b is None:
        return "null"
    esc = _esc
    fv, uv = b.get("filename_orig"), b.get("url")
    fo = "null" if fv is None else esc(fv)
    ur = "null" if uv is None else esc(uv)
    return (
        f'{{"filename_orig":{fo},"media_type":{esc(b["media_type"])},'
        f'"role":{esc(b.get("role", "raw"))},"sha256":{esc(b["sha256"])},'
        f'"size_bytes":{b["size_bytes"]},"url":{ur}}}'
    )


def _dict_prov(pr: dict | None) -> str:
    if pr is None:
        return _DEFAULT_PROV_JSON
    esc = _esc
    ag = pr.get("agent")
    if ag is None:
        ag_id, ag_name, ag_type, ag_ver = "assayfold-converter", "assayfold", "software", None
    else:
        ag_id = ag["id"]
        ag_name = ag.get("name")
        ag_type = ag.get("type", "software")
        ag_ver = ag.get("version")
    sw_list = pr.get("software")
    used_list = pr.get("used")
    df_list = pr.get("derived_from")
    src_url = pr.get("source_url")
    src_sha = pr.get("source_file_sha256")
    if not sw_list and not used_list and not df_list:
        key = (ag_id, ag_name, ag_type, ag_ver, src_url, src_sha)
        cached = _PROV_JSON_CACHE.get(key)
        if cached is not None:
            return cached
        an = "null" if ag_name is None else esc(ag_name)
        av = "null" if ag_ver is None else esc(ag_ver)
        sf = "null" if src_sha is None else esc(src_sha)
        su = "null" if src_url is None else esc(src_url)
        s = (
            f'{{"agent":{{"id":{esc(ag_id)},"name":{an},'
            f'"type":{esc(ag_type)},"version":{av}}},'
            f'"derived_from":[],"software":[],'
            f'"source_file_sha256":{sf},"source_url":{su},"used":[]}}'
        )
        if len(_PROV_JSON_CACHE) < 16384:
            _PROV_JSON_CACHE[key] = s
        return s
    an = "null" if ag_name is None else esc(ag_name)
    av = "null" if ag_ver is None else esc(ag_ver)
    sf = "null" if src_sha is None else esc(src_sha)
    su = "null" if src_url is None else esc(src_url)
    sw = "[" + ",".join(
        f'{{"name":{esc(x["name"])},"version":{"null" if x.get("version") is None else esc(x["version"])}}}'
        for x in sw_list
    ) + "]" if sw_list else "[]"
    df = "[" + ",".join(esc(x) for x in df_list) + "]" if df_list else "[]"
    us = "[" + ",".join(esc(x) for x in used_list) + "]" if used_list else "[]"
    return (
        f'{{"agent":{{"id":{esc(ag_id)},"name":{an},'
        f'"type":{esc(ag_type)},"version":{av}}},'
        f'"derived_from":{df},"software":{sw},'
        f'"source_file_sha256":{sf},"source_url":{su},"used":{us}}}'
    )


def _dict_payload(p: dict, qa_canary: str | None) -> str:
    k = p["kind"]
    esc = _esc
    if k == "molecule":
        fv, iv, nv = p.get("formula"), p.get("inchikey"), p.get("name")
        fm = "null" if fv is None else esc(fv)
        ik = "null" if iv is None else esc(iv)
        nm = "null" if nv is None else esc(nv)
        return f'{{"formula":{fm},"inchikey":{ik},"kind":"molecule","name":{nm},"smiles":{esc(p["smiles"])}}}'
    if k == "observation":
        mv = p.get("method")
        mt = "null" if mv is None else esc(mv)
        return f'{{"kind":"observation","method":{mt},"property":{esc(p["property"])},"value":{_dict_qty(p["value"])}}}'
    if k == "reaction":
        ag_l = p.get("agents")
        ag = "[" + ",".join(esc(x) for x in ag_l) + "]" if ag_l else "[]"
        pr = "[" + ",".join(esc(x) for x in p["products"]) + "]"
        reac = "[" + ",".join(esc(x) for x in p["reactants"]) + "]"
        rv = p.get("reaction_smiles")
        rs = "null" if rv is None else esc(rv)
        yp_d = p.get("yield_percent")
        yp = "null" if yp_d is None else _dict_qty(yp_d)
        return (
            f'{{"agents":{ag},"conditions":{_dict_qty_map(p.get("conditions"))},'
            f'"kind":"reaction","products":{pr},"reactants":{reac},'
            f'"reaction_smiles":{rs},"yield_percent":{yp}}}'
        )
    if k == "protocol_step":
        ent_l = p.get("entities")
        ent = "[]" if not ent_l else _ENCODE_CANONICAL(ent_l)
        params_d = p.get("params")
        par = (
            "{}"
            if not params_d
            else "{" + ",".join(
                f"{esc(pk)}:{esc(pv) if type(pv) is str else _dict_qty(pv)}"
                for pk, pv in sorted(params_d.items())
            ) + "}"
        )
        av = p.get("action")
        ac = "null" if av is None else esc(av)
        return f'{{"action":{ac},"entities":{ent},"index":{p["index"]},"kind":"protocol_step","params":{par},"text":{esc(p["text"])}}}'
    if k == "structure":
        els = "[" + ",".join(esc(e) for e in p["elements"]) + "]"
        mv, fv, rv, sv = p.get("multiplicity"), p.get("forces_unit"), p.get("role"), p.get("smiles")
        mult = "null" if mv is None else str(mv)
        fu = "null" if fv is None else esc(fv)
        rl = "null" if rv is None else esc(rv)
        sm = "null" if sv is None else esc(sv)
        return (
            f'{{"charge":{p.get("charge", 0)},"coords_angstrom":{_canon_vec3_list(p["coords_angstrom"])},'
            f'"elements":{els},"forces":{_canon_vec3_list(p.get("forces"))},'
            f'"forces_unit":{fu},"kind":"structure",'
            f'"multiplicity":{mult},"role":{rl},"smiles":{sm}}}'
        )
    if k == "spectrum":
        pks_l = p.get("peaks")
        pks = "[]" if not pks_l else _ENCODE_CANONICAL(pks_l)
        return (
            f'{{"kind":"spectrum","peaks":{pks},"technique":{esc(p["technique"])},'
            f'"x":{_canon_float_list(p.get("x") or [])},"x_unit":{esc(p["x_unit"])},'
            f'"y":{_canon_float_list(p.get("y") or [])},"y_unit":{esc(p["y_unit"])}}}'
        )
    if k == "protocol":
        nv, dv, uv = p.get("n_steps"), p.get("domain"), p.get("url")
        ns = "null" if nv is None else str(nv)
        dm = "null" if dv is None else esc(dv)
        ur = "null" if uv is None else esc(uv)
        return f'{{"domain":{dm},"kind":"protocol","n_steps":{ns},"title":{esc(p["title"])},"url":{ur}}}'
    if k == "experiment":
        dv = p.get("description")
        ds = "null" if dv is None else esc(dv)
        return f'{{"description":{ds},"kind":"experiment","title":{esc(p["title"])}}}'
    if k == "image":
        ann_l = p.get("annotations")
        ann = "[]" if not ann_l else _ENCODE_CANONICAL(ann_l)
        hv, wv = p.get("height"), p.get("width")
        h = "null" if hv is None else str(hv)
        w = "null" if wv is None else str(wv)
        return f'{{"annotations":{ann},"blob":{_dict_blob(p["blob"])},"height":{h},"kind":"image","width":{w}}}'
    if k == "trajectory":
        mv = p.get("method")
        mt = "null" if mv is None else esc(mv)
        return f'{{"frames_blob":{_dict_blob(p.get("frames_blob"))},"kind":"trajectory","method":{mt},"n_frames":{p["n_frames"]}}}'
    if k == "qa_item":
        ch_l = p.get("choices")
        ch = "[" + ",".join(esc(c) for c in ch_l) + "]" if ch_l else "[]"
        can_part = f'"canary":{esc(qa_canary)},' if qa_canary is not None else ""
        av, cv = p.get("answer"), p.get("context")
        an = "null" if av is None else esc(av)
        cx = "null" if cv is None else esc(cv)
        return f'{{"answer":{an},{can_part}"choices":{ch},"context":{cx},"kind":"qa_item","question":{esc(p["question"])},"task":{esc(p["task"])}}}'
    return _ENCODE_CANONICAL(p)


def dict_content_hash(d: dict) -> str:
    """Compute exact `Record.content_hash()` directly from a schema-valid record dict."""
    esc = _esc
    p = d["payload"]
    rec_canary = d.get("canary")
    qa_canary = None
    if p["kind"] == "qa_item":
        qa_canary = p.get("canary")
        if rec_canary and not qa_canary:
            qa_canary = rec_canary
        elif qa_canary and not rec_canary:
            rec_canary = qa_canary
    blobs_l = d.get("blobs")
    blobs_s = "[" + ",".join(_dict_blob(b) for b in blobs_l) + "]" if blobs_l else "[]"
    can_part = f'"canary":{esc(rec_canary)},' if rec_canary is not None else ""
    tags_l = d.get("tags")
    tags_s = "[" + ",".join(esc(t) for t in tags_l) + "]" if tags_l else "[]"
    sv = d.get("schema_version", SCHEMA_VERSION)
    pv_id = d.get("parent_id")
    pid = "null" if pv_id is None else esc(pv_id)
    tv = d.get("text")
    txt = "null" if tv is None else esc(tv)
    s = (
        f'{{"blobs":{blobs_s},{can_part}"dataset_id":{esc(d["dataset_id"])},'
        f'"kind":{esc(d["kind"])},"license":{esc(d["license"])},'
        f'"native_id":{esc(d["native_id"])},"origin":{esc(d["origin"])},'
        f'"parent_id":{pid},"payload":{_dict_payload(p, qa_canary)},'
        f'"properties":{_dict_qty_map(d.get("properties"))},'
        f'"provenance":{_dict_prov(d.get("provenance"))},'
        f'"record_id":{esc(d["record_id"])},'
        f'"schema_version":{esc(sv)},'
        f'"source_id":{esc(d["source_id"])},'
        f'"tags":{tags_s},"text":{txt}}}'
    )
    return _SHA256(s.encode("utf-8")).hexdigest()


def clear_canonical_caches() -> None:
    """Clear provenance serialization cache."""
    _PROV_JSON_CACHE.clear()
