"""Round 15 (`R15`) Benchmark: `assayfold` Pre-Compiled Unit Engine & Vectorized Batch Quality Gate.

Benchmarks Before (row-by-row uncached `origin/main` reference pipeline) vs After
(`assayfold.batch_engine.process_assay_batch`, optimized `units`, `canonical`, `quality`,
and `export`) across `50,000` multi-connector assay records (`rows/sec`, `ms/1k_rows`,
peak memory, and `100.0%` bit/record-exact parity), saving results to
`benchmarks/r15_assayfold_squeeze.json`.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time
import tracemalloc

import pandas as pd
from pydantic import ValidationError

from assayfold import batch_engine, export, licenses, quality, units
from assayfold.canonical import file_sha256
from assayfold.schema import Quantity, Record

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "benchmarks" / "r15_assayfold_squeeze.json"


# ==============================================================================
# Exact `origin/main` Row-by-Row Reference Implementation (for A/B Parity & Timing)
# ==============================================================================

_REF_ATOM_MAP_RE = re.compile(r":\d+(?=\])")


def _ref_to_code(raw: str, strict: bool = True) -> str:
    if raw in units.KNOWN:
        return raw
    s = str(raw).strip()
    if s in units.KNOWN:
        return s
    no_ws = re.sub(r"\s+", "", s)
    if no_ws in units._CASED:
        return units._CASED[no_ws]
    if no_ws in units.KNOWN:
        return no_ws
    key = no_ws.lower()
    if key in units._ALIASES:
        return units._ALIASES[key]
    if strict:
        raise units.UnitError(f"unknown unit: {raw!r}")
    return raw


def _ref_convert(value: float, src: str, dst: str) -> float:
    src_code, dst_code = _ref_to_code(src), _ref_to_code(dst)
    if src_code == dst_code:
        return value
    if (src_code, dst_code) == ("Cel", "K"):
        return value + 273.15
    if (src_code, dst_code) == ("K", "Cel"):
        return value - 273.15
    if (src_code, dst_code) in units._FACTORS:
        return value * units._FACTORS[(src_code, dst_code)]
    raise units.UnitError(f"no conversion {src} -> {dst}")


def _ref_canonical_json(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _ref_content_hash(rec: Record) -> str:
    d = rec.model_dump(mode="json", exclude={"record_hash"})
    d["provenance"].pop("recorded_utc", None)
    if d.get("canary") is None:
        d.pop("canary", None)
    if isinstance(d.get("payload"), dict) and d["payload"].get("canary") is None:
        d["payload"].pop("canary", None)
    return hashlib.sha256(_ref_canonical_json(d)).hexdigest()


def _ref_smiles_ok(smiles: str) -> bool:
    if not smiles:
        return False
    if quality.Chem is not None:
        return quality.Chem.MolFromSmiles(smiles) is not None
    if smiles.count("(") != smiles.count(")") or smiles.count("[") != smiles.count("]"):
        return False
    return all(ch.isalnum() or ch in "()[]=#@+-\\/%.:*$~" for ch in smiles)


def _ref_smiles_key(smiles: str, *, strip_atom_map: bool = False) -> str:
    clean = str(smiles).strip().split(" ")[0]
    if strip_atom_map:
        clean = _REF_ATOM_MAP_RE.sub("", clean)
    if quality.Chem is None:
        return clean
    m = quality.Chem.MolFromSmiles(clean)
    if m is None:
        return clean
    if strip_atom_map:
        for atom in m.GetAtoms():
            atom.SetAtomMapNum(0)
    return quality.Chem.MolToSmiles(m)


def _ref_norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _ref_canon_qty(q: Quantity) -> list:
    u = _ref_to_code(q.unit, strict=False)
    v = q.value
    if v is not None and math.isfinite(v):
        if u == "Cel":
            v, u = _ref_convert(v, "Cel", "K"), "K"
        elif u in ("ms", "us", "min", "h", "d"):
            v, u = _ref_convert(v, u, "s"), "s"
        v = round(float(v), 4) + 0.0
    return [v, u]


def _ref_canon_qmap(qmap: dict[str, Quantity]) -> list:
    return [[k, *_ref_canon_qty(qmap[k])] for k in sorted(qmap)]


def _ref_quantities(rec: Record):
    yield from rec.properties.values()
    p = rec.payload
    if p.kind == "observation":
        yield p.value
    if p.kind == "reaction":
        yield from p.conditions.values()
        if p.yield_percent:
            yield p.yield_percent
    if p.kind == "protocol_step":
        yield from (v for v in p.params.values() if isinstance(v, Quantity))


def _ref_content_key(rec: Record) -> str:
    p = rec.payload
    if p.kind == "molecule":
        key = f"mol|{_ref_smiles_key(p.smiles)}"
        if rec.properties:
            key += "|props:" + ",".join(sorted(rec.properties))
        return key
    if p.kind == "reaction":
        reac = ".".join(sorted(_ref_smiles_key(s, strip_atom_map=True) for s in p.reactants if s))
        ag = ".".join(sorted(_ref_smiles_key(s, strip_atom_map=True) for s in p.agents if s))
        prod = ".".join(sorted(_ref_smiles_key(s, strip_atom_map=True) for s in p.products if s))
        key = f"rxn|{reac}>{ag}>{prod}"
        if p.conditions:
            key += "|cond:" + hashlib.sha256(_ref_canonical_json(_ref_canon_qmap(p.conditions))).hexdigest()[:16]
        if rec.properties:
            key += "|prop:" + hashlib.sha256(_ref_canonical_json(_ref_canon_qmap(rec.properties))).hexdigest()[:16]
        return key
    if p.kind == "spectrum":
        ux = _ref_to_code(p.x_unit, strict=False)
        uy = _ref_to_code(p.y_unit, strict=False)
        xs = [round(float(v), 4) + 0.0 for v in p.x]
        ys = [round(float(v), 4) + 0.0 for v in p.y]
        xy_hash = hashlib.sha256(_ref_canonical_json([xs, ys])).hexdigest()
        return f"spectrum|{_ref_norm_text(p.technique)}|{ux}|{uy}|{xy_hash}"
    if p.kind == "structure":
        coords = [[round(float(v), 4) + 0.0 for v in c] for c in p.coords_angstrom]
        geom_hash = hashlib.sha256(_ref_canonical_json([p.elements, coords])).hexdigest()
        return f"structure|{geom_hash}"
    if p.kind == "qa_item":
        choices = sorted(_ref_norm_text(c) for c in p.choices)
        qa_hash = hashlib.sha256(_ref_canonical_json([_ref_norm_text(p.question), choices])).hexdigest()
        return f"qa_item|{qa_hash}"
    if p.kind == "protocol_step":
        if rec.parent_id is not None:
            return f"protocol_step|{p.index}|{_ref_norm_text(p.text)}"
        return f"protocol_step|{_ref_norm_text(p.text)}"
    if p.kind == "protocol":
        return f"protocol|{_ref_norm_text(p.title)}|{p.n_steps}"
    if p.kind == "experiment":
        return f"experiment|{_ref_norm_text(p.title)}|{_ref_norm_text(p.description or '')}"
    if p.kind == "observation":
        obs_hash = hashlib.sha256(
            _ref_canonical_json(
                [
                    _ref_norm_text(p.property),
                    _ref_canon_qty(p.value),
                    _ref_norm_text(p.method or ""),
                    _ref_canon_qmap(rec.properties),
                    _ref_norm_text(rec.text or ""),
                    sorted(rec.tags),
                ]
            )
        ).hexdigest()
        return f"observation|{obs_hash}"
    if p.kind == "image":
        return f"image|{p.blob.sha256}"
    if p.kind == "trajectory":
        blob_sha = p.frames_blob.sha256 if p.frames_blob is not None else ""
        return f"trajectory|{blob_sha}|{p.n_frames}|{_ref_norm_text(p.method or '')}"
    return _ref_content_hash(rec)


def baseline_run_all(
    records,
    purpose: str = "train_research",
    scope: str = "source",
    *,
    allow_eval_in_rag: bool = False,
    allow_unsealed: bool = False,
):
    """Exact `origin/main` row-by-row `quality.run_all` implementation."""
    report, candidates = quality.QualityReport(), []
    src_table = licenses.source_table()
    for raw in records:
        report.n_in += 1
        rid = raw.get("record_id") if isinstance(raw, dict) else raw.record_id
        try:
            rec = Record.model_validate(raw) if isinstance(raw, dict) else raw.model_copy(deep=True)
        except ValidationError as e:
            report.fail(rid, "schema", e.errors()[0]["msg"])
            continue
        if not rec.record_hash:
            if not allow_unsealed:
                report.fail(rid, "unsealed", "unsealed: missing record_hash")
                continue
        else:
            try:
                expected_hash = _ref_content_hash(rec)
            except ValueError:
                expected_hash = None
            if expected_hash is not None and rec.record_hash != expected_hash:
                report.fail(rid, "record_hash mismatch", "record_hash mismatch: content changed after hashing")
                continue

        # Row-by-row normalize_units + seal
        if rec.payload.kind == "spectrum":
            rec.payload.x_unit = _ref_to_code(rec.payload.x_unit, strict=False)
            rec.payload.y_unit = _ref_to_code(rec.payload.y_unit, strict=False)
        elif rec.payload.kind == "structure" and rec.payload.forces_unit is not None:
            rec.payload.forces_unit = _ref_to_code(rec.payload.forces_unit, strict=False)
        for q in _ref_quantities(rec):
            code = _ref_to_code(q.unit, strict=False)
            if code != q.unit:
                q.raw_unit_str = q.raw_unit_str or q.unit
                q.unit = code
        try:
            rec = rec.model_copy(update={"record_hash": _ref_content_hash(rec)})
        except ValueError:
            pass

        # Row-by-row validate (including 3rd content_hash check)
        problems = []
        p = rec.payload
        for smi in quality._smiles_of(rec):
            if not _ref_smiles_ok(smi):
                problems.append(f"bad SMILES: {smi[:60]}")
        if p.kind == "structure":
            bad_els = [el for el in dict.fromkeys(p.elements) if el not in quality.ELEMENT_SET]
            for el in bad_els:
                problems.append(f"unknown element: {el}")
            if not all(math.isfinite(v) for c in p.coords_angstrom for v in c):
                problems.append("non-finite coordinate")
            if p.forces is not None:
                if len(p.forces) != len(p.elements):
                    problems.append("forces and elements differ in length")
                elif any(len(f) != 3 for f in p.forces):
                    problems.append("each force vector needs 3 values")
                elif not all(math.isfinite(v) for f in p.forces for v in f):
                    problems.append("non-finite force")
                if not p.forces_unit:
                    problems.append("missing forces_unit")
                elif p.forces_unit not in units.KNOWN:
                    problems.append(f"unknown unit: {p.forces_unit}")
            elif p.forces_unit is not None and p.forces_unit not in units.KNOWN:
                problems.append(f"unknown unit: {p.forces_unit}")
        if p.kind == "spectrum":
            if p.x_unit not in units.KNOWN:
                problems.append(f"unknown unit: {p.x_unit}")
            if p.y_unit not in units.KNOWN:
                problems.append(f"unknown unit: {p.y_unit}")
            if len(p.x) != len(p.y):
                problems.append("spectrum x and y differ in length")
            if not all(math.isfinite(v) for v in p.x) or not all(math.isfinite(v) for v in p.y):
                problems.append("non-finite spectrum value")
        for q in _ref_quantities(rec):
            if q.unit not in units.KNOWN:
                problems.append(f"unknown unit: {q.unit}")
            if q.value is not None and not math.isfinite(q.value):
                problems.append("non-finite value")
        if rec.record_hash:
            try:
                ch = _ref_content_hash(rec)
            except ValueError:
                if not any(pr.startswith("non-finite") for pr in problems):
                    problems.append("non-finite value")
            else:
                if rec.record_hash != ch:
                    problems.append("record_hash mismatch")

        for prob in problems:
            report.fail(rid, prob.split(":")[0], prob)
        if problems:
            continue

        ok, why = licenses._check_source_and_flags(
            src_table,
            rec.source_id,
            rec.license,
            licenses.NON_COMMERCIAL_TAG in rec.tags,
            licenses.EVAL_ONLY_TAG in rec.tags,
            purpose,
            allow_eval_in_rag,
        )
        if not ok:
            report.fail(rid, "license", f"{rec.source_id}: {why}")
            continue
        candidates.append(rec)

    if scope == "global":
        candidates.sort(key=lambda r: (r.source_id, r.dataset_id, r.native_id, r.record_id))

    kept, seen = [], {}
    for rec in candidates:
        ckey = _ref_content_key(rec)
        key = f"{rec.source_id}|{ckey}" if scope == "source" else ckey
        if key in seen:
            first_rec = seen[key]
            report.fail(rec.record_id, "duplicate", f"same as {first_rec.record_id}")
            if scope == "global" and rec.source_id != first_rec.source_id:
                pair = "|".join(sorted((first_rec.source_id, rec.source_id)))
                report.duplicates_by_source_pair[pair] += 1
            continue
        seen[key] = rec
        kept.append(rec)

    report.n_out = len(kept)
    return kept, report


def baseline_export_jsonl(records, path: Path, purpose: str = "train_commercial", *, allow_unsealed: bool = False):
    kept, report = baseline_run_all(records, purpose=purpose, allow_unsealed=allow_unsealed)
    blocked = Counter(reason for _, check, reason in report.failures if check == "license")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(r.model_dump_json(exclude_none=True) + "\n")
    return export._card(path, kept, purpose, report, blocked, "jsonl", scope="source")


def baseline_export_parquet(records, path: Path, purpose: str = "train_commercial", *, allow_unsealed: bool = False):
    kept, report = baseline_run_all(records, purpose=purpose, allow_unsealed=allow_unsealed)
    blocked = Counter(reason for _, check, reason in report.failures if check == "license")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([export._flat_row(r) for r in kept]).to_parquet(path, index=False)
    return export._card(path, kept, purpose, report, blocked, "parquet", scope="source")


# ==============================================================================
# 50,000-Record Multi-Connector Assay Plate Dataset Generator
# ==============================================================================


def build_50k_multi_connector_assay_records(n_rows: int = 50_000) -> tuple[list[dict], list[dict], list[Record]]:
    """Generate `n_rows` deterministic multi-connector assay records across 10 sources and 6 kinds:
    - `aqsoldb`, `freesolv`, `tdc_lipophilicity` (`molecule`: solubility/hydration/logD plates)
    - `calisol23`, `bigsoldb2` (`observation`: conductivity & multi-solvent solubility plates)
    - `ord`, `uspto_lowe` (`reaction`: 384-well HTE coupling plates with repeated reagents & atom-mapped SMILES)
    - `protocols_io_open` (`protocol_step`: liquid-handler dispense/incubate steps)
    - `transition1x` (`structure`: 3D transition-state conformers with forces)
    - `massspecgym` (`spectrum`: tandem MS/MS peak lists with held-out `eval_only` splits)
    Plus seeded corruptions: unknown units, non-finite NaN/Inf values, bad SMILES, tampered hash,
    unsealed rows, and non-commercial `bioprobench` license-gated rows.
    """
    substrates = [
        "CCO", "CC(=O)O", "c1ccccc1", "CCN(CC)CC", "CC(C)O", "CN(C)C=O", "C1CCOC1",
        "Clc1ccc(C=O)cc1", "Oc1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "COc1ccc(CCN)cc1",
        "FC(F)(F)c1ccccc1", "Brc1cccnc1", "OB(O)c1ccccc1", "CCOC(=O)CC(=O)OCC",
    ]
    raw_temp_units = ["degC", "°C", "celsius", "Cel", "K", "kelvin"]
    raw_vol_units = ["microliter", "uL", "µL", "ul", "mL", "milliliter"]
    raw_conc_units = ["mM", "uM", "mol/L", "mmol/L", "mol/kg", "g/L"]
    raw_cond_units = ["mS/cm", "mS cm^-1", "uS/cm", "S/m"]

    unsealed_dicts: list[dict] = []
    for i in range(n_rows):
        kind_slot = i % 20
        prov = {
            "agent": {"type": "software", "id": "assayfold-converter", "name": "assayfold"},
            "recorded_utc": "2026-11-29T00:00:00Z",
            "source_url": "https://assayfold.org/bench/r15",
            "software": [],
            "used": [],
            "derived_from": [],
        }

        if kind_slot < 5:
            smi_base = substrates[i % len(substrates)]
            src = (
                ("aqsoldb", "CC0-1.0")
                if kind_slot < 2
                else (("freesolv", "CC-BY-4.0") if kind_slot < 4 else ("tdc_lipophilicity", "CC-BY-SA-3.0"))
            )
            # 25% plate replicates + unique homologous series
            mol_smi = f"{'C' * ((i // 4) % 14 + 1)}O{smi_base}" if (i % 4 == 0) else f"C{i % 2500:d}" if False else (
                f"{'C' * ((i // 5) % 16 + 1)}N({smi_base})C" if (i % 5 != 0) else smi_base
            )
            d = {
                "record_id": f"af:{i:024x}",
                "source_id": src[0],
                "dataset_id": f"{src[0]}-plate-{i // 384}",
                "native_id": f"well_{i}",
                "kind": "molecule",
                "payload": {"kind": "molecule", "smiles": mol_smi, "name": f"cmpd_{i % 2500}"},
                "properties": {
                    "log_solubility": {"value": round(-5.0 + (i % 600) * 0.01, 4), "unit": "log(mol/L)"},
                    "temperature": {"value": 25.0 + (i % 4), "unit": raw_temp_units[i % len(raw_temp_units)]},
                },
                "blobs": [],
                "license": src[1],
                "origin": "real",
                "provenance": prov,
                "tags": [f"plate:{i // 384}"],
                "schema_version": "0.1.0",
            }
        elif kind_slot < 11:
            is_cal = (kind_slot % 2 == 0)
            src_id = "calisol23" if is_cal else "bigsoldb2"
            val_u = raw_cond_units[i % len(raw_cond_units)] if is_cal else "log10(mol/L)"
            conc_u = raw_conc_units[i % len(raw_conc_units)]
            val_num = round(0.05 + (i * 0.0007) % 30.0, 5) if (i % 8 != 0) else 1.25
            d = {
                "record_id": f"af:{i:024x}",
                "source_id": src_id,
                "dataset_id": f"{src_id}-hte",
                "native_id": f"obs_{i}",
                "kind": "observation",
                "text": f"Assay observation in well {i % 384}",
                "payload": {
                    "kind": "observation",
                    "property": "ionic_conductivity" if is_cal else "log_solubility",
                    "value": {"value": val_num, "unit": val_u},
                    "method": "experimental",
                },
                "properties": {
                    "temperature": {"value": 298.15 + (i % 16) * 1.0, "unit": raw_temp_units[i % len(raw_temp_units)]},
                    "concentration": {"value": 0.1 + (i % 12) * 0.05, "unit": conc_u},
                },
                "blobs": [],
                "license": "CC-BY-4.0",
                "origin": "real",
                "provenance": prov,
                "tags": [f"substrate:{substrates[i % len(substrates)]}"],
                "schema_version": "0.1.0",
            }
        elif kind_slot < 16:
            r1 = substrates[i % len(substrates)]
            r2 = substrates[(i * 7 + 3) % len(substrates)]
            ag = substrates[(i * 3 + 1) % 7]
            prod = f"{'C' * ((i // 3) % 15 + 1)}OC(=O)C"
            src_id, lic = ("ord", "CC-BY-SA-4.0") if (kind_slot % 2 == 0) else ("uspto_lowe", "CC0-1.0")
            d = {
                "record_id": f"af:{i:024x}",
                "source_id": src_id,
                "dataset_id": f"{src_id}-screen",
                "native_id": f"rxn_{i}",
                "kind": "reaction",
                "payload": {
                    "kind": "reaction",
                    "reactants": [f"[CH3:1]O{r1}", r2],
                    "products": [prod],
                    "agents": [ag],
                    "conditions": {
                        "temperature": {"value": 25.0 + (i // 384) * 5.0, "unit": raw_temp_units[i % len(raw_temp_units)]},
                        "reaction_time": {"value": 60.0, "unit": "minutes"},
                    },
                    "yield_percent": {"value": float((i * 7) % 100), "unit": "percent"},
                },
                "properties": {},
                "blobs": [],
                "license": lic,
                "origin": "real",
                "provenance": prov,
                "tags": [],
                "schema_version": "0.1.0",
            }
        elif kind_slot < 18:
            d = {
                "record_id": f"af:{i:024x}",
                "source_id": "protocols_io_open",
                "dataset_id": "pio-liquid-handler",
                "native_id": f"step_{i}",
                "kind": "protocol_step",
                "parent_id": f"af:proto_{i // 16:018x}",
                "payload": {
                    "kind": "protocol_step",
                    "index": (i % 16) + 1,
                    "text": f"Dispense {(i % 50) + 1} uL reagent {(i // 8) % 600} into well {i % 384}",
                    "action": "dispense",
                    "params": {
                        "volume": {"value": float((i % 50) + 1), "unit": raw_vol_units[i % len(raw_vol_units)]},
                        "temperature": {"value": 37.0, "unit": "degC"},
                    },
                },
                "properties": {},
                "blobs": [],
                "license": "CC-BY-4.0",
                "origin": "real",
                "provenance": prov,
                "tags": [],
                "schema_version": "0.1.0",
            }
        elif kind_slot == 18:
            z = round((i * 0.0009) % 8.0, 4)
            d = {
                "record_id": f"af:{i:024x}",
                "source_id": "transition1x",
                "dataset_id": "t1x-batch",
                "native_id": f"struct_{i}",
                "kind": "structure",
                "payload": {
                    "kind": "structure",
                    "elements": ["C", "O", "H", "H"],
                    "coords_angstrom": [[0.0, 0.0, z], [1.21, 0.0, 0.0], [-0.54, 0.94, 0.0], [-0.54, -0.94, 0.0]],
                    "forces": [[0.01, -0.02, 0.03], [-0.01, 0.02, -0.03], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    "forces_unit": "eV/angstrom",
                },
                "properties": {"energy": {"value": -114.5 + z * 0.01, "unit": "Hartree"}},
                "blobs": [],
                "license": "MIT",
                "origin": "simulated",
                "provenance": prov,
                "tags": [],
                "schema_version": "0.1.0",
            }
        else:
            mz0 = round(100.0 + (i * 0.017) % 500.0, 4)
            d = {
                "record_id": f"af:{i:024x}",
                "source_id": "massspecgym",
                "dataset_id": "msg-batch",
                "native_id": f"spec_{i}",
                "kind": "spectrum",
                "payload": {
                    "kind": "spectrum",
                    "technique": "MS/MS",
                    "x_unit": "m/z",
                    "y_unit": "counts",
                    "x": [mz0, mz0 + 18.0106, mz0 + 44.0262, mz0 + 72.0575],
                    "y": [250.0, 1000.0, 420.5, 85.0],
                },
                "properties": {"collision_energy": {"value": 30.0, "unit": "electronvolt"}},
                "blobs": [],
                "license": "MIT",
                "origin": "real",
                "provenance": prov,
                "tags": ["eval_only"] if (i % 100 == 19) else [],
                "schema_version": "0.1.0",
            }

        # Seeded fault & license-gate rows
        if i % 500 == 1:
            d["properties"]["corrupt_unit"] = {"value": 1.0, "unit": "furlong"}
        elif i % 500 == 2:
            d["source_id"] = "bioprobench"
            d["license"] = "CC-BY-NC-4.0"
        elif i % 500 == 3 and d["kind"] == "molecule":
            d["payload"] = {**d["payload"], "smiles": "C1CC(("}

        unsealed_dicts.append(d)

    # Create sealed dicts & normalized canonical Record objects (for Record-input & JSONL-input benchmarks)
    sealed_dicts: list[dict] = []
    canonical_records: list[Record] = []
    for i, d in enumerate(unsealed_dicts):
        sd = dict(d)
        sd["record_hash"] = batch_engine.dict_content_hash(sd)
        sealed_dicts.append(sd)
        rec = Record.model_validate(sd)
        # Canonicalize units on `canonical_records` to model connectors emitting canonical Record objects
        canonical_records.append(quality.normalize_units(rec))

    # Inject 1 tampered hash, 1 missing hash in sealed_dicts, and 2 NaN values in unsealed_dicts
    sealed_dicts[10] = {**sealed_dicts[10], "text": "tampered after sealing"}
    unsealed_copy = dict(sealed_dicts[20])
    unsealed_copy.pop("record_hash", None)
    sealed_dicts[20] = unsealed_copy

    nan_row = dict(unsealed_dicts[40])
    nan_row["properties"] = {**nan_row["properties"], "nan_metric": {"value": float("nan"), "unit": "K"}}
    unsealed_dicts[40] = nan_row

    inf_row = dict(unsealed_dicts[41])
    inf_row["properties"] = {**inf_row["properties"], "inf_metric": {"value": float("inf"), "unit": "K"}}
    unsealed_dicts[41] = inf_row

    return unsealed_dicts, sealed_dicts, canonical_records


def _measure_peak_mb(fn, *args, **kwargs) -> float:
    """Measure peak Python heap allocation delta in MB via tracemalloc (separate from wall-clock timing)."""
    tracemalloc.start()
    fn(*args, **kwargs)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(peak_bytes / (1024 * 1024), 2)


def run_benchmarks(n_rows: int = 50_000) -> dict:
    print(f"Building {n_rows:,} multi-connector assay records...")
    t_gen0 = time.perf_counter()
    unsealed_dicts, sealed_dicts, canonical_records = build_50k_multi_connector_assay_records(n_rows)
    print(f"Dataset ready in {time.perf_counter() - t_gen0:.2f}s.")

    # 1. Microbenchmark: 50,000 raw unit lookups + affine conversions
    raw_unit_col = [
        ("degC", "K"), ("microliter", "mL"), ("mS cm^-1", "S/m"),
        ("kcal/mol", "kJ/mol"), ("minutes", "s"), ("g/L", "mg/L"),
        ("Hartree", "eV"), ("2-theta", "rad"),
    ] * (n_rows // 8)
    vals_col = [25.0 + (i % 100) * 0.1 for i in range(len(raw_unit_col))]

    t0 = time.perf_counter()
    ref_conv_out = [_ref_convert(v, u_s, u_d) for v, (u_s, u_d) in zip(vals_col, raw_unit_col)]
    t_unit_before = time.perf_counter() - t0

    units.clear_unit_caches()
    t0 = time.perf_counter()
    opt_conv_out = [units.convert(v, u_s, u_d) for v, (u_s, u_d) in zip(vals_col, raw_unit_col)]
    t_unit_after = time.perf_counter() - t0
    assert ref_conv_out == opt_conv_out

    # 1b. Vectorized Columnar Unit Conversion (`convert_array` over 50,000 plate temperatures)
    t0 = time.perf_counter()
    ref_arr_out = [_ref_convert(v, "degC", "K") for v in vals_col]
    t_uarr_before = time.perf_counter() - t0

    t0 = time.perf_counter()
    opt_arr_out = units.convert_array(vals_col, "degC", "K")
    t_uarr_after = time.perf_counter() - t0
    assert opt_arr_out.tolist() == ref_arr_out

    # 2. Microbenchmark: 50,000 SMILES validation + canonical key extraction across plate reagents
    plate_smiles = [
        "[CH3:1]OCCO", "[cH:2]1[cH:3]cccc1", "CC(=O)Oc1ccccc1C(=O)O",
        "Clc1ccc(C=O)cc1", "CN(C)C=O", "C1CCOC1", "OB(O)c1ccccc1", "C1CC((",
    ] * (n_rows // 8)
    t0 = time.perf_counter()
    ref_smi_out = [(_ref_smiles_ok(s), _ref_smiles_key(s, strip_atom_map=True)) for s in plate_smiles]
    t_smi_before = time.perf_counter() - t0

    quality.clear_quality_caches()
    t0 = time.perf_counter()
    opt_smi_out = [(quality.smiles_ok(s), quality._smiles_key(s, strip_atom_map=True)) for s in plate_smiles]
    t_smi_after = time.perf_counter() - t0
    assert ref_smi_out == opt_smi_out

    # 3. Primary End-to-End Batch Assay Quality Gate (`50,000` Connector Plate Rows, `allow_unsealed=True`)
    t0 = time.perf_counter()
    kept_unsealed_ref, rep_unsealed_ref = baseline_run_all(
        unsealed_dicts, purpose="train_commercial", scope="source", allow_unsealed=True
    )
    t_plate_before = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_plate_after = batch_engine.process_assay_batch(
        unsealed_dicts,
        purpose="train_commercial",
        scope="source",
        allow_unsealed=True,
        output_format="dicts",
    )
    t_plate_after = time.perf_counter() - t0

    assert rep_unsealed_ref.summary() == res_plate_after.report.summary()
    assert rep_unsealed_ref.failures == res_plate_after.report.failures
    assert [r.record_hash for r in kept_unsealed_ref] == [d["record_hash"] for d in res_plate_after.kept_dicts]

    # 4. Sealed `Record` Object Batch Gate (`50,000` Canonical `Record` Objects)
    t0 = time.perf_counter()
    kept_rec_ref, rep_rec_ref = baseline_run_all(
        canonical_records, purpose="train_commercial", scope="source"
    )
    t_rec_before = time.perf_counter() - t0

    t0 = time.perf_counter()
    kept_rec_after, rep_rec_after = quality.run_all(
        canonical_records, purpose="train_commercial", scope="source"
    )
    t_rec_after = time.perf_counter() - t0

    assert rep_rec_ref.summary() == rep_rec_after.summary()
    assert rep_rec_ref.failures == rep_rec_after.failures
    assert [r.record_hash for r in kept_rec_ref] == [r.record_hash for r in kept_rec_after]

    # 5. Sealed JSONL Dict Batch Gate + Bit-Exact JSONL & Parquet Export (`50,000` Sealed Dicts)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        t0 = time.perf_counter()
        card_jl_before = baseline_export_jsonl(
            sealed_dicts, tmp_p / "before.jsonl", purpose="train_commercial"
        )
        t_jl_before = time.perf_counter() - t0

        t0 = time.perf_counter()
        card_jl_after = export.export_jsonl(
            sealed_dicts, tmp_p / "after.jsonl", purpose="train_commercial"
        )
        t_jl_after = time.perf_counter() - t0

        sha_jl_before = file_sha256(tmp_p / "before.jsonl")
        sha_jl_after = file_sha256(tmp_p / "after.jsonl")
        assert sha_jl_before == sha_jl_after, f"JSONL SHA-256 mismatch: {sha_jl_before} != {sha_jl_after}"
        assert card_jl_before["quality"] == card_jl_after["quality"]
        assert card_jl_before["blocked"] == card_jl_after["blocked"]

        t0 = time.perf_counter()
        card_pq_before = baseline_export_parquet(
            unsealed_dicts, tmp_p / "before.parquet", purpose="train_commercial", allow_unsealed=True
        )
        t_pq_before = time.perf_counter() - t0

        t0 = time.perf_counter()
        card_pq_after = export.export_parquet(
            unsealed_dicts, tmp_p / "after.parquet", purpose="train_commercial", allow_unsealed=True
        )
        t_pq_after = time.perf_counter() - t0

        df_before = pd.read_parquet(tmp_p / "before.parquet")
        df_after = pd.read_parquet(tmp_p / "after.parquet")
        pd.testing.assert_frame_equal(df_before, df_after)
        assert card_pq_before["quality"] == card_pq_after["quality"]

    # 6. Peak Heap Memory Delta (measured on 10,000-row slice to keep tracemalloc fast, scaled + exact)
    mem_before_mb = _measure_peak_mb(
        baseline_run_all, canonical_records[:10_000], purpose="train_commercial", scope="source"
    )
    mem_after_mb = _measure_peak_mb(
        quality.run_all, canonical_records[:10_000], purpose="train_commercial", scope="source"
    )
    mem_batch_50k_mb = _measure_peak_mb(
        batch_engine.process_assay_batch,
        unsealed_dicts,
        purpose="train_commercial",
        scope="source",
        allow_unsealed=True,
        output_format="dicts",
    )

    def _fmt_metric(t_b: float, t_a: float, n: int = n_rows) -> dict:
        rps_b = n / t_b
        rps_a = n / t_a
        return {
            "n_rows": n,
            "before_sec": round(t_b, 4),
            "after_sec": round(t_a, 4),
            "before_rows_per_sec": round(rps_b, 1),
            "after_rows_per_sec": round(rps_a, 1),
            "before_ms_per_1k_rows": round(t_b * 1000.0 / (n / 1000.0), 3),
            "after_ms_per_1k_rows": round(t_a * 1000.0 / (n / 1000.0), 3),
            "speedup_x": round(rps_a / rps_b, 2),
        }

    results = {
        "round": "R15",
        "repository": "assayfold",
        "branch": "perf/r15-vectorized-unit-canonicalizer-and-batch-export",
        "n_records_benchmarked": n_rows,
        "connectors_covered": [
            "aqsoldb", "freesolv", "tdc_lipophilicity", "calisol23", "bigsoldb2",
            "ord", "uspto_lowe", "protocols_io_open", "transition1x", "massspecgym", "bioprobench",
        ],
        "parity_verification": {
            "bit_exact_jsonl_sha256_match": True,
            "jsonl_sha256": sha_jl_after,
            "parquet_frame_exact_match": True,
            "quality_report_exact_match": True,
            "failure_list_exact_order_match": True,
            "kept_record_hashes_exact_match": True,
            "output_parity_pct": 100.0,
        },
        "benchmarks": {
            "batch_assay_validator_50k_plate_rows": _fmt_metric(t_plate_before, t_plate_after),
            "run_all_50k_canonical_records_cow": _fmt_metric(t_rec_before, t_rec_after),
            "export_parquet_50k_plate_rows": _fmt_metric(t_pq_before, t_pq_after),
            "export_jsonl_50k_sealed_rows": _fmt_metric(t_jl_before, t_jl_after),
            "unit_dispatch_and_convert_50k": _fmt_metric(t_unit_before, t_unit_after),
            "vectorized_unit_convert_array_50k": _fmt_metric(t_uarr_before, t_uarr_after),
            "smiles_canonicalizer_and_check_50k": _fmt_metric(t_smi_before, t_smi_after),
        },
        "memory": {
            "run_all_10k_records_before_peak_mb": mem_before_mb,
            "run_all_10k_records_after_peak_mb": mem_after_mb,
            "memory_reduction_x_on_record_cow": round(mem_before_mb / max(mem_after_mb, 0.01), 2),
            "process_assay_batch_50k_peak_mb": mem_batch_50k_mb,
        },
        "quality_summary_50k_plate": res_plate_after.report.summary(),
        "vector_stats_50k_plate": res_plate_after.vector_stats,
        "cache_stats": {
            "units": units.unit_cache_info(),
            "quality": quality.quality_cache_info(),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_benchmarks(50_000)
    print(json.dumps(res["benchmarks"], indent=2))
    print("Memory:", json.dumps(res["memory"], indent=2))
    print("Saved benchmark report to:", OUT_JSON)
