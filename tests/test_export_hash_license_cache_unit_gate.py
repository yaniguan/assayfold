"""Regression tests: export hash round trip, license cache invalidation, range-gate units, huge ints."""

from __future__ import annotations

import json

import pytest

from assayfold import batch_engine, export, licenses, quality
from assayfold.io import read_jsonl
from assayfold.schema import BlobRef, Image, Molecule, ProtocolStep, Quantity, Spectrum, new_record


def _conc_record(native_id: str, value: float, unit: str) -> dict:
    rec = new_record(
        "aqsoldb", "t", native_id, Molecule(smiles="CCO"),
        properties={"conc": Quantity(value=value, unit=unit)},
        license="CC0-1.0", origin="real",
    )
    return rec.model_dump(mode="json", exclude_none=True)


@pytest.mark.parametrize("as_dict", [True, False])
def test_export_keeps_nulls_in_entities_peaks_and_annotations(tmp_path, as_dict):
    step = new_record(
        "aqsoldb", "t", "3",
        ProtocolStep(index=0, text="mix", entities=[{"type": "x", "start": None}]),
        license="CC0-1.0", origin="real",
    )
    spec = new_record(
        "aqsoldb", "t", "4",
        Spectrum(technique="IR", x_unit="cm-1", y_unit="1", x=[1.0], y=[2.0],
                 peaks=[{"x": 1.0, "label": None}]),
        license="CC0-1.0", origin="real",
    )
    out = tmp_path / "o.jsonl"
    export.export_jsonl([step, spec], out)

    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines[0]["payload"]["entities"] == [{"type": "x", "start": None}]
    assert lines[1]["payload"]["peaks"] == [{"x": 1.0, "label": None}]

    kept, rep = quality.run_all(list(read_jsonl(out, as_dict=as_dict)))
    assert len(kept) == 2
    assert rep.failures == []


def test_export_keeps_nulls_in_image_annotations(tmp_path):
    img = new_record(
        "aqsoldb", "t", "5",
        Image(blob=BlobRef(sha256="0" * 64, media_type="image/png", size_bytes=1),
              annotations=[{"label": "a", "polygon": None}]),
        license="CC0-1.0", origin="real",
    )
    out = tmp_path / "img.jsonl"
    export.export_jsonl([img], out)
    assert json.loads(out.read_text())["payload"]["annotations"] == [{"label": "a", "polygon": None}]
    kept, rep = quality.run_all(list(read_jsonl(out, as_dict=True)))
    assert len(kept) == 1 and rep.failures == []


def test_license_cache_follows_reassigned_source_table(monkeypatch):
    rec = new_record("aqsoldb", "t", "9", Molecule(smiles="CCO"), license="CC0-1.0", origin="real")
    assert licenses.allowed(rec, "train_commercial") == (True, "ok")

    monkeypatch.setattr(licenses, "_SOURCES", {})
    ok, why = licenses.allowed(rec, "train_commercial")
    assert ok is False and "unknown source_id" in why
    assert licenses.allowed_fields("aqsoldb", "CC0-1.0", False, False, "train_commercial")[0] is False

    monkeypatch.undo()
    assert licenses.allowed(rec, "train_commercial") == (True, "ok")


def test_range_gate_reports_unconvertible_units_instead_of_comparing_raw_values():
    batch = [
        _conc_record("a", 5.0, "mol/L"),       # 5000 mmol/L
        _conc_record("b", 5000.0, "nmol/L"),   # 0.005 mmol/L
        _conc_record("c", 5.0, "mmol/L"),      # in the target unit and in range
    ]
    res = batch_engine.process_assay_batch(batch, range_bounds={"conc": (0.0, 10.0, "mmol/L")})
    assert [d["native_id"] for d in res.kept_dicts] == ["c"]
    assert res.report.counts["cannot convert unit"] == 2
    assert "out of range" not in res.report.counts
    reasons = sorted(r for _, _, r in res.report.failures)
    assert reasons == [
        "cannot convert unit: conc in mol/L to mmol/L",
        "cannot convert unit: conc in nmol/L to mmol/L",
    ]


def test_huge_int_value_is_a_schema_failure_not_a_crash():
    bad = _conc_record("h", 1.0, "mol/L")
    bad["properties"]["conc"]["value"] = 10**400
    good = _conc_record("g", 1.0, "mol/L")

    kept, rep = quality.run_all([bad, good])
    assert [r.native_id for r in kept] == ["g"]
    assert [(c, r) for _, c, r in rep.failures] == [("schema", "Input should be a valid number")]

    res = batch_engine.process_assay_batch([bad, good])
    assert [d["native_id"] for d in res.kept_dicts] == ["g"]
    assert res.report.counts["schema"] == 1
