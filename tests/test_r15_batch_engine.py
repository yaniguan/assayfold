"""Round 15 (`R15`) parity, fault-injection, dimensionality/range, and benchmark tests."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from assayfold import batch_engine, export, licenses, quality, units
from assayfold.canonical import (
    canonical_json,
    canonical_sha256,
    dict_content_hash,
    file_sha256,
    record_content_hash,
    sha256_hex,
)
from assayfold.io import read_jsonl, write_jsonl
from assayfold.schema import (
    BlobRef,
    Experiment,
    Image,
    Molecule,
    Observation,
    Protocol,
    ProtocolStep,
    QAItem,
    Quantity,
    Reaction,
    Record,
    Spectrum,
    Structure,
    Trajectory,
    Uncertainty,
    new_record,
)

ROOT = Path(__file__).resolve().parents[1]


def _reference_row_by_row_run_all(
    records,
    purpose: str = "train_research",
    scope: str = "source",
    *,
    allow_eval_in_rag: bool = False,
    allow_unsealed: bool = False,
):
    """Independent reference implementation of the original row-by-row quality pipeline."""
    from pydantic import ValidationError

    report = quality.QualityReport()
    candidates: list[Record] = []
    for raw in records:
        report.n_in += 1
        rid = raw.get("record_id") if isinstance(raw, dict) else getattr(raw, "record_id", None)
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
            d_chk = rec.model_dump(mode="json", exclude={"record_hash"})
            d_chk["provenance"].pop("recorded_utc", None)
            if d_chk.get("canary") is None:
                d_chk.pop("canary", None)
            if isinstance(d_chk.get("payload"), dict) and d_chk["payload"].get("canary") is None:
                d_chk["payload"].pop("canary", None)
            try:
                expected = sha256_hex(
                    json.dumps(
                        d_chk, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
                    ).encode("utf-8")
                )
            except ValueError:
                expected = None
            if expected is not None and rec.record_hash != expected:
                report.fail(rid, "record_hash mismatch", "record_hash mismatch: content changed after hashing")
                continue

        rec = quality.normalize_units(rec)
        problems = quality.validate(rec)
        for prob in problems:
            report.fail(rid, prob.split(":")[0], prob)
        if problems:
            continue
        ok, why = licenses.allowed(rec, purpose, allow_eval_in_rag=allow_eval_in_rag)
        if not ok:
            report.fail(rid, "license", f"{rec.source_id}: {why}")
            continue
        candidates.append(rec)

    if scope == "global":
        candidates.sort(key=lambda r: (r.source_id, r.dataset_id, r.native_id, r.record_id))

    kept, seen = [], {}
    for rec in candidates:
        key = quality.dedup_key(rec, scope=scope)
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


# ==============================================================================
# 1. Pre-Compiled Unit Engine & Vectorized Array Conversion Parity
# ==============================================================================


def test_r15_unit_dimensions_cover_all_known_units():
    assert set(units.UNIT_DIMENSIONS.keys()) == units.KNOWN
    assert units.dimension_of("microliter") == "volume"
    assert units.dimension_of("degC") == "temperature"
    assert units.dimension_of("mS cm^-1") == "conductivity"
    assert units.dimension_of("furlong", strict=False) is None
    with pytest.raises(units.UnitError):
        units.dimension_of("furlong", strict=True)

    assert units.compatible_units("degC", "K")
    assert units.compatible_units("microliter", "mL")
    assert units.compatible_units("mS/cm", "S/m")
    assert not units.compatible_units("uL", "K")
    assert not units.compatible_units("furlong", "furlong")


def test_r15_vectorized_convert_array_and_column_normalization():
    units.clear_unit_caches()
    temps_c = np.array([-40.0, 0.0, 25.0, 37.0, 100.0], dtype=np.float64)
    temps_k = units.convert_array(temps_c, "degC", "K")
    expected_k = np.array([units.convert(float(v), "degC", "K") for v in temps_c])
    assert np.array_equal(temps_k, expected_k)

    temps_back = units.convert_array(temps_k, "K", "celsius")
    assert np.allclose(temps_back, temps_c, atol=1e-12)

    energies_eh = [0.0, -0.5, 1.25, -40.47893]
    energies_ev = units.convert_array(energies_eh, "Hartree", "electronvolt")
    assert np.allclose(energies_ev, [units.convert(v, "[Eh]", "eV") for v in energies_eh])

    # Identity returns a distinct copy without mutating caller array
    same = units.convert_array(temps_c, "Cel", "°C")
    assert np.array_equal(same, temps_c) and same is not temps_c

    with pytest.raises(units.UnitError):
        units.convert_array(temps_c, "Cel", "uL")

    col = ["microliter", "degC", "mS cm^-1", "U", "u", "mS", "ms", "furlong"] * 50
    norm_col = units.normalize_unit_column(col, strict=False)
    assert norm_col[:8] == ["uL", "Cel", "mS/cm", "[U]", "g/mol", "mS", "ms", "furlong"]
    assert len(norm_col) == 400
    cinfo = units.unit_cache_info()
    assert cinfo["resolve_unit_str"]["currsize"] >= 4


# ==============================================================================
# 2. Canonical Hash & Memoized Chemistry/Identifier Parity
# ==============================================================================


def test_r15_direct_record_and_dict_content_hash_parity_across_all_samples():
    sample_files = sorted((ROOT / "samples").glob("*/records.jsonl"))
    assert len(sample_files) >= 20
    checked = 0
    for sf in sample_files:
        for d in read_jsonl(sf, as_dict=True):
            rec = Record.model_validate(d)
            d_ref = rec.model_dump(mode="json", exclude={"record_hash"})
            d_ref["provenance"].pop("recorded_utc", None)
            if d_ref.get("canary") is None:
                d_ref.pop("canary", None)
            if isinstance(d_ref.get("payload"), dict) and d_ref["payload"].get("canary") is None:
                d_ref["payload"].pop("canary", None)
            h_json = canonical_sha256(d_ref)
            assert record_content_hash(rec) == h_json
            assert dict_content_hash(d) == h_json
            assert quality.content_key(rec) == quality.content_key_dict(d)
            checked += 1
    assert checked >= 350


def test_r15_smiles_and_text_memoization_with_and_without_rdkit(monkeypatch):
    quality.clear_quality_caches()
    s_valid = "[CH3:1][CH2:2][OH:3]"
    s_invalid = "C1CC(("
    assert quality.smiles_ok("CCO") is True
    assert quality.smiles_ok(s_invalid) is False
    k1 = quality._smiles_key(s_valid, strip_atom_map=True)
    k2 = quality._smiles_key(s_valid, strip_atom_map=True)
    assert k1 == k2

    # Monkeypatching Chem=None mid-process must switch cleanly to fallback cache
    monkeypatch.setattr(quality, "Chem", None)
    assert quality.canonical_smiles(s_valid, strip_atom_map=True) == "[CH3][CH2][OH]"
    assert quality.smiles_ok("CCO") is True
    assert quality.smiles_ok(s_invalid) is False
    qinfo = quality.quality_cache_info()
    assert qinfo["canonical_smiles_fallback"]["currsize"] >= 1


# ==============================================================================
# 3. Mixed Multi-Connector Fault, Unit, NaN & License Exact Parity
# ==============================================================================


def _build_mixed_adversarial_corpus() -> list[dict]:
    """Build a multi-connector corpus covering all 11 kinds + corrupt/unit/NaN/license cases."""
    blob = BlobRef(sha256="b" * 64, media_type="image/png", size_bytes=256)
    records_obj = [
        # Valid & unit-convertible records across connectors
        new_record(
            "aqsoldb", "aq", "m1",
            Molecule(smiles="CCO", name="ethanol"),
            license="CC0-1.0", origin="real",
            properties={"log_solubility": Quantity(value=-0.12, unit="log(mol/L)"), "temp": Quantity(value=25, unit="degC")},
        ),
        # Duplicate of m1 after unit normalization
        new_record(
            "aqsoldb", "aq", "m2_dup",
            Molecule(smiles="CCO", name="ethyl alcohol"),
            license="CC0-1.0", origin="real",
            properties={"log_solubility": Quantity(value=-0.12, unit="[logS]"), "temp": Quantity(value=25.0, unit="Cel")},
        ),
        # Cross-source ethanol in freesolv (kept in source scope, deduped in global scope)
        new_record(
            "freesolv", "fs", "fs1",
            Molecule(smiles="OCC" if quality.Chem is not None else "CCO", name="ethanol"),
            license="CC-BY-4.0", origin="real",
            properties={"hydration": Quantity(value=-5.01, unit="kcal/mol", uncertainty=Uncertainty(kind="std", std=0.1))},
        ),
        # Reaction with raw units (degC, minutes, percent) and atom-mapped reactants
        new_record(
            "ord", "ord1", "r1",
            Reaction(
                reactants=["[CH3:1]C(=O)O", "CCO"],
                agents=["[H+]"],
                products=["CCOC(C)=O"],
                conditions={
                    "temperature": Quantity(value=60.0, unit="degC"),
                    "reaction_time": Quantity(value=30.0, unit="minutes"),
                },
                yield_percent=Quantity(value=85.5, unit="percent"),
            ),
            license="CC-BY-SA-4.0", origin="real",
        ),
        # Equivalent reaction in Kelvin and seconds -> duplicate in global scope vs uspto_lowe
        new_record(
            "uspto_lowe", "ul1", "r2",
            Reaction(
                reactants=["CCO", "CC(=O)O"],
                agents=["[H+]"],
                products=["CCOC(C)=O"],
                conditions={
                    "temperature": Quantity(value=333.15, unit="K"),
                    "reaction_time": Quantity(value=1800.0, unit="s"),
                },
                yield_percent=Quantity(value=91.0, unit="%"),
            ),
            license="CC0-1.0", origin="real",
        ),
        # Observation with raw conductivity unit & scientific-notation small float
        new_record(
            "calisol23", "cal", "o1",
            Observation(property="ionic_conductivity", value=Quantity(value=1e-5, unit="mS cm^-1"), method="expt"),
            license="CC-BY-4.0", origin="real",
            properties={"temperature": Quantity(value=298.15, unit="kelvin")},
        ),
        # Protocol + ProtocolStep with string and Quantity params
        new_record("protocols_io_open", "pio", "p1", Protocol(title="Gibson Mix", n_steps=2), license="CC-BY-4.0", origin="real"),
        new_record(
            "protocols_io_open", "pio", "ps1",
            ProtocolStep(
                index=1, text="Pipette 10 uL DNA",
                params={"volume": Quantity(value=10.0, unit="microliter"), "reagent": "mastermix"},
                entities=[{"type": "reagent", "text": "DNA"}],
            ),
            license="CC-BY-4.0", origin="real", parent_id="af:proto_parent",
        ),
        # Structure with raw forces_unit
        new_record(
            "transition1x", "t1x", "st1",
            Structure(
                elements=["O", "H", "H"],
                coords_angstrom=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
                forces=[[0.01, 0.0, 0.0], [-0.005, 0.0, 0.0], [-0.005, 0.0, 0.0]],
                forces_unit="eV/angstrom",
            ),
            license="MIT", origin="simulated",
        ),
        # Spectrum with raw x_unit and y_unit
        new_record(
            "rod", "rod1", "sp1",
            Spectrum(technique="Raman", x_unit="cm^-1", y_unit="counts", x=[100.00005, 200.5], y=[10.0, 50.0]),
            license="CC0-1.0", origin="real",
        ),
        # Image, Experiment, Trajectory
        new_record("labpics", "lp", "im1", Image(blob=blob, width=64, height=64), license="MIT", origin="real"),
        new_record("wlp", "w", "ex1", Experiment(title="Assay A", description="plate 1"), license="MIT", origin="real"),
        new_record("wlp", "w", "tr1", Trajectory(n_frames=4, method="MD", frames_blob=blob), license="MIT", origin="simulated"),
        # QAItem eval_only + canary (blocked in training & default RAG, allowed with allow_eval_in_rag)
        new_record(
            "chembench", "cb", "qa1",
            QAItem(task="safety", question="Water + NaH?", choices=["H2", "O2"], canary="CHEMBENCH-CANARY-99998888"),
            license="MIT", origin="real", tags=["eval_only"],
        ),
        # Non-commercial BioProBench item
        new_record(
            "bioprobench", "bpb", "nc1",
            QAItem(task="pqa", question="Step 2?"),
            license="CC-BY-NC-4.0", origin="real",
        ),
        # Corrupt: unknown unit in Quantity
        new_record(
            "aqsoldb", "aq", "bad_u",
            Molecule(smiles="CCC"),
            license="CC0-1.0", origin="real",
            properties={"len": Quantity(value=1.0, unit="furlong")},
        ),
        # Corrupt: bad SMILES
        new_record("aqsoldb", "aq", "bad_smi", Molecule(smiles="C1CC(("), license="CC0-1.0", origin="real"),
        # Corrupt: unknown element in Structure
        new_record(
            "qm9", "q", "bad_el",
            Structure(elements=["C", "Xx"], coords_angstrom=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]),
            license="CC0-1.0", origin="simulated",
        ),
        # Corrupt: mismatched spectrum x/y lengths
        new_record(
            "rod", "rod1", "bad_sp",
            Spectrum(technique="Raman", x_unit="/cm", y_unit="{counts}", x=[100.0], y=[1.0, 2.0]),
            license="CC0-1.0", origin="real",
        ),
    ]

    corpus = [r.model_dump(mode="json", exclude_none=True) for r in records_obj]

    # Inject tampered hash
    tampered = copy.deepcopy(corpus[0])
    tampered["record_id"] = "af:tampered_01"
    tampered["text"] = "tampered after sealing"
    corpus.append(tampered)

    # Inject unsealed record (rejected when allow_unsealed=False, sealed & kept when allow_unsealed=True)
    unsealed = copy.deepcopy(corpus[0])
    unsealed["record_id"] = "af:unsealed_01"
    unsealed["native_id"] = "unsealed_unique"
    unsealed["payload"]["smiles"] = "CCCCCO"
    unsealed.pop("record_hash", None)
    corpus.append(unsealed)

    # Inject NaN and Inf Quantity records (tested with allow_unsealed=True and sealed stub)
    nan_rec = copy.deepcopy(unsealed)
    nan_rec["record_id"] = "af:nan_qty_01"
    nan_rec["payload"]["smiles"] = "CCCCCCO"
    nan_rec["properties"]["temp"]["value"] = float("nan")
    corpus.append(nan_rec)

    inf_rec = copy.deepcopy(unsealed)
    inf_rec["record_id"] = "af:inf_qty_01"
    inf_rec["payload"]["smiles"] = "CCCCCCCO"
    inf_rec["properties"]["temp"]["value"] = float("-inf")
    corpus.append(inf_rec)

    # Inject schema-invalid dicts (extra field & coercible string value)
    bad_schema = copy.deepcopy(corpus[0])
    bad_schema["record_id"] = "af:bad_schema_01"
    bad_schema["unexpected_extra_key"] = 123
    corpus.append(bad_schema)

    coerced_num = copy.deepcopy(unsealed)
    coerced_num["record_id"] = "af:coerced_str_float"
    coerced_num["native_id"] = "coerced_1"
    coerced_num["payload"]["smiles"] = "CCCCCCCCO"
    coerced_num["properties"]["temp"]["value"] = "31.5"
    corpus.append(coerced_num)

    return corpus


@pytest.mark.parametrize(
    "purpose,scope,allow_eval,allow_unsealed",
    [
        ("train_commercial", "source", False, False),
        ("train_commercial", "global", False, True),
        ("train_research", "source", False, True),
        ("rag", "source", False, False),
        ("rag", "global", True, True),
        ("rag_research", "source", True, False),
    ],
)
def test_r15_exact_parity_across_purposes_scopes_and_faults(
    tmp_path, purpose, scope, allow_eval, allow_unsealed
):
    corpus = _build_mixed_adversarial_corpus()
    snapshot = copy.deepcopy(corpus)

    kept_ref, rep_ref = _reference_row_by_row_run_all(
        corpus,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval,
        allow_unsealed=allow_unsealed,
    )
    res_batch = batch_engine.process_assay_batch(
        corpus,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval,
        allow_unsealed=allow_unsealed,
        output_format="records",
    )
    kept_fast, rep_fast = quality.run_all(
        corpus,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval,
        allow_unsealed=allow_unsealed,
    )

    # Caller's input dicts must never be mutated
    for orig, snap in zip(corpus, snapshot):
        assert orig.keys() == snap.keys()
        assert orig.get("record_hash") == snap.get("record_hash")

    assert rep_fast.summary() == rep_ref.summary()
    assert res_batch.report.summary() == rep_ref.summary()
    assert rep_fast.failures == rep_ref.failures
    assert res_batch.report.failures == rep_ref.failures
    assert [r.record_hash for r in kept_fast] == [r.record_hash for r in kept_ref]
    assert [r.record_hash for r in res_batch.kept_records] == [r.record_hash for r in kept_ref]
    assert kept_fast == kept_ref

    # Verify byte-for-byte JSONL, Parquet, and RAG export parity on clean serializable subset
    clean_corpus = [d for d in corpus if d.get("record_id") not in ("af:nan_qty_01", "af:inf_qty_01")]
    kept_clean_ref, _ = _reference_row_by_row_run_all(
        clean_corpus,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval,
        allow_unsealed=allow_unsealed,
    )

    ref_jl = tmp_path / "ref.jsonl"
    opt_jl = tmp_path / "opt.jsonl"
    write_jsonl(kept_clean_ref, ref_jl)
    card_jl = export.export_jsonl(
        clean_corpus,
        opt_jl,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval,
        allow_unsealed=allow_unsealed,
    )
    assert file_sha256(ref_jl) == file_sha256(opt_jl) == card_jl["sha256"]

    ref_pq = tmp_path / "ref.parquet"
    opt_pq = tmp_path / "opt.parquet"
    if kept_clean_ref:
        pd.DataFrame([export._flat_row(r) for r in kept_clean_ref]).to_parquet(ref_pq, index=False)
    else:
        pd.DataFrame([]).to_parquet(ref_pq, index=False)
    export.export_parquet(
        clean_corpus,
        opt_pq,
        purpose=purpose,
        scope=scope,
        allow_eval_in_rag=allow_eval,
        allow_unsealed=allow_unsealed,
    )
    pd.testing.assert_frame_equal(pd.read_parquet(ref_pq), pd.read_parquet(opt_pq))

    if purpose in ("rag", "rag_research"):
        ref_rag = tmp_path / "ref.rag.jsonl"
        opt_rag = tmp_path / "opt.rag.jsonl"
        hp = {"aqsoldb": "https://doi.org/10.7910/DVN/OVHAW8", "chembench": "https://chembench.org"}
        with open(ref_rag, "w", encoding="utf-8") as f:
            for r in kept_clean_ref:
                row = {
                    "id": r.record_id,
                    "text": export.chunk_text(r, hp.get(r.source_id, "")),
                    "source_id": r.source_id,
                    "license": r.license,
                    "kind": r.kind,
                    "parent_id": r.parent_id,
                }
                if r.canary:
                    row["canary"] = r.canary
                f.write(json.dumps(row) + "\n")
        card_rag = export.export_rag_chunks(
            clean_corpus,
            opt_rag,
            purpose=purpose,
            homepages=hp,
            scope=scope,
            allow_eval_in_rag=allow_eval,
            allow_unsealed=allow_unsealed,
        )
        assert file_sha256(ref_rag) == file_sha256(opt_rag) == card_rag["sha256"]


def test_r15_record_object_cow_immutability(rxn, mol):
    rxn_orig_unit = rxn.payload.conditions["temperature"].unit
    assert rxn_orig_unit == "degC"

    # Inject a NaN Record object too
    mol_nan = mol.model_copy(deep=True)
    mol_nan.properties["log_solubility"].value = math.nan

    kept, rep = quality.run_all([mol, rxn, mol_nan], purpose="train_commercial")
    assert len(kept) == 2
    assert rep.counts == {"non-finite value": 1}
    # Caller's `rxn` object must still have its un-normalized "degC" unit!
    assert rxn.payload.conditions["temperature"].unit == "degC"
    assert kept[1].payload.conditions["temperature"].unit == "Cel"
    assert kept[1].payload.conditions["temperature"].raw_unit_str == "degC"
    assert kept[1].record_hash == kept[1].content_hash()


# ==============================================================================
# 4. Vectorized Physical Dimensionality & Range Bounds Gate
# ==============================================================================


def test_r15_vectorized_dimensionality_and_range_bounds_gate():
    good_c = new_record(
        "ord", "d", "1",
        Reaction(
            reactants=["CCO"], products=["CC=O"],
            conditions={"temperature": Quantity(value=25.0, unit="degC")},
            yield_percent=Quantity(value=78.0, unit="%"),
        ),
        license="CC-BY-SA-4.0", origin="real",
    )
    wrong_dim = new_record(
        "ord", "d", "2",
        Reaction(
            reactants=["CCO"], products=["CC=O"],
            conditions={"temperature": Quantity(value=25.0, unit="uL")},
        ),
        license="CC-BY-SA-4.0", origin="real",
    )
    below_abs_zero = new_record(
        "ord", "d", "3",
        Reaction(
            reactants=["CCO"], products=["CC=O"],
            conditions={"temperature": Quantity(value=-300.0, unit="degC")},
        ),
        license="CC-BY-SA-4.0", origin="real",
    )
    bad_yield = new_record(
        "ord", "d", "4",
        Reaction(
            reactants=["CCO"], products=["CC=O"],
            conditions={"temperature": Quantity(value=300.0, unit="K")},
            yield_percent=Quantity(value=145.0, unit="%"),
        ),
        license="CC-BY-SA-4.0", origin="real",
    )

    batch = [r.model_dump(mode="json", exclude_none=True) for r in (good_c, wrong_dim, below_abs_zero, bad_yield)]
    res = batch_engine.process_assay_batch(
        batch,
        purpose="train_commercial",
        dimension_rules={"temperature": "temperature", "yield_percent": "dimensionless"},
        range_bounds={
            "temperature": (0.0, 5000.0, "K"),
            "yield_percent": (0.0, 100.0, "%"),
        },
    )
    assert res.report.n_out == 1
    assert res.kept_dicts[0]["native_id"] == "1"
    assert res.report.counts["unit dimensionality mismatch"] == 1
    assert res.report.counts["out of range"] == 2
    assert res.vector_stats["n_dimensionality_hits"] == 1
    assert res.vector_stats["n_range_hits"] == 2


# ==============================================================================
# 5. Committed Benchmark Artifact Integrity Check
# ==============================================================================


def test_r15_benchmark_artifact_present_and_verified():
    bench_path = ROOT / "benchmarks" / "r15_assayfold_squeeze.json"
    assert bench_path.exists(), "benchmarks/r15_assayfold_squeeze.json must exist"
    assert bench_path.stat().st_size < 100 * 1024

    data = json.loads(bench_path.read_text(encoding="utf-8"))
    assert data["round"] == "R15"
    assert data["n_records_benchmarked"] == 50_000
    assert data["parity_verification"]["output_parity_pct"] == 100.0
    assert data["parity_verification"]["bit_exact_jsonl_sha256_match"] is True
    assert data["parity_verification"]["parquet_frame_exact_match"] is True

    plate_bench = data["benchmarks"]["batch_assay_validator_50k_plate_rows"]
    assert plate_bench["n_rows"] == 50_000
    assert plate_bench["speedup_x"] >= 8.0
