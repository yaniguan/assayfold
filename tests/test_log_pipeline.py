"""Tests for the 4 CC-BY-4.0 lab-log connectors and cross-source lab operation-log pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from assayfold import catalog, connectors, quality, units
from assayfold.canonical import sha256_hex
from assayfold.connectors.chemputer_xdl import normalize_xdl_xml
from assayfold.io import read_jsonl
from assayfold.log_pipeline import (
    DEFAULT_LAB_LOG_SOURCES,
    ChecksumVerificationError,
    CrossSourceLabLogPipeline,
    LicenseGateBlockedError,
    LogTimelineRecord,
    default_sample_jsonl_paths,
    enforce_source_license_gate,
    main as log_pipeline_main,
    normalize_to_timeline,
    record_to_timeline_event,
    split_by_campaign_or_run,
    verify_sha256_manifest,
    verify_zero_group_leakage,
)
from assayfold.schema import Experiment, new_record

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_PINNED_SHA256 = {
    "chemotion_files": {
        "The_Chemotion_Files_Case_001_v02.zip": "8ef9285206edd022154415f1e004c6dfbb09406e75ffe7259c13f9c5527b79ff",
    },
    "chemputer_xdl": {
        "Graph_1_No_NMR_No_Chromatography.json": "2185614e635a4ec1fa48a64bdcb3e9943cbbf4ff1b4b00d28e7e660379728aa6",
        "Graph_2_No_NMR_No_Chromatography.json": "568bd70d9073111366700426581f339ea4831c1b65123126b08e7e660379728aa6"[:0]
        + "568bd70d9073111366700426581f339ea4831c1b65123126b08e71c62ab09fe1",
        "XDL_1_4a_Synthesis.xdl": "4f1c437019509e90ff7f9bcd2eafd996b3d41fafb1816cee17b8748349412c4c",
        "XDL_2_5ax_Synthesis.xdl": "0962725418da5eb023df94e3676a560dc97d9755845da65b1a137c60cabd9374",
    },
    "sdl_thinfilm_logs": {
        "Experiment_Data.zip": "772f86d5dae80388f03f63b1ec041285fd767b2d21347e74cb5c95b98b23c3c8",
    },
    "sdl_aunp_logs": {
        "TrainSet_withAL.zip": "c8932d2b05aa83091048516e68a71ca321c4ecc3f1ef2a9902fba2489c781895",
    },
}


@pytest.mark.parametrize("sid", DEFAULT_LAB_LOG_SOURCES)
def test_four_lab_log_sources_samples_and_pinned_zenodo_sha256(sid: str) -> None:
    sources = {s.id: s for s in catalog.load_sources(ROOT)}
    assert sid in sources
    src = sources[sid]
    assert src.license == "CC-BY-4.0"
    assert src.commercial_use_ok is True
    assert src.redistribution_ok is True
    assert src.status == "integrated"

    sample_dir = ROOT / "samples" / sid
    rec_path = sample_dir / "records.jsonl"
    meta_path = sample_dir / "meta.json"
    notice_path = sample_dir / "NOTICE.md"
    assert rec_path.is_file() and meta_path.is_file() and notice_path.is_file()
    assert rec_path.stat().st_size < 60 * 1024

    recs = list(read_jsonl(rec_path, as_dict=True))
    assert 1 <= len(recs) <= 15
    kept, rep = quality.run_all(recs, purpose="train_commercial")
    assert rep.failures == [] and len(kept) == len(recs)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["n_records"] == len(recs)
    assert meta["dataset"]["files"] == EXPECTED_PINNED_SHA256[sid]


def test_electrical_pressure_and_flow_ucum_units() -> None:
    assert units.to_code("V") == "V"
    assert units.to_code("mV") == "mV"
    assert units.to_code("Ohm") == "Ohm"
    assert units.to_code("ohm") == "Ohm"
    assert units.to_code("mA/cm2") == "mA/cm2"
    assert units.to_code("mbar") == "mbar"
    assert units.to_code("ºC") == "Cel"
    assert units.to_code("mL/min") == "mL/min"
    assert units.to_code("μL/s") == "uL/s"

    assert units.convert(-1.3772, "V", "mV") == pytest.approx(-1377.2)
    assert units.convert(1.86548, "kOhm", "Ohm") == pytest.approx(1865.48)
    assert units.convert(500.0, "mbar", "bar") == pytest.approx(0.5)
    assert units.convert(200.0, "uL/s", "mL/min") == pytest.approx(12.0)


def test_chemputer_xdl_reagnet_typo_normalization_and_offline_convert(tmp_path: Path) -> None:
    raw_xdl = """<XDL>
  <Blueprint id='ThreadAndCap'>
    <Hardware>
      <Component id='reactor' type='reactor' />
    </Hardware>
    <Reagents>
      <Reagent name='macrocycle' />
      <Reagnet name='solvent' role='solvent' />
      <Reagnet name='acid_catalyst'>cat</Reagnet>
    </Reagents>
    <Procedure base_scale='1.0 mmol / eq'>
      <Add reagent='macrocycle' vessel='reactor' amount='1.5 mmol / eq' stir='True' />
      <Evaporate vessel='reactor' temp='40 °C' pressure='500 mbar' time='15 mins' />
    </Procedure>
  </Blueprint>
</XDL>
"""
    cleaned, fixes = normalize_xdl_xml(raw_xdl)
    assert "<Reagnet" not in cleaned and "</Reagnet>" not in cleaned
    assert fixes == ["Reagnet->Reagent"]

    xdl_dir = tmp_path / "xdl"
    xdl_dir.mkdir()
    (xdl_dir / "XDL_2_5ax_Synthesis.xdl").write_text(raw_xdl, encoding="utf-8")
    (xdl_dir / "Graph_2_No_NMR_No_Chromatography.json").write_text(
        json.dumps(
            {
                "nodes": [
                    {"id": "reactor", "type": "reactor"},
                    {"id": "valve_1", "type": "valve"},
                    {"id": "pump_1", "type": "pump"},
                ],
                "links": [{"source": "valve_1", "target": "reactor"}],
            }
        ),
        encoding="utf-8",
    )

    recs = list(connectors.get("chemputer_xdl").convert(xdl_dir))
    assert len(recs) == 3
    proto, step1, step2 = recs
    assert proto.kind == "protocol"
    assert "typo_normalized:Reagnet->Reagent" in proto.tags
    assert proto.properties["reagent_count"].value == 3.0
    assert step1.payload.params["amount"].unit == "mmol"
    assert step1.payload.params["amount"].value == pytest.approx(1.5)
    assert step2.payload.params["temperature"].unit == "Cel"
    assert step2.payload.params["pressure"].unit == "mbar"
    assert step2.payload.params["duration"].unit == "min"


def test_offline_chemotion_thinfilm_and_aunp_converters(tmp_path: Path) -> None:
    # 1. chemotion_files plain export.json
    chem_dir = tmp_path / "chemotion"
    chem_dir.mkdir()
    (chem_dir / "export.json").write_text(
        json.dumps(
            {
                "Labimotion::ElementKlass": {
                    "k1": {
                        "name": "sample",
                        "created_at": "2024-01-25T10:00:00Z",
                        "properties_template": {"eln": {"current_revision": 2}},
                    }
                },
                "Collection": {"c1": {"label": "Case_Test"}},
                "ResearchPlan": {
                    "rp12345678": {
                        "name": "Test ELN Plan",
                        "created_at": "2024-01-25T11:00:00Z",
                        "updated_at": "2024-01-25T12:00:00Z",
                        "body": [{"value": {"ops": [{"insert": "Synthesize target compound."}]}}],
                    }
                },
                "Molecule": {
                    "m1": {
                        "inchikey": "OKKJLVBELUTLKV-UHFFFAOYSA-N",
                        "sum_formular": "CH4O",
                        "molecular_weight": 32.042,
                        "iupac_name": "methanol",
                    }
                },
                "Sample": {
                    "s12345678": {
                        "name": "Methanol Stock",
                        "molecule_id": "m1",
                        "target_amount_value": 2.5,
                        "target_amount_unit": "g",
                        "purity": 0.995,
                        "created_at": "2024-01-25T11:30:00Z",
                        "updated_at": "2024-01-25T11:45:00Z",
                    }
                },
                "Chemical": {"ch1": {"sample_id": "s12345678", "cas": "67-56-1"}},
                "Container": {
                    "ct1": {"containable_type": "Sample", "containable_id": "s12345678", "container_type": "vial"}
                },
            }
        ),
        encoding="utf-8",
    )
    chem_recs = list(connectors.get("chemotion_files").convert(chem_dir))
    assert len(chem_recs) == 3
    kept_c, rep_c = quality.run_all(chem_recs, purpose="train_commercial")
    assert not rep_c.failures and len(kept_c) == 3

    # 2. sdl_thinfilm_logs plain LOG_Campaign1.txt + CP/LPR stats
    tf_dir = tmp_path / "thinfilm"
    (tf_dir / "CPs" / "RUN_01").mkdir(parents=True)
    (tf_dir / "LPRs" / "RUN_01").mkdir(parents=True)
    (tf_dir / "LOG_Campaign1.txt").write_text(
        "\n".join(
            [
                "29-07-2025 10:06:30 - INFO - RUN 1 x 1",
                "29-07-2025 10:06:32 - INFO - Command sent: $E1,X0",
                "29-07-2025 10:07:02 - INFO - Optimization Variable Values: Ni 0.237 M, Fe 0.0464 M, i_dep 7.2 mA/cm², t_dep 463 s",
                "29-07-2025 10:07:02 - INFO - Water: 35.829 mL, Ni: 28.464 mL & Fe: 55.707 mL",
                "29-07-2025 10:07:02 - INFO - Starting withdrawal of 35.829 mL at 100 mL/min",
                "29-07-2025 10:47:16 - INFO - RUN 1 x 1: COMPLETED",
            ]
        ),
        encoding="utf-8",
    )
    (tf_dir / "CPs" / "RUN_01" / "Deposition_Stats_CELL1.txt").write_text(
        "Average Potential: -1.3772 V\n95% Confidence Interval: ±0.0004 V\n",
        encoding="latin-1",
    )
    (tf_dir / "LPRs" / "RUN_01" / "LPR_Resistance_CELL1.txt").write_text(
        "OCP (V): -0.6128\nPolarization Resistance (Ohm): 1865.48\n",
        encoding="latin-1",
    )
    tf_recs = list(connectors.get("sdl_thinfilm_logs").convert(tf_dir))
    assert len(tf_recs) == 2
    assert tf_recs[0].properties["avg_deposition_potential"].uncertainty is not None
    assert tf_recs[1].payload.value.unit == "Ohm"

    # 3. sdl_aunp_logs plain JSON
    aunp_dir = tmp_path / "aunp"
    aunp_dir.mkdir()
    (aunp_dir / "1.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "temperature": 25,
                    "humidity": "68%",
                    "jobStartTime": "2025-03-11 11:31:45",
                    "jobWaitingTime(sec)": 0.05,
                    "jobTurnAroundTime(sec)": 5120.5,
                },
                "algorithm": {"surrogateModel": "GPC", "sampling_method": "latin"},
                "process": {
                    "Synthesis": [
                        {
                            "Data": [
                                {"Task": "BatchSynthesis_PrepareContainer", "Data": {"Device": {"Id": "dsr01"}}},
                                {"Task": "BatchSynthesis_Heat", "Data": {"Temperature": {"Value": 30, "Dimension": "ºC"}}},
                                {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "gold", "Volume": 400.0, "Injectionrate": {"Value": 200, "Dimension": "μL/s"}}},
                            ]
                        }
                    ]
                },
                "result": {
                    "UV_GetAbs": {
                        "Hyperparameter": {"WavelengthMin": {"Value": 300}, "WavelengthMax": {"Value": 800}},
                        "Data": {
                            "Name": "C:/Data/20250311_125705_Abs_AuNP.json",
                            "Wavelength": [400.0, 520.0, 650.0],
                            "RawSpectrum": [0.12, 0.84, 0.21],
                            "lambdamax": 520.0,
                            "intensity": 0.84,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    aunp_recs = list(connectors.get("sdl_aunp_logs").convert(aunp_dir))
    assert len(aunp_recs) == 2
    assert aunp_recs[0].properties["synthesis_temperature"].unit == "Cel"
    assert aunp_recs[1].kind == "spectrum"


def test_sha256_checksum_and_license_gate_blocks_finebio_and_tampering(tmp_path: Path) -> None:
    # 1. SHA-256 file manifest verification
    f_path = tmp_path / "sample.bin"
    f_path.write_bytes(b"verified-zenodo-payload")
    good_sha = sha256_hex(b"verified-zenodo-payload")
    assert verify_sha256_manifest(tmp_path, {"sample.bin": good_sha}) == {"sample.bin": good_sha}

    with pytest.raises(ChecksumVerificationError, match="SHA-256 mismatch"):
        verify_sha256_manifest(tmp_path, {"sample.bin": "0" * 64})
    with pytest.raises(ChecksumVerificationError, match="Missing raw file"):
        verify_sha256_manifest(tmp_path, {"missing.bin": good_sha})

    # 2. Sealed Record tamper detection
    valid_rec = new_record(
        "chemotion_files",
        "ds",
        "1",
        Experiment(title="Clean ELN Run"),
        license="CC-BY-4.0",
        origin="real",
    )
    tampered = valid_rec.model_dump(mode="json")
    tampered["text"] = "mutated after sealing"
    with pytest.raises(ChecksumVerificationError, match="Tampered record_hash"):
        record_to_timeline_event(tampered)

    # 3. License gate: explicitly blocks `finebio` when commercial_only=True or require_redistribution=True
    with pytest.raises(LicenseGateBlockedError, match="finebio"):
        enforce_source_license_gate("finebio", commercial_only=True)

    with pytest.raises(LicenseGateBlockedError, match="finebio"):
        enforce_source_license_gate(
            "finebio", commercial_only=False, require_redistribution=True
        )

    # Academic non-redistributed research mode permits finebio
    src_fb, note_fb = enforce_source_license_gate(
        "finebio", commercial_only=False, require_redistribution=False
    )
    assert src_fb.id == "finebio" and "non-commercial" in note_fb

    # Full pipeline rejects FineBio record when commercial_only=True
    fb_rec = new_record(
        "finebio",
        "finebio-v1",
        "P01_01_01",
        Experiment(title="FineBio PCR trial"),
        license="LicenseRef-FineBio-NC",
        origin="real",
        tags=["non_commercial"],
    )
    pipe_comm = CrossSourceLabLogPipeline(commercial_only=True)
    with pytest.raises(LicenseGateBlockedError, match="finebio"):
        pipe_comm.run_records([fb_rec])

    # Also blocks eval_only benchmark items and share-alike under disallow_share_alike=True
    eval_rec = new_record(
        "chemotion_files",
        "ds",
        "eval1",
        Experiment(title="Held-out eval item"),
        license="CC-BY-4.0",
        origin="real",
        tags=["eval_only"],
    )
    with pytest.raises(LicenseGateBlockedError, match="eval_only"):
        pipe_comm.run_records([eval_rec])

    with pytest.raises(LicenseGateBlockedError, match="share-alike"):
        enforce_source_license_gate("ord", commercial_only=True, disallow_share_alike=True)


def test_cross_source_timeline_and_leak_free_group_splits_end_to_end(tmp_path: Path) -> None:
    paths = default_sample_jsonl_paths(ROOT)
    assert len(paths) == 4

    all_dicts = [r for p in paths for r in read_jsonl(p, as_dict=True)]
    assert len(all_dicts) == 48

    timeline = normalize_to_timeline(
        all_dicts,
        commercial_only=True,
        require_redistribution=True,
        disallow_share_alike=True,
    )
    assert len(timeline) == 48
    assert all(isinstance(ev, LogTimelineRecord) for ev in timeline)
    assert {ev.source_id for ev in timeline} == set(DEFAULT_LAB_LOG_SOURCES)

    # Verify chronological monotonicity and sequence_index 0..k-1 within every (source_id, run_id)
    by_run: dict[tuple[str, str], list[LogTimelineRecord]] = {}
    for ev in timeline:
        assert ev.timestamp_utc.endswith("Z")
        assert len(ev.content_hash()) == 64
        assert ev.run_id and ev.campaign_id and ev.actor_device and ev.event_kind
        by_run.setdefault((ev.source_id, ev.run_id), []).append(ev)

    for (_, _), run_events in by_run.items():
        assert [e.sequence_index for e in run_events] == list(range(len(run_events)))

    # Leak-free split across runs & campaigns
    for mode in ("campaign_or_run", "run", "campaign"):
        splits = split_by_campaign_or_run(timeline, group_by=mode, seed=17)
        assert sum(len(v) for v in splits.values()) == 48
        verify_zero_group_leakage(splits, check_campaign=(mode == "campaign"))

    # Verify artificial run leakage is caught by verify_zero_group_leakage
    multi_event_run = next(evs for evs in by_run.values() if len(evs) >= 2)
    leaked_splits = {"train": [multi_event_run[0]], "val": [], "test": [multi_event_run[1]]}
    with pytest.raises(ValueError, match="Run leakage detected"):
        verify_zero_group_leakage(leaked_splits)

    # Test CLI entrypoint `python -m assayfold.log_pipeline`
    out_dir = tmp_path / "pipeline_out"
    rc = log_pipeline_main(["--require-redistribution", "--disallow-share-alike", "--out-dir", str(out_dir)])
    assert rc == 0
    manifest = json.loads((out_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_total_events"] == 48
    assert manifest["zero_run_leakage_verified"] is True
    assert set(manifest["counts_by_source"]) == set(DEFAULT_LAB_LOG_SOURCES)

    # Also verify subprocess invocation `python -m assayfold.log_pipeline`
    sub_out = tmp_path / "sub_out"
    proc = subprocess.run(
        [sys.executable, "-m", "assayfold.log_pipeline", "--chronological", "--out-dir", str(sub_out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (sub_out / "train.jsonl").is_file()
    assert (sub_out / "test.jsonl").is_file()
