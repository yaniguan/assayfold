"""Protocol density reports over protocol / protocol_step records."""
from __future__ import annotations

import json
from pathlib import Path

from assayfold import protocol_density as pdens
from assayfold.cli import main
from assayfold.density import density_files, entity_density, group_protocols, protocol_report, summarize
from assayfold.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
WLP = ROOT / "samples" / "wlp" / "records.jsonl"
PIO = ROOT / "samples" / "protocols_io_open" / "records.jsonl"


def _step(pid: str, i: int, text: str, entities=None) -> dict:
    return {"record_id": f"{pid}#{i}", "kind": "protocol_step", "parent_id": pid, "source_id": "x",
            "license": "CC-BY-4.0", "text": text,
            "payload": {"kind": "protocol_step", "index": i, "text": text, "entities": entities or []}}


def test_group_protocols_orders_steps_and_keeps_license():
    recs = list(read_jsonl(WLP, as_dict=True))
    protos = group_protocols(recs)
    assert len(protos) == 3
    for p in protos:
        idx = [r["payload"]["index"] for r in p["step_records"]]
        assert idx == sorted(idx) and p["license"] and p["steps"]
    # shuffled input gives the same order
    shuffled = group_protocols(list(reversed(recs)))
    assert [p["steps"] for p in sorted(shuffled, key=lambda p: p["protocol_id"])] == \
        [p["steps"] for p in sorted(protos, key=lambda p: p["protocol_id"])]


def test_report_density_duty_padding_and_cleaning():
    head = {"record_id": "p1", "kind": "protocol", "source_id": "x", "license": "CC-BY-4.0",
            "text": "demo", "payload": {"kind": "protocol", "title": "demo"}}
    steps = [
        _step("p1", 2, "Incubate at 37 °C for 30 min."),
        _step("p1", 1, "Add 100 µL substrate to each well. Note: wear gloves at all times."),
        _step("p1", 3, "Add 50 µL stop solution and centrifuge at 500 x g for 2 min."),
    ]
    (proto,) = group_protocols([head] + steps)
    assert proto["steps"][0].startswith("Add 100")
    rep = protocol_report(proto)
    d = rep["density"]
    assert d["n_quantities"] >= 6 and d["actions_per_1k"] > 0
    assert rep["duty_cycle"]["passive_seconds"] >= 30 * 60
    assert 0 < rep["duty_cycle"]["active_duty_cycle"] < 0.2
    assert rep["time_padding"]["tier"] in {"tight_window", "ramp"}
    assert rep["cleaning"]["implicit_added"] > 0
    cleaned = pdens.clean_protocol(proto["steps"]).steps
    for q in ("100 µL", "37 °C", "30 min", "50 µL", "500 x g", "2 min"):
        assert q in " ".join(cleaned)
    assert "entity_density" not in rep


def test_entity_audit_on_annotated_wlp_sample():
    reports, rows, summary = density_files([WLP, PIO])
    assert summary["n_protocols"] == len(reports) == len(rows) == 4
    audit = summary["entity_audit"]
    assert audit["n_protocols"] == 3 and audit["gold_actions"] > 0
    assert 0.5 < audit["action_count_ratio"] < 1.5
    assert 0.5 < audit["quantity_count_ratio"] < 1.5
    assert all(r["license"] and r["steps"] for r in rows)
    gold = entity_density(group_protocols(read_jsonl(WLP, as_dict=True))[0]["step_records"])
    assert gold is not None and gold["actions_per_1k"] > 0
    assert summarize([])["n_protocols"] == 0


def test_cli_density_writes_reports_and_rows(tmp_path, capsys):
    out, rows = tmp_path / "density.jsonl", tmp_path / "rows.jsonl"
    main(["density", str(WLP), "--out", str(out), "--steps-out", str(rows)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_protocols"] == 3
    reps = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert {"density", "duty_cycle", "time_padding", "cleaning"} <= set(reps[0])
    row = json.loads(rows.read_text(encoding="utf-8").splitlines()[0])
    assert {"protocol_id", "steps", "license", "source_id"} <= set(row)
