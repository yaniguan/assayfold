"""Similarity-aware splits and leakage metrics (#17).

Only the tests that genuinely need a chemistry toolkit (scaffolds, fingerprints, Tanimoto) ask
for RDKit; the row bookkeeping is pure Python and runs in the default CI job too (#25).
"""

import pytest

from assayfold.splits import (
    SplitRow,
    murcko_scaffold,
    rows_by_split,
    split_group_solute,
    split_leakage,
    split_random_rows,
    split_scaffold,
)

_SMILES = {
    "k_ethanol": "CCO",
    "k_propanol": "CCCO",
    "k_benzene": "c1ccccc1",
    "k_phenol": "c1ccccc1O",
    "k_octane": "CCCCCCCC",
    "k_acetic": "CC(=O)O",
}


def _rows():
    rows = []
    for i, k in enumerate(_SMILES):
        for j in range(3):
            rows.append(SplitRow(f"{k}:{j}", "aqsoldb" if i % 2 else "bigsoldb2", k))
    return rows


def test_group_solute_has_no_solute_overlap():
    rows = _rows()
    parts = rows_by_split(rows, split_group_solute(rows, seed=0), by="key")
    lk = split_leakage(parts, _SMILES)
    assert lk["test_solute_in_train_rate"] == 0.0


def test_group_solute_tanimoto_is_a_similarity():
    pytest.importorskip("rdkit")
    rows = _rows()
    parts = rows_by_split(rows, split_group_solute(rows, seed=0), by="key")
    lk = split_leakage(parts, _SMILES)
    assert 0.0 <= lk["mean_max_tanimoto_test_to_train"] <= 1.0


def test_random_rows_leaks_solutes():
    rows = _rows()
    parts = rows_by_split(rows, split_random_rows(rows, seed=1), by="row")
    lk = split_leakage(parts, _SMILES)
    assert lk["test_solute_in_train_rate"] > 0.0


def test_split_leakage_without_rdkit_reports_overlap_but_no_tanimoto(monkeypatch):
    """Without a toolkit the similarity columns are None, and row bookkeeping still holds."""
    import assayfold.splits as sp

    def _no_rdkit():
        raise ImportError("rdkit is not installed")

    monkeypatch.setattr(sp, "_rdkit", _no_rdkit)
    rows = _rows()
    parts = rows_by_split(rows, split_group_solute(rows, seed=0), by="key")
    lk = sp.split_leakage(parts, _SMILES)
    assert lk["test_solute_in_train_rate"] == 0.0
    assert lk["mean_max_tanimoto_test_to_train"] is None
    assert lk["n_test_rows_scored"] == 0
    assert sum(lk["n_rows"].values()) == len(rows)


def test_rows_by_split_sends_eval_only_rows_to_test():
    rows = [SplitRow("r0", "aqsoldb", "k_ethanol"), SplitRow("e0", "lab_bench", "k_ethanol", eval_only=True)]
    parts = rows_by_split(rows, {"k_ethanol": "train"}, by="key")
    assert [r.row_id for r in parts["train"]] == ["r0"]
    assert [r.row_id for r in parts["test"]] == ["e0"]


def test_scaffold_split_ratios_and_eval_only():
    pytest.importorskip("rdkit")
    rows = _rows() + [SplitRow("eval:0", "lab_bench", "k_ethanol", eval_only=True)]
    assign = split_scaffold(rows, _SMILES)
    parts = rows_by_split(rows, assign, by="key")
    # eval_only rows never land in train
    assert all(not r.eval_only for r in parts["train"])
    total = sum(len(v) for v in parts.values())
    assert total == len(rows)


def test_murcko_scaffold_of_invalid_smiles():
    pytest.importorskip("rdkit")
    assert murcko_scaffold("xxx(((").startswith("invalid:")


def test_split_records_passthrough_and_eval_only():
    from assayfold.schema import Molecule, new_record
    from assayfold.splits import split_records

    recs = [
        new_record("aqsoldb", "t", "m1", Molecule(smiles="CCO"), license="CC0-1.0", origin="real"),
        new_record("aqsoldb", "t", "m2", Molecule(smiles="c1ccccc1"), license="CC0-1.0", origin="real"),
        new_record("aqsoldb", "t", "m3", Molecule(smiles="CCCCCCCC"), license="CC0-1.0", origin="real"),
    ]
    assign, summary = split_records(recs, "group", seed=0)
    assert set(assign.values()) <= {"train", "val", "test"}
    assert summary["method"] == "group"
    assert len(assign) == len(recs)


def test_split_records_partitions_bigsoldb_observations_and_keeps_eval_only_out_of_train():
    """Issues #23 and #24: observation records with solute_smiles tags are partitioned, and eval_only passthrough never lands in train."""
    from assayfold.splits import split_records

    obs_recs = [
        {
            "record_id": f"obs_{i}",
            "source_id": "bigsoldb2",
            "kind": "observation",
            "payload": {"property": "log_solubility"},
            "tags": [f"solute_smiles:{'C' * (i + 1)}O"],
        }
        for i in range(20)
    ]
    eval_qa = {
        "record_id": "qa_eval_1",
        "source_id": "bioprobench",
        "kind": "qa_item",
        "payload": {"question": "q", "answer": "a"},
        "tags": ["eval_only"],
    }
    assign, summary = split_records(obs_recs + [eval_qa], method="group", seed=0)
    obs_splits = {assign[f"obs_{i}"] for i in range(20)}
    assert "val" in obs_splits or "test" in obs_splits
    assert summary["n_passthrough_to_train"] == 0
    assert assign["qa_eval_1"] == "test"
    assert summary["n_passthrough_eval_only_to_test"] == 1


def test_export_split_uses_gated_records_only(tmp_path):
    """Issue #23: export --split writes only gated records (no blocked license, eval_only, or duplicates)."""
    import argparse
    import json
    from assayfold.cli import cmd_export
    from assayfold.schema import Molecule, QAItem, new_record

    recs = []
    for i in range(10):
        smi = "C" * (i + 1) + "O"
        recs.append(new_record(
            source_id="aqsoldb",
            dataset_id="aqsoldb",
            native_id=f"mol_{i}",
            text=f"mol {i}",
            payload=Molecule(smiles=smi),
            license="CC0-1.0",
            origin="real",
        ))
    recs.append(new_record(
        source_id="aqsoldb",
        dataset_id="aqsoldb",
        native_id="mol_dup",
        text="mol dup",
        payload=Molecule(smiles="CCO"),
        license="CC0-1.0",
        origin="real",
    ))
    recs.append(new_record(
        source_id="bioprobench",
        dataset_id="bioprobench",
        native_id="qa_1",
        text="eval question",
        payload=QAItem(task="qa", question="q?", answer="a"),
        license="CC-BY-NC-4.0",
        origin="real",
        tags=["eval_only"],
    ))

    in_path = tmp_path / "in.jsonl"
    in_path.write_text("\n".join(r.model_dump_json() for r in recs) + "\n", encoding="utf-8")
    out_path = tmp_path / "out.jsonl"
    args = argparse.Namespace(
        files=[str(in_path)],
        out=str(out_path),
        format="jsonl",
        purpose="train_commercial",
        dedup="source",
        allow_eval_in_rag=False,
        allow_unsealed=True,
        split="group",
        seed=0,
    )
    cmd_export(args)

    gated_ids = [json.loads(line)["record_id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    split_ids = []
    for s in ("train", "val", "test"):
        sp = tmp_path / f"out.{s}.jsonl"
        for line in sp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                split_ids.append(obj["record_id"])
                if s == "train":
                    assert "eval_only" not in (obj.get("tags") or [])
    assert sorted(split_ids) == sorted(gated_ids)
    assert len(gated_ids) == 10
