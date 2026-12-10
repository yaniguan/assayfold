"""Similarity-aware splits and leakage metrics (#17)."""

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

pytest.importorskip("rdkit")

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
    assert 0.0 <= lk["mean_max_tanimoto_test_to_train"] <= 1.0


def test_random_rows_leaks_solutes():
    rows = _rows()
    parts = rows_by_split(rows, split_random_rows(rows, seed=1), by="row")
    lk = split_leakage(parts, _SMILES)
    assert lk["test_solute_in_train_rate"] > 0.0


def test_scaffold_split_ratios_and_eval_only():
    rows = _rows() + [SplitRow("eval:0", "lab_bench", "k_ethanol", eval_only=True)]
    assign = split_scaffold(rows, _SMILES)
    parts = rows_by_split(rows, assign, by="key")
    # eval_only rows never land in train
    assert all(not r.eval_only for r in parts["train"])
    total = sum(len(v) for v in parts.values())
    assert total == len(rows)


def test_murcko_scaffold_of_invalid_smiles():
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
