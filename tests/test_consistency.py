"""Cross-source property consistency audit (#18)."""

import pytest

from assayfold import quality
from assayfold.consistency import audit_property_conflicts, conflict_rate_drift, inchikey_from_smiles
from assayfold.schema import Molecule, new_record

rdkit = pytest.importorskip("rdkit")


def _mol(src, smi, props, rid="1"):
    return new_record(src, "t", rid, Molecule(smiles=smi), license="CC0-1.0", origin="real", properties=props)


def test_dedup_keeps_different_properties_on_same_smiles():
    from assayfold.schema import Quantity

    a = _mol("aqsoldb", "CCO", {"log_solubility": Quantity(value=-1.1, unit="[logS]")}, "a")
    b = new_record("freesolv", "t", "b", Molecule(smiles="CCO"), license="CC-BY-4.0", origin="real",
                   properties={"hydration_free_energy": Quantity(value=-5.0, unit="kcal/mol")})
    kept, rep = quality.run_all([a, b], scope="global")
    assert len(kept) == 2 and rep.counts.get("duplicate", 0) == 0
    # Same property + same SMILES across sources still dedups under global scope.
    c = _mol("aqsoldb", "CCO", {"log_solubility": Quantity(value=-1.0, unit="[logS]")}, "c")
    kept2, rep2 = quality.run_all([a, c], scope="global")
    assert len(kept2) == 1 and rep2.counts["duplicate"] == 1


def test_inchikey_from_smiles():
    assert inchikey_from_smiles("CCO") == "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    assert inchikey_from_smiles("not a smiles(((") is None


def test_audit_property_conflicts_flags_cross_source_gap():
    from assayfold.schema import Quantity

    recs = [
        _mol("aqsoldb", "CCO", {"logS": Quantity(value=-1.0, unit="[logS]")}, "1"),
        _mol("bigsoldb2", "CCO", {"logS": Quantity(value=-1.9, unit="[logS]")}, "2"),
        _mol("aqsoldb", "c1ccccc1", {"logS": Quantity(value=-2.0, unit="[logS]")}, "3"),
        _mol("bigsoldb2", "c1ccccc1", {"logS": Quantity(value=-2.1, unit="[logS]")}, "4"),
    ]
    out = audit_property_conflicts(recs, abs_tol=0.5)
    assert out["shared_keys"] == 2 and out["conflicts"] == 1
    assert out["source_pairs"] == {"aqsoldb|bigsoldb2": 1}
    assert out["conflict_examples"][0]["property"] == "logS"


def test_conflict_rate_drift():
    assert conflict_rate_drift({"conflict_rate": 0.22}, 0.20)["ok"]
    assert not conflict_rate_drift({"conflict_rate": 0.40}, 0.20)["ok"]
    assert not conflict_rate_drift({}, 0.20)["ok"]
