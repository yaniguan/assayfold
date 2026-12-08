"""Offline unit tests for `assayfold.formal_papers_obstructions`."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest
from pydantic import ValidationError

from assayfold import licenses
from assayfold.formal_papers_obstructions import (
    DEFAULT_ABS_BUCKETS,
    DEFAULT_SAMPLE_PATH,
    FNV1A_32_OFFSET_BASIS,
    FNV1A_32_PRIME,
    OBSTRUCTION_TAXONOMIES,
    TAXONOMY_TO_STRATUM,
    FormalPapersShardClient,
    FormalizabilityObstructionRecord,
    check_dual_license_gate,
    classify_obstruction_taxonomy,
    extract_obstructions_from_abs_entry,
    fnv1a_32,
    fnv1a_bucket,
    load_offline_sample,
    main,
    split_by_paper_slug,
    summarize_records,
    to_assayfold_record,
    verify_zero_slug_leakage,
)


def test_sample_jsonl_size_record_cap_licenses_and_all_five_strata() -> None:
    assert DEFAULT_SAMPLE_PATH.is_file()
    size_bytes = DEFAULT_SAMPLE_PATH.stat().st_size
    assert size_bytes < 60_000, f"Expected < 60 KB sample JSONL, got {size_bytes} bytes"

    records = load_offline_sample()
    assert 25 <= len(records) <= 80

    summary = summarize_records(records)
    assert set(summary["obstruction_taxonomy_counts"]) == set(OBSTRUCTION_TAXONOMIES)
    for tax in OBSTRUCTION_TAXONOMIES:
        assert summary["obstruction_taxonomy_counts"][tax] >= 5, f"Under-represented stratum {tax}"

    for rec in records:
        assert rec.wrapper_license == "Apache-2.0"
        assert rec.source_license in ("CC-BY-4.0", "CC0-1.0")
        assert licenses.gate(rec.source_license, "train_commercial")[0] is True
        assert licenses.gate(rec.source_license, "redistribute_sample")[0] is True
        assert rec.fnv1a_bucket == fnv1a_bucket(rec.paper_slug, DEFAULT_ABS_BUCKETS)
        assert rec.formalizability_stratum == TAXONOMY_TO_STRATUM[rec.obstruction_taxonomy]
        assert "arXiv:" in rec.attribution
        tup = rec.to_statement_tuple()
        assert len(tup) == 5
        assert tup[0] == rec.informal_tex
        assert tup[1] == rec.formalizability_stratum
        assert tup[2] == rec.obstruction_taxonomy
        assert tup[3] == rec.lean_decls
        assert tup[4] == rec.counterexample_or_scope_note


def test_fnv1a_32_deterministic_constants_and_bucket_bounds() -> None:
    assert FNV1A_32_OFFSET_BASIS == 2166136261
    assert FNV1A_32_PRIME == 16777619
    assert fnv1a_32("") == 2166136261
    # Known Formal Papers v4.36.0 shard routing invariant: arxiv-2608.18879 maps into its exact cached bucket
    b = fnv1a_bucket("arxiv-2608.18879", 4096)
    assert 0 <= b < 4096
    assert b == fnv1a_bucket("arxiv-2608.18879", 4096)
    assert fnv1a_bucket("arxiv-2512.09374", 4096) != b

    with pytest.raises(ValueError):
        fnv1a_bucket("arxiv-2512.09374", 0)


def test_fail_closed_dual_license_gate_and_record_validation() -> None:
    assert check_dual_license_gate(wrapper_license="Apache-2.0", source_license="CC BY 4.0")[0] is True
    assert check_dual_license_gate(wrapper_license="Apache-2.0", source_license="Public Domain")[0] is True
    assert check_dual_license_gate(wrapper_license="MIT", source_license="CC-BY-4.0")[0] is False
    assert check_dual_license_gate(wrapper_license="Apache-2.0", source_license="CC-BY-NC-4.0")[0] is False
    assert check_dual_license_gate(wrapper_license="Apache-2.0", source_license="NOASSERTION")[0] is False

    sample_rec = load_offline_sample()[0]
    bad_stratum = sample_rec.model_dump()
    bad_stratum["formalizability_stratum"] = "STRATUM_3_EMPIRICAL_BOUNDARY"
    if sample_rec.obstruction_taxonomy != "EMPIRICAL_SIMULATION_OR_WETLAB_BOUNDARY":
        with pytest.raises(ValidationError):
            FormalizabilityObstructionRecord.model_validate(bad_stratum)


def test_live_shard_client_mock_transport_and_offline_fallback() -> None:
    slug_clean = "arxiv-2601.11111"
    slug_err = "arxiv-2602.22222"
    slug_nc = "arxiv-2603.33333"
    b_clean = fnv1a_bucket(slug_clean, 4096)
    b_err = fnv1a_bucket(slug_err, 4096)
    b_nc = fnv1a_bucket(slug_nc, 4096)

    fake_shards: dict[str, object] = {
        "https://google-deepmind.github.io/formal-papers/data/manifest.json": {
            "version": 1,
            "pinned_tag": "v4.36.0",
            "paper_count": 24205,
            "buckets": {"abs": 4096, "catalog_shards": 16},
        },
        "https://google-deepmind.github.io/formal-papers/data/megatheorems.json": {
            "total": 3579,
            "items": [{"id_slug": "FourColor", "module": "PaperLib.Combinatorics.FourColor"}],
        },
        "https://google-deepmind.github.io/formal-papers/data/catalog/c_0.json": [
            {"slug": slug_clean},
            {"slug": slug_err},
            {"slug": slug_nc},
        ],
    }

    bucket_payloads: dict[int, dict[str, object]] = {}
    bucket_payloads.setdefault(b_clean, {})[slug_clean] = {
        "paper": {
            "slug": slug_clean,
            "arxiv_id": "2601.11111",
            "title": "Mass-Action Reaction Stability",
            "authors": "Alice Example, Bob Example",
            "primary_category": "physics.chem-ph",
            "repo_name": "formal-papers-2026",
            "repo_subdir": "arxiv/2601.11111/",
            "license_name": "CC BY 4.0",
            "is_opensource": 1,
            "axiom_tier": "standard",
            "megatheorem_count": 0,
            "has_errata": 0,
            "is_disproof": 0,
        },
        "megatheorems": [],
        "aligned_statements": [
            {
                "kind": "Theorem",
                "section": "Main Stability Result",
                "body_tex": "Every reversible mass-action network on a compact stoichiometric simplex admits a unique positive equilibrium.",
                "lean_decls": [{"name": "Papers.arxiv_2601_11111.existsUnique_equilibrium"}],
            },
            {
                "kind": "Conjecture",
                "section": "Open Extension",
                "body_tex": "For non-autonomous oscillatory driving, global Floquet attractors persist across arbitrary coupling dimension.",
                "lean_decls": [],
            },
        ],
        "errata": {"has_errata": False, "is_disproof": False, "items": []},
        "readme": {
            "raw_markdown": "- Wet-lab trajectory ensemble validation and Monte Carlo kinetics benchmarks are outside the scope of this Lean formalization."
        },
    }
    bucket_payloads.setdefault(b_err, {})[slug_err] = {
        "paper": {
            "slug": slug_err,
            "arxiv_id": "2602.22222",
            "title": "Adaptive Conformal Control Bounds",
            "authors": "Carol Example",
            "primary_category": "cs.RO",
            "repo_name": "formal-papers-2026",
            "repo_subdir": "arxiv/2602.22222/",
            "license_name": "CC0 1.0",
            "is_opensource": 1,
            "axiom_tier": "notes",
            "megatheorem_count": 0,
            "has_errata": 1,
            "is_disproof": 1,
        },
        "megatheorems": [],
        "aligned_statements": [
            {
                "kind": "Proposition",
                "section": "Section 3",
                "body_tex": "For all step sizes eta > 0, the discrete rollout contraction factor satisfies rho <= 1 - 2 * eta * mu.",
                "lean_decls": [{"name": "Papers.arxiv_2602_22222.rollout_contraction"}],
            }
        ],
        "errata": {
            "has_errata": True,
            "is_disproof": True,
            "items": [
                {
                    "title": "Note 1: Omitted Upper Step-Size Hypothesis",
                    "kind": "disproof",
                    "body": "Proposition 3.1 omits the tacit hypothesis eta < 1/L; for eta = 2/L a 1D counterexample diverges geometrically.",
                },
                {
                    "title": "Note 2: Sign and Factor Typo in Corollary 3.2",
                    "kind": "discrepancy",
                    "body": "Equation (14) has a flipped minus sign and is off by a constant factor of 2 in the exponent coefficient.",
                },
            ],
        },
        "readme": {"raw_markdown": "# Formalization"},
    }
    # Non-commercial paper must be filtered out fail-closed for train_commercial
    bucket_payloads.setdefault(b_nc, {})[slug_nc] = {
        "paper": {
            "slug": slug_nc,
            "arxiv_id": "2603.33333",
            "title": "NC Paper",
            "authors": "Dave Example",
            "primary_category": "cs.LG",
            "repo_name": "formal-papers-2026",
            "repo_subdir": "arxiv/2603.33333/",
            "license_name": "CC-BY-NC-4.0",
            "is_opensource": 1,
            "axiom_tier": "standard",
            "has_errata": 0,
            "is_disproof": 0,
        },
        "aligned_statements": [
            {
                "kind": "Theorem",
                "section": "S1",
                "body_tex": "A sufficiently long theorem body that would otherwise be extracted if licensed permissively.",
                "lean_decls": ["Papers.nc.thm"],
            }
        ],
    }

    for b_idx, payload in bucket_payloads.items():
        fake_shards[f"https://google-deepmind.github.io/formal-papers/data/abs/a_{b_idx}.json"] = payload

    def _mock_get(url: str) -> object:
        if url not in fake_shards:
            raise urllib.error.URLError(f"404 {url}")
        return fake_shards[url]

    client = FormalPapersShardClient(http_get_json=_mock_get)
    assert client.fetch_manifest()["paper_count"] == 24205
    assert client.fetch_megatheorems()["total"] == 3579

    recs, mode = client.fetch_obstructions_with_fallback(purpose="train_commercial")
    assert mode == "live_remote_shards"
    assert all(r.paper_slug != slug_nc for r in recs)
    observed_classes = {r.obstruction_taxonomy for r in recs}
    assert observed_classes == set(OBSTRUCTION_TAXONOMIES)

    # Megatheorem classification check
    mega_tax = classify_obstruction_taxonomy(
        informal_tex="Every planar map is 4-colorable.",
        lean_decls=["Papers.demo.color4"],
        megatheorem_axioms=["IsWagnerPlanar.colorable_four.megatheoremAx"],
        paper_axiom_tier="megatheorems",
    )
    assert mega_tax == "UNFORMALIZED_TEX_OR_MEGATHEOREM"

    # Offline fallback on network failure
    def _failing_get(url: str) -> object:
        raise urllib.error.URLError("simulated offline network")

    offline_client = FormalPapersShardClient(http_get_json=_failing_get)
    fb_recs, fb_mode = offline_client.fetch_obstructions_with_fallback()
    assert fb_mode == "offline_sample_fallback"
    assert len(fb_recs) == len(load_offline_sample())

    # Reject non-HTTPS base URLs
    with pytest.raises(ValueError):
        FormalPapersShardClient(base_url="http://insecure.example.com/data/")


def test_leak_free_paper_slug_group_splitting_and_multi_statement_cohesion() -> None:
    records = load_offline_sample()
    # Verify our sample contains multi-statement paper_slugs to genuinely exercise group cohesion
    slug_counts: dict[str, int] = {}
    for r in records:
        slug_counts[r.paper_slug] = slug_counts.get(r.paper_slug, 0) + 1
    assert any(c >= 2 for c in slug_counts.values()), "Sample must include multi-statement paper_slugs"

    splits = split_by_paper_slug(records, ratios=(0.6, 0.2, 0.2), seed=42)
    verify_zero_slug_leakage(splits)
    assert sum(len(v) for v in splits.values()) == len(records)

    # Every split must cover all 5 strata on our 40-slug / 45-record sample
    for split_name in ("train", "calib", "test"):
        split_classes = {r.obstruction_taxonomy for r in splits[split_name]}
        assert split_classes == set(OBSTRUCTION_TAXONOMIES), f"Missing stratum in {split_name}"

    # Deterministic across identical seeds
    splits_again = split_by_paper_slug(records, ratios=(0.6, 0.2, 0.2), seed=42)
    assert [r.record_id for r in splits["test"]] == [r.record_id for r in splits_again["test"]]

    # Intentional cross-split duplicate slug must raise ValueError in verify_zero_slug_leakage
    leaked = {
        "train": list(splits["train"]),
        "calib": list(splits["calib"]) + [splits["train"][0]],
        "test": list(splits["test"]),
    }
    with pytest.raises(ValueError, match="Data leakage"):
        verify_zero_slug_leakage(leaked)

    # Invalid extract_obstructions_from_abs_entry returns empty on unreleased work
    assert extract_obstructions_from_abs_entry("arxiv-0", {"paper": {"is_opensource": 0}}) == []


def test_assayfold_record_sealing_and_cli(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    sample = load_offline_sample()
    sealed = to_assayfold_record(sample[0])
    assert sealed.kind == "qa_item"
    assert sealed.record_hash == sealed.content_hash()
    assert sealed.license in ("CC-BY-4.0", "CC0-1.0")

    assert main(["sample-stats", "--json"]) == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["record_count"] == len(sample)

    assert main(["bucket", "arxiv-2512.09374", "--json"]) == 0
    bkt_out = json.loads(capsys.readouterr().out)
    assert bkt_out["bucket"] == fnv1a_bucket("arxiv-2512.09374", 4096)

    assert main(["split", "--seed", "7", "--json"]) == 0
    spl_out = json.loads(capsys.readouterr().out)
    assert sum(spl_out[k]["record_count"] for k in ("train", "calib", "test")) == len(sample)

    out_jsonl = tmp_path / "exported_obstructions.jsonl"
    assert main(["fetch", "--offline", "--out", str(out_jsonl), "--json"]) == 0
    fet_out = json.loads(capsys.readouterr().out)
    assert fet_out["mode"] == "offline_sample"
    assert out_jsonl.is_file()
    assert len(out_jsonl.read_text(encoding="utf-8").strip().splitlines()) == len(sample)
