"""Offline unit tests for assayfold.precondition_pairs_harvester and the 7,838-paper digest."""

from __future__ import annotations

import pytest

from assayfold.precondition_pairs_harvester import (
    DEFAULT_DIGEST_PATH,
    EDITORIAL_LEAK_RE,
    FormalPapersPreconditionHarvester,
    PreconditionDiscoveryPair,
    check_dual_spdx_gate,
    extract_pairs_from_abs_entry,
    fnv1a_32,
    fnv1a_bucket,
    load_formal_papers_7838_digest,
    normalize_spdx_license,
    parse_pinned_readme_into_abs_entry,
    partition_pairs_split_guard,
    scrub_editorial_artifacts,
)


def test_fnv1a_routing_and_spdx_dual_license_gate() -> None:
    assert fnv1a_bucket("arxiv-2208.12543", 4096) == 241
    assert fnv1a_bucket("arxiv-2203.09361", 4096) == 3434
    assert fnv1a_32("arxiv-2208.12543") > 0

    assert normalize_spdx_license("CC BY 4.0") == "CC-BY-4.0"
    assert normalize_spdx_license("Public Domain") == "CC0-1.0"
    ok, _ = check_dual_spdx_gate(wrapper_license="Apache-2.0", source_license="CC BY 4.0")
    assert ok is True
    bad_wrap, _ = check_dual_spdx_gate(wrapper_license="CC-BY-NC-4.0", source_license="CC-BY-4.0")
    assert bad_wrap is False
    bad_src, _ = check_dual_spdx_gate(wrapper_license="Apache-2.0", source_license="CC-BY-NC-4.0")
    assert bad_src is False


def test_anti_leak_scrubber_and_abs_entry_extraction() -> None:
    dirty = (
        "- **Source text**: In `main.tex:551` (lines 550-555, `arXiv:2211.16695v1`), "
        "the preprint states that $vc_d(G) \\le m$ holds for all graphs $G$, which is "
        "false as stated due to errata / disproof counterexample in `GraphParams.lean`."
    )
    cleaned = scrub_editorial_artifacts(dirty)
    assert not EDITORIAL_LEAK_RE.search(cleaned)
    assert "$vc_d(G) \\le m$" in cleaned

    sample_abs = {
        "paper": {
            "slug": "arxiv-2208.12543",
            "arxiv_id": "2208.12543",
            "year": 2022,
            "title": "Parameterized Complexity of Binary CSP",
            "primary_category": "cs.DM",
            "domain_bucket": "5_formal_logic_verification_alg",
            "license_name": "CC BY 4.0",
            "axiom_tier": "notes",
            "megatheorem_count": 0,
            "has_errata": 1,
            "is_disproof": 1,
        },
        "megatheorems": [],
        "errata": {
            "has_errata": True,
            "is_disproof": True,
            "count": 2,
            "items": [
                {
                    "title": "Formalisation remark",
                    "kind": "discrepancy",
                    "body": "During formalization of `arXivApril2023.tex`, minor edge cases are documented below.",
                    "lean_refs": ["arXivApril2023.tex"],
                },
                {
                    "title": "1. Boundary case m = 0 in Observation obs:d_foldvc_relations",
                    "kind": "disproof",
                    "body": (
                        "The preprint states that the d-fold vertex cover number vc_d(G) is bounded above "
                        "by the size m of a minimum modulator to treedepth d. When G is a nonempty graph "
                        "with m = 0, vc_d(G) >= 1 > 0 = m. Accordingly, obs_d_foldvc_relations proves the "
                        "sharp bound vc_d(G) <= max 1 m (and vc_d(G) <= m whenever 1 <= m)."
                    ),
                    "lean_refs": ["GraphParams.lean", "dFoldVertexCoverNum_le_modToTreedepthNum"],
                },
            ],
        },
        "aligned_statements": [],
    }
    pairs = extract_pairs_from_abs_entry(paper_slug="arxiv-2208.12543", abs_entry=sample_abs)
    assert len(pairs) == 1
    p0 = pairs[0]
    assert p0.verdict == "NEEDS_PRECONDITION"
    assert not EDITORIAL_LEAK_RE.search(p0.prompt_claim)
    assert "NONEMPTY_OR_CARDINALITY" in p0.precondition_guard_tags or "POSITIVITY_OR_LOWER_BOUND" in p0.precondition_guard_tags

    sealed_rec = p0.to_assayfold_record()
    assert sealed_rec.record_hash is not None and len(sealed_rec.record_hash) == 64
    assert sealed_rec.license == "CC-BY-4.0"
    assert sealed_rec.kind == "qa_item"


def test_megatheorem_quarantine_and_split_guard_disjointness() -> None:
    rows: list[PreconditionDiscoveryPair] = []
    for idx in range(12):
        slug = f"arxiv-2401.{10000 + idx}"
        is_mega = idx == 0
        entry = {
            "paper": {
                "slug": slug,
                "arxiv_id": f"2401.{10000 + idx}",
                "year": 2024,
                "title": f"Test theorem family {idx}",
                "primary_category": "math.OC",
                "domain_bucket": "3_optimization_control_robotics",
                "license_name": "CC BY 4.0",
                "axiom_tier": "megatheorems" if is_mega else "notes",
                "megatheorem_count": 1 if is_mega else 0,
                "has_errata": 1,
                "is_disproof": 1,
            },
            "megatheorems": ["ax1"] if is_mega else [],
            "errata": {
                "has_errata": True,
                "is_disproof": True,
                "count": 1,
                "items": [
                    {
                        "title": "Boundary positivity condition",
                        "kind": "disproof",
                        "body": (
                            "- **Source statement**: For every symmetric operator A, ||A x|| >= c ||x||.\n"
                            "- **Discrepancy**: Fails when A has zero kernel.\n"
                            "- **Resolution**: Require invertible positive definite A with c > 0."
                        ),
                        "lean_refs": ["op_pos_def"],
                    }
                ],
            },
        }
        rows.extend(extract_pairs_from_abs_entry(paper_slug=slug, abs_entry=entry))

    partition = partition_pairs_split_guard(rows, seed=42)
    assert len(partition["quarantine_megatheorem"]) == 1
    assert partition["quarantine_megatheorem"][0].paper_slug == "arxiv-2401.10000"
    train_slugs = {r.paper_slug for r in partition["train"]}
    val_slugs = {r.paper_slug for r in partition["val"]}
    test_slugs = {r.paper_slug for r in partition["test"]}
    assert not (train_slugs & val_slugs)
    assert not (train_slugs & test_slugs)
    assert not (val_slugs & test_slugs)


def test_pinned_v4_36_0_readme_fallback_client() -> None:
    readme_md = (
        "# Splinets 1.5.0 -- Periodic Splinets\n\n"
        "Circular functional data framework on periodic dyadic splinets over [0, 2*pi].\n\n"
        "## Refuted Key Results\n\n"
        "- **Proposition 1 inner-product count**: The closed-form inner-product count omits "
        "periodic wrap-around support overlap on small dyadic levels N <= 1; repaired by adding "
        "explicit dyadic level lower bound N >= 2 in `periodicDyadicSplinet_count`.\n"
    )
    meta = {
        "slug": "arxiv-2302.07552",
        "arxiv_id": "2302.07552",
        "year": 2023,
        "title": "Splinets 1.5.0 -- Periodic Splinets",
        "primary_category": "math.NA",
        "domain_bucket": "5_formal_logic_verification_alg",
        "license_name": "CC BY 4.0",
        "axiom_tier": "notes",
        "megatheorem_count": 0,
        "has_errata": 1,
        "is_disproof": 1,
        "errata_count": 1,
    }
    parsed = parse_pinned_readme_into_abs_entry(
        paper_slug="arxiv-2302.07552",
        manifest_meta=meta,
        readme_markdown=readme_md,
    )
    assert parsed["errata"]["has_errata"] is True

    client = FormalPapersPreconditionHarvester(
        http_get_json=lambda _url: {},
        http_get_text=lambda _url: readme_md,
    )
    pairs = client.fetch_paper_pairs("arxiv-2302.07552", manifest_meta=meta)
    assert len(pairs) == 1
    assert pairs[0].verdict == "NEEDS_PRECONDITION"


def test_bundled_7838_domain_digest_integrity_and_size() -> None:
    assert DEFAULT_DIGEST_PATH.exists(), f"Missing digest resource at {DEFAULT_DIGEST_PATH}"
    size_kb = DEFAULT_DIGEST_PATH.stat().st_size / 1024.0
    assert size_kb < 950.0, f"Digest resource must stay < 1 MB for CI, got {size_kb:.1f} KB"

    digest, exemplars = load_formal_papers_7838_digest()
    cov = digest["coverage"]
    assert cov["target_errata_papers"] == 7838
    assert cov["harvested_errata_papers"] == 7838
    assert cov["errata_paper_coverage_ratio"] == pytest.approx(1.0)
    assert cov["declared_errata_item_sum"] == 28510
    assert cov["quarantined_megatheorem_errata_papers"] >= 12
    assert len(exemplars) >= 20

    for ex in exemplars:
        assert not EDITORIAL_LEAK_RE.search(ex.prompt_claim)
        rec = ex.to_assayfold_record()
        assert rec.record_hash is not None
