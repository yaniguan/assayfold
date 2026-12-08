"""Live FNV-1a shard fetcher, 5-stratum formalizability obstruction parser, and leak-free splitter
for `google-deepmind/formal-papers` (`Apache-2.0`, `v4.36.0`).

Implements:
1. Deterministic 32-bit FNV-1a (`offset_basis=2166136261`, `prime=16777619`, `4096` buckets)
   routing over `https://google-deepmind.github.io/formal-papers/data/` (`manifest.json`,
   `catalog/c_{0..15}.json`, `abs/a_{bucket}.json`, `megatheorems.json`) with automatic
   offline fallback to `assayfold/resources/formal_papers_obstructions_sample.jsonl`.
2. Dual-layer SPDX license gating (`Apache-2.0` formalization wrapper + permissive source
   work license `CC-BY-4.0` / `CC0-1.0` / `CC-BY-3.0`) checked via `assayfold.licenses.gate`.
3. Statement-level extraction of `(informal_tex, formalizability_stratum, obstruction_taxonomy,
   lean_decls, counterexample_or_scope_note)` across 5 canonical obstruction classes:
   - `DEDUCTIVELY_FORMALIZABLE`
   - `TACIT_HYPOTHESIS_OMISSION`
   - `ALGEBRAIC_OR_SIGN_DISCREPANCY`
   - `UNFORMALIZED_TEX_OR_MEGATHEOREM`
   - `EMPIRICAL_SIMULATION_OR_WETLAB_BOUNDARY`
4. Deterministic, leak-free `paper_slug`-grouped stratified splitting into `(train, calib, test)`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import licenses
from .schema import AgentRef, Provenance, QAItem, Record, SoftwareRef, new_record

FNV1A_32_OFFSET_BASIS: int = 2166136261
FNV1A_32_PRIME: int = 16777619
FNV1A_32_MASK: int = 0xFFFFFFFF
DEFAULT_ABS_BUCKETS: int = 4096
DEFAULT_CATALOG_SHARDS: int = 16
DEFAULT_BASE_URL: str = "https://google-deepmind.github.io/formal-papers/data/"

RESOURCE_DIR: Path = Path(__file__).resolve().parent / "resources"
DEFAULT_SAMPLE_PATH: Path = RESOURCE_DIR / "formal_papers_obstructions_sample.jsonl"

ObstructionTaxonomy = Literal[
    "DEDUCTIVELY_FORMALIZABLE",
    "TACIT_HYPOTHESIS_OMISSION",
    "ALGEBRAIC_OR_SIGN_DISCREPANCY",
    "UNFORMALIZED_TEX_OR_MEGATHEOREM",
    "EMPIRICAL_SIMULATION_OR_WETLAB_BOUNDARY",
]

FormalizabilityStratum = Literal[
    "STRATUM_0_DEDUCTIVE_LEAN",
    "STRATUM_1A_TACIT_HYPOTHESIS",
    "STRATUM_1B_ALGEBRAIC_DISCREPANCY",
    "STRATUM_2_UNFORMALIZED_OR_MEGATHEOREM",
    "STRATUM_3_EMPIRICAL_BOUNDARY",
]

OBSTRUCTION_TAXONOMIES: tuple[ObstructionTaxonomy, ...] = (
    "DEDUCTIVELY_FORMALIZABLE",
    "TACIT_HYPOTHESIS_OMISSION",
    "ALGEBRAIC_OR_SIGN_DISCREPANCY",
    "UNFORMALIZED_TEX_OR_MEGATHEOREM",
    "EMPIRICAL_SIMULATION_OR_WETLAB_BOUNDARY",
)

TAXONOMY_TO_STRATUM: dict[str, FormalizabilityStratum] = {
    "DEDUCTIVELY_FORMALIZABLE": "STRATUM_0_DEDUCTIVE_LEAN",
    "TACIT_HYPOTHESIS_OMISSION": "STRATUM_1A_TACIT_HYPOTHESIS",
    "ALGEBRAIC_OR_SIGN_DISCREPANCY": "STRATUM_1B_ALGEBRAIC_DISCREPANCY",
    "UNFORMALIZED_TEX_OR_MEGATHEOREM": "STRATUM_2_UNFORMALIZED_OR_MEGATHEOREM",
    "EMPIRICAL_SIMULATION_OR_WETLAB_BOUNDARY": "STRATUM_3_EMPIRICAL_BOUNDARY",
}

SOURCE_LICENSE_TO_SPDX: dict[str, str] = {
    "cc by 4.0": "CC-BY-4.0",
    "cc-by-4.0": "CC-BY-4.0",
    "cc by": "CC-BY-4.0",
    "cc0 1.0": "CC0-1.0",
    "cc0-1.0": "CC0-1.0",
    "cc0": "CC0-1.0",
    "public domain": "CC0-1.0",
    "public-domain": "CC0-1.0",
    "cc by 3.0": "CC-BY-3.0",
    "cc-by-3.0": "CC-BY-3.0",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "mit": "MIT",
    "bsd-3-clause": "BSD-3-Clause",
}

_ALGEBRAIC_SIGN_RE = re.compile(
    r"\b(sign|minus|typo|constant|factor of|coefficient|exponent|index|inequality|"
    r"flipped|off by|algebraic|rescale|prefactor)\b",
    re.IGNORECASE,
)
_TACIT_HYPOTHESIS_RE = re.compile(
    r"\b(missing|tacit|omitted|hypothesis|assumption|counterexample|non-empty|nonempty|"
    r"compact|finite|nonzero|non-zero|degenerate|boundary condition|domain)\b",
    re.IGNORECASE,
)
_EMPIRICAL_SCOPE_RE = re.compile(
    r"([^\n]*(?:empirical|numerical simulation|computational experiment|outside the scope|"
    r"non-theorem|Monte Carlo|benchmark|trajectory ensemble|experimental statistics|wet-lab|"
    r"in vitro|in vivo)[^\n]*)",
    re.IGNORECASE,
)


def fnv1a_32(text: str) -> int:
    """Compute deterministic 32-bit FNV-1a hash (`2166136261`, `16777619`) over UTF-8 bytes."""
    if not isinstance(text, str):
        raise TypeError(f"fnv1a_32 expects str, got {type(text).__name__}")
    h = FNV1A_32_OFFSET_BASIS
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * FNV1A_32_PRIME) & FNV1A_32_MASK
    return h


def fnv1a_bucket(text: str, buckets: int = DEFAULT_ABS_BUCKETS) -> int:
    """Map `paper_slug` or symbol key to its deterministic shard index in `[0, buckets)`."""
    if not isinstance(buckets, int) or isinstance(buckets, bool) or buckets <= 0:
        raise ValueError(f"buckets must be a positive integer, got {buckets!r}")
    return fnv1a_32(text) % buckets


def normalize_formal_papers_license(raw_license: str | None) -> str:
    """Normalize a Formal Papers `license_name` string to an `assayfold.licenses` SPDX identifier."""
    if not isinstance(raw_license, str) or not raw_license.strip():
        return ""
    cleaned = re.sub(r"\s+", " ", raw_license.strip())
    return SOURCE_LICENSE_TO_SPDX.get(cleaned.lower(), cleaned)


def check_dual_license_gate(
    *,
    wrapper_license: str,
    source_license: str,
    purpose: str = "train_commercial",
) -> tuple[bool, str]:
    """Verify both the `Apache-2.0` wrapper and underlying source paper license via `licenses.gate`."""
    wrap_spdx = normalize_formal_papers_license(wrapper_license)
    if wrap_spdx != "Apache-2.0":
        return False, f"formalization wrapper license must be 'Apache-2.0', got {wrapper_license!r}"
    ok_wrap, reason_wrap = licenses.gate(wrap_spdx, purpose)
    if not ok_wrap:
        return False, f"wrapper license blocked: {reason_wrap}"

    src_spdx = normalize_formal_papers_license(source_license)
    ok_src, reason_src = licenses.gate(src_spdx, purpose)
    if not ok_src:
        return False, f"source license blocked: {reason_src}"
    return True, "ok"


class FormalizabilityObstructionRecord(BaseModel):
    """Typed statement-level formalizability and epistemic-obstruction record."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(min_length=6)
    paper_slug: str = Field(min_length=3)
    arxiv_id: str = ""
    title: str
    authors: str
    primary_category: str
    repo_name: str
    repo_subdir: str
    pinned_tag: str = "v4.36.0"
    fnv1a_bucket: int = Field(ge=0, lt=DEFAULT_ABS_BUCKETS)
    wrapper_license: str = "Apache-2.0"
    source_license: str
    attribution: str
    statement_kind: str
    section: str = ""
    informal_tex: str = Field(min_length=10)
    formalizability_stratum: FormalizabilityStratum
    obstruction_taxonomy: ObstructionTaxonomy
    lean_decls: list[str] = Field(default_factory=list)
    megatheorem_axioms: list[str] = Field(default_factory=list)
    counterexample_or_scope_note: str = Field(min_length=5)
    paper_axiom_tier: Literal["standard", "megatheorems", "notes"] = "notes"
    paper_has_errata: bool = False
    paper_is_disproof: bool = False

    @model_validator(mode="after")
    def _validate_invariants(self) -> "FormalizabilityObstructionRecord":
        expected_stratum = TAXONOMY_TO_STRATUM[self.obstruction_taxonomy]
        if self.formalizability_stratum != expected_stratum:
            raise ValueError(
                f"formalizability_stratum {self.formalizability_stratum!r} does not match "
                f"obstruction_taxonomy {self.obstruction_taxonomy!r} (expected {expected_stratum!r})"
            )
        expected_bucket = fnv1a_bucket(self.paper_slug, DEFAULT_ABS_BUCKETS)
        if self.fnv1a_bucket != expected_bucket:
            raise ValueError(
                f"fnv1a_bucket {self.fnv1a_bucket} != expected {expected_bucket} for {self.paper_slug!r}"
            )
        if self.obstruction_taxonomy == "DEDUCTIVELY_FORMALIZABLE" and not self.lean_decls:
            raise ValueError("DEDUCTIVELY_FORMALIZABLE records must carry non-empty lean_decls")
        return self

    def to_statement_tuple(
        self,
    ) -> tuple[str, FormalizabilityStratum, ObstructionTaxonomy, list[str], str]:
        """Return `(informal_tex, formalizability_stratum, obstruction_taxonomy, lean_decls, counterexample_or_scope_note)`."""
        return (
            self.informal_tex,
            self.formalizability_stratum,
            self.obstruction_taxonomy,
            list(self.lean_decls),
            self.counterexample_or_scope_note,
        )


def classify_obstruction_taxonomy(
    *,
    informal_tex: str,
    lean_decls: Sequence[str],
    megatheorem_axioms: Sequence[str] = (),
    erratum_kind: str | None = None,
    erratum_title: str = "",
    erratum_body: str = "",
    is_scope_boundary: bool = False,
    paper_has_errata: bool = False,
    paper_axiom_tier: str = "standard",
) -> ObstructionTaxonomy:
    """Classify a statement or formalization note into one of the 5 canonical obstruction strata."""
    if is_scope_boundary:
        return "EMPIRICAL_SIMULATION_OR_WETLAB_BOUNDARY"

    if erratum_kind is not None or erratum_body.strip():
        combined = f"{erratum_title} {erratum_body}"
        has_alg = bool(_ALGEBRAIC_SIGN_RE.search(combined))
        has_tacit = bool(_TACIT_HYPOTHESIS_RE.search(combined))
        if (erratum_kind == "discrepancy" and has_alg) or (has_alg and not has_tacit):
            return "ALGEBRAIC_OR_SIGN_DISCREPANCY"
        return "TACIT_HYPOTHESIS_OMISSION"

    if megatheorem_axioms or paper_axiom_tier == "megatheorems" or not lean_decls:
        if not lean_decls and _EMPIRICAL_SCOPE_RE.search(informal_tex):
            return "EMPIRICAL_SIMULATION_OR_WETLAB_BOUNDARY"
        return "UNFORMALIZED_TEX_OR_MEGATHEOREM"

    if not paper_has_errata and paper_axiom_tier == "standard":
        return "DEDUCTIVELY_FORMALIZABLE"

    # Formalized statement inside a paper with errata/notes: check text cues
    if _ALGEBRAIC_SIGN_RE.search(informal_tex):
        return "ALGEBRAIC_OR_SIGN_DISCREPANCY"
    return "TACIT_HYPOTHESIS_OMISSION"


def _extract_decl_names(raw_decls: Sequence[Any] | None) -> list[str]:
    out: list[str] = []
    for item in raw_decls or ():
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict):
            name = item.get("name") or item.get("fqn") or item.get("decl")
            if isinstance(name, str) and name.strip():
                out.append(name.strip())
    return out


def extract_obstructions_from_abs_entry(
    paper_slug: str,
    abs_entry: dict[str, Any],
    *,
    purpose: str = "train_commercial",
    max_per_paper: int = 16,
) -> list[FormalizabilityObstructionRecord]:
    """Parse a raw `data/abs/a_{bucket}.json` paper entry into validated statement-level obstruction records."""
    paper = abs_entry.get("paper") or {}
    if not paper.get("is_opensource", 1):
        return []

    raw_lic = paper.get("license_name") or paper.get("source_license") or ""
    src_spdx = normalize_formal_papers_license(raw_lic)
    ok_lic, _ = check_dual_license_gate(
        wrapper_license="Apache-2.0",
        source_license=src_spdx,
        purpose=purpose,
    )
    if not ok_lic:
        return []

    arxiv_id = str(paper.get("arxiv_id") or paper_slug.removeprefix("arxiv-"))
    title = re.sub(r"\s+", " ", str(paper.get("title") or paper_slug)).strip()[:120]
    authors_raw = re.sub(r"\s+", " ", str(paper.get("authors") or "Unknown")).strip()
    first_author = authors_raw.split(",")[0].strip()[:48]
    authors = f"{first_author} et al." if "," in authors_raw else first_author
    category = str(paper.get("primary_category") or "unknown")
    repo_name = str(paper.get("repo_name") or "formal-papers")
    repo_subdir = str(paper.get("repo_subdir") or f"arxiv/{arxiv_id}/")
    pinned_tag = str(paper.get("pinned_tag") or "v4.36.0")
    raw_tier = str(paper.get("axiom_tier") or "notes")
    axiom_tier: Literal["standard", "megatheorems", "notes"] = (
        raw_tier if raw_tier in ("standard", "megatheorems", "notes") else "notes"
    )
    has_errata = bool(paper.get("has_errata"))
    is_disproof = bool(paper.get("is_disproof"))
    bucket = fnv1a_bucket(paper_slug, DEFAULT_ABS_BUCKETS)
    attribution = f"{authors} (arXiv:{arxiv_id}, {src_spdx}); google-deepmind/{repo_name} (Apache-2.0)"

    mega_list = [
        str(m.get("axiom_key") or m.get("id_slug") or m)
        for m in (abs_entry.get("megatheorems") or [])
        if m
    ]
    if not mega_list and int(paper.get("megatheorem_count", 0) or 0) > 0:
        mega_list = [f"{paper_slug}.megatheoremAx"]

    aligned = [
        st for st in (abs_entry.get("aligned_statements") or [])
        if isinstance(st, dict) and len(str(st.get("body_tex") or "").strip()) >= 25
    ]

    records: list[FormalizabilityObstructionRecord] = []

    def _emit(
        *,
        informal_tex: str,
        taxonomy: ObstructionTaxonomy,
        lean_decls: list[str],
        note: str,
        stmt_kind: str,
        section: str,
        megas: list[str],
    ) -> None:
        if len(records) >= max_per_paper:
            return
        tex_clean = re.sub(r"\s+", " ", informal_tex).strip()[:320]
        note_clean = re.sub(r"\s+", " ", note).strip()[:280]
        if len(tex_clean) < 10 or len(note_clean) < 5:
            return
        digest = hashlib.sha256(
            f"{paper_slug}|{taxonomy}|{stmt_kind}|{tex_clean}".encode("utf-8")
        ).hexdigest()[:12]
        records.append(
            FormalizabilityObstructionRecord(
                record_id=f"fp-obs-{digest}",
                paper_slug=paper_slug,
                arxiv_id=arxiv_id,
                title=title,
                authors=authors,
                primary_category=category,
                repo_name=repo_name,
                repo_subdir=repo_subdir,
                pinned_tag=pinned_tag,
                fnv1a_bucket=bucket,
                wrapper_license="Apache-2.0",
                source_license=src_spdx,
                attribution=attribution,
                statement_kind=stmt_kind[:32] or "Statement",
                section=section[:64],
                informal_tex=tex_clean,
                formalizability_stratum=TAXONOMY_TO_STRATUM[taxonomy],
                obstruction_taxonomy=taxonomy,
                lean_decls=lean_decls[:4],
                megatheorem_axioms=megas[:3],
                counterexample_or_scope_note=note_clean,
                paper_axiom_tier=axiom_tier,
                paper_has_errata=has_errata,
                paper_is_disproof=is_disproof,
            )
        )

    # 1. Aligned statements (deductive, unformalized TeX, or megatheorem-backed)
    for st in aligned[:8]:
        body_tex = str(st.get("body_tex") or "")
        decls = _extract_decl_names(st.get("lean_decls"))
        taxonomy = classify_obstruction_taxonomy(
            informal_tex=body_tex,
            lean_decls=decls,
            megatheorem_axioms=mega_list,
            paper_has_errata=has_errata,
            paper_axiom_tier=axiom_tier,
        )
        if taxonomy == "DEDUCTIVELY_FORMALIZABLE":
            note = (
                "Verified in Lean 4 v4.36.0 using standard axioms only "
                "(propext, Classical.choice, Quot.sound) with zero formalization discrepancies."
            )
        elif taxonomy == "UNFORMALIZED_TEX_OR_MEGATHEOREM":
            if mega_list:
                note = f"Depends on @[megatheorem] private axiom(s): {', '.join(mega_list[:2])}."
            else:
                note = "Unmatched informal TeX statement (lean_decls=[]): missing background library coverage."
        else:
            note = "Formalized package carries per-paper formalization notes; inspect tacit hypotheses/errata."
        _emit(
            informal_tex=body_tex,
            taxonomy=taxonomy,
            lean_decls=decls,
            note=note,
            stmt_kind=str(st.get("kind") or "Theorem"),
            section=str(st.get("section") or ""),
            megas=mega_list if taxonomy == "UNFORMALIZED_TEX_OR_MEGATHEOREM" else [],
        )

    # 2. Errata / disproof notes (tacit hypothesis omissions vs algebraic/sign discrepancies)
    anchor_tex = str(aligned[0]["body_tex"]) if aligned else ""
    anchor_decls = _extract_decl_names(aligned[0].get("lean_decls")) if aligned else []
    for it in (abs_entry.get("errata", {}).get("items") or [])[:5]:
        if not isinstance(it, dict):
            continue
        ebody = str(it.get("body") or "").strip()
        etitle = str(it.get("title") or "").strip()
        ekind = str(it.get("kind") or "note").strip()
        if len(ebody) < 30:
            continue
        taxonomy = classify_obstruction_taxonomy(
            informal_tex=anchor_tex or ebody,
            lean_decls=anchor_decls,
            erratum_kind=ekind,
            erratum_title=etitle,
            erratum_body=ebody,
            paper_has_errata=True,
            paper_axiom_tier=axiom_tier,
        )
        _emit(
            informal_tex=anchor_tex or ebody,
            taxonomy=taxonomy,
            lean_decls=anchor_decls if taxonomy != "DEDUCTIVELY_FORMALIZABLE" else [],
            note=f"[{etitle or ekind}] {ebody}",
            stmt_kind=f"Erratum:{ekind}",
            section=etitle or "Formalization Notes",
            megas=[],
        )

    # 3. Empirical / simulation / wet-lab scope boundaries from README
    readme_md = str((abs_entry.get("readme") or {}).get("raw_markdown") or "")
    for m_emp in list(_EMPIRICAL_SCOPE_RE.finditer(readme_md))[:3]:
        line = m_emp.group(1).strip(" -*>\t")
        if len(line) >= 40:
            _emit(
                informal_tex=line,
                taxonomy="EMPIRICAL_SIMULATION_OR_WETLAB_BOUNDARY",
                lean_decls=[],
                note=line,
                stmt_kind="ScopeBoundary",
                section="README Scope Boundary",
                megas=[],
            )

    return records


def load_offline_sample(
    sample_path: str | Path | None = None,
    *,
    purpose: str = "train_commercial",
) -> list[FormalizabilityObstructionRecord]:
    """Load and validate the bundled `formal_papers_obstructions_sample.jsonl` resource."""
    resolved = (DEFAULT_SAMPLE_PATH if sample_path is None else Path(sample_path)).resolve()
    out: list[FormalizabilityObstructionRecord] = []
    with resolved.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            rec = FormalizabilityObstructionRecord.model_validate(raw)
            ok, reason = check_dual_license_gate(
                wrapper_license=rec.wrapper_license,
                source_license=rec.source_license,
                purpose=purpose,
            )
            if not ok:
                raise ValueError(f"License gate rejected sample line {line_no} ({rec.record_id}): {reason}")
            out.append(rec)
    return out


def _default_https_json_fetcher(url: str, timeout: float = 15.0) -> Any:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"FormalPapersShardClient requires an HTTPS URL, got {url!r}")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "assayfold-formal-papers-connector/0.1",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class FormalPapersShardClient:
    """Deterministic FNV-1a shard fetcher for `https://google-deepmind.github.io/formal-papers/data/`."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        abs_buckets: int = DEFAULT_ABS_BUCKETS,
        catalog_shards: int = DEFAULT_CATALOG_SHARDS,
        timeout: float = 15.0,
        http_get_json: Callable[[str], Any] | None = None,
        sample_path: str | Path | None = None,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"base_url must use https://, got {base_url!r}")
        self.base_url = base_url.rstrip("/") + "/"
        self.abs_buckets = abs_buckets
        self.catalog_shards = catalog_shards
        self.timeout = timeout
        self._http_get_json = http_get_json
        self.sample_path = DEFAULT_SAMPLE_PATH if sample_path is None else Path(sample_path)
        self._bucket_cache: dict[int, dict[str, Any]] = {}

    def _get_json(self, rel_path: str) -> Any:
        url = urllib.parse.urljoin(self.base_url, rel_path.lstrip("/"))
        if self._http_get_json is not None:
            return self._http_get_json(url)
        return _default_https_json_fetcher(url, timeout=self.timeout)

    def abs_shard_relpath(self, paper_slug: str) -> tuple[int, str]:
        bucket = fnv1a_bucket(paper_slug, self.abs_buckets)
        return bucket, f"abs/a_{bucket}.json"

    def fetch_manifest(self) -> dict[str, Any]:
        data = self._get_json("manifest.json")
        if not isinstance(data, dict):
            raise ValueError("manifest.json payload must be a JSON object")
        return data

    def fetch_catalog_shard(self, shard_index: int) -> list[dict[str, Any]]:
        if not (0 <= shard_index < self.catalog_shards):
            raise ValueError(f"shard_index {shard_index} outside [0, {self.catalog_shards})")
        data = self._get_json(f"catalog/c_{shard_index}.json")
        if not isinstance(data, list):
            raise ValueError(f"catalog/c_{shard_index}.json payload must be a JSON array")
        return data

    def fetch_megatheorems(self) -> dict[str, Any]:
        data = self._get_json("megatheorems.json")
        if not isinstance(data, dict):
            raise ValueError("megatheorems.json payload must be a JSON object")
        return data

    def fetch_abs_bucket(self, bucket: int) -> dict[str, Any]:
        if not (0 <= bucket < self.abs_buckets):
            raise ValueError(f"bucket {bucket} outside [0, {self.abs_buckets})")
        if bucket not in self._bucket_cache:
            data = self._get_json(f"abs/a_{bucket}.json")
            if not isinstance(data, dict):
                raise ValueError(f"abs/a_{bucket}.json payload must be a JSON object")
            self._bucket_cache[bucket] = data
        return self._bucket_cache[bucket]

    def fetch_paper_abs(self, paper_slug: str) -> dict[str, Any] | None:
        bucket, _ = self.abs_shard_relpath(paper_slug)
        shard = self.fetch_abs_bucket(bucket)
        entry = shard.get(paper_slug)
        return entry if isinstance(entry, dict) else None

    def fetch_obstructions_with_fallback(
        self,
        paper_slugs: Sequence[str] | None = None,
        *,
        offline: bool = False,
        purpose: str = "train_commercial",
    ) -> tuple[list[FormalizabilityObstructionRecord], str]:
        """Fetch and parse live `abs/a_{bucket}.json` shards, falling back cleanly to offline JSONL."""
        if offline:
            recs = load_offline_sample(self.sample_path, purpose=purpose)
            if paper_slugs:
                wanted = set(paper_slugs)
                recs = [r for r in recs if r.paper_slug in wanted]
            return recs, "offline_sample"

        try:
            target_slugs = list(paper_slugs or ())
            if not target_slugs:
                cat0 = self.fetch_catalog_shard(0)
                target_slugs = [
                    str(p["slug"])
                    for p in cat0[:12]
                    if isinstance(p, dict) and p.get("slug")
                ]
            extracted: list[FormalizabilityObstructionRecord] = []
            for slug in target_slugs:
                entry = self.fetch_paper_abs(slug)
                if entry is not None:
                    extracted.extend(
                        extract_obstructions_from_abs_entry(slug, entry, purpose=purpose)
                    )
            if extracted:
                return extracted, "live_remote_shards"
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

        recs = load_offline_sample(self.sample_path, purpose=purpose)
        if paper_slugs:
            wanted = set(paper_slugs)
            filtered = [r for r in recs if r.paper_slug in wanted]
            if filtered:
                return filtered, "offline_sample_fallback"
        return recs, "offline_sample_fallback"


def verify_zero_slug_leakage(
    splits: dict[str, Sequence[FormalizabilityObstructionRecord]],
) -> None:
    """Raise `ValueError` if any `paper_slug` appears in more than one split."""
    slug_sets = {name: {r.paper_slug for r in recs} for name, recs in splits.items()}
    names = sorted(slug_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = slug_sets[a] & slug_sets[b]
            if overlap:
                raise ValueError(
                    f"Data leakage detected: paper_slug(s) {sorted(overlap)} shared between {a!r} and {b!r}"
                )


def split_by_paper_slug(
    records: Sequence[FormalizabilityObstructionRecord],
    *,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> dict[str, list[FormalizabilityObstructionRecord]]:
    """Deterministic, leak-free `paper_slug`-grouped stratified split into `train`, `calib`, `test`."""
    if len(ratios) != 3 or any(r <= 0 for r in ratios):
        raise ValueError(f"ratios must be 3 positive floats (train, calib, test), got {ratios!r}")
    total_r = sum(ratios)
    norm_ratios = (ratios[0] / total_r, ratios[1] / total_r, ratios[2] / total_r)

    by_slug: dict[str, list[FormalizabilityObstructionRecord]] = collections.defaultdict(list)
    for rec in records:
        by_slug[rec.paper_slug].append(rec)

    # Group unique paper_slugs by their dominant obstruction_taxonomy for stratified assignment
    stratum_to_slugs: dict[str, list[str]] = collections.defaultdict(list)
    for slug in sorted(by_slug):
        counts = collections.Counter(r.obstruction_taxonomy for r in by_slug[slug])
        dominant_tax = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        stratum_to_slugs[dominant_tax].append(slug)

    rng = random.Random(seed)
    splits: dict[str, list[FormalizabilityObstructionRecord]] = {
        "train": [],
        "calib": [],
        "test": [],
    }

    for tax in sorted(stratum_to_slugs):
        slugs = list(stratum_to_slugs[tax])
        rng.shuffle(slugs)
        n = len(slugs)
        if n >= 3:
            n_test = max(1, int(round(n * norm_ratios[2])))
            n_calib = max(1, int(round(n * norm_ratios[1])))
            if n_test + n_calib >= n:
                n_test = 1
                n_calib = 1
            n_train = n - n_calib - n_test
        elif n == 2:
            n_train, n_calib, n_test = 1, 0, 1
        else:
            n_train, n_calib, n_test = n, 0, 0

        for slug in slugs[:n_train]:
            splits["train"].extend(by_slug[slug])
        for slug in slugs[n_train : n_train + n_calib]:
            splits["calib"].extend(by_slug[slug])
        for slug in slugs[n_train + n_calib :]:
            splits["test"].extend(by_slug[slug])

    verify_zero_slug_leakage(splits)
    return splits


def to_assayfold_record(
    obs: FormalizabilityObstructionRecord,
    *,
    source_id: str = "formal_papers",
    dataset_id: str = "formal_papers_v4_36_0_obstructions",
) -> Record:
    """Convert an obstruction record into a sealed `assayfold.schema.Record` (`QAItem` payload)."""
    qa = QAItem(
        task="formalizability_obstruction_classification",
        question=(
            f"Classify the formalizability stratum and epistemic obstruction of the following "
            f"{obs.primary_category} statement ({obs.statement_kind}) from {obs.paper_slug}:\n{obs.informal_tex}"
        ),
        choices=list(OBSTRUCTION_TAXONOMIES),
        answer=obs.obstruction_taxonomy,
        context=obs.counterexample_or_scope_note,
    )
    prov = Provenance(
        agent=AgentRef(type="software", id="assayfold-formal-papers", name="assayfold", version="0.1.0"),
        source_url=f"https://github.com/google-deepmind/{obs.repo_name}/tree/{obs.pinned_tag}/{obs.repo_subdir.strip('/')}",
        software=[
            SoftwareRef(name="google-deepmind/formal-papers", version=obs.pinned_tag),
            SoftwareRef(name="leanprover/lean4", version=obs.pinned_tag),
        ],
        derived_from=[f"arxiv:{obs.arxiv_id}"] if obs.arxiv_id else [obs.paper_slug],
    )
    tags = [
        f"stratum:{obs.formalizability_stratum}",
        f"obstruction:{obs.obstruction_taxonomy}",
        f"category:{obs.primary_category}",
        f"axiom_tier:{obs.paper_axiom_tier}",
        f"wrapper_license:{obs.wrapper_license}",
    ]
    return new_record(
        source_id=source_id,
        dataset_id=dataset_id,
        native_id=obs.record_id,
        payload=qa,
        license=obs.source_license,
        origin="real",
        text=obs.informal_tex,
        provenance=prov,
        tags=tags,
    )


def summarize_records(records: Sequence[FormalizabilityObstructionRecord]) -> dict[str, Any]:
    """Build deterministic summary metrics over a collection of obstruction records."""
    by_tax = collections.Counter(r.obstruction_taxonomy for r in records)
    by_stratum = collections.Counter(r.formalizability_stratum for r in records)
    by_lic = collections.Counter(r.source_license for r in records)
    by_cat = collections.Counter(r.primary_category for r in records)
    return {
        "record_count": len(records),
        "unique_paper_slugs": len({r.paper_slug for r in records}),
        "obstruction_taxonomy_counts": {k: by_tax.get(k, 0) for k in OBSTRUCTION_TAXONOMIES},
        "formalizability_stratum_counts": dict(sorted(by_stratum.items())),
        "source_license_counts": dict(sorted(by_lic.items())),
        "category_counts": dict(by_cat.most_common()),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m assayfold.formal_papers_obstructions",
        description=(
            "Fetch, classify, and group-split statement-level formalizability obstructions from "
            "google-deepmind/formal-papers (v4.36.0) with offline sample fallback."
        ),
    )
    parser.add_argument(
        "--sample-path",
        type=Path,
        default=None,
        help="Optional override path to formal_papers_obstructions_sample.jsonl.",
    )
    sub = parser.add_subparsers(dest="command")

    p_stats = sub.add_parser("sample-stats", help="Inspect the bundled CC-BY-4.0 / CC0-1.0 sample across 5 strata.")
    p_stats.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_bkt = sub.add_parser("bucket", help="Compute deterministic 32-bit FNV-1a shard bucket for a paper slug.")
    p_bkt.add_argument("paper_slug", help="Paper slug (e.g. arxiv-2512.09374).")
    p_bkt.add_argument("--buckets", type=int, default=DEFAULT_ABS_BUCKETS, help="Number of shards (default: 4096).")
    p_bkt.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_spl = sub.add_parser("split", help="Run leak-free paper_slug-grouped stratified split on the sample.")
    p_spl.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed.")
    p_spl.add_argument("--ratios", default="0.6,0.2,0.2", help="Comma-separated train,calib,test ratios.")
    p_spl.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_fet = sub.add_parser("fetch", help="Fetch live Formal Papers shards or fall back to offline sample.")
    p_fet.add_argument("--slug", action="append", default=None, help="Paper slug(s) to fetch (repeatable).")
    p_fet.add_argument("--offline", action="store_true", help="Force offline bundled sample mode.")
    p_fet.add_argument("--purpose", default="train_commercial", choices=list(licenses.PURPOSES), help="License gate purpose.")
    p_fet.add_argument("--out", type=Path, default=None, help="Optional output JSONL file path.")
    p_fet.add_argument("--json", action="store_true", help="Emit JSON summary.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "sample-stats"

    if cmd == "sample-stats":
        recs = load_offline_sample(args.sample_path)
        stats = summarize_records(recs)
        if getattr(args, "json", False):
            print(json.dumps(stats, indent=2))
        else:
            print(
                f"Formal Papers Obstruction Sample ({stats['record_count']} records across "
                f"{stats['unique_paper_slugs']} unique paper_slugs)"
            )
            for tax, cnt in stats["obstruction_taxonomy_counts"].items():
                print(f"  {tax:42s}: {cnt}")
            print(f"  Licenses: {stats['source_license_counts']}")
        return 0

    if cmd == "bucket":
        h32 = fnv1a_32(args.paper_slug)
        b = h32 % args.buckets
        payload = {
            "paper_slug": args.paper_slug,
            "fnv1a_32": h32,
            "buckets": args.buckets,
            "bucket": b,
            "shard_url": f"{DEFAULT_BASE_URL}abs/a_{b}.json",
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"{args.paper_slug} -> fnv1a_32={h32} -> bucket={b} ({payload['shard_url']})")
        return 0

    if cmd == "split":
        parts = [float(x.strip()) for x in args.ratios.split(",")]
        if len(parts) != 3:
            print("--ratios must contain exactly 3 comma-separated positive floats", file=sys.stderr)
            return 1
        recs = load_offline_sample(args.sample_path)
        splits = split_by_paper_slug(recs, ratios=(parts[0], parts[1], parts[2]), seed=args.seed)
        report = {
            name: summarize_records(items)
            for name, items in splits.items()
        }
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for name, st in report.items():
                print(f"{name:5s}: {st['record_count']:2d} records ({st['unique_paper_slugs']:2d} unique slugs) | {st['obstruction_taxonomy_counts']}")
        return 0

    if cmd == "fetch":
        client = FormalPapersShardClient(sample_path=args.sample_path)
        recs, mode = client.fetch_obstructions_with_fallback(
            args.slug,
            offline=args.offline,
            purpose=args.purpose,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            lines = [json.dumps(r.model_dump(), ensure_ascii=False) for r in recs]
            args.out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        summary = {"mode": mode, **summarize_records(recs)}
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"[{mode}] Extracted {summary['record_count']} records across {summary['unique_paper_slugs']} papers.")
        return 0

    return 1


__all__ = [
    "DEFAULT_ABS_BUCKETS",
    "DEFAULT_BASE_URL",
    "DEFAULT_CATALOG_SHARDS",
    "DEFAULT_SAMPLE_PATH",
    "FNV1A_32_MASK",
    "FNV1A_32_OFFSET_BASIS",
    "FNV1A_32_PRIME",
    "OBSTRUCTION_TAXONOMIES",
    "SOURCE_LICENSE_TO_SPDX",
    "TAXONOMY_TO_STRATUM",
    "FormalPapersShardClient",
    "FormalizabilityObstructionRecord",
    "FormalizabilityStratum",
    "ObstructionTaxonomy",
    "build_arg_parser",
    "check_dual_license_gate",
    "classify_obstruction_taxonomy",
    "extract_obstructions_from_abs_entry",
    "fnv1a_32",
    "fnv1a_bucket",
    "load_offline_sample",
    "main",
    "normalize_formal_papers_license",
    "split_by_paper_slug",
    "summarize_records",
    "to_assayfold_record",
    "verify_zero_slug_leakage",
]


if __name__ == "__main__":
    sys.exit(main())
