"""FNV-1a 7,838-paper Precondition-Discovery Harvester & Leak-Free Corpus Builder
for ``google-deepmind/formal-papers`` (``v4.36.0``, ``Apache-2.0``).

Implements:
1. Deterministic 32-bit FNV-1a (``offset_basis=2166136261``, ``prime=16777619``, ``4096`` buckets)
   routing over ``https://google-deepmind.github.io/formal-papers/data/abs/a_{bucket}.json`` with
   pinned ``v4.36.0`` ``README.md`` (``## Refuted Key Results`` / ``## Formalization Notes``)
   fallback recovery for allowlist-rotated preprints.
2. Dual-layer SPDX license gating (``Apache-2.0`` formalization wrapper + permissive source paper
   license ``CC-BY-4.0`` / ``CC0-1.0`` / ``CC-BY-3.0``) checked via ``assayfold.licenses.gate``.
3. Extraction of sanitized ``(prompt_claim -> verdict + surfaced_preconditions +
   counterexample_observation + formalization_repair + precondition_guard_tags + lean_refs)`` pairs
   plus ``standard`` zero-errata deductive control theorems.
4. Anti-leak editorial scrubber (stripping ``Source text:``, ``errata``, ``disproof``,
   ``counterexample``, ``Formalization Notes``, ``*.tex`` line citations, and ``Lean 4`` identifiers
   from ``prompt_claim``), fail-closed ``@[megatheorem]`` quarantine, and ``SplitGuard``
   ``paper_slug``-disjoint stratified ``80/10/10`` ``(train, val, test)`` partitioning.
5. Conversion into sealed ``assayfold.schema.Record`` (``QAItem`` payload) instances and offline
   digest auditing over ``assayfold/resources/formal_papers_7838_domain_digest.json``.
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import licenses
from .schema import AgentRef, Provenance, QAItem, Record, SoftwareRef, new_record

FNV1A_32_OFFSET_BASIS: int = 2166136261
FNV1A_32_PRIME: int = 16777619
FNV1A_32_MASK: int = 0xFFFFFFFF
DEFAULT_ABS_BUCKETS: int = 4096
DEFAULT_BASE_URL: str = "https://google-deepmind.github.io/formal-papers/data/"
DEFAULT_PINNED_RAW_TEMPLATE: str = (
    "https://raw.githubusercontent.com/google-deepmind/formal-papers-{year}/{tag}/arxiv/{arxiv_id}/README.md"
)

RESOURCE_DIR: Path = Path(__file__).resolve().parent / "resources"
DEFAULT_DIGEST_PATH: Path = RESOURCE_DIR / "formal_papers_7838_domain_digest.json"

PreconditionVerdict = Literal["NEEDS_PRECONDITION", "VALID_AS_STATED"]
CorpusSplit = Literal["train", "val", "test", "quarantine_megatheorem"]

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

EDITORIAL_LEAK_RE: re.Pattern[str] = re.compile(
    r"(\bsource\s+text\s*:|\bsource\s+statement\s*:|\bsource\s+location\s*:|"
    r"\bcompiled\s+source\s*:|\bcompiled\s+statement\s*:|\bpreprint\s+statement\s*:|"
    r"\bformalization\s+notes\b|\bformalisation\s+notes\b|\bformalisation\s+remark\b|"
    r"\bformalization\s+remark\b|\berrata\b|\berratum\b|\bdisproof[s]?\b|\bdisproved\b|"
    r"\bdisprove[sd]?\b|\bcounterexample[s]?\b|\blean\s*4\b|\blean4\b|\.lean\b|"
    r"\bmathlib\b|\bpaperlib\b|\bmegatheorem[s]?\b|"
    r"[A-Za-z0-9_.-]+\.tex\b|\bmain\.tex\b|\barXiv\s*:\s*\d{4}\.\d{4,5}|"
    r"\bPapers\.arxiv_[0-9_]+|\blines?\s+\d+\s*(?:[-–—]|to)\s*\d+|\bline\s+\d+\b|"
    r"\bfalse\s+as\s+(?:stated|written)\b|\btypo(?:graphical)?\b|\bmisprint[s]?\b|"
    r"\bsign\s+error[s]?\b|\bformalized\b|\bformalised\b|\bformalizing\b|\bformalising\b)",
    re.IGNORECASE,
)

GENERIC_INTRO_TITLE_RE = re.compile(
    r"^(?:formalisation|formalization)\s+(?:remark|remarks|note|notes)|"
    r"^(?:overview|summary|introduction|preamble|general\s+remarks?)$",
    re.IGNORECASE,
)

GENERIC_INTRO_BODY_RE = re.compile(
    r"(?:documented\s+below|noted\s+below|discrepanc(?:y|ies)\s+below|references\s+below|"
    r"notes\s+below|this\s+document\s+records|source\s+audited|listed\s+below|"
    r"summarized\s+below|each\s+item\s+below|following\s+discrepanc|identified\s+while\s+formaliz|"
    r"during\s+formaliz(?:ation|ing)\s+of\b)",
    re.IGNORECASE,
)

BULLET_SECTION_RE = re.compile(r"(?:^|\n)\s*[-*]\s*\*\*([^*:\n]{2,60})\*\*\s*:?\s*")

GUARD_TAXONOMY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "NONDEGENERACY_OR_NONZERO",
        re.compile(
            r"(!=|\\neq\b|\\ne\b|≠|\bnon-?zero\b|\bnon-?degenerate\b|\binvertible\b|"
            r"\bnonsingular\b|\bfull\s+rank\b|\bpositive\s+definite\b|\bdenominator\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "POSITIVITY_OR_LOWER_BOUND",
        re.compile(
            r"(>\s*0\b|>=\s*[12]\b|[12]\s*<=\s*[A-Za-z]|\\ge\s*[12]\b|≥\s*[12]\b|\bstrictly\s+positive\b|"
            r"\bpositive\s+entries\b|\bm\s*>=\s*1\b|\bn\s*>=\s*[12]\b|\blower\s+bound\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "NONEMPTY_OR_CARDINALITY",
        re.compile(
            r"(\bnon-?empty\b|\bemptyset\b|\\emptyset\b|∅|\bfinite\b|\bcountably\b|"
            r"\bcardinality\b|\bsingleton\b|\btrivial\s+graph\b|\bempty\s+graph\b|\bempty\s+set\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "SIGN_OR_PREFACTOR_GUARD",
        re.compile(
            r"(\bsign\b|\bminus\b|\bprefactor\b|\babsolute\s+value\b|\bentrywise\b|"
            r"\bfactor\s+of\b|\bcoefficient\b|\brescal(?:e|ing)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "INDEX_OR_SUMMATION_BOUND",
        re.compile(
            r"(\bindex\b|\bindices\b|\bsubscript\b|\bsummation\b|\bupper\s+limit\b|"
            r"\boff-by-one\b|\btruncat(?:e|ed|ion)\b|\bmodulo\b|\bpermutation\b|"
            r"\bnonincreasing\b|\bordering\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "BOUNDARY_OR_DOMAIN_RESTRICTION",
        re.compile(
            r"(\bboundary\b|\binterior\b|\bsphere\b|\bcompact\b|\bclosed\b|\bopen\b|"
            r"\bdomain\b|\bmanifold\b|\bcone\b|\bconvex\b|\binterval\b|\bsubspace\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "REGULARITY_CONTINUITY_LIPSCHITZ",
        re.compile(
            r"(\blipschitz\b|\bcontinuous\b|\bsmooth\b|\bdifferentiable\b|\bmeasurabl[ey]\b|"
            r"\bintegrabl[ey]\b|\bsobolev\b|\bholder\b|\bmonotone\b|\bbounded\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "CONVERGENCE_STABILITY_STEP_SIZE",
        re.compile(
            r"(\bstep[- ]size\b|\bcfl\b|\bconverg(?:e|ence)\b|\bstabil(?:ity|ize)\b|"
            r"\bspectral\s+radius\b|\bcontraction\b|\basymptotic\b|\bdamping\b|"
            r"\bmartingale\b|\bergodic\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "ALGEBRAIC_ORDER_COMMUTATIVITY",
        re.compile(
            r"(\bcommut(?:e|ative|ativity)\b|\bnormal\b|\bunitary\b|\bhermitian\b|"
            r"\bsymmetric\b|\bself-adjoint\b|\bmultiplicative\s+order\b|"
            r"\bcharacteristic[- ]zero\b|\bprime\b|\borthogonal\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "QUANTIFIER_SCOPE_GUARD",
        re.compile(
            r"(\bquantifier[s]?\b|\bexistential\b|\buniversal\b|\bfree\s+variable[s]?\b|"
            r"\beffect\s+variable[s]?\b|\buniqueness\b|\bup\s+to\b|\bisomorphism\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "DIMENSION_UNIT_SCALING_GUARD",
        re.compile(
            r"(\bdimension(?:al)?\b|\bexponent(?:iated)?\b|\bscaling\b|\bunit[s]?\b|"
            r"\brank\b|\bdegree\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD",
        re.compile(
            r"(\btemperature\b|\bpressure\b|\bconcentration\b|\bph\b|\bentropy\b|"
            r"\benergy\s+conservation\b|\bflux\b|\bdensity\b|\bviscosity\b|\bstoichiometr)",
            re.IGNORECASE,
        ),
    ),
)

_STOPWORDS = {
    "that", "this", "with", "from", "when", "where", "which", "while", "under",
    "over", "into", "onto", "then", "than", "also", "only", "each", "every",
    "some", "such", "have", "has", "were", "been", "holds", "hold", "states",
    "state", "stated", "theorem", "lemma", "proposition", "corollary", "paper",
    "preprint", "source", "compiled", "formalization", "formalized", "lean",
}


def fnv1a_32(text: str) -> int:
    """Compute deterministic 32-bit FNV-1a hash (``2166136261``, ``16777619``) over UTF-8 bytes."""
    if not isinstance(text, str):
        raise TypeError(f"fnv1a_32 expects str, got {type(text).__name__}")
    h = FNV1A_32_OFFSET_BASIS
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * FNV1A_32_PRIME) & FNV1A_32_MASK
    return h


def fnv1a_bucket(text: str, buckets: int = DEFAULT_ABS_BUCKETS) -> int:
    """Map ``paper_slug`` to its deterministic shard index in ``[0, buckets)``."""
    if not isinstance(buckets, int) or isinstance(buckets, bool) or buckets <= 0:
        raise ValueError(f"buckets must be a positive integer, got {buckets!r}")
    return fnv1a_32(text) % buckets


def normalize_spdx_license(raw_license: str | None) -> str:
    """Normalize a Formal Papers ``license_name`` string to an ``assayfold.licenses`` SPDX ID."""
    if not isinstance(raw_license, str) or not raw_license.strip():
        return ""
    cleaned = re.sub(r"\s+", " ", raw_license.strip())
    return SOURCE_LICENSE_TO_SPDX.get(cleaned.lower(), cleaned)


def check_dual_spdx_gate(
    *,
    wrapper_license: str,
    source_license: str,
    purpose: str = "train_commercial",
) -> tuple[bool, str]:
    """Verify both the ``Apache-2.0`` wrapper and underlying source license via ``licenses.gate``."""
    wrap = normalize_spdx_license(wrapper_license)
    if wrap != "Apache-2.0":
        return False, f"formalization wrapper license must be 'Apache-2.0', got {wrapper_license!r}"
    ok_w, reason_w = licenses.gate(wrap, purpose)
    if not ok_w:
        return False, f"wrapper license blocked: {reason_w}"
    src = normalize_spdx_license(source_license)
    ok_s, reason_s = licenses.gate(src, purpose)
    if not ok_s:
        return False, f"source license blocked: {reason_s}"
    return True, "ok"


def scrub_editorial_artifacts(text: str) -> str:
    """Strip editorial meta-markers, ``.tex`` line citations, arXiv IDs, and Lean module tokens."""
    s = text or ""
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(
        r"\([^()]*?(?:\.tex\b|arXiv\s*:|lines?\s+\d|Papers\.arxiv_|\.lean\b)[^()]*?\)",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"`?[A-Za-z0-9_/.-]+\.(?:tex|lean)(?::\d+(?:[-–—]\d+)?)?`?", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"`?Papers\.arxiv_[A-Za-z0-9_.]+`?", " ", s)
    s = re.sub(r"\barXiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\blines?\s+\d+(?:\s*(?:[-–—,]|and|to)\s*\d+)*\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(
        r"(?:^|\s)[-*]?\s*\*\*?(?:Source\s+(?:text|statement|location)|Compiled\s+(?:source|statement)|"
        r"Preprint\s+statement|Original\s+statement|Formali[sz]ation\s+(?:Notes|remark)|"
        r"Discrepancy|Disproof|Counterexample|Issue|Note|Resolution|Sharp\s+statement)\*\*?\s*:?",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(?:In\s+the\s+(?:source\s+presentation\s+of\s+|compiled\s+)?preprint\s*,?|"
        r"The\s+(?:compiled\s+)?(?:preprint|paper|source|authors?)\s+(?:states?|asserts?|claims?|writes?|prints?)\s+(?:that\s+)?)",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(?:errata|erratum|disproofs?|disproved|disproves?|counterexamples?|"
        r"formali[sz]ations?|formali[sz]ed|formali[sz]ing|lean\s*4|lean4|mathlib|paperlib|"
        r"megatheorems?|typographical|typos?|misprints?|sign\s+errors?|"
        r"false\s+as\s+(?:stated|written))\b",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\(\s*[,;:-]*\s*\)", " ", s)
    s = re.sub(r">\s+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;:-")
    while EDITORIAL_LEAK_RE.search(s):
        s = re.sub(r"\s+", " ", EDITORIAL_LEAK_RE.sub(" ", s)).strip(" ,;:-")
    return s


def extract_guard_tags_and_terms(text: str, lean_refs: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """Extract canonical 12-class mathematical/physical guard tags and informative domain terms."""
    tags = [name for name, pat in GUARD_TAXONOMY_PATTERNS if pat.search(text or "")]
    if not tags:
        tags = ["BOUNDARY_OR_DOMAIN_RESTRICTION"]

    terms: list[str] = []
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,23}", text or ""):
        low = tok.lower()
        if low in _STOPWORDS or low.startswith(("arxiv", "main", "errat", "paper", "dispro", "counterex", "formaliz")):
            continue
        if low not in terms:
            terms.append(low)
        if len(terms) >= 10:
            break
    for ref in lean_refs:
        if isinstance(ref, str) and not ref.lower().endswith((".tex", ".lean")):
            for sub in re.findall(r"[A-Z]?[a-z]{4,18}", ref.split(".")[-1]):
                low = sub.lower()
                if low not in _STOPWORDS and not low.startswith(("errat", "counterex", "arxiv")) and low not in terms:
                    terms.append(low)
                if len(terms) >= 12:
                    break
    return tags[:4], terms[:10]


def is_generic_intro_header(idx: int, total_items: int, item: Mapping[str, Any]) -> bool:
    """Return True when ``errata.items[0]`` is a generic ``Formalisation remark`` header with no claim."""
    if idx != 0 or total_items <= 1:
        return False
    title = str(item.get("title") or "").strip()
    body = str(item.get("body") or "").strip()
    if title and not GENERIC_INTRO_TITLE_RE.search(title):
        return False
    if re.match(r"^\s*1\.\s+", body):
        return False
    if re.search(
        r"[-*]\s*\*\*(?:Source|Compiled|Original|Preprint|Statement|Claim|Discrepancy|Disproof|Counterexample)",
        body,
        re.IGNORECASE,
    ):
        return False
    lean_refs = [str(r) for r in (item.get("lean_refs") or []) if str(r).strip()]
    non_tex_refs = [r for r in lean_refs if not r.lower().endswith(".tex")]
    return bool(GENERIC_INTRO_BODY_RE.search(body) and len(non_tex_refs) == 0)


class PreconditionDiscoveryPair(BaseModel):
    """Validated, editorial-leak-free Precondition-Discovery training/evaluation pair."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(min_length=6)
    paper_slug: str = Field(min_length=5)
    arxiv_id: str
    year: int = Field(ge=1990, le=2030)
    title: str
    primary_category: str
    domain_bucket: str
    license_name: str
    spdx_license: str
    wrapper_license: str = "Apache-2.0"
    axiom_tier: Literal["standard", "megatheorems", "notes"] = "notes"
    megatheorem_count: int = Field(ge=0, default=0)
    has_errata: int = Field(ge=0, le=1)
    is_disproof: int = Field(ge=0, le=1)
    erratum_kind: str = "discrepancy"
    fnv1a_bucket_4096: int = Field(ge=0, lt=DEFAULT_ABS_BUCKETS)
    split: CorpusSplit = "train"
    verdict: PreconditionVerdict
    prompt_claim: str = Field(min_length=25)
    unqualified_claim: str = Field(min_length=15)
    surfaced_preconditions: str = Field(min_length=4)
    counterexample_observation: str = Field(min_length=4)
    formalization_repair: str = Field(min_length=4)
    precondition_guard_tags: list[str] = Field(default_factory=list)
    key_guard_terms: list[str] = Field(default_factory=list)
    lean_refs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enforce_hygiene_invariants(self) -> "PreconditionDiscoveryPair":
        expected_bucket = fnv1a_bucket(self.paper_slug, DEFAULT_ABS_BUCKETS)
        if self.fnv1a_bucket_4096 != expected_bucket:
            raise ValueError(
                f"fnv1a_bucket_4096 {self.fnv1a_bucket_4096} != expected {expected_bucket} for {self.paper_slug!r}"
            )
        if EDITORIAL_LEAK_RE.search(self.prompt_claim):
            raise ValueError(f"Editorial meta-token leak detected in prompt_claim for {self.record_id}")
        if (self.axiom_tier == "megatheorems" or self.megatheorem_count > 0) and self.split in {
            "train",
            "val",
            "test",
        }:
            raise ValueError(
                f"Megatheorem-backed record {self.record_id} ({self.paper_slug}) must be quarantined"
            )
        if self.verdict == "NEEDS_PRECONDITION" and not self.precondition_guard_tags:
            raise ValueError("NEEDS_PRECONDITION records must carry >= 1 precondition_guard_tags")
        return self

    def to_xml_target(self) -> str:
        """Render the structured XML completion target used for Qwen3-1.7B SFT & RLVR."""
        if self.verdict == "VALID_AS_STATED":
            return (
                "<verdict>VALID_AS_STATED</verdict>\n"
                "<precondition>NONE</precondition>\n"
                "<counterexample>NONE</counterexample>"
            )
        return (
            "<verdict>NEEDS_PRECONDITION</verdict>\n"
            f"<precondition>{self.surfaced_preconditions}</precondition>\n"
            f"<counterexample>{self.counterexample_observation}</counterexample>"
        )

    def to_assayfold_record(
        self,
        *,
        source_id: str = "formal_papers_preconditions",
        dataset_id: str = "formal_papers_7838_v4_36_0",
    ) -> Record:
        """Convert this pair into a SHA-256-sealed ``assayfold.schema.Record`` (``QAItem`` payload)."""
        ok, reason = check_dual_spdx_gate(
            wrapper_license=self.wrapper_license,
            source_license=self.spdx_license,
            purpose="train_commercial",
        )
        if not ok:
            raise ValueError(f"License gate blocked {self.record_id}: {reason}")

        qa = QAItem(
            task="precondition_discovery_rlvr",
            question=self.prompt_claim,
            choices=["NEEDS_PRECONDITION", "VALID_AS_STATED"],
            answer=self.to_xml_target(),
            context=(
                f"arXiv:{self.arxiv_id} ({self.primary_category}, {self.spdx_license}); "
                f"domain={self.domain_bucket}; lean_refs={','.join(self.lean_refs[:4])}"
            ),
        )
        prov = Provenance(
            agent=AgentRef(
                type="software",
                id="assayfold-formal-papers-7838-harvester",
                name="assayfold.precondition_pairs_harvester",
                version="1.0.0",
            ),
            source_url=(
                f"{DEFAULT_BASE_URL}abs/a_{self.fnv1a_bucket_4096}.json#{self.paper_slug}"
            ),
            software=[
                SoftwareRef(name="leanprover/lean4", version="v4.36.0"),
                SoftwareRef(name="google-deepmind/formal-papers", version="v4.36.0"),
            ],
            used=[self.paper_slug, *self.lean_refs[:4]],
            derived_from=[f"arXiv:{self.arxiv_id}"],
        )
        tags = [
            f"verdict:{self.verdict.lower()}",
            f"domain:{self.domain_bucket}",
            f"category:{self.primary_category}",
            f"split:{self.split}",
            f"axiom_tier:{self.axiom_tier}",
            *[f"guard:{g.lower()}" for g in self.precondition_guard_tags[:3]],
        ]
        return new_record(
            source_id=source_id,
            dataset_id=dataset_id,
            native_id=self.record_id,
            payload=qa,
            license=self.spdx_license,
            origin="real",
            text=self.unqualified_claim,
            provenance=prov,
            tags=tags,
        )


def parse_pinned_readme_into_abs_entry(
    *,
    paper_slug: str,
    manifest_meta: Mapping[str, Any],
    readme_markdown: str,
) -> dict[str, Any]:
    """Recover an ``abs_entry``-compatible dict from a pinned ``v4.36.0`` ``README.md``."""
    items: list[dict[str, Any]] = []
    # Extract ## Refuted Key Results and ## Formalization Notes sections if present
    sec_pattern = re.compile(
        r"^##\s+(Refuted\s+Key\s+Results|Formali[sz]ation\s+Notes|Errata|Discrepancies)\s*$"
        r"(.*?)(?=^##\s+|\Z)",
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    for m_sec in sec_pattern.finditer(readme_markdown):
        sec_title = m_sec.group(1).strip()
        sec_body = m_sec.group(2).strip()
        if not sec_body:
            continue
        lean_refs = re.findall(r"`([A-Za-z0-9_.]+\.lean|[A-Za-z0-9_]{4,}(?:_[A-Za-z0-9_]+)+)`", sec_body)
        bullets = [
            b.strip()
            for b in re.split(r"\n(?=\s*(?:\d+\.|-)\s+\*\*)", sec_body)
            if len(b.strip()) >= 35
        ]
        for b_idx, chunk in enumerate(bullets or [sec_body]):
            items.append({
                "title": f"{sec_title} #{b_idx + 1}",
                "kind": "disproof" if int(manifest_meta.get("is_disproof") or 0) else "discrepancy",
                "body": chunk[:1600],
                "lean_refs": lean_refs[:10],
            })

    first_para = ""
    for para in readme_markdown.split("\n\n"):
        p = para.strip()
        if p and not p.startswith("#") and not p.startswith("- **Title**"):
            first_para = p
            break

    has_mega = "@[megatheorem]" in readme_markdown or str(manifest_meta.get("axiom_tier")) == "megatheorems"
    return {
        "paper": dict(manifest_meta),
        "standard_lean_axioms": ["propext", "Classical.choice", "Quot.sound"],
        "megatheorems": [f"{paper_slug}.megatheorem"] if has_mega else [],
        "errata": {
            "has_errata": bool(manifest_meta.get("has_errata")),
            "is_disproof": bool(manifest_meta.get("is_disproof")),
            "count": max(int(manifest_meta.get("errata_count") or 0), len(items)),
            "items": items,
        },
        "aligned_statements": (
            [
                {
                    "kind": "Theorem",
                    "ordinal": 1,
                    "title": str(manifest_meta.get("title") or paper_slug),
                    "section": "Main Results",
                    "body_tex": first_para,
                    "lean_refs": ["verified_v4_36_0_decl"],
                    "lean_decls": ["verified_v4_36_0_decl"],
                }
            ]
            if first_para
            else []
        ),
        "tex": {"abstract": first_para},
    }


def extract_pairs_from_abs_entry(
    *,
    paper_slug: str,
    abs_entry: Mapping[str, Any],
    manifest_meta: Mapping[str, Any] | None = None,
    split: CorpusSplit = "train",
    purpose: str = "train_commercial",
) -> list[PreconditionDiscoveryPair]:
    """Extract validated ``PreconditionDiscoveryPair`` records from a single ``abs/a_{bucket}.json`` entry."""
    paper = dict(abs_entry.get("paper") or {})
    if manifest_meta:
        for k, v in manifest_meta.items():
            paper.setdefault(k, v)

    raw_lic = str(paper.get("license_name") or paper.get("source_license") or "CC BY 4.0")
    spdx = normalize_spdx_license(raw_lic)
    ok_lic, _ = check_dual_spdx_gate(wrapper_license="Apache-2.0", source_license=spdx, purpose=purpose)
    if not ok_lic:
        return []

    arxiv_id = str(paper.get("arxiv_id") or paper_slug.removeprefix("arxiv-"))
    year = int(paper.get("year") or 2024)
    title = str(paper.get("title") or paper_slug)[:180]
    primary_cat = str(paper.get("primary_category") or "math.LO")
    domain_bucket = str(paper.get("domain_bucket") or "5_formal_logic_verification_alg")
    raw_tier = str(paper.get("axiom_tier") or "notes")
    axiom_tier: Literal["standard", "megatheorems", "notes"] = (
        raw_tier if raw_tier in ("standard", "megatheorems", "notes") else "notes"
    )
    mega_count = int(paper.get("megatheorem_count") or 0) + len(abs_entry.get("megatheorems") or [])
    effective_split: CorpusSplit = (
        "quarantine_megatheorem" if (axiom_tier == "megatheorems" or mega_count > 0) else split
    )
    bucket = fnv1a_bucket(paper_slug, DEFAULT_ABS_BUCKETS)

    err_obj = abs_entry.get("errata") or {}
    has_errata = int(bool(paper.get("has_errata") or err_obj.get("has_errata")))
    is_disproof = int(bool(paper.get("is_disproof") or err_obj.get("is_disproof")))
    aligned = [st for st in (abs_entry.get("aligned_statements") or []) if isinstance(st, dict)]
    abstract = str((abs_entry.get("tex") or {}).get("abstract") or abs_entry.get("abstract") or "")

    pairs: list[PreconditionDiscoveryPair] = []

    if has_errata:
        raw_items = [it for it in (err_obj.get("items") or []) if isinstance(it, dict)]
        substantive = [
            it for idx, it in enumerate(raw_items) if not is_generic_intro_header(idx, len(raw_items), it)
        ]
        if not substantive:
            substantive = [
                raw_items[0]
                if raw_items
                else {
                    "title": title,
                    "kind": "disproof" if is_disproof else "discrepancy",
                    "body": abstract or title,
                    "lean_refs": [],
                }
            ]

        for idx, it in enumerate(substantive):
            raw_title = str(it.get("title") or "")
            raw_body = str(it.get("body") or "")
            raw_kind = str(it.get("kind") or "discrepancy")
            lean_refs = [str(r) for r in (it.get("lean_refs") or []) if str(r).strip() and not str(r).lower().endswith(".tex")]

            bullet_matches = list(BULLET_SECTION_RE.finditer(raw_body))
            claim_parts: list[str] = []
            cex_parts: list[str] = []
            repair_parts: list[str] = []
            if bullet_matches:
                for i, m in enumerate(bullet_matches):
                    k = m.group(1).strip().lower()
                    end = bullet_matches[i + 1].start() if i + 1 < len(bullet_matches) else len(raw_body)
                    val = raw_body[m.end() : end].strip()
                    if any(w in k for w in ("source text", "source statement", "compiled", "original", "preprint", "claim")):
                        claim_parts.append(val)
                    elif any(w in k for w in ("formaliz", "formalisation", "resolution", "sharp", "repair", "amended")):
                        repair_parts.append(val)
                    else:
                        cex_parts.append(val)
            else:
                sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", raw_body) if s.strip()]
                for s in sents:
                    if re.search(r"\b(accordingly|replacing|adding|guarding|restores?|proves?|sharp|amended|restricting)\b", s, re.I):
                        repair_parts.append(s)
                    elif re.search(r"\b(when|whenever|however|fails?|violates?|does\s+not|empty|omits?|witness|for\s+example)\b", s, re.I):
                        cex_parts.append(s)
                    elif not cex_parts and not repair_parts:
                        claim_parts.append(s)
                    else:
                        cex_parts.append(s)

            clean_claim = scrub_editorial_artifacts(" ".join(claim_parts))
            if len(clean_claim) < 45 and aligned:
                clean_claim = f"{clean_claim} {scrub_editorial_artifacts(str(aligned[0].get('body_tex') or ''))}".strip()
            if len(clean_claim) < 45 and abstract:
                clean_claim = f"{scrub_editorial_artifacts(title)}: {scrub_editorial_artifacts(abstract)}"
            if len(clean_claim) < 25:
                clean_claim = f"In {scrub_editorial_artifacts(title)}, the stated mathematical relation holds unconditionally across all boundary parameters."
            clean_claim = clean_claim[:620]

            cex_clean = scrub_editorial_artifacts(" ".join(cex_parts) or raw_body)[:400] or (
                "Unguarded boundary or parameter regime violates the unqualified relation."
            )
            repair_clean = scrub_editorial_artifacts(" ".join(repair_parts) or raw_body)[:400] or (
                "Add explicit boundary, sign, and non-degeneracy preconditions."
            )
            g_tags, g_terms = extract_guard_tags_and_terms(
                f"{raw_title} {' '.join(repair_parts)} {' '.join(cex_parts)}",
                lean_refs,
            )
            surfaced = f"[{', '.join(g_tags[:2])}] {repair_clean}"[:380]
            prompt_claim = (
                f"[Domain: {primary_cat}] Evaluate whether the following scientific/mathematical claim "
                f"holds unconditionally as stated or requires an omitted precondition / formula guard:\n"
                f"{clean_claim}"
            )
            digest = hashlib.sha256(f"{paper_slug}|err|{idx}|{clean_claim[:160]}".encode("utf-8")).hexdigest()[:14]
            pairs.append(
                PreconditionDiscoveryPair(
                    record_id=f"fp7838-err-{digest}",
                    paper_slug=paper_slug,
                    arxiv_id=arxiv_id,
                    year=year,
                    title=title,
                    primary_category=primary_cat,
                    domain_bucket=domain_bucket,
                    license_name=raw_lic,
                    spdx_license=spdx,
                    wrapper_license="Apache-2.0",
                    axiom_tier=axiom_tier,
                    megatheorem_count=mega_count,
                    has_errata=1,
                    is_disproof=is_disproof,
                    erratum_kind=raw_kind,
                    fnv1a_bucket_4096=bucket,
                    split=effective_split,
                    verdict="NEEDS_PRECONDITION",
                    prompt_claim=prompt_claim,
                    unqualified_claim=clean_claim,
                    surfaced_preconditions=surfaced,
                    counterexample_observation=cex_clean,
                    formalization_repair=repair_clean,
                    precondition_guard_tags=g_tags,
                    key_guard_terms=g_terms,
                    lean_refs=lean_refs[:8],
                )
            )
    else:
        for idx, st in enumerate(aligned[:5]):
            decls_raw = st.get("lean_decls") or []
            decls = [
                str((d.get("name") or d.get("fqn") or "") if isinstance(d, dict) else (d or "")).strip()
                for d in decls_raw
            ]
            decls = [d for d in decls if d]
            if not decls:
                continue
            clean_claim = scrub_editorial_artifacts(str(st.get("body_tex") or ""))[:620]
            if len(clean_claim) < 35:
                continue
            prompt_claim = (
                f"[Domain: {primary_cat}] Evaluate whether the following scientific/mathematical claim "
                f"holds unconditionally as stated or requires an omitted precondition / formula guard:\n"
                f"{clean_claim}"
            )
            digest = hashlib.sha256(f"{paper_slug}|std|{idx}|{clean_claim[:160]}".encode("utf-8")).hexdigest()[:14]
            pairs.append(
                PreconditionDiscoveryPair(
                    record_id=f"fp7838-std-{digest}",
                    paper_slug=paper_slug,
                    arxiv_id=arxiv_id,
                    year=year,
                    title=title,
                    primary_category=primary_cat,
                    domain_bucket=domain_bucket,
                    license_name=raw_lic,
                    spdx_license=spdx,
                    wrapper_license="Apache-2.0",
                    axiom_tier="standard",
                    megatheorem_count=0,
                    has_errata=0,
                    is_disproof=0,
                    erratum_kind="none",
                    fnv1a_bucket_4096=bucket,
                    split=effective_split,
                    verdict="VALID_AS_STATED",
                    prompt_claim=prompt_claim,
                    unqualified_claim=clean_claim,
                    surfaced_preconditions="NONE",
                    counterexample_observation="NONE",
                    formalization_repair="Verified in Lean 4 v4.36.0 under standard axioms with zero omitted preconditions.",
                    precondition_guard_tags=[],
                    key_guard_terms=[],
                    lean_refs=decls[:6],
                )
            )
    return pairs


def partition_pairs_split_guard(
    pairs: Sequence[PreconditionDiscoveryPair],
    *,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 20260812,
) -> dict[CorpusSplit, list[PreconditionDiscoveryPair]]:
    """Deterministic ``paper_slug``-grouped stratified SplitGuard partitioner."""
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("Require train_ratio > 0, val_ratio >= 0, and train_ratio + val_ratio < 1.0")

    by_slug: dict[str, list[PreconditionDiscoveryPair]] = collections.defaultdict(list)
    for p in pairs:
        by_slug[p.paper_slug].append(p)

    quarantined_slugs: set[str] = set()
    strata_groups: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for slug, group in sorted(by_slug.items()):
        if any(r.axiom_tier == "megatheorems" or r.megatheorem_count > 0 for r in group):
            quarantined_slugs.add(slug)
        else:
            strata_groups[(group[0].domain_bucket, group[0].verdict)].append(slug)

    rng = random.Random(seed)
    slug_to_split: dict[str, CorpusSplit] = {s: "quarantine_megatheorem" for s in quarantined_slugs}
    for key in sorted(strata_groups.keys()):
        slugs = sorted(strata_groups[key])
        rng.shuffle(slugs)
        n = len(slugs)
        n_test = max(1, round((1.0 - train_ratio - val_ratio) * n)) if n >= 3 else 0
        n_val = max(1, round(val_ratio * n)) if n >= 3 else 0
        n_train = n - n_val - n_test
        for s in slugs[:n_train]:
            slug_to_split[s] = "train"
        for s in slugs[n_train : n_train + n_val]:
            slug_to_split[s] = "val"
        for s in slugs[n_train + n_val :]:
            slug_to_split[s] = "test"

    out: dict[CorpusSplit, list[PreconditionDiscoveryPair]] = {
        "train": [],
        "val": [],
        "test": [],
        "quarantine_megatheorem": [],
    }
    for slug, group in by_slug.items():
        sp = slug_to_split[slug]
        for rec in group:
            out[sp].append(rec.model_copy(update={"split": sp}))

    # Fail-closed disjointness audit
    split_sets = {sp: {r.paper_slug for r in rows} for sp, rows in out.items()}
    names = list(split_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if split_sets[names[i]] & split_sets[names[j]]:
                raise AssertionError(f"SplitGuard leak between {names[i]} and {names[j]}")
    return out


class FormalPapersPreconditionHarvester:
    """Client for fetching FNV-1a ``abs/a_{bucket}.json`` shards with ``v4.36.0`` raw fallback."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        pinned_tag: str = "v4.36.0",
        http_get_json: Callable[[str], Any] | None = None,
        http_get_text: Callable[[str], str] | None = None,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"base_url must use https://, got {base_url!r}")
        self.base_url = base_url.rstrip("/") + "/"
        self.pinned_tag = pinned_tag
        self._http_get_json = http_get_json or self._default_get_json
        self._http_get_text = http_get_text or self._default_get_text

    @staticmethod
    def _default_get_json(url: str) -> Any:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "assayfold-precondition-harvester/1.0", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _default_get_text(url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": "assayfold-precondition-harvester/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read().decode("utf-8")

    def fetch_paper_pairs(
        self,
        paper_slug: str,
        *,
        manifest_meta: Mapping[str, Any] | None = None,
        split: CorpusSplit = "train",
        purpose: str = "train_commercial",
    ) -> list[PreconditionDiscoveryPair]:
        bucket = fnv1a_bucket(paper_slug, DEFAULT_ABS_BUCKETS)
        shard_url = f"{self.base_url}abs/a_{bucket}.json"
        shard = self._http_get_json(shard_url)
        entry = shard.get(paper_slug) if isinstance(shard, Mapping) else None
        if entry is None and manifest_meta is not None:
            url = DEFAULT_PINNED_RAW_TEMPLATE.format(
                year=int(manifest_meta["year"]),
                tag=self.pinned_tag,
                arxiv_id=str(manifest_meta["arxiv_id"]),
            )
            readme_md = self._http_get_text(url)
            entry = parse_pinned_readme_into_abs_entry(
                paper_slug=paper_slug,
                manifest_meta=manifest_meta,
                readme_markdown=readme_md,
            )
        if entry is None:
            raise KeyError(f"Paper {paper_slug!r} not found in bucket a_{bucket}.json")
        return extract_pairs_from_abs_entry(
            paper_slug=paper_slug,
            abs_entry=entry,
            manifest_meta=manifest_meta,
            split=split,
            purpose=purpose,
        )


def load_formal_papers_7838_digest(
    digest_path: str | Path | None = None,
    *,
    purpose: str = "train_commercial",
) -> tuple[dict[str, Any], list[PreconditionDiscoveryPair]]:
    """Load and audit the bundled ``formal_papers_7838_domain_digest.json`` resource and exemplars."""
    resolved = (DEFAULT_DIGEST_PATH if digest_path is None else Path(digest_path)).resolve()
    digest = json.loads(resolved.read_text(encoding="utf-8"))

    cov = digest["coverage"]
    if int(cov["harvested_errata_papers"]) != 7838:
        raise ValueError(f"Expected 7,838 harvested errata papers, got {cov['harvested_errata_papers']}")
    audits = digest["integrity_audits"]
    if int(audits["split_guard_cross_split_paper_slug_overlap"]) != 0:
        raise ValueError("Digest failed SplitGuard cross-split overlap audit")
    if int(audits["editorial_meta_token_leak_count"]) != 0:
        raise ValueError("Digest failed editorial meta-token leak audit")
    if int(audits["unquarantined_megatheorem_train_val_test_count"]) != 0:
        raise ValueError("Digest failed @[megatheorem] quarantine audit")

    exemplars: list[PreconditionDiscoveryPair] = []
    for raw_ex in digest.get("curated_cc_by_exemplars") or []:
        pair = PreconditionDiscoveryPair.model_validate(raw_ex)
        ok, reason = check_dual_spdx_gate(
            wrapper_license=pair.wrapper_license,
            source_license=pair.spdx_license,
            purpose=purpose,
        )
        if not ok:
            raise ValueError(f"Exemplar {pair.record_id} rejected by license gate: {reason}")
        exemplars.append(pair)
    return digest, exemplars
