"""License gate. Unknown or missing licenses are always blocked.

This is an engineering guard, not legal advice. Each source's license is checked by a
person and recorded with an evidence URL in sources/<id>.yaml.
"""

from __future__ import annotations

from functools import lru_cache

# SPDX id -> (redistribute, commercial, share_alike, attribution)
TABLE = {
    "CC0-1.0":      (True, True, False, False),
    "PDDL-1.0":     (True, True, False, False),
    "CC-BY-4.0":    (True, True, False, True),
    "CC-BY-3.0":    (True, True, False, True),
    "CC-BY-SA-3.0": (True, True, True, True),
    "CC-BY-SA-4.0": (True, True, True, True),
    "ODbL-1.0":     (True, True, True, True),
    "MIT":          (True, True, False, True),
    "Apache-2.0":   (True, True, False, True),
    "BSD-3-Clause": (True, True, False, True),
    "CC-BY-NC-4.0": (True, False, False, True),
    "CC-BY-NC-SA-4.0": (True, False, True, True),
    "LicenseRef-FineBio-NC": (False, False, False, True),
}

# "rag" means an index that may serve a commercial product, so non-commercial data is
# blocked there. "rag_research" allows it and returns a research-use-only note.
PURPOSES = ("train_commercial", "train_research", "rag", "rag_research", "redistribute_sample")
COMMERCIAL_PURPOSES = ("train_commercial", "rag")
_PURPOSES_SET = frozenset(PURPOSES)
_COMMERCIAL_SET = frozenset(COMMERCIAL_PURPOSES)
NC_RESEARCH_NOTE = "non-commercial: research use only"


def info(spdx: str) -> dict:
    """Return the license flags, or None values when the id is unknown."""
    if spdx not in TABLE:
        return {"known": False}
    r, c, sa, att = TABLE[spdx]
    return {"known": True, "redistribute": r, "commercial": c, "share_alike": sa,
            "attribution": att, "non_commercial": not c}


@lru_cache(maxsize=512)
def gate(spdx: str, purpose: str) -> tuple[bool, str]:
    """Is data under `spdx` allowed for `purpose`? Returns (ok, reason)."""
    if purpose not in _PURPOSES_SET:
        raise ValueError(f"unknown purpose {purpose!r}; use one of {PURPOSES}")
    if not spdx:
        return False, "missing license"
    i = info(spdx)
    if not i["known"]:
        return False, f"unknown license {spdx!r}"
    if purpose in _COMMERCIAL_SET and not i["commercial"]:
        return False, f"{spdx} does not allow commercial use (purpose {purpose})"
    if purpose == "redistribute_sample" and i["non_commercial"]:
        # NC data is never committed to this repo; it is fetched by script only.
        return False, f"{spdx} is non-commercial; not committed, fetch by script only"
    if purpose == "redistribute_sample" and not i["redistribute"]:
        return False, f"{spdx} does not allow redistribution"
    notes = []
    if i["share_alike"]:
        notes.append("share-alike: derived data keeps the same license")
    if i["non_commercial"]:
        notes.append(NC_RESEARCH_NOTE)
    return True, "; ".join(notes) or "ok"


EVAL_ONLY_TAG = "eval_only"
NON_COMMERCIAL_TAG = "non_commercial"

_SOURCES = None


def source_table() -> dict:
    """source_id -> Source from sources/*.yaml, loaded once."""
    global _SOURCES
    if _SOURCES is None:
        from .catalog import load_sources
        _SOURCES = {s.id: s for s in load_sources()}
    return _SOURCES


def _check_source_and_flags(
    src_map: dict,
    source_id: str,
    rec_license: str,
    has_nc_tag: bool,
    has_eval_tag: bool,
    purpose: str,
    allow_eval_in_rag: bool,
) -> tuple[bool, str]:
    src = src_map.get(source_id)
    if src is None:
        return False, f"unknown source_id {source_id!r} (no sources/<id>.yaml)"
    if rec_license != src.license:
        return False, f"record license {rec_license!r} differs from source license {src.license!r}"
    if purpose in _COMMERCIAL_SET and (not src.commercial_use_ok or has_nc_tag):
        return False, f"non-commercial source or record; blocked for {purpose}"
    if purpose == "redistribute_sample" and not src.redistribution_ok:
        return False, "source does not allow redistribution"
    if has_eval_tag:
        if purpose.startswith("train") or purpose == "redistribute_sample":
            return False, "benchmark item (eval_only): keep out of training corpora and committed samples"
        if purpose in ("rag", "rag_research") and not allow_eval_in_rag:
            return False, "benchmark item (eval_only): blocked for RAG exports unless --allow-eval-in-rag is set"
    return gate(rec_license, purpose)


# Source table the memo below was filled from; a reassigned `_SOURCES` invalidates it.
_CACHED_TABLE = None


@lru_cache(maxsize=4096)
def _allowed_fields_cached(
    source_id: str,
    rec_license: str,
    has_nc_tag: bool,
    has_eval_tag: bool,
    purpose: str,
    allow_eval_in_rag: bool,
) -> tuple[bool, str]:
    return _check_source_and_flags(
        _CACHED_TABLE, source_id, rec_license, has_nc_tag, has_eval_tag, purpose, allow_eval_in_rag
    )


def allowed_fields(
    source_id: str,
    rec_license: str,
    has_nc_tag: bool,
    has_eval_tag: bool,
    purpose: str,
    allow_eval_in_rag: bool = False,
) -> tuple[bool, str]:
    """Memoized license + eval/NC tag check against the default catalog source table."""
    global _CACHED_TABLE
    table = source_table()
    if table is not _CACHED_TABLE:
        _allowed_fields_cached.cache_clear()
        _CACHED_TABLE = table
    return _allowed_fields_cached(
        source_id, rec_license, has_nc_tag, has_eval_tag, purpose, allow_eval_in_rag
    )


def allowed(
    record,
    purpose: str,
    sources: dict | None = None,
    allow_eval_in_rag: bool = False,
) -> tuple[bool, str]:
    """License gate checked against sources/<id>.yaml, plus the benchmark rule.

    The record's own license string is not trusted: its source_id must be known and its
    license must equal the source's license. Eval-only records never enter training or
    committed samples, and are blocked for RAG exports unless `allow_eval_in_rag=True`.
    """
    tags = record.tags
    has_nc = NON_COMMERCIAL_TAG in tags if tags else False
    has_eval = EVAL_ONLY_TAG in tags if tags else False
    if sources is None and _SOURCES is not None:
        return allowed_fields(
            record.source_id, record.license, has_nc, has_eval, purpose, allow_eval_in_rag
        )
    if sources is None:
        source_table()
        return allowed_fields(
            record.source_id, record.license, has_nc, has_eval, purpose, allow_eval_in_rag
        )
    return _check_source_and_flags(
        sources, record.source_id, record.license, has_nc, has_eval, purpose, allow_eval_in_rag
    )
