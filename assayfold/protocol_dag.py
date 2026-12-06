"""Universal cross-dataset Protocol Step DAG compiler, LLM unstructured adapter, and formal verifier.

Compiles structured and unstructured protocol records across all protocol-bearing `assayfold`
corpora (`wlp`, `protocols_io_open`, `protocols_io`, `ord`, `uspto`, `uspto_lowe`, `rgd1`,
`bioprobench`, `finebio`, `chemotion_files`, `chemputer_xdl`, `sdl_aunp_logs`,
`sdl_thinfilm_logs`, `alab`, etc.) into canonical `autolab-protocol-dag/v1` directed acyclic
graphs (`ProtocolDAG`), backed by:
  1. Pluggable OpenAI / Gemini / Anthropic JSON-schema LLM adapter + deterministic discourse
     fallback (`LLMUnstructuredProtocolExtractor`) with a CEGAR verifier-guided repair loop.
  2. Deterministic hygiene/unit rules + formal mathematical DAG verification
     (`verify_assayfold_dag`): SPDX & `commercial_only` license gate, UCUM dimensional
     consistency, topological rank acyclicity certificate (`tau(u) < tau(v)`), Bernstein
     `RAW`/`WAR`/`WAW` hazard completeness & confluence, resource state invariants, and
     Bellman-Ford temporal difference-bound schedule feasibility.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import heapq
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable, Literal, Optional, Sequence
import urllib.error
import urllib.request

from pydantic import ConfigDict, Field

from . import licenses, units
from .canonical import canonical_json, canonical_sha256, sha256_hex
from .io import read_jsonl
from .schema import (
    Experiment,
    Observation,
    Protocol,
    ProtocolStep,
    QAItem,
    Quantity,
    Reaction,
    Record,
    Spectrum,
    Trajectory,
    _Model,
)


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved


PROTOCOL_DAG_SCHEMA_VERSION = "autolab-protocol-dag/v1"

EdgeKind = Literal["RAW", "WAR", "WAW", "DISCOURSE", "TEMPORAL", "CONTROL"]

PROTOCOL_BEARING_KINDS: frozenset[str] = frozenset(
    {"protocol", "protocol_step", "reaction", "experiment"}
)


# ---------- Exceptions ----------


class ProtocolDAGError(ValueError):
    """Base error raised during ProtocolDAG compilation or verification."""


class LicenseGateError(ProtocolDAGError):
    """Raised when SPDX or commercial/eval-only policy blocks a record or DAG."""


class VagueProtocolError(ProtocolDAGError):
    """Raised when unstructured text contains unquantified vague parameters."""


class DimensionalConsistencyError(ProtocolDAGError):
    """Raised when a quantity violates UCUM unit validity or slot dimensionality."""


class CEGARRepairExhaustedError(ProtocolDAGError):
    """Raised when CEGAR verifier-guided repair fails to converge within `max_repairs`."""


class UnsupportedNonProtocolRecordError(ProtocolDAGError):
    """Raised when compiling a non-protocol static record in strict mode."""


# ---------- Canonical `autolab-protocol-dag/v1` Models ----------


class ProtocolStepNode(_Model):
    """Single executable operation node inside a `ProtocolDAG`."""

    model_config = ConfigDict(extra="forbid")

    node_id: str
    index: int
    op: str
    text: str
    reads_resources: list[str] = Field(default_factory=list)
    writes_resources: list[str] = Field(default_factory=list)
    duration_s: float = 0.0
    quantities: dict[str, Quantity] = Field(default_factory=dict)
    resource_preconditions: dict[str, str] = Field(default_factory=dict)
    resource_effects: dict[str, str] = Field(default_factory=dict)
    source_record_id: Optional[str] = None
    topological_rank: int = 0


class DependencyEdge(_Model):
    """Directed causal, data-hazard, discourse, or temporal edge between two DAG nodes."""

    model_config = ConfigDict(extra="forbid")

    src: str
    dst: str
    kind: EdgeKind = "RAW"
    resource: Optional[str] = None
    min_lag_s: float = 0.0
    max_lag_s: Optional[float] = None


class ProtocolDAG(_Model):
    """Canonical `autolab-protocol-dag/v1` directed acyclic protocol execution graph."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = PROTOCOL_DAG_SCHEMA_VERSION
    dag_id: str
    source_id: str
    dataset_id: str
    root_record_id: str
    license: str
    origin: str = "real"
    title: str
    tags: list[str] = Field(default_factory=list)
    nodes: list[ProtocolStepNode]
    edges: list[DependencyEdge] = Field(default_factory=list)
    reads_resources: list[str] = Field(default_factory=list)
    writes_resources: list[str] = Field(default_factory=list)
    topological_order: list[str] = Field(default_factory=list)
    depth_layers: list[list[str]] = Field(default_factory=list)
    serial_duration_s: float = 0.0
    critical_path_s: float = 0.0
    parallelism_speedup: float = 1.0
    dag_sha256: str = ""

    def canonical_payload_dict(self) -> dict[str, Any]:
        """Return deterministic dictionary excluding `dag_sha256` for content hashing."""
        data = self.model_dump(mode="json")
        data.pop("dag_sha256", None)
        return data

    def compute_sha256(self) -> str:
        """Compute canonical SHA-256 digest over the DAG structure and parameters."""
        return canonical_sha256(self.canonical_payload_dict())

    def sealed(self) -> "ProtocolDAG":
        """Return a copy with `dag_sha256` computed and populated."""
        return self.model_copy(update={"dag_sha256": self.compute_sha256()})

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return self.model_dump(mode="json")

    def to_json(self, *, indent: Optional[int] = None) -> str:
        """Serialize to canonical or pretty-printed JSON."""
        if indent is None:
            return canonical_json(self.to_dict()).decode("utf-8")
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False)

    def to_mermaid(self) -> str:
        """Render the `ProtocolDAG` as a Mermaid `flowchart TD` diagram."""
        lines = ["flowchart TD"]
        for node in self.nodes:
            safe_label = (
                f"{node.node_id}: {node.op} ({round(node.duration_s, 2)}s)"
                .replace('"', "'")
                .replace("[", "(")
                .replace("]", ")")
            )
            lines.append(f'    {node.node_id}["{safe_label}"]')
        for edge in self.edges:
            lbl = edge.kind if not edge.resource else f"{edge.kind}:{edge.resource}"
            lbl = lbl.replace('"', "'")
            lines.append(f'    {edge.src} -->|"{lbl}"| {edge.dst}')
        return "\n".join(lines)

    def to_dot(self) -> str:
        """Render the `ProtocolDAG` in Graphviz DOT format."""
        lines = [f'digraph "{self.dag_id}" {{', "  rankdir=TB;"]
        for layer_idx, layer in enumerate(self.depth_layers):
            members = "; ".join(f'"{nid}"' for nid in layer)
            lines.append(f"  {{ rank=same; /* layer {layer_idx} */ {members} }}")
        for node in self.nodes:
            lbl = f"{node.node_id}\\n{node.op} ({round(node.duration_s, 2)}s)".replace('"', '\\"')
            lines.append(f'  "{node.node_id}" [label="{lbl}", shape=box];')
        for edge in self.edges:
            lbl = edge.kind if not edge.resource else f"{edge.kind}:{edge.resource}"
            lbl = lbl.replace('"', '\\"')
            lines.append(f'  "{edge.src}" -> "{edge.dst}" [label="{lbl}"];')
        lines.append("}")
        return "\n".join(lines)

    def transitive_reduction(self) -> "ProtocolDAG":
        """Return an equivalent `ProtocolDAG` with redundant transitive zero-lag edges pruned."""
        reduced_edges = _transitive_reduce_edges(self.nodes, self.edges)
        return _finalize_dag_topology(self.model_copy(update={"edges": reduced_edges}))


# ---------- UCUM & Slot Dimensionality Tables ----------

# Supplemental read-only UCUM codes for electrochemical/engineering logs (e.g. PR #14 corpora)
_EXTENDED_UCUM_DIMENSIONS: dict[str, str] = {
    "Ohm": "electrical_resistance",
    "mOhm": "electrical_resistance",
    "kOhm": "electrical_resistance",
    "V": "electric_potential",
    "mV": "electric_potential",
    "A": "electric_current",
    "mA": "electric_current",
    "uA": "electric_current",
    "mA/cm2": "current_density",
    "A/m2": "current_density",
    "rpm": "rotational_speed",
}

_SLOT_EXPECTED_DIMENSIONS: dict[str, frozenset[str]] = {
    "volume": frozenset({"volume"}),
    "mass": frozenset({"mass"}),
    "temperature": frozenset({"temperature"}),
    "time": frozenset({"time"}),
    "duration": frozenset({"time"}),
    "start_time": frozenset({"time"}),
    "end_time": frozenset({"time"}),
    "reaction_time": frozenset({"time"}),
    "speed_rcf": frozenset({"acceleration"}),
    "speed_rpm": frozenset({"rotational_speed"}),
    "speed": frozenset({"acceleration", "rotational_speed", "frequency"}),
    "concentration": frozenset({"molar_concentration", "mass_concentration", "dimensionless"}),
    "amount": frozenset({"amount", "mass", "volume"}),
    "molar_amount": frozenset({"amount"}),
    "pressure": frozenset({"pressure"}),
    "ph": frozenset({"ph", "dimensionless"}),
    "yield": frozenset({"dimensionless"}),
    "yield_percent": frozenset({"dimensionless"}),
    "frame_rate": frozenset({"frequency"}),
}

_NON_NEGATIVE_DIMENSIONS: frozenset[str] = frozenset(
    {
        "volume",
        "mass",
        "time",
        "amount",
        "molar_concentration",
        "mass_concentration",
        "acceleration",
        "rotational_speed",
        "pressure",
        "frequency",
        "length",
        "area",
        "catalytic_activity",
        "catalytic_concentration",
    }
)

# Shorthand unit and condition canonicalization rules
_SHORTHAND_TEMP_PATTERNS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (re.compile(r"\b(?:dry[\s-]*ice(?:\s*/\s*acetone)?)\b", re.IGNORECASE), -78.0, "dry-ice"),
    (
        re.compile(r"\b(?:ice[\s-]*bath|ice[\s-]*water(?:\s*bath)?|on\s+ice|ice[\s-]*cooled)\b", re.IGNORECASE),
        0.0,
        "ice-bath",
    ),
    (
        re.compile(
            r"(?<![-\w])(?:RT|r\.t\.|room\s+temp(?:erature)?|ambient\s+temp(?:erature)?)\b"
            r"(?!\s*[-/]\s*(?:PCR|qPCR|LAMP))",
            re.IGNORECASE,
        ),
        25.0,
        "RT",
    ),
    (re.compile(r"\b(?:boiling\s+water\s+bath)\b", re.IGNORECASE), 100.0, "boiling-water-bath"),
)

_SHORTHAND_TIME_PATTERNS: tuple[tuple[re.Pattern[str], float, str, str], ...] = (
    (re.compile(r"(?<![\w/])(?:overnight|O/N)\b", re.IGNORECASE), 16.0, "h", "overnight"),
)

# Vague quantity traps that MUST fail closed rather than hallucinate numbers
_VAGUE_QUANTITY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:add|dispense|pipet(?:te)?|transfer|aliquot|inject|charge)\s+"
            r"(?:some|a\s+(?:little(?:\s+bit)?|bit|splash|pinch|dash|drop\s+or\s+two|few\s+drops|handful|touch|smidge)|"
            r"an?\s+unspecified\s+amount\s+of|enough)\b",
            re.IGNORECASE,
        ),
        "vague_addition_quantity",
    ),
    (
        re.compile(
            r"\b(?:a\s+(?:splash|pinch|dash|smidge|tad|heap)\s+of)\b",
            re.IGNORECASE,
        ),
        "colloquial_unquantified_measure",
    ),
    (
        re.compile(
            r"\b(?:incubat\w*|stir\w*|heat\w*|centrifug\w*|spin\w*|vortex\w*|react\w*|boil\w*|shak\w*)\b[^.;]*"
            r"\b(?:for\s+a\s+(?:while|bit|moment|spell)|briefly(?:\s+until\s+ready)?|until\s+it\s+looks\s+done)\b",
            re.IGNORECASE,
        ),
        "vague_duration_parameter",
    ),
)

_REPEAT_WASH_RE = re.compile(
    r"^(?:"
    r"(?P<count1>\d+)\s*[x×]\s*wash(?:es)?(?:\s+(?P<target1>[a-zA-Z0-9_\-\s]+?))?"
    r"|"
    r"wash(?:ed|ing)?\s+(?:(?P<target2>[a-zA-Z0-9_\-\s]+?)\s+)?(?P<count2>\d+)\s*(?:[x×]|times?)"
    r")(?:\s+with\s+(?P<rest>.+))?$",
    re.IGNORECASE,
)

# Quantity extraction regexes for unstructured text
_SCALAR_RE = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_RANGE_VAL_RE = rf"(?P<v1>{_SCALAR_RE})(?:\s*(?:-|–|to)\s*(?P<v2>{_SCALAR_RE}))?"

_VOLUME_EXTRACT_RE = re.compile(
    rf"(?<![\w.])({_RANGE_VAL_RE})\s*(?P<u_vol>µL|μL|uL|µl|μl|ul|mL|ml|nL|nl|L|liters?|litres?|microliters?|milliliters?)\b"
)
_MASS_EXTRACT_RE = re.compile(
    rf"(?<![\w.])({_RANGE_VAL_RE})\s*(?P<u_mass>kg|mg|µg|μg|ug|grams?|milligrams?|micrograms?|g)\b(?!\s*(?:/|\bforce\b))"
)
_TEMP_EXTRACT_RE = re.compile(
    rf"(?<![\w.])(?P<tval>[-+]?\d+(?:\.\d+)?)\s*(?P<u_temp>°\s*C|º\s*C|deg\s*C|C\b|°\s*F|K\b|celsius|kelvin)",
    re.IGNORECASE,
)
_TIME_EXTRACT_RE = re.compile(
    rf"(?<![\w.])({_RANGE_VAL_RE})\s*(?P<u_time>days?|hrs?|hours?|mins?|minutes?|secs?|seconds?|ms|h|s)\b",
    re.IGNORECASE,
)
_SPEED_EXTRACT_RE = re.compile(
    rf"(?<![\w.])(?P<sval>(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)\s*(?P<u_spd>[x×]\s*g\b|xg\b|rcf\b|rpm\b)",
    re.IGNORECASE,
)
_CONC_EXTRACT_RE = re.compile(
    rf"(?<![\w.])(?P<cval>\d+(?:\.\d+)?)\s*(?P<u_conc>mM|uM|µM|μM|nM|M|mol/L|mmol/L|mg/mL|g/L|%)\b"
)
_MOLAR_EXTRACT_RE = re.compile(
    rf"(?<![\w.])(?P<mval>\d+(?:\.\d+)?|\.\d+)\s*(?P<u_mol>mmol|µmol|μmol|umol|nmol|moles?|mol)\b",
    re.IGNORECASE,
)
_MAX_LAG_EXTRACT_RE = re.compile(
    r"\b(?:within(?:\s+at\s+most)?|at\s+most|no\s+more\s+than|<=\s*)(?P<lag>\d+(?:\.\d+)?)\s*(?P<u_lag>s|sec|seconds?|min|minutes?)\b",
    re.IGNORECASE,
)

# Explicit vessel / tube / flask / plate mentions
_VESSEL_RE = re.compile(
    r"\b(?P<kind>tube|flask|vessel|plate|vial|column|reactor|well|beaker)[\s_-]*(?P<id>[A-Za-z0-9]+)\b",
    re.IGNORECASE,
)
_WELL_COORD_RE = re.compile(r"\b([A-H](?:1[0-2]|[1-9]))\b")

# Operation verb classification
_OP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("uncap", re.compile(r"\b(?:uncap\w*|open\s+(?:the\s+)?(?:cap|lid|tube|vial|flask))\b", re.IGNORECASE)),
    ("cap", re.compile(r"\b(?:recap\w*|cap\b|seal\w*|close\s+(?:the\s+)?(?:cap|lid|tube|vial|flask))\b", re.IGNORECASE)),
    ("resuspend", re.compile(r"\b(?:resuspend\w*|suspend\w*|dissolv\w*)\b", re.IGNORECASE)),
    ("centrifuge", re.compile(r"\b(?:centrifug\w*|microcentrifug\w*|spin\w*|(?<!the\s)(?<!cell\s)pellet(?:\s+cells|\s+bacteria|\s+down|ed|ing))\b", re.IGNORECASE)),
    ("vortex", re.compile(r"\b(?:vortex\w*)\b", re.IGNORECASE)),
    ("filter", re.compile(r"\b(?:filter\w*|filtrat\w*)\b", re.IGNORECASE)),
    ("wash", re.compile(r"\b(?:wash\w*|rins\w*)\b", re.IGNORECASE)),
    ("elute", re.compile(r"\b(?:elut\w*)\b", re.IGNORECASE)),
    ("quench", re.compile(r"\b(?:quench\w*)(?!\s+(?:buffer|reagent|solution))\b", re.IGNORECASE)),
    ("transfer", re.compile(r"\b(?:transfer\w*|cannula[\s-]*transfer\w*|decant\w*|pour\w*)\b", re.IGNORECASE)),
    ("discard", re.compile(r"\b(?:discard\w*|aspirate\s+off|remove\s+supernatant)\b", re.IGNORECASE)),
    ("add", re.compile(r"\b(?:add\w*|dispens\w*|pipet\w*|aliquot\w*|charge\w*|inject\w*|pass(?:ed)?)\b", re.IGNORECASE)),
    ("thermocycle", re.compile(r"\b(?:pcr|amplif\w*|thermocycl\w*|denatur\w*|anneal\w*)\b", re.IGNORECASE)),
    ("incubate", re.compile(r"\b(?:incubat\w*|equilibrat\w*)\b", re.IGNORECASE)),
    ("cool", re.compile(r"\b(?:cool\w*|chill\w*|ice[\s-]*cool\w*|freez\w*)\b", re.IGNORECASE)),
    ("heat", re.compile(r"\b(?:heat\w*|warm\w*|boil\w*|reflux\w*|autoclave\w*)\b", re.IGNORECASE)),
    ("stir", re.compile(r"\b(?:stir\w*|agit\w*|shak\w*|mix\w*)\b", re.IGNORECASE)),
    ("isolate", re.compile(r"\b(?:recrystallis\w*|recrystalliz\w*|evaporat\w*|concentrat\w*|dry|dried|isolat\w*|purif\w*)\b", re.IGNORECASE)),
    ("measure", re.compile(r"\b(?:measur\w*|record\w*|acquir\w*|quantif\w*|analyz\w*|analys\w*|read\b)\b", re.IGNORECASE)),
)


def _parse_float_token(tok: str) -> float:
    return float(tok.replace(",", "").strip())


def _canonical_slot_prefix(slot: str) -> str:
    """Strip trailing numeric disambiguators (`volume_2` -> `volume`) for dimension lookup."""
    base = re.sub(r"_\d+$", "", slot.strip().lower())
    return base


def _resolve_dimension(unit_str: str, *, allow_extended: bool = True) -> tuple[str, str]:
    """Return `(canonical_unit_code, physical_dimension)` or raise `DimensionalConsistencyError`."""
    try:
        code = units.to_code(unit_str, strict=True)
        dim = units.dimension_of(code, strict=True)
        if dim is None:
            raise DimensionalConsistencyError(f"Unit {unit_str!r} ({code!r}) lacks dimension mapping")
        return code, dim
    except units.UnitError as exc:
        if allow_extended and unit_str in _EXTENDED_UCUM_DIMENSIONS:
            return unit_str, _EXTENDED_UCUM_DIMENSIONS[unit_str]
        raise DimensionalConsistencyError(f"Invalid or unknown UCUM unit {unit_str!r}") from exc


def _quantity_to_seconds(q: Quantity) -> float:
    """Convert a time `Quantity` into seconds."""
    if q.value is None:
        return 0.0
    code = units.to_code(q.unit, strict=True)
    if code == "ns":
        return float(q.value) * 1e-9
    return float(units.convert(float(q.value), code, "s"))


def _default_duration_for_op(op: str) -> float:
    """Fallback physical duration (seconds) when a step specifies no explicit time quantity."""
    defaults = {
        "prepare_stock": 5.0,
        "uncap": 2.0,
        "cap": 2.0,
        "add": 5.0,
        "transfer": 8.0,
        "discard": 5.0,
        "resuspend": 15.0,
        "vortex": 10.0,
        "stir": 30.0,
        "centrifuge": 60.0,
        "incubate": 300.0,
        "cool": 60.0,
        "heat": 120.0,
        "thermocycle": 1800.0,
        "quench": 15.0,
        "filter": 45.0,
        "wash": 20.0,
        "elute": 30.0,
        "react": 300.0,
        "isolate": 120.0,
        "measure": 30.0,
    }
    return defaults.get(op, 10.0)


def extract_quantities_from_text(text: str) -> dict[str, Quantity]:
    """Deterministically extract and UCUM-canonicalize physical quantities from step prose."""
    out: dict[str, Quantity] = {}

    # 1. Shorthand temperatures ("RT", "ice-bath", "dry ice")
    for pat, deg_c, label in _SHORTHAND_TEMP_PATTERNS:
        if pat.search(text):
            out["temperature"] = Quantity(value=deg_c, unit="Cel", raw_unit_str=label)
            break

    # 2. Explicit temperatures (override shorthand if explicit numeric temp is also given)
    m_temp = _TEMP_EXTRACT_RE.search(text)
    if m_temp:
        tval = float(m_temp.group("tval"))
        ut = m_temp.group("u_temp").strip()
        if ut.upper().endswith("F"):
            tval = round((tval - 32.0) * 5.0 / 9.0, 4)
            out["temperature"] = Quantity(value=tval, unit="Cel", raw_unit_str=ut)
        elif ut.upper() == "K" or ut.lower() == "kelvin":
            out["temperature"] = Quantity(value=tval, unit="K", raw_unit_str=ut)
        else:
            out["temperature"] = Quantity(value=tval, unit="Cel", raw_unit_str=ut)

    # 3. Shorthand time ("overnight", "O/N")
    for pat, val, unit_code, label in _SHORTHAND_TIME_PATTERNS:
        if pat.search(text):
            out["time"] = Quantity(value=val, unit=unit_code, raw_unit_str=label)
            break

    # 4. Explicit time durations
    m_time = _TIME_EXTRACT_RE.search(text)
    if m_time:
        v1 = _parse_float_token(m_time.group("v1"))
        v2 = _parse_float_token(m_time.group("v2")) if m_time.group("v2") else v1
        val = 0.5 * (v1 + v2)
        raw_u = m_time.group("u_time")
        u_map = {
            "s": "s",
            "sec": "s",
            "secs": "s",
            "second": "s",
            "seconds": "s",
            "ms": "ms",
            "min": "min",
            "mins": "min",
            "minute": "min",
            "minutes": "min",
            "h": "h",
            "hr": "h",
            "hrs": "h",
            "hour": "h",
            "hours": "h",
            "day": "d",
            "days": "d",
        }
        code = u_map.get(raw_u.lower(), "s")
        out["time"] = Quantity(value=val, unit=code, raw_unit_str=raw_u)

    # 5. Volumes (may have multiple in one sentence)
    for idx, m_vol in enumerate(_VOLUME_EXTRACT_RE.finditer(text)):
        v1 = _parse_float_token(m_vol.group("v1"))
        v2 = _parse_float_token(m_vol.group("v2")) if m_vol.group("v2") else v1
        val = 0.5 * (v1 + v2)
        raw_u = m_vol.group("u_vol")
        low_u = raw_u.lower().rstrip("s")
        if low_u in ("ul", "µl", "μl", "microliter"):
            code = "uL"
        elif low_u in ("ml", "milliliter"):
            code = "mL"
        elif low_u in ("nl", "nanoliter"):
            code = "nL"
        else:
            code = "L"
        key = "volume" if idx == 0 else f"volume_{idx + 1}"
        out[key] = Quantity(value=val, unit=code, raw_unit_str=raw_u)

    # 6. Speed (RCF x g or RPM) — extract before mass so `11,000 x g` is never misread as grams
    m_spd = _SPEED_EXTRACT_RE.search(text)
    if m_spd:
        sval = _parse_float_token(m_spd.group("sval"))
        raw_u = m_spd.group("u_spd")
        if "rpm" in raw_u.lower():
            out["speed_rpm"] = Quantity(value=sval, unit="{rpm}", raw_unit_str=raw_u)
        else:
            out["speed_rcf"] = Quantity(value=sval, unit="{g-force}", raw_unit_str=raw_u)

    # 7. Mass (exclude matches overlapping `x g` RCF spans)
    spd_span = m_spd.span() if m_spd else (-1, -1)
    for idx, m_mass in enumerate(_MASS_EXTRACT_RE.finditer(text)):
        if m_mass.start() >= spd_span[0] and m_mass.end() <= spd_span[1]:
            continue
        prefix = text[max(0, m_mass.start() - 4) : m_mass.start()]
        if re.search(r"[x×]\s*$", prefix):
            continue
        v1 = _parse_float_token(m_mass.group("v1"))
        v2 = _parse_float_token(m_mass.group("v2")) if m_mass.group("v2") else v1
        val = 0.5 * (v1 + v2)
        raw_u = m_mass.group("u_mass")
        code = units.to_code(raw_u.rstrip("s") if raw_u.lower().endswith("grams") else raw_u)
        key = "mass" if "mass" not in out else f"mass_{idx + 1}"
        out[key] = Quantity(value=val, unit=code, raw_unit_str=raw_u)

    # 8. Concentration
    m_conc = _CONC_EXTRACT_RE.search(text)
    if m_conc:
        cval = float(m_conc.group("cval"))
        raw_u = m_conc.group("u_conc")
        code = units.to_code(raw_u)
        out["concentration"] = Quantity(value=cval, unit=code, raw_unit_str=raw_u)

    # 9. Molar amount
    m_mol = _MOLAR_EXTRACT_RE.search(text)
    if m_mol:
        mval = float(m_mol.group("mval"))
        raw_u = m_mol.group("u_mol")
        low_u = raw_u.lower()
        if low_u in ("mole", "moles", "mol"):
            code = "mol"
        elif low_u == "mmol":
            code = "mmol"
        else:
            code = "mmol"
            if low_u in ("umol", "µmol", "μmol"):
                mval = mval * 1e-3
            elif low_u == "nmol":
                mval = mval * 1e-6
        out["molar_amount"] = Quantity(value=mval, unit=code, raw_unit_str=raw_u)

    return out


def classify_step_op(text: str, explicit_action: Optional[str] = None) -> str:
    """Map an explicit connector action or raw step clause to a canonical step verb."""
    if explicit_action:
        act = explicit_action.strip().lower()
        if act not in ("start", "step", "perform", "use", "carry", "do", ""):
            for canon, pat in _OP_PATTERNS:
                if pat.search(act):
                    return canon
            return re.sub(r"[^a-z0-9_]+", "_", act).strip("_") or "step"
    for canon, pat in _OP_PATTERNS:
        if pat.search(text):
            return canon
    return "step"


def detect_vague_quantities(text: str) -> list[str]:
    """Return all vague/unquantified parameter violations detected in `text`."""
    hits: list[str] = []
    for pat, code in _VAGUE_QUANTITY_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(f"{code}: {m.group(0)!r}")
    return hits


# ---------- Graph Topology, SSA Bernstein Hazards, and Transitive Reduction ----------


def _slug_resource(prefix: str, raw_name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw_name.strip().lower()).strip("_")
    return f"{prefix}:{cleaned or 'default'}"


def _build_bernstein_hazard_edges(
    nodes: Sequence[ProtocolStepNode],
    explicit_edges: Sequence[DependencyEdge] = (),
) -> list[DependencyEdge]:
    """Construct complete `RAW`, `WAR`, and `WAW` hazard edges in node sequence order.

    Given `nodes` already ordered in causal execution sequence (after retroactive discourse
    reordering) plus any `explicit_edges`, tracks the latest writer and active readers since
    the latest write for every shared resource `r`:
      - Reader of `r` depends on `last_writer[r]` (`RAW`).
      - Writer of `r` depends on all `active_readers[r]` (`WAR`) if non-empty, otherwise on
        `last_writer[r]` (`WAW`).
    """
    edge_map: dict[tuple[str, str], DependencyEdge] = {}
    for e in explicit_edges:
        if e.src != e.dst:
            edge_map[(e.src, e.dst)] = e

    last_writer: dict[str, str] = {}
    active_readers: dict[str, list[str]] = defaultdict(list)

    for node in nodes:
        nid = node.node_id
        reads = set(node.reads_resources)
        writes = set(node.writes_resources)

        # 1. RAW hazards on read resources
        for res in sorted(reads):
            lw = last_writer.get(res)
            if lw is not None and lw != nid and (lw, nid) not in edge_map:
                edge_map[(lw, nid)] = DependencyEdge(src=lw, dst=nid, kind="RAW", resource=res)

        # 2. WAR / WAW hazards on written resources
        for res in sorted(writes):
            readers = [r for r in active_readers.get(res, []) if r != nid]
            if readers:
                for r_nid in readers:
                    if (r_nid, nid) not in edge_map:
                        edge_map[(r_nid, nid)] = DependencyEdge(
                            src=r_nid, dst=nid, kind="WAR", resource=res
                        )
            else:
                lw = last_writer.get(res)
                if lw is not None and lw != nid and (lw, nid) not in edge_map:
                    edge_map[(lw, nid)] = DependencyEdge(
                        src=lw, dst=nid, kind="WAW", resource=res
                    )

        # 3. Update SSA resource state
        for res in sorted(reads - writes):
            if nid not in active_readers[res]:
                active_readers[res].append(nid)
        for res in sorted(writes):
            last_writer[res] = nid
            active_readers[res] = []

    return list(edge_map.values())


def _compute_reachability(
    node_ids: Sequence[str], edges: Sequence[DependencyEdge]
) -> dict[str, set[str]]:
    """Compute transitive reachability sets `reach[u] = {v | u ->+ v}` on a DAG."""
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    for e in edges:
        if e.src in adj and e.dst in adj:
            adj[e.src].append(e.dst)

    reach: dict[str, set[str]] = {}
    for nid in node_ids:
        visited: set[str] = set()
        stack = list(adj[nid])
        while stack:
            cur = stack.pop()
            if cur not in visited:
                visited.add(cur)
                stack.extend(adj.get(cur, ()))
        reach[nid] = visited
    return reach


def _transitive_reduce_edges(
    nodes: Sequence[ProtocolStepNode], edges: Sequence[DependencyEdge]
) -> list[DependencyEdge]:
    """Remove edge `(u, v)` iff `v` is reachable from `u` via a path of length >= 2 and edge carries no lag."""
    node_ids = [n.node_id for n in nodes]
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    for e in edges:
        if e.src in adj and e.dst in adj:
            adj[e.src].append(e.dst)

    kept: list[DependencyEdge] = []
    for e in edges:
        if e.min_lag_s > 0.0 or e.max_lag_s is not None:
            kept.append(e)
            continue
        # Check if `e.dst` is reachable from any intermediate neighbor `w != e.dst` of `e.src`
        alt_reachable = False
        visited: set[str] = set()
        stack = [w for w in adj.get(e.src, ()) if w != e.dst]
        while stack:
            cur = stack.pop()
            if cur == e.dst:
                alt_reachable = True
                break
            if cur not in visited:
                visited.add(cur)
                stack.extend(adj.get(cur, ()))
        if not alt_reachable:
            kept.append(e)
    return kept


def _finalize_dag_topology(dag: ProtocolDAG) -> ProtocolDAG:
    """Compute deterministic topological order, ranks, depth layers, critical path, and SHA-256."""
    node_by_id = {n.node_id: n for n in dag.nodes}
    index_by_id = {n.node_id: idx for idx, n in enumerate(dag.nodes)}
    in_deg: dict[str, int] = {n.node_id: 0 for n in dag.nodes}
    adj: dict[str, list[DependencyEdge]] = {n.node_id: [] for n in dag.nodes}
    preds: dict[str, list[DependencyEdge]] = {n.node_id: [] for n in dag.nodes}

    sorted_edges = sorted(
        dag.edges,
        key=lambda e: (index_by_id.get(e.src, 0), index_by_id.get(e.dst, 0), e.kind, e.resource or ""),
    )
    for e in sorted_edges:
        if e.src in adj and e.dst in in_deg:
            adj[e.src].append(e)
            preds[e.dst].append(e)
            in_deg[e.dst] += 1

    # Deterministic lexicographic Kahn topological sort (ordered by `(node.index, node.node_id)`)
    heap: list[tuple[int, str]] = [
        (node_by_id[nid].index, nid) for nid, deg in in_deg.items() if deg == 0
    ]
    heapq.heapify(heap)

    topo_order: list[str] = []
    deg_work = dict(in_deg)
    while heap:
        _, u = heapq.heappop(heap)
        topo_order.append(u)
        for e in adj[u]:
            deg_work[e.dst] -= 1
            if deg_work[e.dst] == 0:
                heapq.heappush(heap, (node_by_id[e.dst].index, e.dst))

    if len(topo_order) == len(dag.nodes):
        # Acyclic: assign topological rank = position in topological order, plus ASAP depth layers
        rank_map = {nid: r for r, nid in enumerate(topo_order)}
        depth_map: dict[str, int] = {}
        earliest_finish: dict[str, float] = {}
        for nid in topo_order:
            inc = preds[nid]
            if not inc:
                depth_map[nid] = 0
                earliest_start = 0.0
            else:
                depth_map[nid] = max(depth_map[e.src] + 1 for e in inc)
                earliest_start = max(earliest_finish[e.src] + max(0.0, e.min_lag_s) for e in inc)
            earliest_finish[nid] = earliest_start + max(0.0, float(node_by_id[nid].duration_s))

        max_depth = max(depth_map.values(), default=-1)
        layers: list[list[str]] = [[] for _ in range(max_depth + 1)]
        for nid in topo_order:
            layers[depth_map[nid]].append(nid)
        crit_s = round(max(earliest_finish.values(), default=0.0), 6)
    else:
        # Graph contains a cycle: keep existing order/ranks so `verify_assayfold_dag` catches it cleanly
        topo_order = [n.node_id for n in dag.nodes]
        rank_map = {n.node_id: n.topological_rank for n in dag.nodes}
        layers = [[n.node_id for n in dag.nodes]] if dag.nodes else []
        crit_s = round(sum(max(0.0, float(n.duration_s)) for n in dag.nodes), 6)

    updated_nodes = [
        n.model_copy(
            update={
                "reads_resources": sorted(set(n.reads_resources)),
                "writes_resources": sorted(set(n.writes_resources)),
                "topological_rank": rank_map[n.node_id],
            }
        )
        for n in dag.nodes
    ]
    all_reads = sorted({r for n in updated_nodes for r in n.reads_resources})
    all_writes = sorted({r for n in updated_nodes for r in n.writes_resources})
    serial_s = round(sum(max(0.0, float(n.duration_s)) for n in updated_nodes), 6)
    speedup = round(serial_s / crit_s, 6) if crit_s > 0.0 else 1.0

    assembled = dag.model_copy(
        update={
            "nodes": updated_nodes,
            "edges": sorted_edges,
            "reads_resources": all_reads,
            "writes_resources": all_writes,
            "topological_order": topo_order,
            "depth_layers": layers,
            "serial_duration_s": serial_s,
            "critical_path_s": crit_s,
            "parallelism_speedup": speedup,
        }
    )
    return assembled.sealed()


# ---------- Deterministic Rules + Formal Mathematical DAG Verifier ----------


@dataclass(frozen=True)
class DAGViolation:
    """Machine-readable deterministic rule or formal verification counterexample."""

    code: str
    message: str
    node_id: Optional[str] = None
    edge: Optional[tuple[str, str]] = None
    resource: Optional[str] = None


@dataclass(frozen=True)
class DAGVerificationResult:
    """Result returned by `verify_assayfold_dag`."""

    ok: bool
    violations: tuple[DAGViolation, ...] = ()
    license_note: str = "ok"
    topological_rank_witness: dict[str, int] = field(default_factory=dict)
    schedule_start_s: dict[str, float] = field(default_factory=dict)
    confluent_final_state: dict[str, str] = field(default_factory=dict)

    @property
    def violation_codes(self) -> list[str]:
        return [v.code for v in self.violations]


def _solve_bellman_ford_schedule(
    nodes: Sequence[ProtocolStepNode], edges: Sequence[DependencyEdge]
) -> tuple[bool, dict[str, float], Optional[str]]:
    """Solve difference-bound temporal constraints for node start timestamps `start_s[v] >= 0`.

    Constraints:
      1. `start_s[v] >= 0`  -> `0 - start_s[v] <= 0`
      2. `start_s[dst] >= start_s[src] + dur(src) + min_lag_s`
         -> `start_s[src] - start_s[dst] <= -(dur(src) + min_lag_s)`
      3. If `max_lag_s is not None`:
         `start_s[dst] <= start_s[src] + dur(src) + max_lag_s`
         -> `start_s[dst] - start_s[src] <= dur(src) + max_lag_s`

    We rewrite in terms of `y[v] = -start_s[v] <= 0` so shortest-path relaxation from super-source
    with `y[v] = 0` finds the minimal non-negative `start_s[v] = -y[v]` when feasible!
    """
    dur = {n.node_id: max(0.0, float(n.duration_s)) for n in nodes}
    # Difference constraints of form `y[b] - y[a] <= weight`  <=>  `y[b] <= y[a] + weight`
    db_edges: list[tuple[str, str, float]] = []
    for e in edges:
        if e.src not in dur or e.dst not in dur:
            continue
        min_sep = dur[e.src] + float(e.min_lag_s)
        # start[dst] - start[src] >= min_sep  <=>  y[dst] - y[src] <= -min_sep
        db_edges.append((e.src, e.dst, -min_sep))
        if e.max_lag_s is not None:
            max_sep = dur[e.src] + float(e.max_lag_s)
            # start[dst] - start[src] <= max_sep  <=>  y[src] - y[dst] <= max_sep
            db_edges.append((e.dst, e.src, max_sep))

    # Also enforce `start[v] >= 0` <=> `y[v] <= 0` via initial `dist[v] = 0.0` and capping at 0.0
    dist: dict[str, float] = {n.node_id: 0.0 for n in nodes}
    n_vars = len(nodes)
    for _ in range(max(1, n_vars)):
        changed = False
        for u, v, w in db_edges:
            cand = dist[u] + w
            if cand < dist[v] - 1e-9:
                dist[v] = cand
                changed = True
        if not changed:
            break

    for u, v, w in db_edges:
        if dist[u] + w < dist[v] - 1e-7:
            return False, {}, f"Infeasible temporal lag cycle involving ({u}, {v})"

    schedule = {nid: round(max(0.0, -val), 6) for nid, val in dist.items()}
    return True, schedule, None


def _simulate_state_along_order(
    order: Sequence[str],
    node_by_id: dict[str, ProtocolStepNode],
) -> tuple[list[DAGViolation], dict[str, str]]:
    """Execute `resource_preconditions` and `resource_effects` along a topological order."""
    state: dict[str, str] = {}
    violations: list[DAGViolation] = []
    for nid in order:
        node = node_by_id[nid]
        for res_key, expected in sorted(node.resource_preconditions.items()):
            actual = state.get(res_key)
            if expected.startswith("!"):
                forbidden = expected[1:]
                if actual == forbidden:
                    violations.append(
                        DAGViolation(
                            code="RESOURCE_INVARIANT_VIOLATION",
                            message=(
                                f"Node {nid!r} ({node.op}) forbids {res_key}=={forbidden!r}, "
                                f"found {actual!r}"
                            ),
                            node_id=nid,
                            resource=res_key,
                        )
                    )
            elif actual != expected:
                violations.append(
                    DAGViolation(
                        code="RESOURCE_INVARIANT_VIOLATION",
                        message=(
                            f"Node {nid!r} ({node.op}) requires precondition "
                            f"{res_key}=={expected!r}, found {actual!r}"
                        ),
                        node_id=nid,
                        resource=res_key,
                    )
                )
        for res_key, new_val in sorted(node.resource_effects.items()):
            state[res_key] = new_val
    return violations, state


def _extremal_topological_orders(
    nodes: Sequence[ProtocolStepNode], edges: Sequence[DependencyEdge]
) -> tuple[list[str], list[str]]:
    """Return min-first and max-first Kahn topological linearizations to test confluence."""
    ids = [n.node_id for n in nodes]
    idx_of = {nid: i for i, nid in enumerate(ids)}
    in_deg_base = {nid: 0 for nid in ids}
    adj: dict[str, list[str]] = {nid: [] for nid in ids}
    for e in edges:
        if e.src in adj and e.dst in in_deg_base:
            adj[e.src].append(e.dst)
            in_deg_base[e.dst] += 1

    # Min-index order
    deg_min = dict(in_deg_base)
    h_min = [(idx_of[nid], nid) for nid, d in deg_min.items() if d == 0]
    heapq.heapify(h_min)
    order_min: list[str] = []
    while h_min:
        _, u = heapq.heappop(h_min)
        order_min.append(u)
        for v in adj[u]:
            deg_min[v] -= 1
            if deg_min[v] == 0:
                heapq.heappush(h_min, (idx_of[v], v))

    # Max-index order (reverses tie-breaking across all parallel wavefronts!)
    deg_max = dict(in_deg_base)
    h_max = [(-idx_of[nid], nid) for nid, d in deg_max.items() if d == 0]
    heapq.heapify(h_max)
    order_max: list[str] = []
    while h_max:
        _, u = heapq.heappop(h_max)
        order_max.append(u)
        for v in adj[u]:
            deg_max[v] -= 1
            if deg_max[v] == 0:
                heapq.heappush(h_max, (-idx_of[v], v))

    return order_min, order_max


def verify_assayfold_dag(
    dag: ProtocolDAG,
    *,
    commercial_only: bool = False,
    purpose: Optional[str] = None,
    allow_eval_only: bool = False,
    strict_vague_quantities: bool = True,
    allow_extended_ucum: bool = True,
    sources: Optional[dict[str, Any]] = None,
) -> DAGVerificationResult:
    """Formally verify an `assayfold` `ProtocolDAG` against license, unit, graph, and state rules.

    Enforces:
      1. SPDX license & `commercial_only` / `eval_only` / canary gate (`finebio` & `bioprobench`
         non-commercial corpora strictly blocked when `commercial_only=True`).
      2. Deterministic vague-quantity abstention & parameter hygiene.
      3. UCUM unit validity, slot dimensional consistency, and physical bounds (`K >= 0`, `vol >= 0`).
      4. Topological rank acyclicity certificate (`tau(src) < tau(dst)` for every edge).
      5. Bernstein `RAW` / `WAR` / `WAW` hazard completeness across all conflicting resource accesses.
      6. Resource state invariant safety and confluence across extremal topological linearizations,
         plus Bellman-Ford `[min_lag_s, max_lag_s]` temporal schedule feasibility.
    """
    violations: list[DAGViolation] = []
    effective_purpose = purpose or ("train_commercial" if commercial_only else "train_research")

    # 1. SPDX & commercial_only / eval_only / canary gate
    src_map = sources if sources is not None else licenses.source_table()
    has_nc_tag = licenses.NON_COMMERCIAL_TAG in dag.tags
    has_eval_tag = licenses.EVAL_ONLY_TAG in dag.tags
    has_canary = any(t.startswith("canary:") for t in dag.tags)

    if has_canary and not allow_eval_only:
        violations.append(
            DAGViolation(
                code="CANARY_LEAK_BLOCKED",
                message=f"DAG {dag.dag_id!r} carries evaluation canary tag and cannot enter training",
            )
        )

    if dag.source_id in src_map:
        src_obj = src_map[dag.source_id]
        if dag.license != src_obj.license:
            violations.append(
                DAGViolation(
                    code="LICENSE_MISMATCH",
                    message=(
                        f"DAG license {dag.license!r} disagrees with catalog source "
                        f"{dag.source_id!r} license {src_obj.license!r}"
                    ),
                )
            )
        if (commercial_only or effective_purpose in licenses.COMMERCIAL_PURPOSES) and (
            not src_obj.commercial_use_ok or has_nc_tag
        ):
            violations.append(
                DAGViolation(
                    code="LICENSE_BLOCKED",
                    message=(
                        f"Non-commercial source {dag.source_id!r} ({dag.license}) blocked under "
                        f"commercial_only={commercial_only} / purpose={effective_purpose!r}"
                    ),
                )
            )

    lic_ok, lic_reason = licenses.gate(dag.license, effective_purpose)
    if not lic_ok:
        violations.append(DAGViolation(code="LICENSE_BLOCKED", message=lic_reason))
    elif (commercial_only or effective_purpose in licenses.COMMERCIAL_PURPOSES) and has_nc_tag:
        violations.append(
            DAGViolation(
                code="LICENSE_BLOCKED",
                message=f"Tag 'non_commercial' blocked for purpose {effective_purpose!r}",
            )
        )

    if has_eval_tag and not allow_eval_only and (
        effective_purpose.startswith("train") or effective_purpose == "redistribute_sample"
    ):
        violations.append(
            DAGViolation(
                code="EVAL_ONLY_BLOCKED",
                message=f"Benchmark eval_only DAG {dag.dag_id!r} blocked for {effective_purpose!r}",
            )
        )

    # 2. Structural sanity & deterministic vague-quantity check
    if dag.schema_version != PROTOCOL_DAG_SCHEMA_VERSION:
        violations.append(
            DAGViolation(
                code="INVALID_SCHEMA_VERSION",
                message=f"Expected {PROTOCOL_DAG_SCHEMA_VERSION!r}, got {dag.schema_version!r}",
            )
        )
    if not dag.nodes:
        violations.append(DAGViolation(code="EMPTY_DAG", message="ProtocolDAG must contain >= 1 node"))
        return DAGVerificationResult(ok=False, violations=tuple(violations), license_note=lic_reason)

    node_by_id: dict[str, ProtocolStepNode] = {}
    for node in dag.nodes:
        if node.node_id in node_by_id:
            violations.append(
                DAGViolation(
                    code="DUPLICATE_NODE_ID",
                    message=f"Duplicate node_id {node.node_id!r}",
                    node_id=node.node_id,
                )
            )
        node_by_id[node.node_id] = node

        if not math.isfinite(node.duration_s) or node.duration_s < 0.0:
            violations.append(
                DAGViolation(
                    code="NEGATIVE_DURATION",
                    message=f"Node {node.node_id!r} has invalid duration_s={node.duration_s}",
                    node_id=node.node_id,
                )
            )

        if strict_vague_quantities:
            for vague_hit in detect_vague_quantities(node.text):
                violations.append(
                    DAGViolation(
                        code="VAGUE_QUANTITY",
                        message=f"Node {node.node_id!r} contains ambiguous parameter ({vague_hit})",
                        node_id=node.node_id,
                    )
                )

        # 3. UCUM dimensional consistency & physical domain bounds
        for slot, qty in node.quantities.items():
            try:
                canon_code, dim = _resolve_dimension(qty.unit, allow_extended=allow_extended_ucum)
            except DimensionalConsistencyError as exc:
                violations.append(
                    DAGViolation(
                        code="UCUM_INVALID_UNIT",
                        message=f"Node {node.node_id!r} slot {slot!r}: {exc}",
                        node_id=node.node_id,
                    )
                )
                continue

            if canon_code != qty.unit:
                violations.append(
                    DAGViolation(
                        code="UCUM_NON_CANONICAL_UNIT",
                        message=(
                            f"Node {node.node_id!r} slot {slot!r} uses uncanonicalized unit "
                            f"{qty.unit!r} (expected {canon_code!r})"
                        ),
                        node_id=node.node_id,
                    )
                )

            slot_base = _canonical_slot_prefix(slot)
            expected_dims = _SLOT_EXPECTED_DIMENSIONS.get(slot_base)
            if expected_dims is not None and dim not in expected_dims:
                violations.append(
                    DAGViolation(
                        code="UCUM_DIMENSION_MISMATCH",
                        message=(
                            f"Node {node.node_id!r} slot {slot!r} expects dimension in "
                            f"{sorted(expected_dims)}, got {dim!r} ({qty.unit!r})"
                        ),
                        node_id=node.node_id,
                    )
                )

            if qty.value is not None:
                if not math.isfinite(qty.value):
                    violations.append(
                        DAGViolation(
                            code="NON_FINITE_QUANTITY",
                            message=f"Node {node.node_id!r} slot {slot!r} has non-finite value",
                            node_id=node.node_id,
                        )
                    )
                elif dim == "temperature":
                    kelvin = qty.value + 273.15 if canon_code == "Cel" else qty.value
                    if kelvin < -1e-6:
                        violations.append(
                            DAGViolation(
                                code="PHYSICAL_BOUND_VIOLATION",
                                message=(
                                    f"Node {node.node_id!r} temperature {qty.value} {canon_code} "
                                    f"is below absolute zero (0 K)"
                                ),
                                node_id=node.node_id,
                            )
                        )
                elif dim in _NON_NEGATIVE_DIMENSIONS and qty.value < 0.0:
                    violations.append(
                        DAGViolation(
                            code="PHYSICAL_BOUND_VIOLATION",
                            message=(
                                f"Node {node.node_id!r} slot {slot!r} has negative physical "
                                f"magnitude {qty.value} {canon_code}"
                            ),
                            node_id=node.node_id,
                        )
                    )
                elif dim == "ph" and not (0.0 <= qty.value <= 14.0):
                    violations.append(
                        DAGViolation(
                            code="PHYSICAL_BOUND_VIOLATION",
                            message=f"Node {node.node_id!r} pH {qty.value} outside [0, 14]",
                            node_id=node.node_id,
                        )
                    )

    # 4. Edge endpoint validity + Topological Rank Acyclicity Witness (`tau(src) < tau(dst)`)
    rank_witness = {n.node_id: n.topological_rank for n in dag.nodes}
    acyclic = True
    for edge in dag.edges:
        if edge.src not in node_by_id or edge.dst not in node_by_id:
            violations.append(
                DAGViolation(
                    code="DANGLING_EDGE",
                    message=f"Edge ({edge.src!r} -> {edge.dst!r}) references missing node",
                    edge=(edge.src, edge.dst),
                )
            )
            acyclic = False
            continue
        if edge.min_lag_s < 0.0 or not math.isfinite(edge.min_lag_s):
            violations.append(
                DAGViolation(
                    code="INVALID_EDGE_LAG",
                    message=f"Edge ({edge.src} -> {edge.dst}) has invalid min_lag_s={edge.min_lag_s}",
                    edge=(edge.src, edge.dst),
                )
            )
        if edge.max_lag_s is not None and edge.max_lag_s < edge.min_lag_s:
            violations.append(
                DAGViolation(
                    code="INVALID_EDGE_LAG",
                    message=(
                        f"Edge ({edge.src} -> {edge.dst}) has max_lag_s={edge.max_lag_s} "
                        f"< min_lag_s={edge.min_lag_s}"
                    ),
                    edge=(edge.src, edge.dst),
                )
            )
        if rank_witness[edge.src] >= rank_witness[edge.dst]:
            acyclic = False
            violations.append(
                DAGViolation(
                    code="TOPOLOGICAL_RANK_VIOLATION",
                    message=(
                        f"Rank witness violated on edge ({edge.src} -> {edge.dst}): "
                        f"tau({edge.src})={rank_witness[edge.src]} >= "
                        f"tau({edge.dst})={rank_witness[edge.dst]}"
                    ),
                    edge=(edge.src, edge.dst),
                )
            )

    if set(dag.topological_order) != set(node_by_id) or len(dag.topological_order) != len(dag.nodes):
        acyclic = False
        violations.append(
            DAGViolation(
                code="INVALID_TOPOLOGICAL_ORDER",
                message="topological_order is not a bijection over DAG nodes",
            )
        )
    else:
        pos_in_topo = {nid: idx for idx, nid in enumerate(dag.topological_order)}
        for edge in dag.edges:
            if edge.src in pos_in_topo and edge.dst in pos_in_topo:
                if pos_in_topo[edge.src] >= pos_in_topo[edge.dst]:
                    acyclic = False
                    violations.append(
                        DAGViolation(
                            code="TOPOLOGICAL_ORDER_CYCLE",
                            message=f"Edge ({edge.src} -> {edge.dst}) violates topological_order",
                            edge=(edge.src, edge.dst),
                        )
                    )

    # 5. Bernstein RAW / WAR / WAW hazard completeness & state confluence (requires acyclicity)
    schedule_witness: dict[str, float] = {}
    confluent_state: dict[str, str] = {}
    if acyclic and len(node_by_id) == len(dag.nodes):
        node_ids = [n.node_id for n in dag.nodes]
        reach = _compute_reachability(node_ids, dag.edges)

        for i in range(len(dag.nodes)):
            u = dag.nodes[i]
            u_reads = set(u.reads_resources)
            u_writes = set(u.writes_resources)
            for j in range(i + 1, len(dag.nodes)):
                v = dag.nodes[j]
                if v.node_id in reach[u.node_id] or u.node_id in reach[v.node_id]:
                    continue
                v_reads = set(v.reads_resources)
                v_writes = set(v.writes_resources)
                waw = u_writes & v_writes
                raw_uv = u_writes & v_reads
                raw_vu = v_writes & u_reads
                conflicting = sorted(waw | raw_uv | raw_vu)
                for res in conflicting:
                    h_kind = "WAW" if res in waw else ("RAW" if res in raw_uv else "WAR")
                    violations.append(
                        DAGViolation(
                            code="BERNSTEIN_HAZARD_RACE",
                            message=(
                                f"Unscheduled concurrent {h_kind} hazard on resource {res!r} "
                                f"between causally incomparable nodes {u.node_id!r} and {v.node_id!r}"
                            ),
                            edge=(u.node_id, v.node_id),
                            resource=res,
                        )
                    )

        # 6a. Resource state preconditions & confluence across extremal topological orders
        order_min, order_max = _extremal_topological_orders(dag.nodes, dag.edges)
        v_min, state_min = _simulate_state_along_order(order_min, node_by_id)
        v_max, state_max = _simulate_state_along_order(order_max, node_by_id)
        seen_inv = {(v.code, v.node_id, v.resource) for v in v_min}
        violations.extend(v_min)
        for v in v_max:
            key = (v.code, v.node_id, v.resource)
            if key not in seen_inv:
                violations.append(v)
        if state_min != state_max:
            violations.append(
                DAGViolation(
                    code="NON_CONFLUENT_RESOURCE_STATE",
                    message=(
                        f"Final resource states diverge across topological orders: "
                        f"{state_min!r} vs {state_max!r}"
                    ),
                )
            )
        confluent_state = state_min

        # 6b. Bellman-Ford temporal difference-bound witness
        sched_ok, schedule_witness, sched_err = _solve_bellman_ford_schedule(dag.nodes, dag.edges)
        if not sched_ok:
            violations.append(
                DAGViolation(
                    code="TEMPORAL_DEADLINE_INFEASIBLE",
                    message=sched_err or "Infeasible temporal difference-bound constraints",
                )
            )

    # 7. Content SHA-256 integrity
    expected_sha = dag.compute_sha256()
    if dag.dag_sha256 != expected_sha:
        violations.append(
            DAGViolation(
                code="DAG_SHA256_MISMATCH",
                message=f"dag_sha256 {dag.dag_sha256!r} != canonical {expected_sha!r}",
            )
        )

    return DAGVerificationResult(
        ok=len(violations) == 0,
        violations=tuple(violations),
        license_note=lic_reason,
        topological_rank_witness=rank_witness,
        schedule_start_s=schedule_witness,
        confluent_final_state=confluent_state,
    )


# ---------- LLM Non-Standard Input Adapter + Deterministic Discourse Parser + CEGAR ----------


_LLM_DAG_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "vague_error": {"type": ["string", "null"]},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string"},
                    "op": {"type": "string"},
                    "text": {"type": "string"},
                    "reads_resources": {"type": "array", "items": {"type": "string"}},
                    "writes_resources": {"type": "array", "items": {"type": "string"}},
                    "duration_s": {"type": "number"},
                    "quantities": {"type": "object"},
                    "resource_preconditions": {"type": "object"},
                    "resource_effects": {"type": "object"},
                },
                "required": ["node_id", "op", "text", "reads_resources", "writes_resources"],
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "src": {"type": "string"},
                    "dst": {"type": "string"},
                    "kind": {"type": "string"},
                    "resource": {"type": ["string", "null"]},
                    "min_lag_s": {"type": "number"},
                    "max_lag_s": {"type": ["number", "null"]},
                },
                "required": ["src", "dst", "kind"],
            },
        },
    },
    "required": ["title", "steps", "edges"],
}


@dataclass
class ParsedDiscourseClause:
    """Intermediate clause extracted from messy protocol text prior to DAG assembly."""

    text: str
    parallel_with_previous: bool = False
    max_lag_after_prev_s: Optional[float] = None


def _split_retroactive_clause(sentence: str) -> list[str]:
    """Reorder retroactive temporal subordinate clauses into true causal execution order.

    Handles all four English temporal clause geometries:
      1. `Before X, Y` / `Prior to X, Y`  -> `[Y, X]`
      2. `After X, Y` / `Following X, Y` / `Once X, Y`  -> `[X, Y]`
      3. `X after Y` / `X following Y` / `X once Y`  -> `[Y, X]`
      4. `X before Y` / `X prior to Y`  -> `[X, Y]`
    """
    s = sentence.strip()
    if not s:
        return []

    # 1. Preposed "Before / Prior to X, Y" -> Y then X
    m = re.match(r"^(?:before|prior\s+to)\s+(?P<x>[^,]+),\s*(?P<y>.+)$", s, re.IGNORECASE)
    if m:
        return [m.group("y").strip(), m.group("x").strip()]

    # 2. Preposed "After / Following / Once X, Y" -> X then Y
    m = re.match(r"^(?:after|following|once)\s+(?P<x>[^,]+),\s*(?P<y>.+)$", s, re.IGNORECASE)
    if m:
        return [m.group("x").strip(), m.group("y").strip()]

    # 3. Postposed "X after / following / once Y" -> Y then X
    m = re.match(
        r"^(?P<x>.+?)\s+\b(?:after|following|once)\s+(?P<y>(?:incubat|centrifug|spin|pellet|chill|cool|heat|stir|mix|add|dispens|transfer|wash|equilibrat|prepar)\w*\b.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return [m.group("y").strip(), m.group("x").strip()]

    # 4. Postposed "X before / prior to Y" -> X then Y
    m = re.match(
        r"^(?P<x>.+?)\s+\b(?:before|prior\s+to)\s+(?P<y>(?:incubat|centrifug|spin|pellet|chill|cool|heat|stir|mix|add|dispens|transfer|wash|quench|filter|elut|pipet|aspirat)\w*\b.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        return [m.group("x").strip(), m.group("y").strip()]

    return [s]


def _segment_nonstandard_prose(text: str) -> list[ParsedDiscourseClause]:
    """Segment messy supplementary-methods prose into ordered/parallel atomic clauses."""
    raw_chunks = re.split(r"(?:\r?\n+|;\s+|\.(?=\s+[A-Z0-9]))", text.strip())
    clauses: list[ParsedDiscourseClause] = []

    for chunk in raw_chunks:
        c = chunk.strip().rstrip(".")
        if not c:
            continue

        parallel_flag = False
        if re.match(
            r"^(?:meanwhile|separately|in\s+parallel|simultaneously|at\s+the\s+same\s+time|"
            r"in\s+a\s+separate\s+(?:tube|flask|vessel|vial|plate))\b[,:\s]*",
            c,
            re.IGNORECASE,
        ):
            parallel_flag = True
            c = re.sub(
                r"^(?:meanwhile|separately|in\s+parallel|simultaneously|at\s+the\s+same\s+time)\b[,:\s]*",
                "",
                c,
                flags=re.IGNORECASE,
            ).strip()

        max_lag_s: Optional[float] = None
        m_lag = _MAX_LAG_EXTRACT_RE.search(c)
        if m_lag:
            lag_val = float(m_lag.group("lag"))
            u_lag = m_lag.group("u_lag").lower()
            max_lag_s = lag_val * 60.0 if u_lag.startswith("min") else lag_val

        # Handle inline `... while <doing parallel branch>`
        m_while = re.match(
            r"^(?P<a>.+?)\s+\bwhile\s+(?:simultaneously\s+|separately\s+)?(?P<b>(?:resuspend|transfer|prepar|incubat|chill|cool|heat|add|dispens)\w*\b.+)$",
            c,
            re.IGNORECASE,
        )
        if m_while:
            sub_parts = [
                (m_while.group("a").strip(), parallel_flag),
                (m_while.group("b").strip(), True),
            ]
        else:
            ordered = _split_retroactive_clause(c)
            sub_parts = [(part, parallel_flag if i == 0 else False) for i, part in enumerate(ordered)]

        for sub_text, is_par in sub_parts:
            # Split compound sequential `... , then ...` / `... and then ...`
            seq_pieces = re.split(r"(?:,\s*then\s+|\s+and\s+then\s+)", sub_text, flags=re.IGNORECASE)
            for p_idx, piece in enumerate(seq_pieces):
                piece = piece.strip()
                if not piece:
                    continue
                # Expand bounded `3x wash ...` / `wash 3 times ...` loops deterministically
                m_rep = _REPEAT_WASH_RE.match(piece)
                if m_rep:
                    cnt = int(m_rep.group("count1") or m_rep.group("count2") or "1")
                    cnt = max(1, min(cnt, 12))
                    target = (m_rep.group("target1") or m_rep.group("target2") or "").strip()
                    rest = (m_rep.group("rest") or "wash buffer").strip()
                    target_part = f" {target}" if target else ""
                    for k in range(1, cnt + 1):
                        clauses.append(
                            ParsedDiscourseClause(
                                text=f"Wash{target_part} (cycle {k}/{cnt}) with {rest}",
                                parallel_with_previous=(is_par if (p_idx == 0 and k == 1) else False),
                                max_lag_after_prev_s=max_lag_s if (p_idx == 0 and k == 1) else None,
                            )
                        )
                else:
                    clauses.append(
                        ParsedDiscourseClause(
                            text=piece,
                            parallel_with_previous=(is_par if p_idx == 0 else False),
                            max_lag_after_prev_s=max_lag_s if p_idx == 0 else None,
                        )
                    )
    return clauses


def _infer_clause_vessels(text: str, default_vessel: str) -> tuple[list[str], Optional[str]]:
    """Infer primary and transfer-destination vessel resources mentioned in a step clause."""
    found: list[str] = []
    for m in _VESSEL_RE.finditer(text):
        v = _slug_resource("vessel", f"{m.group('kind')}_{m.group('id')}")
        if v not in found:
            found.append(v)
    for m_well in _WELL_COORD_RE.finditer(text):
        w = _slug_resource("well", m_well.group(1))
        if w not in found:
            found.append(w)

    # Check directional `from X to/into Y` or `Combine X into Y` or `transfer ... to Y`
    m_into = re.search(
        r"\b(?:to|into)\s+(?P<kind>tube|flask|vessel|plate|vial|column|reactor|well)[\s_-]*(?P<id>[A-Za-z0-9]+)\b",
        text,
        re.IGNORECASE,
    )
    dst_vessel = (
        _slug_resource("vessel", f"{m_into.group('kind')}_{m_into.group('id')}") if m_into else None
    )
    if not found:
        return [default_vessel], dst_vessel
    return found, dst_vessel


class LLMUnstructuredProtocolExtractor:
    """Pluggable OpenAI/Gemini/Anthropic JSON-schema extractor + discourse fallback + CEGAR repair."""

    def __init__(
        self,
        *,
        provider: Literal["deterministic", "openai", "gemini", "anthropic", "callable"] = "deterministic",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        llm_callable: Optional[Callable[[str, dict[str, Any], list[str]], dict[str, Any] | str]] = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.llm_callable = llm_callable
        self.timeout_s = timeout_s

    def _call_provider_json(self, text: str, feedback: list[str]) -> dict[str, Any]:
        """Invoke configured LLM provider with structured JSON schema and optional CEGAR feedback."""
        if self.provider == "callable":
            if self.llm_callable is None:
                raise ProtocolDAGError("provider='callable' requires `llm_callable`")
            raw = self.llm_callable(text, _LLM_DAG_JSON_SCHEMA, feedback)
            return json.loads(raw) if isinstance(raw, str) else dict(raw)

        system_prompt = (
            "You are a formal laboratory protocol compiler emitting `autolab-protocol-dag/v1` JSON. "
            "Reorder retroactive 'before/prior to/after' clauses into true causal order, preserve "
            "parallel 'meanwhile/separately' branches, canonicalize UCUM units ('RT'->25 Cel, "
            "'ice-bath'->0 Cel, 'overnight'->16 h), unroll 'Nx wash' loops, and set `vague_error` "
            "non-null whenever any quantity/duration is vague (e.g. 'add some buffer')."
        )
        user_prompt = f"Protocol text:\n{text}"
        if feedback:
            user_prompt += "\n\nFormal verifier counterexamples to repair:\n" + "\n".join(
                f"- {item}" for item in feedback
            )

        if self.provider == "openai":
            key = self.api_key or os.environ.get("OPENAI_API_KEY", "")
            if not key:
                raise ProtocolDAGError("OPENAI_API_KEY is not set")
            url = (self.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
            payload = {
                "model": _resolve_llm_model(self.model),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "autolab_protocol_dag_v1",
                        "schema": _LLM_DAG_JSON_SCHEMA,
                    },
                },
                "temperature": 0.0,
            }
            req = urllib.request.Request(
                f"{url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return json.loads(body["choices"][0]["message"]["content"])

        if self.provider == "gemini":
            key = self.api_key or os.environ.get("GEMINI_API_KEY", "")
            if not key:
                raise ProtocolDAGError("GEMINI_API_KEY is not set")
            mdl = _resolve_llm_model(self.model)
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={key}"
            )
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            txt = body["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(txt)

        if self.provider == "anthropic":
            key = self.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            if not key:
                raise ProtocolDAGError("ANTHROPIC_API_KEY is not set")
            payload = {
                "model": _resolve_llm_model(self.model),
                "max_tokens": 4096,
                "temperature": 0.0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
                "tools": [
                    {
                        "name": "emit_protocol_dag",
                        "description": "Emit canonical ProtocolDAG JSON",
                        "input_schema": _LLM_DAG_JSON_SCHEMA,
                    }
                ],
                "tool_choice": {"type": "tool", "name": "emit_protocol_dag"},
            }
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            for block in body.get("content", []):
                if block.get("type") == "tool_use":
                    return dict(block["input"])
            raise ProtocolDAGError("Anthropic response did not contain tool_use payload")

        raise ProtocolDAGError(f"Unsupported LLM provider {self.provider!r}")

    def _deterministic_parse_to_dag(
        self,
        text: str,
        *,
        dag_id: str,
        source_id: str,
        dataset_id: str,
        root_record_id: str,
        license_spdx: str,
        origin: str,
        title: Optional[str],
        tags: Sequence[str],
        strict_vague_quantities: bool,
    ) -> ProtocolDAG:
        """Compile messy prose into a `ProtocolDAG` using deterministic discourse & resource rules."""
        if strict_vague_quantities:
            vague_hits = detect_vague_quantities(text)
            if vague_hits:
                raise VagueProtocolError(
                    f"Refusing to hallucinate vague protocol parameters: {'; '.join(vague_hits)}"
                )

        clauses = _segment_nonstandard_prose(text)
        if not clauses:
            clauses = [ParsedDiscourseClause(text=text.strip() or "noop")]

        nodes: list[ProtocolStepNode] = []
        explicit_edges: list[DependencyEdge] = []
        active_vessel = "vessel:main"
        branch_idx = 0
        vessel_initialized: set[str] = set()
        separated_vessels: set[str] = set()

        for idx, clause in enumerate(clauses):
            if strict_vague_quantities:
                vh = detect_vague_quantities(clause.text)
                if vh:
                    raise VagueProtocolError(
                        f"Refusing to hallucinate vague protocol parameters: {'; '.join(vh)}"
                    )

            op = classify_step_op(clause.text)
            qtys = extract_quantities_from_text(clause.text)
            dur_s = (
                _quantity_to_seconds(qtys["time"])
                if "time" in qtys
                else _default_duration_for_op(op)
            )

            if clause.parallel_with_previous:
                branch_idx += 1
                default_v = f"vessel:branch_{branch_idx}"
            else:
                default_v = active_vessel

            vessels, dst_vessel = _infer_clause_vessels(clause.text, default_v)
            primary_v = vessels[0]
            if not clause.parallel_with_previous:
                active_vessel = dst_vessel or primary_v

            reads: list[str] = []
            writes: list[str] = []
            preconds: dict[str, str] = {}
            effects: dict[str, str] = {}

            low_txt = clause.text.lower()
            mentions_supernatant = "supernatant" in low_txt
            mentions_pellet = "pellet" in low_txt and op not in ("centrifuge",)

            if op == "centrifuge":
                if primary_v in vessel_initialized:
                    reads.append(primary_v)
                writes.extend([primary_v, "phase:supernatant", "phase:pellet"])
                effects[f"{primary_v}:loaded"] = "present"
                effects["phase:separated"] = "true"
                separated_vessels.add(primary_v)
                vessel_initialized.add(primary_v)
            elif mentions_supernatant:
                reads.append("phase:supernatant")
                target_v = dst_vessel or "vessel:supernatant_fraction"
                writes.append(target_v)
                if separated_vessels:
                    preconds["phase:separated"] = "true"
                effects[f"{target_v}:loaded"] = "present"
                vessel_initialized.add(target_v)
            elif mentions_pellet:
                reads.append("phase:pellet")
                target_v = dst_vessel or "vessel:pellet_fraction"
                writes.append(target_v)
                if separated_vessels:
                    preconds["phase:separated"] = "true"
                effects[f"{target_v}:loaded"] = "present"
                vessel_initialized.add(target_v)
            elif len(vessels) >= 2 and dst_vessel is not None:
                # Multi-vessel combine / cannula transfer `from A into B`
                for v in vessels:
                    if v != dst_vessel or v in vessel_initialized:
                        reads.append(v)
                writes.append(dst_vessel)
                effects[f"{dst_vessel}:loaded"] = "present"
                vessel_initialized.add(dst_vessel)
            elif op == "uncap":
                if primary_v in vessel_initialized:
                    reads.append(primary_v)
                writes.append(primary_v)
                effects[f"{primary_v}:cap"] = "open"
                vessel_initialized.add(primary_v)
            elif op == "cap":
                if primary_v in vessel_initialized:
                    reads.append(primary_v)
                writes.append(primary_v)
                effects[f"{primary_v}:cap"] = "closed"
                vessel_initialized.add(primary_v)
            elif op in ("vortex",):
                if primary_v in vessel_initialized:
                    reads.append(primary_v)
                writes.append(primary_v)
                preconds[f"{primary_v}:cap"] = "!open"
                effects[f"{primary_v}:loaded"] = "present"
                vessel_initialized.add(primary_v)
            else:
                if primary_v in vessel_initialized:
                    reads.append(primary_v)
                writes.append(primary_v)
                effects[f"{primary_v}:loaded"] = "present"
                vessel_initialized.add(primary_v)

            nid = f"step_{idx}"
            nodes.append(
                ProtocolStepNode(
                    node_id=nid,
                    index=idx,
                    op=op,
                    text=clause.text,
                    reads_resources=sorted(set(reads)),
                    writes_resources=sorted(set(writes)),
                    duration_s=round(dur_s, 6),
                    quantities=qtys,
                    resource_preconditions=preconds,
                    resource_effects=effects,
                    source_record_id=root_record_id,
                )
            )

            if clause.max_lag_after_prev_s is not None and idx > 0:
                prev_nid = nodes[idx - 1].node_id
                explicit_edges.append(
                    DependencyEdge(
                        src=prev_nid,
                        dst=nid,
                        kind="TEMPORAL",
                        min_lag_s=0.0,
                        max_lag_s=clause.max_lag_after_prev_s,
                    )
                )

        edges = _build_bernstein_hazard_edges(nodes, explicit_edges)
        raw_dag = ProtocolDAG(
            dag_id=dag_id,
            source_id=source_id,
            dataset_id=dataset_id,
            root_record_id=root_record_id,
            license=license_spdx,
            origin=origin,
            title=title or (clauses[0].text[:80] if clauses else "Unstructured Protocol"),
            tags=list(tags),
            nodes=nodes,
            edges=edges,
        )
        return _finalize_dag_topology(raw_dag)

    def _dag_from_llm_dict(
        self,
        payload: dict[str, Any],
        *,
        dag_id: str,
        source_id: str,
        dataset_id: str,
        root_record_id: str,
        license_spdx: str,
        origin: str,
        tags: Sequence[str],
    ) -> ProtocolDAG:
        """Convert raw LLM JSON-schema output into a `ProtocolDAG` instance (prior to repair)."""
        if payload.get("vague_error"):
            raise VagueProtocolError(str(payload["vague_error"]))

        nodes: list[ProtocolStepNode] = []
        for idx, s in enumerate(payload.get("steps", [])):
            qtys: dict[str, Quantity] = {}
            for slot, qraw in (s.get("quantities") or {}).items():
                if isinstance(qraw, Quantity):
                    qtys[slot] = qraw
                elif isinstance(qraw, dict):
                    qtys[slot] = Quantity(
                        value=qraw.get("value"),
                        unit=str(qraw.get("unit", "1")),
                        raw_unit_str=qraw.get("raw_unit_str"),
                    )
            nodes.append(
                ProtocolStepNode(
                    node_id=str(s["node_id"]),
                    index=int(s.get("index", idx)),
                    op=str(s.get("op", "step")),
                    text=str(s.get("text", "")),
                    reads_resources=list(s.get("reads_resources", [])),
                    writes_resources=list(s.get("writes_resources", [])),
                    duration_s=float(s.get("duration_s", _default_duration_for_op(str(s.get("op", "step"))))),
                    quantities=qtys,
                    resource_preconditions=dict(s.get("resource_preconditions") or {}),
                    resource_effects=dict(s.get("resource_effects") or {}),
                    source_record_id=root_record_id,
                    topological_rank=int(s.get("topological_rank", idx)),
                )
            )

        edges: list[DependencyEdge] = []
        valid_kinds = {"RAW", "WAR", "WAW", "DISCOURSE", "TEMPORAL", "CONTROL"}
        for e in payload.get("edges", []):
            kind_raw = str(e.get("kind", "RAW"))
            kind: EdgeKind = kind_raw if kind_raw in valid_kinds else "DISCOURSE"  # type: ignore[assignment]
            edges.append(
                DependencyEdge(
                    src=str(e["src"]),
                    dst=str(e["dst"]),
                    kind=kind,
                    resource=e.get("resource"),
                    min_lag_s=float(e.get("min_lag_s", 0.0)),
                    max_lag_s=float(e["max_lag_s"]) if e.get("max_lag_s") is not None else None,
                )
            )

        return ProtocolDAG(
            dag_id=dag_id,
            source_id=source_id,
            dataset_id=dataset_id,
            root_record_id=root_record_id,
            license=license_spdx,
            origin=origin,
            title=str(payload.get("title") or "LLM Extracted Protocol"),
            tags=list(tags),
            nodes=nodes,
            edges=edges,
            topological_order=[n.node_id for n in nodes],
            depth_layers=[[n.node_id for n in nodes]] if nodes else [],
        ).sealed()

    @staticmethod
    def _symbolic_cegar_repair(dag: ProtocolDAG, violations: Sequence[DAGViolation]) -> ProtocolDAG:
        """Apply deterministic symbolic CEGAR repair passes guided by formal counterexamples."""
        codes = {v.code for v in violations}
        nodes = [n.model_copy(deep=True) for n in dag.nodes]
        edges = [e.model_copy(deep=True) for e in dag.edges]

        # 1. Canonicalize non-UCUM shorthand units & clamp negative durations
        shorthand_unit_map = {
            "rt": (25.0, "Cel"),
            "ice-bath": (0.0, "Cel"),
            "on ice": (0.0, "Cel"),
            "overnight": (16.0, "h"),
            "o/n": (16.0, "h"),
            "mins": (None, "min"),
            "secs": (None, "s"),
            "hrs": (None, "h"),
        }
        for i, n in enumerate(nodes):
            new_dur = max(0.0, float(n.duration_s)) if math.isfinite(n.duration_s) else 10.0
            new_qtys: dict[str, Quantity] = {}
            for slot, q in n.quantities.items():
                low_u = q.unit.strip().lower()
                if low_u in shorthand_unit_map:
                    override_val, canon_u = shorthand_unit_map[low_u]
                    new_qtys[slot] = Quantity(
                        value=override_val if override_val is not None else q.value,
                        unit=canon_u,
                        raw_unit_str=q.raw_unit_str or q.unit,
                    )
                else:
                    try:
                        canon_u = units.to_code(q.unit, strict=True)
                        new_qtys[slot] = q.model_copy(update={"unit": canon_u})
                    except units.UnitError:
                        new_qtys[slot] = q
            nodes[i] = n.model_copy(update={"duration_s": new_dur, "quantities": new_qtys})

        # 2. Break back-edges if LLM introduced a cycle (`src` index >= `dst` index)
        if "TOPOLOGICAL_RANK_VIOLATION" in codes or "TOPOLOGICAL_ORDER_CYCLE" in codes:
            idx_of = {n.node_id: idx for idx, n in enumerate(nodes)}
            edges = [
                e
                for e in edges
                if e.src in idx_of and e.dst in idx_of and idx_of[e.src] < idx_of[e.dst]
            ]

        # 3. Synthesize missing precondition interlocks (e.g. `cap` before `vortex`)
        if "RESOURCE_INVARIANT_VIOLATION" in codes:
            repaired_nodes: list[ProtocolStepNode] = []
            for n in nodes:
                for res_key, req in list(n.resource_preconditions.items()):
                    if req == "!open" and res_key.endswith(":cap"):
                        vessel_res = res_key[: -len(":cap")]
                        cap_nid = f"auto_cap_{n.node_id}"
                        repaired_nodes.append(
                            ProtocolStepNode(
                                node_id=cap_nid,
                                index=len(repaired_nodes),
                                op="cap",
                                text=f"Close cap on {vessel_res}",
                                reads_resources=[vessel_res],
                                writes_resources=[vessel_res],
                                duration_s=2.0,
                                resource_effects={res_key: "closed"},
                                source_record_id=n.source_record_id,
                            )
                        )
                repaired_nodes.append(n.model_copy(update={"index": len(repaired_nodes)}))
            nodes = repaired_nodes

        # 4. Complete missing Bernstein RAW/WAR/WAW hazard edges
        if "BERNSTEIN_HAZARD_RACE" in codes or "RESOURCE_INVARIANT_VIOLATION" in codes:
            edges = _build_bernstein_hazard_edges(nodes, edges)

        return _finalize_dag_topology(dag.model_copy(update={"nodes": nodes, "edges": edges}))

    def extract(
        self,
        text: str,
        *,
        dag_id: Optional[str] = None,
        source_id: str = "unstructured_prose",
        dataset_id: str = "unstructured_prose",
        root_record_id: str = "af:unstructured",
        license_spdx: str = "MIT",
        origin: str = "model_generated",
        title: Optional[str] = None,
        tags: Sequence[str] = (),
        commercial_only: bool = False,
        allow_eval_only: bool = False,
        strict_vague_quantities: bool = True,
        max_repairs: int = 3,
    ) -> tuple[ProtocolDAG, DAGVerificationResult, int]:
        """Extract and formally verify a `ProtocolDAG` with up to `max_repairs` CEGAR iterations.

        Returns `(verified_dag, verification_result, repairs_used)`.
        Fails closed immediately on `LICENSE_BLOCKED` or `VAGUE_QUANTITY` violations.
        """
        resolved_dag_id = dag_id or f"dag:{sha256_hex(text.encode('utf-8'))[:16]}"
        feedback: list[str] = []
        non_repairable = {
            "LICENSE_BLOCKED",
            "LICENSE_MISMATCH",
            "EVAL_ONLY_BLOCKED",
            "CANARY_LEAK_BLOCKED",
            "VAGUE_QUANTITY",
        }

        if self.provider == "deterministic":
            dag = self._deterministic_parse_to_dag(
                text,
                dag_id=resolved_dag_id,
                source_id=source_id,
                dataset_id=dataset_id,
                root_record_id=root_record_id,
                license_spdx=license_spdx,
                origin="real" if origin == "real" else origin,
                title=title,
                tags=tags,
                strict_vague_quantities=strict_vague_quantities,
            )
            vres = verify_assayfold_dag(
                dag,
                commercial_only=commercial_only,
                allow_eval_only=allow_eval_only,
                strict_vague_quantities=strict_vague_quantities,
            )
            if not vres.ok:
                if any(v.code == "LICENSE_BLOCKED" for v in vres.violations):
                    raise LicenseGateError(vres.violations[0].message)
                if any(v.code == "VAGUE_QUANTITY" for v in vres.violations):
                    raise VagueProtocolError(vres.violations[0].message)
            return dag, vres, 0

        # Pluggable LLM provider + CEGAR verifier-guided repair loop
        cand_dag: Optional[ProtocolDAG] = None
        last_vres: Optional[DAGVerificationResult] = None

        for attempt in range(max_repairs + 1):
            llm_dict = self._call_provider_json(text, feedback)
            cand_dag = self._dag_from_llm_dict(
                llm_dict,
                dag_id=resolved_dag_id,
                source_id=source_id,
                dataset_id=dataset_id,
                root_record_id=root_record_id,
                license_spdx=license_spdx,
                origin=origin,
                tags=tags,
            )
            last_vres = verify_assayfold_dag(
                cand_dag,
                commercial_only=commercial_only,
                allow_eval_only=allow_eval_only,
                strict_vague_quantities=strict_vague_quantities,
            )
            if last_vres.ok:
                return cand_dag, last_vres, attempt

            # Fail closed immediately on non-repairable policy or ambiguity violations
            for v in last_vres.violations:
                if v.code == "LICENSE_BLOCKED":
                    raise LicenseGateError(v.message)
                if v.code == "VAGUE_QUANTITY":
                    raise VagueProtocolError(v.message)
                if v.code in non_repairable:
                    raise ProtocolDAGError(v.message)

            if attempt < max_repairs:
                feedback = [f"[{v.code}] {v.message}" for v in last_vres.violations]
                # If the next LLM attempt is unavailable or deterministic assistance is needed,
                # also test symbolic repair if this is the final repair budget step.
                repaired = self._symbolic_cegar_repair(cand_dag, last_vres.violations)
                rep_vres = verify_assayfold_dag(
                    repaired,
                    commercial_only=commercial_only,
                    allow_eval_only=allow_eval_only,
                    strict_vague_quantities=strict_vague_quantities,
                )
                # Still let `llm_callable` / live LLM receive the counterexample feedback first!
                # Store symbolic repair as fallback if the final LLM attempt still leaves fixable edges.
                cand_dag = repaired if attempt == max_repairs - 1 and rep_vres.ok else cand_dag

        assert cand_dag is not None and last_vres is not None
        # Final symbolic repair attempt on the last LLM candidate before failing closed
        sym_dag = self._symbolic_cegar_repair(cand_dag, last_vres.violations)
        sym_vres = verify_assayfold_dag(
            sym_dag,
            commercial_only=commercial_only,
            allow_eval_only=allow_eval_only,
            strict_vague_quantities=strict_vague_quantities,
        )
        if sym_vres.ok:
            return sym_dag, sym_vres, max_repairs

        raise CEGARRepairExhaustedError(
            f"CEGAR repair exhausted after {max_repairs} iterations; remaining violations: "
            + "; ".join(f"[{v.code}] {v.message}" for v in sym_vres.violations)
        )


# ---------- All-Corpus `assayfold` Record -> `ProtocolDAG` Compiler ----------


def is_protocol_bearing_record(record: Record) -> bool:
    """Return True if `record` carries an executable/reaction/experimental protocol payload."""
    if record.kind in PROTOCOL_BEARING_KINDS:
        return True
    if record.kind == "qa_item" and isinstance(record.payload, QAItem):
        t = record.payload.task.lower()
        return any(k in t for k in ("bioprobench", "protocol", "ord", "gen", "err"))
    return False


def _sanitize_quantities_dict(raw_params: dict[str, Any]) -> dict[str, Quantity]:
    """Normalize structured `ProtocolStep.params` / `Reaction.conditions` into valid UCUM `Quantity` items."""
    out: dict[str, Quantity] = {}
    for key, val in raw_params.items():
        if isinstance(val, Quantity):
            try:
                canon_u, _ = _resolve_dimension(val.unit, allow_extended=True)
                out[key] = val.model_copy(update={"unit": canon_u})
            except DimensionalConsistencyError:
                continue
    return out


def _compile_structured_steps_to_dag(
    root: Record,
    children: Sequence[Record],
    *,
    extractor: LLMUnstructuredProtocolExtractor,
    strict_vague_quantities: bool,
) -> ProtocolDAG:
    """Compile a `Protocol` / `Experiment` record and its child `ProtocolStep` / measurement records."""
    step_children = [c for c in children if isinstance(c.payload, ProtocolStep)]
    obs_children = [c for c in children if isinstance(c.payload, (Observation, Spectrum))]
    step_children.sort(key=lambda r: (r.payload.index, r.native_id))  # type: ignore[union-attr]

    if not step_children and not obs_children:
        # Unstructured text fallback on `Protocol` or `Experiment`
        prose = ""
        if isinstance(root.payload, Experiment) and root.payload.description:
            prose = root.payload.description
        elif root.text:
            prose = root.text
        dag, _, _ = extractor.extract(
            prose or root.native_id,
            dag_id=f"dag:{root.record_id}",
            source_id=root.source_id,
            dataset_id=root.dataset_id,
            root_record_id=root.record_id,
            license_spdx=root.license,
            origin=root.origin,
            title=(
                root.payload.title
                if isinstance(root.payload, (Protocol, Experiment))
                else (root.text or root.native_id)
            ),
            tags=root.tags,
            allow_eval_only=True,
            strict_vague_quantities=strict_vague_quantities,
        )
        return dag

    nodes: list[ProtocolStepNode] = []
    explicit_edges: list[DependencyEdge] = []
    vessel_initialized: set[str] = set()
    separated_active = False
    active_vessel = "vessel:main"

    for idx, step_rec in enumerate(step_children):
        sp: ProtocolStep = step_rec.payload  # type: ignore[assignment]
        op = classify_step_op(sp.text, sp.action)
        qtys = extract_quantities_from_text(sp.text)
        qtys.update(_sanitize_quantities_dict(sp.params))

        # Duration resolution: explicit `duration`, `end_time - start_time`, `time`, or op default
        if "duration" in qtys and qtys["duration"].value is not None:
            dur_s = _quantity_to_seconds(qtys["duration"])
        elif "time" in qtys and qtys["time"].value is not None:
            dur_s = _quantity_to_seconds(qtys["time"])
        else:
            dur_s = _default_duration_for_op(op)

        reads: list[str] = []
        writes: list[str] = []
        preconds: dict[str, str] = {}
        effects: dict[str, str] = {}

        # Inspect structured connector params (`chemputer_xdl`, `finebio`) and WLP brat entities
        raw_vessel = sp.params.get("vessel") if isinstance(sp.params.get("vessel"), str) else None
        from_vessel = sp.params.get("from_vessel") if isinstance(sp.params.get("from_vessel"), str) else None
        to_vessel = sp.params.get("to_vessel") if isinstance(sp.params.get("to_vessel"), str) else None
        hand_param = sp.params.get("hand") if isinstance(sp.params.get("hand"), str) else None

        # Extract WLP / FineBio entity resources
        ent_locations: list[str] = []
        ent_reagents: list[str] = []
        for ent in sp.entities:
            etype = str(ent.get("type") or ent.get("role") or "")
            etext = str(ent.get("text") or ent.get("label") or "").strip()
            if not etext or etext == "none":
                continue
            if etype in ("Location", "affected"):
                ent_locations.append(_slug_resource("vessel", etext))
            elif etype in ("Reagent", "manipulated"):
                ent_reagents.append(_slug_resource("item", etext))

        if from_vessel and to_vessel:
            src_v = _slug_resource("vessel", from_vessel)
            dst_v = _slug_resource("vessel", to_vessel)
            if src_v in vessel_initialized:
                reads.append(src_v)
            writes.append(dst_v)
            vessel_initialized.add(dst_v)
            active_vessel = dst_v
        elif raw_vessel:
            v_res = _slug_resource("vessel", raw_vessel)
            if v_res in vessel_initialized:
                reads.append(v_res)
            writes.append(v_res)
            vessel_initialized.add(v_res)
            active_vessel = v_res
        elif hand_param and hand_param not in ("unknown", "none"):
            # FineBio bimanual / unimanual atomic steps: track hand + manipulated/affected objects
            for arm_tok in ("left", "right"):
                if arm_tok in hand_param.lower():
                    arm_res = f"hand:{arm_tok}"
                    if arm_res in vessel_initialized:
                        reads.append(arm_res)
                    writes.append(arm_res)
                    vessel_initialized.add(arm_res)
            target_objs = ent_locations or ent_reagents or [active_vessel]
            for obj_res in target_objs:
                if obj_res in vessel_initialized:
                    reads.append(obj_res)
                writes.append(obj_res)
                vessel_initialized.add(obj_res)
        else:
            inferred_vessels, dst_v = _infer_clause_vessels(
                sp.text, ent_locations[0] if ent_locations else active_vessel
            )
            primary_v = inferred_vessels[0]
            low_txt = sp.text.lower()
            if op == "centrifuge":
                if primary_v in vessel_initialized:
                    reads.append(primary_v)
                writes.extend([primary_v, "phase:supernatant", "phase:pellet"])
                effects["phase:separated"] = "true"
                separated_active = True
                vessel_initialized.add(primary_v)
                # Note if the same step sentence also discards supernatant (common in WLP!)
                if "discard" in low_txt and "supernatant" in low_txt:
                    effects["phase:supernatant_state"] = "discarded"
            elif "supernatant" in low_txt and separated_active:
                reads.append("phase:supernatant")
                target_v = dst_v or primary_v
                writes.append(target_v)
                preconds["phase:separated"] = "true"
                vessel_initialized.add(target_v)
            elif "pellet" in low_txt and separated_active and op != "centrifuge":
                reads.append("phase:pellet")
                target_v = dst_v or primary_v
                writes.append(target_v)
                preconds["phase:separated"] = "true"
                vessel_initialized.add(target_v)
            else:
                if primary_v in vessel_initialized:
                    reads.append(primary_v)
                target_v = dst_v or primary_v
                writes.append(target_v)
                vessel_initialized.add(target_v)
                active_vessel = target_v

            # Fresh stock reagent inputs read independently in parallel
            for r_res in ent_reagents[:3]:
                if "pellet" not in r_res and "supernatant" not in r_res and r_res not in writes:
                    reads.append(r_res)

        effects[f"{writes[0]}:loaded"] = "present"
        nodes.append(
            ProtocolStepNode(
                node_id=f"step_{len(nodes)}",
                index=len(nodes),
                op=op,
                text=sp.text,
                reads_resources=sorted(set(reads)),
                writes_resources=sorted(set(writes)),
                duration_s=round(dur_s, 6),
                quantities=qtys,
                resource_preconditions=preconds,
                resource_effects=effects,
                source_record_id=step_rec.record_id,
            )
        )

    # Append any child characterization / sensor readout nodes (e.g. SDL AuNP UV-Vis, LPR observation)
    if not nodes and obs_children:
        # Experiment parent description serves as synthesis node feeding parallel measurements!
        desc = (
            root.payload.description
            if isinstance(root.payload, Experiment) and root.payload.description
            else (root.text or root.native_id)
        )
        synth_qtys = extract_quantities_from_text(desc)
        synth_qtys.update(_sanitize_quantities_dict(root.properties))
        synth_dur = (
            _quantity_to_seconds(synth_qtys["time"])
            if "time" in synth_qtys
            else 300.0
        )
        nodes.append(
            ProtocolStepNode(
                node_id="step_0",
                index=0,
                op="execute_experiment",
                text=desc,
                reads_resources=["stock:precursors"],
                writes_resources=[active_vessel],
                duration_s=round(synth_dur, 6),
                quantities=synth_qtys,
                resource_effects={f"{active_vessel}:loaded": "present"},
                source_record_id=root.record_id,
            )
        )
        vessel_initialized.add(active_vessel)

    for obs_idx, obs_rec in enumerate(obs_children):
        obs_qtys = _sanitize_quantities_dict(obs_rec.properties)
        if isinstance(obs_rec.payload, Observation):
            try:
                canon_u, _ = _resolve_dimension(obs_rec.payload.value.unit, allow_extended=True)
                obs_qtys["measurement"] = obs_rec.payload.value.model_copy(update={"unit": canon_u})
            except DimensionalConsistencyError:
                pass
            op_label = f"measure_{re.sub(r'[^a-z0-9]+', '_', obs_rec.payload.property.lower()).strip('_')}"
        else:
            spec_p: Spectrum = obs_rec.payload  # type: ignore[assignment]
            op_label = f"acquire_{re.sub(r'[^a-z0-9]+', '_', spec_p.technique.lower()).strip('_')}"

        out_res = f"readout:{obs_idx}"
        nodes.append(
            ProtocolStepNode(
                node_id=f"step_{len(nodes)}",
                index=len(nodes),
                op=op_label,
                text=obs_rec.text or op_label,
                reads_resources=[active_vessel] if active_vessel in vessel_initialized else [],
                writes_resources=[out_res],
                duration_s=15.0,
                quantities=obs_qtys,
                resource_preconditions={f"{active_vessel}:loaded": "present"}
                if active_vessel in vessel_initialized
                else {},
                resource_effects={f"{out_res}:recorded": "true"},
                source_record_id=obs_rec.record_id,
            )
        )

    edges = _build_bernstein_hazard_edges(nodes, explicit_edges)
    title = (
        root.payload.title
        if isinstance(root.payload, (Protocol, Experiment))
        else (root.text or root.native_id)
    )
    dag = ProtocolDAG(
        dag_id=f"dag:{root.record_id}",
        source_id=root.source_id,
        dataset_id=root.dataset_id,
        root_record_id=root.record_id,
        license=root.license,
        origin=root.origin,
        title=title,
        tags=list(root.tags),
        nodes=nodes,
        edges=edges,
    )
    return _finalize_dag_topology(dag)


def _is_rich_experimental_prose(text: Optional[str]) -> bool:
    """Distinguish real patent/ELN synthesis paragraphs (`uspto_lowe`) from short metadata headers."""
    if not text or len(text.strip()) < 60:
        return False
    low = text.strip().lower()
    if low.startswith(("reaction from ", "computed reaction ")):
        return False
    return True


def _compile_reaction_record_to_dag(record: Record) -> ProtocolDAG:
    """Compile an `ORD`, `USPTO`, `USPTO-Lowe`, or `RGD1` `Reaction` record into a fork-join `ProtocolDAG`."""
    rxn: Reaction = record.payload  # type: ignore[assignment]
    nodes: list[ProtocolStepNode] = []

    # Wavefront 0: Independent parallel preparation of reactants and agents/solvents
    staged_resources: list[str] = []
    for r_idx, smi in enumerate(rxn.reactants):
        src_res = f"stock:reactant_{r_idx}"
        staged_res = f"staged:reactant_{r_idx}"
        staged_resources.append(staged_res)
        nodes.append(
            ProtocolStepNode(
                node_id=f"step_{len(nodes)}",
                index=len(nodes),
                op="prepare_stock",
                text=f"Dispense reactant {r_idx + 1} ({smi})",
                reads_resources=[src_res],
                writes_resources=[staged_res],
                duration_s=5.0,
                resource_effects={f"{staged_res}:ready": "true"},
                source_record_id=record.record_id,
            )
        )

    for a_idx, agent_smi in enumerate(rxn.agents):
        src_res = f"stock:agent_{a_idx}"
        staged_res = f"staged:agent_{a_idx}"
        staged_resources.append(staged_res)
        nodes.append(
            ProtocolStepNode(
                node_id=f"step_{len(nodes)}",
                index=len(nodes),
                op="prepare_stock",
                text=f"Prepare reagent/solvent {a_idx + 1} ({agent_smi})",
                reads_resources=[src_res],
                writes_resources=[staged_res],
                duration_s=5.0,
                resource_effects={f"{staged_res}:ready": "true"},
                source_record_id=record.record_id,
            )
        )

    reactor_res = "vessel:reactor"
    cond_qtys = _sanitize_quantities_dict(rxn.conditions)
    prop_qtys = _sanitize_quantities_dict(record.properties)

    # Join & Workup: Either lower rich experimental prose (`uspto_lowe`) or structured reaction step
    if _is_rich_experimental_prose(record.text):
        clauses = _segment_nonstandard_prose(record.text or "")
        for c_idx, cl in enumerate(clauses):
            op = classify_step_op(cl.text, "react" if c_idx == 0 else None)
            step_qtys = extract_quantities_from_text(cl.text)
            if c_idx == 0:
                for k, v in cond_qtys.items():
                    step_qtys.setdefault(k, v)
            dur_s = (
                _quantity_to_seconds(step_qtys["time"])
                if "time" in step_qtys
                else (
                    _quantity_to_seconds(step_qtys["reaction_time"])
                    if "reaction_time" in step_qtys
                    else _default_duration_for_op(op)
                )
            )
            reads = list(staged_resources) if c_idx == 0 else [reactor_res]
            preconds = (
                {f"{sr}:ready": "true" for sr in staged_resources}
                if c_idx == 0
                else {f"{reactor_res}:loaded": "present"}
            )
            nodes.append(
                ProtocolStepNode(
                    node_id=f"step_{len(nodes)}",
                    index=len(nodes),
                    op=op,
                    text=cl.text,
                    reads_resources=sorted(set(reads)),
                    writes_resources=[reactor_res],
                    duration_s=round(dur_s, 6),
                    quantities=step_qtys,
                    resource_preconditions=preconds,
                    resource_effects={f"{reactor_res}:loaded": "present"},
                    source_record_id=record.record_id,
                )
            )
    else:
        merged_qtys = {**prop_qtys, **cond_qtys}
        rxn_dur = 300.0
        for t_key in ("reaction_time", "time", "duration"):
            if t_key in merged_qtys and merged_qtys[t_key].value is not None:
                rxn_dur = _quantity_to_seconds(merged_qtys[t_key])
                break
        nodes.append(
            ProtocolStepNode(
                node_id=f"step_{len(nodes)}",
                index=len(nodes),
                op="react",
                text=record.text or (rxn.reaction_smiles or f"Reaction {record.native_id}"),
                reads_resources=sorted(set(staged_resources)),
                writes_resources=[reactor_res],
                duration_s=round(rxn_dur, 6),
                quantities=merged_qtys,
                resource_preconditions={f"{sr}:ready": "true" for sr in staged_resources},
                resource_effects={f"{reactor_res}:loaded": "present"},
                source_record_id=record.record_id,
            )
        )

    # Downstream product isolation wavefront (parallelizable across multiple distinct products!)
    iso_qtys: dict[str, Quantity] = {}
    if rxn.yield_percent is not None:
        iso_qtys.update(_sanitize_quantities_dict({"yield_percent": rxn.yield_percent}))
    for p_idx, prod_smi in enumerate(rxn.products or ["product"]):
        prod_res = f"product:{p_idx}"
        nodes.append(
            ProtocolStepNode(
                node_id=f"step_{len(nodes)}",
                index=len(nodes),
                op="isolate",
                text=f"Isolate product {p_idx + 1} ({prod_smi})",
                reads_resources=[reactor_res],
                writes_resources=[prod_res],
                duration_s=30.0,
                quantities=iso_qtys if p_idx == 0 else {},
                resource_preconditions={f"{reactor_res}:loaded": "present"},
                resource_effects={f"{prod_res}:isolated": "true"},
                source_record_id=record.record_id,
            )
        )

    edges = _build_bernstein_hazard_edges(nodes)
    dag = ProtocolDAG(
        dag_id=f"dag:{record.record_id}",
        source_id=record.source_id,
        dataset_id=record.dataset_id,
        root_record_id=record.record_id,
        license=record.license,
        origin=record.origin,
        title=(record.text or rxn.reaction_smiles or record.native_id)[:120],
        tags=list(record.tags),
        nodes=nodes,
        edges=edges,
    )
    return _finalize_dag_topology(dag)


def _compile_qa_protocol_record_to_dag(
    record: Record,
    *,
    extractor: LLMUnstructuredProtocolExtractor,
    strict_vague_quantities: bool,
) -> ProtocolDAG:
    """Compile protocol-bearing `QAItem` records (such as `BioProBench` `ORD` / `GEN` / `ERR`)."""
    qa: QAItem = record.payload  # type: ignore[assignment]
    tags = list(record.tags)
    if record.canary and f"canary:{record.canary}" not in tags:
        tags.append(f"canary:{record.canary}")

    step_texts: list[str] = []
    if qa.answer and qa.task.endswith("/ORD"):
        try:
            parsed = json.loads(qa.answer)
            if isinstance(parsed, list):
                step_texts = [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    elif qa.answer and qa.task.endswith("/GEN"):
        step_texts = [ln.strip() for ln in qa.answer.splitlines() if ln.strip()]

    prose = "\n".join(step_texts) if step_texts else (qa.question or record.text or record.native_id)
    dag, _, _ = extractor.extract(
        prose,
        dag_id=f"dag:{record.record_id}",
        source_id=record.source_id,
        dataset_id=record.dataset_id,
        root_record_id=record.record_id,
        license_spdx=record.license,
        origin=record.origin,
        title=f"{qa.task}: {record.native_id}",
        tags=tags,
        allow_eval_only=True,
        strict_vague_quantities=strict_vague_quantities,
    )
    return dag


def compile_record_to_dag(
    record: Record | dict[str, Any],
    children: Sequence[Record | dict[str, Any]] = (),
    *,
    commercial_only: bool = False,
    purpose: Optional[str] = None,
    allow_eval_only: bool = False,
    strict_vague_quantities: bool = False,
    extractor: Optional[LLMUnstructuredProtocolExtractor] = None,
    sources: Optional[dict[str, Any]] = None,
) -> ProtocolDAG:
    """Compile any protocol-bearing `assayfold` `Record` (+ optional children) into a verified `ProtocolDAG`.

    Raises:
      - `LicenseGateError` when `commercial_only=True` (or `purpose` is commercial) on
        non-commercial records (`finebio`, `bioprobench`, `CC-BY-NC-4.0`, `LicenseRef-FineBio-NC`)
        or on `eval_only`/canary records unless `allow_eval_only=True`.
      - `UnsupportedNonProtocolRecordError` on static non-protocol records (`molecule`, `structure`, etc.).
    """
    rec = Record.model_validate(record) if isinstance(record, dict) else record
    child_recs = [Record.model_validate(c) if isinstance(c, dict) else c for c in children]

    effective_purpose = purpose or ("train_commercial" if commercial_only else "train_research")
    has_nc = licenses.NON_COMMERCIAL_TAG in rec.tags
    has_eval = licenses.EVAL_ONLY_TAG in rec.tags

    # Pre-compilation fail-closed license & benchmark gate
    src_map = sources if sources is not None else licenses.source_table()
    if rec.source_id in src_map:
        check_purpose = (
            ("rag_research" if not commercial_only else "rag")
            if allow_eval_only and has_eval
            else effective_purpose
        )
        ok_lic, reason_lic = licenses.allowed(
            rec, check_purpose, sources=src_map, allow_eval_in_rag=allow_eval_only
        )
        if not ok_lic:
            raise LicenseGateError(reason_lic)
    else:
        ok_gate, reason_gate = licenses.gate(rec.license, effective_purpose)
        if not ok_gate:
            raise LicenseGateError(reason_gate)
        if (commercial_only or effective_purpose in licenses.COMMERCIAL_PURPOSES) and has_nc:
            raise LicenseGateError(f"Non-commercial tag blocked for {effective_purpose!r}")
        if has_eval and not allow_eval_only:
            raise LicenseGateError(f"Benchmark eval_only record blocked for {effective_purpose!r}")

    if rec.canary and not allow_eval_only:
        raise LicenseGateError(f"Record {rec.record_id!r} carries canary and is blocked for training")

    if not is_protocol_bearing_record(rec):
        raise UnsupportedNonProtocolRecordError(
            f"Record {rec.record_id!r} has non-protocol kind {rec.kind!r}"
        )

    ext = extractor or LLMUnstructuredProtocolExtractor(provider="deterministic")

    if rec.kind in ("protocol", "experiment"):
        dag = _compile_structured_steps_to_dag(
            rec,
            child_recs,
            extractor=ext,
            strict_vague_quantities=strict_vague_quantities,
        )
    elif rec.kind == "protocol_step":
        # Standalone `ProtocolStep` record
        synthetic_parent = rec.model_copy(
            update={
                "kind": "protocol",
                "payload": Protocol(title=rec.text or rec.native_id, n_steps=1),
            }
        )
        dag = _compile_structured_steps_to_dag(
            synthetic_parent,
            [rec],
            extractor=ext,
            strict_vague_quantities=strict_vague_quantities,
        )
    elif rec.kind == "reaction":
        dag = _compile_reaction_record_to_dag(rec)
    elif rec.kind == "qa_item":
        dag = _compile_qa_protocol_record_to_dag(
            rec, extractor=ext, strict_vague_quantities=strict_vague_quantities
        )
    else:
        raise UnsupportedNonProtocolRecordError(f"Unsupported record kind {rec.kind!r}")

    vres = verify_assayfold_dag(
        dag,
        commercial_only=commercial_only,
        purpose=effective_purpose,
        allow_eval_only=allow_eval_only,
        strict_vague_quantities=strict_vague_quantities,
        sources=src_map,
    )
    if not vres.ok:
        if any(v.code == "LICENSE_BLOCKED" for v in vres.violations):
            raise LicenseGateError(vres.violations[0].message)
        raise ProtocolDAGError(
            f"Compiled DAG {dag.dag_id!r} failed formal verification: "
            + "; ".join(f"[{v.code}] {v.message}" for v in vres.violations)
        )
    return dag


@dataclass
class CorpusDAGCompilationReport:
    """Summary and compiled `ProtocolDAG` artifacts across one or more `assayfold` corpora."""

    corpus_name: str
    total_records: int
    compiled_dags: list[ProtocolDAG]
    verification_results: list[DAGVerificationResult]
    skipped_non_protocol: int = 0
    blocked_license_ids: list[str] = field(default_factory=list)

    @property
    def n_dags(self) -> int:
        return len(self.compiled_dags)

    @property
    def all_verified(self) -> bool:
        return all(r.ok for r in self.verification_results)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "corpus_name": self.corpus_name,
            "total_records": self.total_records,
            "n_dags": self.n_dags,
            "skipped_non_protocol": self.skipped_non_protocol,
            "n_blocked_license": len(self.blocked_license_ids),
            "all_verified": self.all_verified,
            "max_parallelism_speedup": round(
                max((d.parallelism_speedup for d in self.compiled_dags), default=1.0), 4
            ),
        }


def compile_corpus_dags(
    records_or_path: Path | str | Iterable[Record | dict[str, Any]],
    *,
    corpus_name: Optional[str] = None,
    commercial_only: bool = False,
    purpose: Optional[str] = None,
    allow_eval_only: bool = False,
    strict_license_raise: bool = False,
    extractor: Optional[LLMUnstructuredProtocolExtractor] = None,
    sources: Optional[dict[str, Any]] = None,
) -> CorpusDAGCompilationReport:
    """Group parent/child records in a JSONL file or iterable and compile all protocol DAGs."""
    if isinstance(records_or_path, (str, Path)):
        path = Path(records_or_path)
        recs = list(read_jsonl(path))
        resolved_name = corpus_name or path.parent.name
    else:
        recs = [Record.model_validate(r) if isinstance(r, dict) else r for r in records_or_path]
        resolved_name = corpus_name or (recs[0].source_id if recs else "empty")

    by_id: dict[str, Record] = {r.record_id: r for r in recs}
    children_by_parent: dict[str, list[Record]] = defaultdict(list)
    top_level: list[Record] = []

    for r in recs:
        if r.parent_id and r.parent_id in by_id:
            children_by_parent[r.parent_id].append(r)
        elif r.parent_id and r.kind == "protocol_step":
            # Orphan `ProtocolStep` slice without parent in file: group under synthetic parent
            children_by_parent[r.parent_id].append(r)
        else:
            top_level.append(r)

    # Synthesize group headers for orphan `parent_id` step groups
    seen_parents = {r.record_id for r in top_level}
    for pid, orphan_steps in list(children_by_parent.items()):
        if pid not in seen_parents and orphan_steps:
            first = orphan_steps[0]
            synth = Record(
                record_id=pid,
                source_id=first.source_id,
                dataset_id=first.dataset_id,
                native_id=f"{first.native_id.split('#')[0]}",
                kind="protocol",
                text=f"Grouped steps for {pid}",
                payload=Protocol(title=f"Grouped steps for {pid}", n_steps=len(orphan_steps)),
                license=first.license,
                origin=first.origin,
                provenance=first.provenance,
                tags=list(first.tags),
            )
            top_level.append(synth)

    compiled: list[ProtocolDAG] = []
    verifications: list[DAGVerificationResult] = []
    skipped = 0
    blocked: list[str] = []
    src_map = sources if sources is not None else licenses.source_table()

    for root_rec in top_level:
        if not is_protocol_bearing_record(root_rec):
            skipped += 1
            continue
        kids = children_by_parent.get(root_rec.record_id, [])
        try:
            dag = compile_record_to_dag(
                root_rec,
                kids,
                commercial_only=commercial_only,
                purpose=purpose,
                allow_eval_only=allow_eval_only,
                extractor=extractor,
                sources=src_map,
            )
            vres = verify_assayfold_dag(
                dag,
                commercial_only=commercial_only,
                purpose=purpose,
                allow_eval_only=allow_eval_only,
                strict_vague_quantities=False,
                sources=src_map,
            )
            compiled.append(dag)
            verifications.append(vres)
        except LicenseGateError:
            if strict_license_raise:
                raise
            blocked.append(root_rec.record_id)

    return CorpusDAGCompilationReport(
        corpus_name=resolved_name,
        total_records=len(recs),
        compiled_dags=compiled,
        verification_results=verifications,
        skipped_non_protocol=skipped,
        blocked_license_ids=blocked,
    )


def compile_all_sample_corpora(
    samples_root: Optional[Path | str] = None,
    *,
    commercial_only: bool = False,
    allow_eval_only: bool = False,
) -> dict[str, CorpusDAGCompilationReport]:
    """Scan and compile every `samples/*/records.jsonl` corpus present in the repository."""
    if samples_root is None:
        samples_root = Path(__file__).resolve().parent.parent / "samples"
    root = Path(samples_root)
    reports: dict[str, CorpusDAGCompilationReport] = {}
    for rf in sorted(root.glob("*/records.jsonl")):
        reports[rf.parent.name] = compile_corpus_dags(
            rf,
            corpus_name=rf.parent.name,
            commercial_only=commercial_only,
            allow_eval_only=allow_eval_only,
        )
    return reports


# ---------- Command-Line Interface (`python -m assayfold.protocol_dag`) ----------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m assayfold.protocol_dag",
        description="Universal Cross-Dataset Protocol DAG Compiler & Formal Verifier (autolab-protocol-dag/v1).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan-samples", help="Compile and verify all samples/*/records.jsonl corpora.")
    p_scan.add_argument("--samples-dir", type=Path, default=None, help="Path to samples/ directory.")
    p_scan.add_argument("--commercial-only", action="store_true", help="Block non-commercial licenses.")

    p_corp = sub.add_parser("compile-corpus", help="Compile a JSONL record file into ProtocolDAGs.")
    p_corp.add_argument("input_jsonl", type=Path, help="Input assayfold records.jsonl path.")
    p_corp.add_argument("-o", "--output", type=Path, default=None, help="Output JSONL/Mermaid/DOT path.")
    p_corp.add_argument(
        "--format",
        choices=("jsonl", "json", "mermaid", "dot"),
        default="jsonl",
        help="Output serialization format.",
    )
    p_corp.add_argument("--commercial-only", action="store_true", help="Block non-commercial licenses.")
    p_corp.add_argument("--allow-eval-only", action="store_true", help="Permit eval_only benchmark records.")

    p_txt = sub.add_parser("compile-text", help="Compile unstructured protocol prose into a verified ProtocolDAG.")
    p_txt.add_argument("text", type=str, help="Unstructured wet-lab or synthesis protocol prose.")
    p_txt.add_argument(
        "--provider",
        choices=("deterministic", "openai", "gemini", "anthropic"),
        default="deterministic",
    )
    p_txt.add_argument("--model", type=str, default=None)
    p_txt.add_argument("--max-repairs", type=int, default=3)
    p_txt.add_argument("--format", choices=("json", "mermaid", "dot"), default="json")

    p_ver = sub.add_parser("verify", help="Formally verify a serialized ProtocolDAG JSON file.")
    p_ver.add_argument("dag_json", type=Path, help="Path to serialized ProtocolDAG JSON.")
    p_ver.add_argument("--commercial-only", action="store_true", help="Enforce commercial license gate.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "scan-samples":
        reports = compile_all_sample_corpora(
            args.samples_dir, commercial_only=args.commercial_only
        )
        summary = {
            name: rep.summary_dict()
            for name, rep in sorted(reports.items())
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if all(r.all_verified for r in reports.values()) else 1

    if args.command == "compile-corpus":
        report = compile_corpus_dags(
            args.input_jsonl,
            commercial_only=args.commercial_only,
            allow_eval_only=args.allow_eval_only,
        )
        if args.format == "jsonl":
            rendered = "\n".join(d.to_json() for d in report.compiled_dags)
        elif args.format == "json":
            rendered = json.dumps([d.to_dict() for d in report.compiled_dags], indent=2)
        elif args.format == "mermaid":
            rendered = "\n\n".join(d.to_mermaid() for d in report.compiled_dags)
        else:
            rendered = "\n\n".join(d.to_dot() for d in report.compiled_dags)

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + ("\n" if rendered else ""), encoding="utf-8")
        else:
            print(rendered)
        return 0 if report.all_verified else 1

    if args.command == "compile-text":
        ext = LLMUnstructuredProtocolExtractor(provider=args.provider, model=args.model)
        dag, vres, _ = ext.extract(args.text, max_repairs=args.max_repairs)
        if not vres.ok:
            print(json.dumps([v.__dict__ for v in vres.violations], indent=2), file=sys.stderr)
            return 1
        if args.format == "mermaid":
            print(dag.to_mermaid())
        elif args.format == "dot":
            print(dag.to_dot())
        else:
            print(dag.to_json(indent=2))
        return 0

    if args.command == "verify":
        dag = ProtocolDAG.model_validate_json(args.dag_json.read_text(encoding="utf-8"))
        vres = verify_assayfold_dag(dag, commercial_only=args.commercial_only)
        print(
            json.dumps(
                {
                    "ok": vres.ok,
                    "license_note": vres.license_note,
                    "violations": [v.__dict__ for v in vres.violations],
                    "schedule_start_s": vres.schedule_start_s,
                },
                indent=2,
            )
        )
        return 0 if vres.ok else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
