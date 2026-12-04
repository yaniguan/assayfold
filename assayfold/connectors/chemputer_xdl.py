"""Cronin Group Chemputer modular robot XDL synthesis scripts & topology graphs. CC-BY-4.0."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from .. import units
from ..canonical import file_sha256
from ..schema import AgentRef, Protocol, ProtocolStep, Provenance, Quantity, Record, new_record
from .base import Connector, download

BASE_URL = "https://zenodo.org/api/records/15080399/files/{key}/content"

# Ordered so XDL_2_5ax (with upstream <Reagnet> tag typo) and XDL_1_4a are both sampled under small limits.
FILES: tuple[tuple[str, str], ...] = (
    ("Graph_2_No_NMR_No_Chromatography.json", "568bd70d9073111366700426581f339ea4831c1b65123126b08e71c62ab09fe1"),
    ("XDL_2_5ax_Synthesis.xdl", "0962725418da5eb023df94e3676a560dc97d9755845da65b1a137c60cabd9374"),
    ("Graph_1_No_NMR_No_Chromatography.json", "2185614e635a4ec1fa48a64bdcb3e9943cbbf4ff1b4b00d28e7e660379728aa6"),
    ("XDL_1_4a_Synthesis.xdl", "4f1c437019509e90ff7f9bcd2eafd996b3d41fafb1816cee17b8748349412c4c"),
)

XDL_TO_GRAPH: dict[str, str] = {
    "XDL_2_5ax_Synthesis.xdl": "Graph_2_No_NMR_No_Chromatography.json",
    "XDL_2_5bx_Synthesis.xdl": "Graph_2_No_NMR_No_Chromatography.json",
    "XDL_1_4a_Synthesis.xdl": "Graph_1_No_NMR_No_Chromatography.json",
    "XDL_1_4b_Synthesis.xdl": "Graph_1_No_NMR_No_Chromatography.json",
}

_REAGNET_OPEN_RE = re.compile(r"<\s*Reagnet\b")
_REAGNET_CLOSE_RE = re.compile(r"</\s*Reagnet\s*>")
_PER_EQ_RE = re.compile(r"\s*/\s*eq(?:uiv)?\.?\b", re.IGNORECASE)
_QTY_NUM_RE = re.compile(r"^([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(.+)$")

_PARAM_ATTR_MAP: dict[str, str] = {
    "volume": "volume",
    "amount": "amount",
    "mass": "mass",
    "temp": "temperature",
    "temperature": "temperature",
    "time": "duration",
    "pressure": "pressure",
    "stir_speed": "stir_speed",
    "repeats": "repeats",
}


def normalize_xdl_xml(raw_xml: str) -> tuple[str, list[str]]:
    """Normalize known upstream XDL XML tag typos (such as `<Reagnet>` -> `<Reagent>`)."""
    fixes: list[str] = []
    cleaned = raw_xml
    if _REAGNET_OPEN_RE.search(cleaned) or _REAGNET_CLOSE_RE.search(cleaned):
        cleaned = _REAGNET_OPEN_RE.sub("<Reagent", cleaned)
        cleaned = _REAGNET_CLOSE_RE.sub("</Reagent>", cleaned)
        fixes.append("Reagnet->Reagent")
    return cleaned, fixes


def parse_xdl_quantity(raw_val: str) -> Quantity | None:
    """Parse XDL attribute strings like `'10 mL'`, `'40 °C'`, `'500 mbar'`, `'1.0 mmol / eq'`."""
    s = str(raw_val).strip()
    if not s:
        return None
    stripped_eq = _PER_EQ_RE.sub("", s).strip()
    m = _QTY_NUM_RE.match(stripped_eq)
    if not m:
        try:
            fv = float(stripped_eq)
            if math.isfinite(fv):
                return Quantity(value=fv, unit="{counts}", raw_unit_str="counts")
        except ValueError:
            return None
        return None
    num = float(m.group(1))
    if not math.isfinite(num):
        return None
    u_part = m.group(2).strip()
    code = units.to_code(u_part, strict=False)
    if code not in units.KNOWN:
        return None
    return Quantity(value=round(num, 6), unit=code, raw_unit_str=s)


def _summarize_graph(graph_path: Path | None) -> dict[str, int]:
    if graph_path is None or not graph_path.is_file():
        return {"nodes": 0, "links": 0, "valves": 0, "pumps": 0, "reactors": 0}
    g = json.loads(graph_path.read_text(encoding="utf-8"))
    nodes = g.get("nodes") or []
    links = g.get("links") or g.get("edges") or []
    return {
        "nodes": len(nodes),
        "links": len(links),
        "valves": sum(1 for n in nodes if "valve" in str(n.get("type", "")).lower()),
        "pumps": sum(1 for n in nodes if "pump" in str(n.get("type", "")).lower()),
        "reactors": sum(1 for n in nodes if "reactor" in str(n.get("type", "")).lower()),
    }


class ChemputerXDL(Connector):
    source_id = "chemputer_xdl"
    dataset_id = "chemputer-modular-xdl-15080399"
    dataset_version = "Zenodo record 15080399"
    dataset_url = "https://doi.org/10.5281/zenodo.15080399"

    def fetch(self, raw_dir: Path | None = None, limit: int | None = None) -> Path:
        d = Path(raw_dir or self.raw_dir())
        for fname, sha in FILES:
            download(BASE_URL.format(key=fname), d / fname, sha256=sha)
        return d

    def convert(self, raw_dir: Path | None = None, limit: int | None = None) -> Iterator[Record]:
        d = Path(raw_dir or self.raw_dir())
        emitted = 0

        # Maintain deterministic order preferring XDL_2_5ax first, then XDL_1_4a, then any extra *.xdl
        preferred = [d / fname for fname, _ in FILES if fname.endswith(".xdl") and (d / fname).is_file()]
        others = sorted(
            p for p in d.glob("*.xdl") if p.is_file() and p not in preferred
        )
        xdl_files = preferred + others

        base_epoch = datetime(2025, 3, 24, 9, 0, 0, tzinfo=timezone.utc)

        for f_idx, xdl_path in enumerate(xdl_files):
            raw_xml = xdl_path.read_text(encoding="utf-8")
            norm_xml, typo_fixes = normalize_xdl_xml(raw_xml)
            root = ET.fromstring(norm_xml)
            xdl_sha = file_sha256(xdl_path)
            src_url = BASE_URL.format(key=xdl_path.name)

            graph_name = XDL_TO_GRAPH.get(xdl_path.name)
            graph_path = (d / graph_name) if graph_name and (d / graph_name).is_file() else None
            if graph_path is None:
                cand_graphs = sorted(d.glob("*Graph*.json"))
                graph_path = cand_graphs[0] if cand_graphs else None
            g_stats = _summarize_graph(graph_path)

            blueprints = root.findall(".//Blueprint")
            sections: list[tuple[str, ET.Element]] = []
            if blueprints:
                for bp in blueprints:
                    bp_id = bp.attrib.get("id") or "Blueprint"
                    sections.append((bp_id, bp))
            else:
                sections.append((xdl_path.stem, root))

            # Cap steps per blueprint when small sample limit is active so >=2 files/blueprints appear
            per_bp_step_cap = 4 if (limit is not None and limit <= 15) else None

            for bp_idx, (bp_id, bp_elem) in enumerate(sections):
                if limit is not None and emitted >= limit:
                    return
                proc_elem = bp_elem.find("Procedure")
                if proc_elem is None:
                    continue
                step_elems = list(proc_elem)
                if not step_elems:
                    continue

                reagent_elems = bp_elem.findall("./Reagents/*")
                reagent_names = [
                    r.attrib.get("name", "").strip()
                    for r in reagent_elems
                    if r.attrib.get("name")
                ]
                hw_elems = bp_elem.findall("./Hardware/Component")
                hw_ids = [c.attrib.get("id", "reactor") for c in hw_elems]

                run_id = f"{xdl_path.stem}_{bp_id}".lower()
                run_start = base_epoch + timedelta(hours=6 * f_idx + bp_idx)
                run_ts = run_start.strftime("%Y-%m-%dT%H:%M:%SZ")

                proto_tags = [
                    "campaign:chemputer_15080399",
                    f"run:{run_id}",
                    f"timestamp_utc:{run_ts}",
                    "event_kind:xdl_blueprint",
                    "actor:chemputer_workcell",
                ]
                if typo_fixes:
                    proto_tags.append(f"typo_normalized:{','.join(typo_fixes)}")

                proto_props: dict[str, Quantity] = {
                    "reagent_count": Quantity(
                        value=float(len(reagent_names)), unit="{counts}", raw_unit_str="counts"
                    ),
                    "blueprint_components": Quantity(
                        value=float(len(hw_ids)), unit="{counts}", raw_unit_str="counts"
                    ),
                }
                if g_stats["nodes"] > 0:
                    proto_props["hardware_nodes"] = Quantity(
                        value=float(g_stats["nodes"]), unit="{counts}", raw_unit_str="nodes"
                    )
                    proto_props["fluidic_links"] = Quantity(
                        value=float(g_stats["links"]), unit="{counts}", raw_unit_str="links"
                    )

                proto_title = f"Chemputer XDL {xdl_path.stem} :: Blueprint {bp_id}"
                proto_rec = new_record(
                    self.source_id,
                    self.dataset_id,
                    f"{xdl_path.stem}:{bp_id}",
                    Protocol(
                        title=proto_title,
                        n_steps=len(step_elems),
                        url=src_url,
                        domain="chemical_synthesis",
                    ),
                    license=self.source.license,
                    origin="real",
                    text=(
                        f"{proto_title} ({len(step_elems)} steps; reagents: {', '.join(reagent_names)}; "
                        f"topology nodes={g_stats['nodes']}, links={g_stats['links']})"
                    ),
                    properties=proto_props,
                    tags=proto_tags,
                    provenance=Provenance(
                        agent=AgentRef(type="robot", id="chemputer-xdl", name="Chemputer Modular Robot", version="XDL-2.0"),
                        recorded_utc=run_ts,
                        source_url=src_url,
                        source_file_sha256=xdl_sha,
                    ),
                )
                yield proto_rec
                emitted += 1

                elapsed_s = 0.0
                selected_steps = (
                    step_elems[:per_bp_step_cap] if per_bp_step_cap is not None else step_elems
                )
                for s_idx, st in enumerate(selected_steps, start=1):
                    if limit is not None and emitted >= limit:
                        return
                    op_tag = st.tag
                    vessel = (
                        st.attrib.get("vessel")
                        or st.attrib.get("from_vessel")
                        or st.attrib.get("rotavap_name")
                        or (hw_ids[0] if hw_ids else "reactor")
                    )
                    step_params: dict[str, Quantity | str] = {}
                    step_dur_s = 30.0
                    for attr_k, attr_v in st.attrib.items():
                        mapped_k = _PARAM_ATTR_MAP.get(attr_k.lower())
                        if mapped_k == "repeats":
                            try:
                                step_params["repeats"] = Quantity(
                                    value=float(attr_v), unit="{counts}", raw_unit_str="repeats"
                                )
                            except ValueError:
                                step_params[attr_k] = attr_v
                        elif mapped_k is not None:
                            q = parse_xdl_quantity(attr_v)
                            if q is not None:
                                step_params[mapped_k] = q
                                if units.dimension_of(q.unit) == "time" and q.value is not None:
                                    step_dur_s = max(1.0, units.convert(q.value, q.unit, "s"))
                            else:
                                step_params[attr_k] = attr_v
                        else:
                            step_params[attr_k] = attr_v

                    step_time = run_start + timedelta(seconds=elapsed_s + s_idx)
                    step_ts = step_time.strftime("%Y-%m-%dT%H:%M:%SZ")
                    elapsed_s += step_dur_s

                    kv_desc = ", ".join(f"{k}={v}" for k, v in st.attrib.items())
                    step_text = f"[{xdl_path.stem} · {bp_id} · Step {s_idx}] {op_tag} ({kv_desc})"

                    yield new_record(
                        self.source_id,
                        self.dataset_id,
                        f"{xdl_path.stem}:{bp_id}:step:{s_idx}",
                        ProtocolStep(
                            index=s_idx,
                            text=step_text,
                            action=op_tag.lower(),
                            params=step_params,
                        ),
                        license=self.source.license,
                        origin="real",
                        parent_id=proto_rec.record_id,
                        text=step_text,
                        tags=[
                            "campaign:chemputer_15080399",
                            f"run:{run_id}",
                            f"timestamp_utc:{step_ts}",
                            f"event_kind:xdl_{op_tag.lower()}",
                            f"actor:chemputer_{vessel}",
                        ],
                        provenance=Provenance(
                            agent=AgentRef(type="robot", id=f"chemputer-{vessel}", name="Chemputer Module"),
                            recorded_utc=step_ts,
                            source_url=src_url,
                            source_file_sha256=xdl_sha,
                        ),
                    )
                    emitted += 1


CONNECTOR = ChemputerXDL
