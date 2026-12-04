"""Chemotion Files ELN archival sample, container hierarchy, and revision logs. CC-BY-4.0."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Iterator

from ..canonical import file_sha256
from .. import units
from ..schema import AgentRef, Experiment, ProtocolStep, Provenance, Quantity, Record, new_record
from .base import Connector, download

CASE_001_URL = "https://zenodo.org/api/records/10577628/files/The_Chemotion_Files_Case_001_v02.zip/content"
CASE_001_ARCHIVE = "The_Chemotion_Files_Case_001_v02.zip"
CASE_001_SHA256 = "8ef9285206edd022154415f1e004c6dfbb09406e75ffe7259c13f9c5527b79ff"


def _extract_quill_text(body: object) -> str:
    if not isinstance(body, list):
        return ""
    chunks: list[str] = []
    for blk in body:
        if not isinstance(blk, dict):
            continue
        val = blk.get("value")
        if isinstance(val, dict) and isinstance(val.get("ops"), list):
            for op in val["ops"]:
                if isinstance(op, dict) and isinstance(op.get("insert"), str):
                    txt = " ".join(op["insert"].split())
                    if txt:
                        chunks.append(txt)
    return " ".join(chunks).strip()


def _norm_iso_utc(ts: str | None, fallback: str = "2024-01-25T11:15:23Z") -> str:
    if not ts or not str(ts).strip():
        return fallback
    s = str(ts).strip().replace(" ", "T")
    if s.endswith("Z") or "+" in s[10:] or "-" in s[10:]:
        return s
    return s + "Z"


def _iter_export_payloads(d: Path) -> Iterator[tuple[str, dict, str | None]]:
    """Yield `(archive_label, export_dict, file_sha256)` from zip archives or plain export.json."""
    zips = sorted(p for p in d.glob("*.zip") if p.is_file())
    for zp in zips:
        sha = file_sha256(zp)
        with zipfile.ZipFile(zp) as zf:
            if "export.json" in zf.namelist():
                yield zp.stem, json.loads(zf.read("export.json").decode("utf-8")), sha
    plain = d / "export.json"
    if plain.is_file():
        yield "chemotion_export", json.loads(plain.read_text(encoding="utf-8")), file_sha256(plain)


class ChemotionFiles(Connector):
    source_id = "chemotion_files"
    dataset_id = "chemotion-files-case001"
    dataset_version = "Zenodo record 10577628 (The_Chemotion_Files_Case_001_v02.zip)"
    dataset_url = "https://doi.org/10.5281/zenodo.10577628"

    def fetch(self, raw_dir: Path | None = None, limit: int | None = None) -> Path:
        d = Path(raw_dir or self.raw_dir())
        download(CASE_001_URL, d / CASE_001_ARCHIVE, sha256=CASE_001_SHA256)
        return d

    def convert(self, raw_dir: Path | None = None, limit: int | None = None) -> Iterator[Record]:
        d = Path(raw_dir or self.raw_dir())
        emitted = 0

        for archive_label, exp, f_sha in _iter_export_payloads(d):
            campaign_slug = (
                "chemotion_case_001"
                if "001" in archive_label or archive_label == "chemotion_export"
                else archive_label.lower()
            )
            klasses = exp.get("Labimotion::ElementKlass") or {}
            molecules = exp.get("Molecule") or {}
            mol_names_raw = exp.get("MoleculeName") or {}
            samples = exp.get("Sample") or {}
            containers = exp.get("Container") or {}
            chemicals = exp.get("Chemical") or {}
            plans = exp.get("ResearchPlan") or {}
            attachments = exp.get("Attachment") or {}
            collections = exp.get("Collection") or {}

            mol_name_by_mid: dict[str, str] = {}
            for mn in mol_names_raw.values():
                if isinstance(mn, dict) and mn.get("molecule_id") and mn.get("name"):
                    mol_name_by_mid.setdefault(str(mn["molecule_id"]), str(mn["name"]).strip())

            cas_by_sid: dict[str, str] = {}
            for ch in chemicals.values():
                if isinstance(ch, dict) and ch.get("sample_id") and ch.get("cas"):
                    cas_by_sid[str(ch["sample_id"])] = str(ch["cas"]).strip()

            containers_by_sid: dict[str, list[dict]] = {}
            for cid, cont in containers.items():
                if isinstance(cont, dict) and cont.get("containable_type") == "Sample":
                    sid = str(cont.get("containable_id") or "")
                    c_copy = dict(cont)
                    c_copy["_uuid"] = cid
                    containers_by_sid.setdefault(sid, []).append(c_copy)

            sample_klass_rev = 0
            for kl in klasses.values():
                if isinstance(kl, dict) and kl.get("name") == "sample":
                    pt = (kl.get("properties_template") or {}).get("eln") or {}
                    sample_klass_rev = int(pt.get("current_revision") or 0)

            coll_labels = [
                str(c.get("label"))
                for c in collections.values()
                if isinstance(c, dict) and c.get("label")
            ]
            coll_str = coll_labels[0] if coll_labels else campaign_slug

            # 1) Emit ResearchPlan parent Experiment record (or synthetic collection header if absent)
            plan_items = list(plans.items()) or [
                (
                    f"{campaign_slug}_eln_root",
                    {
                        "name": f"Chemotion ELN {coll_str}",
                        "created_at": "2024-01-25T11:15:23.754Z",
                        "updated_at": "2024-01-26T12:12:28.188Z",
                        "body": [],
                    },
                )
            ]
            rp_uuid, rp_obj = plan_items[0]
            run_id = f"{campaign_slug}_{str(rp_uuid)[:8]}"
            rp_created = _norm_iso_utc(rp_obj.get("created_at"))
            rp_updated = _norm_iso_utc(rp_obj.get("updated_at"), fallback=rp_created)
            rp_title = str(rp_obj.get("name") or f"Chemotion ELN {coll_str}").strip()
            rp_prose = _extract_quill_text(rp_obj.get("body"))
            att_count = len(attachments)
            desc = (
                f"Chemotion ELN ResearchPlan in collection '{coll_str}' "
                f"({len(samples)} samples, {len(containers)} containers, {att_count} attachments). "
                + (rp_prose[:240] if rp_prose else "")
            ).strip()

            exp_props = {
                "sample_count": Quantity(
                    value=float(len(samples)), unit="{counts}", raw_unit_str="counts"
                ),
                "container_count": Quantity(
                    value=float(len(containers)), unit="{counts}", raw_unit_str="counts"
                ),
                "element_klass_count": Quantity(
                    value=float(len(klasses)), unit="{counts}", raw_unit_str="counts"
                ),
            }
            exp_rec = new_record(
                self.source_id,
                self.dataset_id,
                f"{campaign_slug}:plan:{rp_uuid}",
                Experiment(title=rp_title, description=desc),
                license=self.source.license,
                origin="real",
                text=f"{rp_title} — {desc}",
                properties=exp_props,
                tags=[
                    f"campaign:{campaign_slug}",
                    f"run:{run_id}",
                    f"timestamp_utc:{rp_created}",
                    "event_kind:eln_research_plan",
                    "actor:chemotion_eln",
                ],
                provenance=Provenance(
                    agent=AgentRef(type="software", id="chemotion-eln", name="Chemotion ELN", version="1.2.1"),
                    recorded_utc=rp_updated,
                    source_url=CASE_001_URL,
                    source_file_sha256=f_sha,
                ),
            )
            if limit is not None and emitted >= limit:
                return
            yield exp_rec
            emitted += 1

            # 2) Emit ElementKlass schema release audit step if klasses exist
            if klasses:
                if limit is not None and emitted >= limit:
                    return
                first_kl_uuid, first_kl = next(iter(klasses.items()))
                kl_ts = _norm_iso_utc(first_kl.get("released_at") or first_kl.get("created_at"))
                kl_names = ", ".join(
                    sorted(str(v.get("name")) for v in klasses.values() if isinstance(v, dict) and v.get("name"))
                )
                step_text = (
                    f"[{campaign_slug} · ELN Schema] Release Labimotion ElementKlass definitions "
                    f"({kl_names}; revision {sample_klass_rev})"
                )
                yield new_record(
                    self.source_id,
                    self.dataset_id,
                    f"{campaign_slug}:klass:{first_kl_uuid}",
                    ProtocolStep(
                        index=0,
                        text=step_text,
                        action="release_eln_schema",
                        params={
                            "klass_count": Quantity(
                                value=float(len(klasses)), unit="{counts}", raw_unit_str="counts"
                            ),
                            "current_revision": Quantity(
                                value=float(sample_klass_rev), unit="{counts}", raw_unit_str="counts"
                            ),
                            "klass_names": kl_names,
                        },
                    ),
                    license=self.source.license,
                    origin="real",
                    parent_id=exp_rec.record_id,
                    text=step_text,
                    tags=[
                        f"campaign:{campaign_slug}",
                        f"run:{run_id}",
                        f"timestamp_utc:{kl_ts}",
                        "event_kind:eln_klass_release",
                        "actor:labimotion_registry",
                    ],
                    provenance=Provenance(
                        agent=AgentRef(type="software", id="chemotion-eln", name="Chemotion ELN", version="1.2.1"),
                        recorded_utc=kl_ts,
                        source_url=CASE_001_URL,
                        source_file_sha256=f_sha,
                    ),
                )
                emitted += 1

            # 3) Emit chronologically ordered Sample + Container + Molecule revision logs
            ordered_samples = sorted(
                samples.items(),
                key=lambda kv: (_norm_iso_utc(kv[1].get("created_at")), kv[0]),
            )
            for idx, (s_uuid, s_obj) in enumerate(ordered_samples, start=1):
                if limit is not None and emitted >= limit:
                    return
                mol_id = str(s_obj.get("molecule_id") or "")
                mol = molecules.get(mol_id) if isinstance(molecules.get(mol_id), dict) else {}
                chem_name = (
                    str(s_obj.get("name") or "").strip()
                    or str(mol.get("iupac_name") or "").strip()
                    or mol_name_by_mid.get(mol_id, "")
                    or str(s_obj.get("external_label") or f"sample_{s_uuid[:8]}")
                )
                inchikey = str(mol.get("inchikey") or "").strip()
                formula = str(mol.get("sum_formular") or "").strip()
                cas = cas_by_sid.get(s_uuid, "")
                s_conts = containers_by_sid.get(s_uuid, [])
                cont_types = sorted(
                    {str(c.get("container_type") or "unknown") for c in s_conts}
                )
                cont_summary = "/".join(cont_types) if cont_types else "unassigned"

                s_created = _norm_iso_utc(s_obj.get("created_at"), fallback=rp_created)
                s_updated = _norm_iso_utc(s_obj.get("updated_at"), fallback=s_created)

                step_params: dict[str, Quantity | str] = {
                    "chemical_name": chem_name,
                    "container_hierarchy": cont_summary,
                }
                if inchikey:
                    step_params["inchikey"] = inchikey
                if cas:
                    step_params["cas"] = cas

                raw_amt = s_obj.get("target_amount_value")
                raw_unit = str(s_obj.get("target_amount_unit") or "g").strip()
                if raw_amt is not None and math.isfinite(float(raw_amt)):
                    u_code = units.to_code(raw_unit, strict=False)
                    if u_code in units.KNOWN:
                        step_params["target_amount"] = Quantity(
                            value=round(float(raw_amt), 6),
                            unit=u_code,
                            raw_unit_str=raw_unit,
                        )

                props: dict[str, Quantity] = {
                    "container_nodes": Quantity(
                        value=float(len(s_conts)), unit="{counts}", raw_unit_str="counts"
                    ),
                }
                mw = mol.get("molecular_weight")
                if mw is not None and math.isfinite(float(mw)) and float(mw) > 0:
                    props["molecular_weight"] = Quantity(
                        value=round(float(mw), 5), unit="g/mol", raw_unit_str="g/mol"
                    )
                purity = s_obj.get("purity")
                if purity is not None and str(purity).strip() != "":
                    try:
                        pf = float(purity)
                        if math.isfinite(pf):
                            props["purity"] = Quantity(
                                value=round(pf * 100.0 if pf <= 1.0 else pf, 3),
                                unit="%",
                                raw_unit_str="fraction",
                            )
                    except (TypeError, ValueError):
                        pass

                step_text = (
                    f"[{campaign_slug} · Sample {idx} ({s_uuid[:8]})] Register ELN sample '{chem_name}' "
                    f"({formula or 'unknown formula'}, InChIKey={inchikey or 'n/a'}, CAS={cas or 'n/a'}) "
                    f"in {len(s_conts)} container node(s) ({cont_summary})"
                )
                yield new_record(
                    self.source_id,
                    self.dataset_id,
                    f"{campaign_slug}:sample:{s_uuid}",
                    ProtocolStep(
                        index=idx,
                        text=step_text,
                        action="register_eln_sample",
                        params=step_params,
                    ),
                    license=self.source.license,
                    origin="real",
                    parent_id=exp_rec.record_id,
                    text=step_text,
                    properties=props,
                    tags=[
                        f"campaign:{campaign_slug}",
                        f"run:{run_id}",
                        f"timestamp_utc:{s_updated}",
                        "event_kind:eln_sample_revision",
                        "actor:chemotion_eln",
                    ],
                    provenance=Provenance(
                        agent=AgentRef(type="software", id="chemotion-eln", name="Chemotion ELN", version="1.2.1"),
                        recorded_utc=s_updated,
                        source_url=CASE_001_URL,
                        source_file_sha256=f_sha,
                    ),
                )
                emitted += 1


CONNECTOR = ChemotionFiles
