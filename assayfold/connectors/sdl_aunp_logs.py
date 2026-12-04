"""KIST autonomous gold nanoparticle synthesis JSON logs & UV-Vis spectra. CC-BY-4.0."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Iterator
import zipfile

from .. import units
from ..canonical import file_sha256
from ..schema import AgentRef, Experiment, Provenance, Quantity, Record, Spectrum, new_record
from .base import Connector, download

URL = "https://zenodo.org/api/records/17786205/files/TrainSet_withAL.zip/content"
ARCHIVE = "TrainSet_withAL.zip"
SHA256 = "c8932d2b05aa83091048516e68a71ca321c4ecc3f1ef2a9902fba2489c781895"

_UV_NAME_TS_RE = re.compile(r"(\d{8})_(\d{6})")
_PCT_RE = re.compile(r"([-+]?\d*\.?\d+)")


def _parse_kist_dt(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _parse_uv_filename_dt(name: object) -> datetime | None:
    if not isinstance(name, str):
        return None
    m = _UV_NAME_TS_RE.search(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(
            tzinfo=timezone.utc
        )
    except ValueError:
        return None


def _extract_numeric(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val) if math.isfinite(float(val)) else None
    if isinstance(val, dict) and "Value" in val:
        return _extract_numeric(val["Value"])
    if isinstance(val, str):
        try:
            fv = float(val.strip())
            return fv if math.isfinite(fv) else None
        except ValueError:
            return None
    return None


def _iter_aunp_jsons(d: Path) -> Iterator[tuple[str, dict, str]]:
    zp = d / ARCHIVE
    if zp.is_file():
        f_sha = file_sha256(zp)
        with zipfile.ZipFile(zp) as zf:
            j_names = [
                n for n in zf.namelist() if n.endswith(".json") and not n.endswith("/")
            ]
            loaded: list[tuple[datetime, int, str, dict]] = []
            for n in j_names:
                obj = json.loads(zf.read(n).decode("utf-8"))
                stem = Path(n).stem
                num_idx = int(re.sub(r"\D+", "", stem) or "0")
                dt = _parse_kist_dt((obj.get("metadata") or {}).get("jobStartTime")) or datetime(
                    2025, 3, 10, tzinfo=timezone.utc
                )
                loaded.append((dt, num_idx, stem, obj))
            # Sort chronologically by jobStartTime then run index
            loaded.sort(key=lambda item: (item[0], item[1], item[2]))
            for _, _, stem, obj in loaded:
                yield stem, obj, f_sha
        return

    for jp in sorted(d.glob("*.json"), key=lambda p: (int(re.sub(r"\D+", "", p.stem) or "0"), p.stem)):
        yield jp.stem, json.loads(jp.read_text(encoding="utf-8")), file_sha256(jp)


class SDLAuNPLogs(Connector):
    source_id = "sdl_aunp_logs"
    dataset_id = "sdl-aunp-kist-17786205"
    dataset_version = "Zenodo record 17786205 (TrainSet_withAL.zip)"
    dataset_url = "https://doi.org/10.5281/zenodo.17786205"

    def fetch(self, raw_dir: Path | None = None, limit: int | None = None) -> Path:
        d = Path(raw_dir or self.raw_dir())
        download(URL, d / ARCHIVE, sha256=SHA256)
        return d

    def convert(self, raw_dir: Path | None = None, limit: int | None = None) -> Iterator[Record]:
        d = Path(raw_dir or self.raw_dir())
        emitted = 0

        for stem, job, f_sha in _iter_aunp_jsons(d):
            if limit is not None and emitted >= limit:
                return
            meta = job.get("metadata") or {}
            algo = job.get("algorithm") or {}
            proc = (job.get("process") or {}).get("Synthesis") or []
            uv_root = (job.get("result") or {}).get("UV_GetAbs") or {}
            uv_hyp = uv_root.get("Hyperparameter") or {}
            uv_data = uv_root.get("Data") or {}

            campaign_id = "kist_aunp_active_learning"
            run_id = f"kist_aunp_run_{stem}"

            start_dt = _parse_kist_dt(meta.get("jobStartTime")) or _parse_kist_dt(
                meta.get("jobSubmitTime")
            ) or datetime(2025, 3, 10, 10, 37, 46, tzinfo=timezone.utc)
            finish_dt = _parse_kist_dt(meta.get("jobFinishTime")) or _parse_uv_filename_dt(
                uv_data.get("Name")
            )
            if finish_dt is None or finish_dt < start_dt:
                finish_dt = start_dt

            start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            finish_iso = finish_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

            props: dict[str, Quantity] = {}
            amb_t = _extract_numeric(meta.get("temperature"))
            if amb_t is not None:
                props["ambient_temperature"] = Quantity(
                    value=amb_t, unit="Cel", raw_unit_str="Cel"
                )
            hum_raw = str(meta.get("humidity") or "")
            m_hum = _PCT_RE.search(hum_raw)
            if m_hum:
                props["ambient_humidity"] = Quantity(
                    value=float(m_hum.group(1)), unit="%", raw_unit_str="%"
                )
            wait_s = _extract_numeric(meta.get("jobWaitingTime(sec)"))
            if wait_s is not None:
                props["job_waiting_time"] = Quantity(
                    value=wait_s, unit="s", raw_unit_str="sec"
                )
            tat_s = _extract_numeric(meta.get("jobTurnAroundTime(sec)"))
            if tat_s is None and finish_dt > start_dt:
                tat_s = (finish_dt - start_dt).total_seconds()
            if tat_s is not None:
                props["job_turnaround_time"] = Quantity(
                    value=round(tat_s, 3), unit="s", raw_unit_str="sec"
                )

            robot_id = "dsr01"
            stirrer_name = "IKA_RET_0"
            n_tasks = 0
            for blk in proc:
                for task_item in blk.get("Data") or []:
                    n_tasks += 1
                    t_name = str(task_item.get("Task") or "")
                    t_data = task_item.get("Data") or {}
                    dev = t_data.get("Device") or {}
                    if isinstance(dev, dict) and dev.get("Id"):
                        robot_id = str(dev["Id"])
                    if t_name == "BatchSynthesis_Heat":
                        tv = _extract_numeric(t_data.get("Temperature"))
                        raw_dim = str((t_data.get("Temperature") or {}).get("Dimension") or "ºC")
                        if tv is not None:
                            props["synthesis_temperature"] = Quantity(
                                value=tv,
                                unit=units.to_code(raw_dim, strict=False),
                                raw_unit_str=raw_dim,
                            )
                    elif t_name == "BatchSynthesis_Stir":
                        sv = _extract_numeric(t_data.get("StirRate"))
                        if sv is not None:
                            props["stir_rate"] = Quantity(
                                value=sv, unit="{rpm}", raw_unit_str="rpm"
                            )
                    elif t_name == "BatchSynthesis_AddSolution":
                        sol = re.sub(r"[^a-z0-9]+", "_", str(t_data.get("Solution") or "reagent").lower()).strip("_")
                        vol_v = _extract_numeric(t_data.get("Volume"))
                        if vol_v is not None:
                            props[f"volume_{sol}"] = Quantity(
                                value=vol_v, unit="uL", raw_unit_str="uL"
                            )
                        inj_v = _extract_numeric(t_data.get("Injectionrate"))
                        if inj_v is not None and "injection_rate" not in props:
                            props["injection_rate"] = Quantity(
                                value=inj_v, unit="uL/s", raw_unit_str="uL/s"
                            )
                    elif t_name == "BatchSynthesis_React":
                        rv = _extract_numeric(t_data.get("Time"))
                        if rv is not None:
                            props["reaction_time"] = Quantity(
                                value=rv, unit="s", raw_unit_str="sec"
                            )

            props["robot_task_count"] = Quantity(
                value=float(n_tasks), unit="{counts}", raw_unit_str="tasks"
            )
            lmax = _extract_numeric(uv_data.get("lambdamax"))
            peak_abs = _extract_numeric(uv_data.get("intensity"))
            if lmax is not None:
                props["plasmon_lambda_max"] = Quantity(
                    value=round(lmax, 4), unit="nm", raw_unit_str="nm"
                )
            if peak_abs is not None:
                props["peak_absorbance"] = Quantity(
                    value=round(peak_abs, 6), unit="1", raw_unit_str="absorbance"
                )

            surrogate = str(algo.get("surrogateModel") or "GPC")
            sampling = str(algo.get("sampling_method") or "active")
            title = f"KIST Autonomous AuNP Synthesis Run #{stem} ({surrogate}/{sampling})"
            desc = (
                f"Autonomous batch AuNP synthesis via robot arm {robot_id} and {stirrer_name} "
                f"({n_tasks} hardware tasks; lambda_max={lmax} nm, peak_abs={peak_abs})"
            )

            exp_rec = new_record(
                self.source_id,
                self.dataset_id,
                f"trainset:{stem}:synthesis",
                Experiment(title=title, description=desc),
                license=self.source.license,
                origin="real",
                text=f"{title} — {desc}",
                properties=props,
                tags=[
                    f"campaign:{campaign_id}",
                    f"run:{run_id}",
                    f"timestamp_utc:{start_iso}",
                    "event_kind:sdl_autonomous_synthesis",
                    f"actor:{robot_id}_and_{stirrer_name.lower()}",
                    f"surrogate:{surrogate}",
                ],
                provenance=Provenance(
                    agent=AgentRef(type="robot", id=robot_id, name="Doosan M0609 Autonomous Synthesis Cell"),
                    recorded_utc=start_iso,
                    source_url=URL,
                    source_file_sha256=f_sha,
                ),
            )
            yield exp_rec
            emitted += 1
            if limit is not None and emitted >= limit:
                return

            # Emit paired UV-Vis absorbance spectrum record sliced to [WavelengthMin, WavelengthMax]
            raw_wl = uv_data.get("Wavelength") or []
            raw_abs = uv_data.get("RawSpectrum") or []
            wl_min = _extract_numeric(uv_hyp.get("WavelengthMin")) or 300.0
            wl_max = _extract_numeric(uv_hyp.get("WavelengthMax")) or 850.0
            pairs = [
                (round(float(x), 3), round(float(y), 5))
                for x, y in zip(raw_wl, raw_abs)
                if x is not None
                and y is not None
                and math.isfinite(float(x))
                and math.isfinite(float(y))
                and wl_min <= float(x) <= wl_max
            ]
            # Stride by 12 (~115-140 points across 300-850 nm) to preserve plasmon peak shape compactly
            if len(pairs) > 140:
                stride = max(1, len(pairs) // 128)
                pairs = pairs[::stride]
            if pairs:
                xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
                spec_props: dict[str, Quantity] = {}
                if lmax is not None:
                    spec_props["plasmon_lambda_max"] = Quantity(
                        value=round(lmax, 4), unit="nm", raw_unit_str="nm"
                    )
                if peak_abs is not None:
                    spec_props["peak_absorbance"] = Quantity(
                        value=round(peak_abs, 6), unit="1", raw_unit_str="absorbance"
                    )
                peaks = (
                    [{"wavelength_nm": round(lmax, 3), "absorbance": round(peak_abs, 5)}]
                    if (lmax is not None and peak_abs is not None)
                    else []
                )
                yield new_record(
                    self.source_id,
                    self.dataset_id,
                    f"trainset:{stem}:uv_vis",
                    Spectrum(
                        technique="UV-Vis",
                        x_unit="nm",
                        y_unit="1",
                        x=xs,
                        y=ys,
                        peaks=peaks,
                    ),
                    license=self.source.license,
                    origin="real",
                    parent_id=exp_rec.record_id,
                    text=f"USB2000+ UV-Vis absorbance spectrum for KIST AuNP Run #{stem} (lambda_max={lmax} nm)",
                    properties=spec_props,
                    tags=[
                        f"campaign:{campaign_id}",
                        f"run:{run_id}",
                        f"timestamp_utc:{finish_iso}",
                        "event_kind:sdl_uv_vis_characterization",
                        "actor:usb2000_uv_vis_spectrometer",
                    ],
                    provenance=Provenance(
                        agent=AgentRef(type="instrument", id="usb2000plus", name="Ocean Optics USB2000+"),
                        recorded_utc=finish_iso,
                        source_url=URL,
                        source_file_sha256=f_sha,
                    ),
                )
                emitted += 1


CONNECTOR = SDLAuNPLogs
