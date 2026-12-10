"""Self-Driving Lab thin-film alloy campaign & gantry/pump operation logs. CC-BY-4.0."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import re
from typing import Iterator
import zipfile

from ..canonical import file_sha256
from ..schema import AgentRef, Experiment, Observation, Provenance, Quantity, Record, Uncertainty, new_record
from .base import Connector, download

URL = "https://zenodo.org/api/records/16901298/files/Experiment_Data.zip/content"
ARCHIVE = "Experiment_Data.zip"
SHA256 = "772f86d5dae80388f03f63b1ec041285fd767b2d21347e74cb5c95b98b23c3c8"

_LOG_LINE_RE = re.compile(r"^(\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}:\d{2})\s+-\s+\w+\s+-\s+(.*)$")
_RUN_START_RE = re.compile(r"^RUN\s+(\d+)\s*x\s*(\d+)\s*$")
_RUN_DONE_RE = re.compile(r"^RUN\s+(\d+)\s*x\s*(\d+)\s*:\s*COMPLETED\s*$")
_OPT_VARS_RE = re.compile(
    r"Ni\s+([-+]?\d*\.?\d+)\s*M,\s*Fe\s+([-+]?\d*\.?\d+)\s*M,\s*"
    r"i_dep\s+([-+]?\d*\.?\d+)\s*mA/cm.*?,\s*t_dep\s+([-+]?\d*\.?\d+)\s*s"
)
_DOSING_RE = re.compile(
    r"Water:\s*([-+]?\d*\.?\d+)\s*mL,\s*Ni:\s*([-+]?\d*\.?\d+)\s*mL\s*&\s*Fe:\s*([-+]?\d*\.?\d+)\s*mL"
)
_PUMP_START_RE = re.compile(
    r"Starting\s+(withdrawal|infusion)\s+of\s+([-+]?\d*\.?\d+)\s*mL\s+at\s+([-+]?\d*\.?\d+)\s*mL/min",
    re.IGNORECASE,
)
_AVG_POT_RE = re.compile(r"Average\s+Potential:\s*([-+]?\d*\.?\d+)\s*V", re.IGNORECASE)
_CI_POT_RE = re.compile(r"Confidence\s+Interval:\s*[^\d\-+]*([-+]?\d*\.?\d+)\s*V", re.IGNORECASE)
_OCP_RE = re.compile(r"OCP\s*\(V\):\s*([-+]?\d*\.?\d+)", re.IGNORECASE)
_RPOL_RE = re.compile(r"Polarization\s+Resistance\s*\(Ohm\):\s*([-+]?\d*\.?\d+)", re.IGNORECASE)


def _parse_log_ts(raw_ts: str) -> datetime:
    return datetime.strptime(raw_ts.strip(), "%d-%m-%Y %H:%M:%S").replace(tzinfo=timezone.utc)


def _parse_cell_metrics(
    cp_text: str | None, lpr_text: str | None
) -> dict[str, tuple[float, float | None]]:
    out: dict[str, tuple[float, float | None]] = {}
    if cp_text:
        m_avg = _AVG_POT_RE.search(cp_text)
        m_ci = _CI_POT_RE.search(cp_text)
        if m_avg:
            ci = float(m_ci.group(1)) if m_ci else None
            out["avg_deposition_potential_v"] = (float(m_avg.group(1)), ci)
    if lpr_text:
        m_ocp = _OCP_RE.search(lpr_text)
        m_rp = _RPOL_RE.search(lpr_text)
        if m_ocp:
            out["ocp_potential_v"] = (float(m_ocp.group(1)), None)
        if m_rp:
            out["polarization_resistance_ohm"] = (float(m_rp.group(1)), None)
    return out


def parse_campaign_runs(log_text: str, campaign_id: str = "campaign_1") -> list[dict]:
    """Parse chronological `RUN r x c` hardware blocks from `LOG_Campaign*.txt`."""
    runs: list[dict] = []
    cur: dict | None = None
    seq_num = 0

    for line in log_text.splitlines():
        m_line = _LOG_LINE_RE.match(line.strip())
        if not m_line:
            continue
        ts = _parse_log_ts(m_line.group(1))
        msg = m_line.group(2).strip()

        m_start = _RUN_START_RE.match(msg)
        if m_start:
            if cur is not None:
                runs.append(cur)
            seq_num += 1
            r_idx, c_idx = int(m_start.group(1)), int(m_start.group(2))
            cur = {
                "campaign_id": campaign_id,
                "seq_num": seq_num,
                "grid_row": r_idx,
                "grid_col": c_idx,
                "start_dt": ts,
                "end_dt": ts,
                "completed": False,
                "gantry_cmds": 0,
                "pump_ops": 0,
                "pump_flow_ml_min": None,
                "ni_m": None,
                "fe_m": None,
                "i_dep_ma_cm2": None,
                "t_dep_s": None,
                "water_ml": None,
                "ni_vol_ml": None,
                "fe_vol_ml": None,
            }
            continue

        if cur is None:
            continue

        cur["end_dt"] = ts
        if msg.startswith("Command sent:"):
            cur["gantry_cmds"] += 1
            continue

        m_opt = _OPT_VARS_RE.search(msg)
        if m_opt:
            cur["ni_m"] = float(m_opt.group(1))
            cur["fe_m"] = float(m_opt.group(2))
            cur["i_dep_ma_cm2"] = float(m_opt.group(3))
            cur["t_dep_s"] = float(m_opt.group(4))
            continue

        m_dos = _DOSING_RE.search(msg)
        if m_dos:
            cur["water_ml"] = float(m_dos.group(1))
            cur["ni_vol_ml"] = float(m_dos.group(2))
            cur["fe_vol_ml"] = float(m_dos.group(3))
            continue

        m_pump = _PUMP_START_RE.search(msg)
        if m_pump:
            cur["pump_ops"] += 1
            cur["pump_flow_ml_min"] = float(m_pump.group(3))
            continue

        if _RUN_DONE_RE.match(msg):
            cur["completed"] = True
            runs.append(cur)
            cur = None

    if cur is not None:
        runs.append(cur)
    return runs


class SDLThinFilmLogs(Connector):
    source_id = "sdl_thinfilm_logs"
    dataset_id = "sdl-thinfilm-16901298"
    dataset_version = "Zenodo record 16901298 (Experiment_Data.zip)"
    dataset_url = "https://doi.org/10.5281/zenodo.16901298"

    def fetch(self, raw_dir: Path | None = None, limit: int | None = None) -> Path:
        d = Path(raw_dir or self.raw_dir())
        download(URL, d / ARCHIVE, sha256=SHA256)
        return d

    def convert(self, raw_dir: Path | None = None, limit: int | None = None) -> Iterator[Record]:
        d = Path(raw_dir or self.raw_dir())
        emitted = 0

        zp = d / ARCHIVE
        if zp.is_file():
            f_sha = file_sha256(zp)
            with zipfile.ZipFile(zp) as zf:
                names = set(zf.namelist())
                log_text = zf.read("Experiment_Data/02_LOGs&Models/LOG_Campaign1.txt").decode(
                    "utf-8", errors="replace"
                )
                runs = parse_campaign_runs(log_text, campaign_id="thinfilm_campaign_1")
                for run in runs:
                    if limit is not None and emitted >= limit:
                        return
                    run_tag = f"RUN_{run['seq_num']:02d}"
                    cp_key = f"Experiment_Data/CPs/{run_tag}/Deposition_Stats_CELL1.txt"
                    lpr_key = f"Experiment_Data/LPRs/{run_tag}/LPR_Resistance_CELL1.txt"
                    cp_txt = zf.read(cp_key).decode("latin-1") if cp_key in names else None
                    lpr_txt = zf.read(lpr_key).decode("latin-1") if lpr_key in names else None
                    for rec in self._emit_run_records(run, cp_txt, lpr_txt, f_sha):
                        if limit is not None and emitted >= limit:
                            return
                        yield rec
                        emitted += 1
            return

        # Plain-directory fallback for offline unit testing
        log_file = d / "LOG_Campaign1.txt"
        if log_file.is_file():
            f_sha = file_sha256(log_file)
            runs = parse_campaign_runs(
                log_file.read_text(encoding="utf-8", errors="replace"),
                campaign_id="thinfilm_campaign_1",
            )
            for run in runs:
                run_tag = f"RUN_{run['seq_num']:02d}"
                cp_p = d / "CPs" / run_tag / "Deposition_Stats_CELL1.txt"
                lpr_p = d / "LPRs" / run_tag / "LPR_Resistance_CELL1.txt"
                cp_txt = cp_p.read_text(encoding="latin-1") if cp_p.is_file() else None
                lpr_txt = lpr_p.read_text(encoding="latin-1") if lpr_p.is_file() else None
                for rec in self._emit_run_records(run, cp_txt, lpr_txt, f_sha):
                    if limit is not None and emitted >= limit:
                        return
                    yield rec
                    emitted += 1

    def _emit_run_records(
        self, run: dict, cp_txt: str | None, lpr_txt: str | None, f_sha: str
    ) -> list[Record]:
        seq = run["seq_num"]
        campaign_id = run["campaign_id"]
        run_id = f"{campaign_id}_run_{seq:02d}"
        start_iso = run["start_dt"].strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = run["end_dt"].strftime("%Y-%m-%dT%H:%M:%SZ")
        wall_s = max(0.0, (run["end_dt"] - run["start_dt"]).total_seconds())

        props: dict[str, Quantity] = {
            "wall_duration": Quantity(value=round(wall_s, 2), unit="s", raw_unit_str="s"),
            "gantry_commands": Quantity(
                value=float(run["gantry_cmds"]), unit="{counts}", raw_unit_str="commands"
            ),
            "pump_operations": Quantity(
                value=float(run["pump_ops"]), unit="{counts}", raw_unit_str="operations"
            ),
        }
        if run["ni_m"] is not None:
            props["ni_concentration"] = Quantity(
                value=run["ni_m"], unit="mol/L", raw_unit_str="M"
            )
        if run["fe_m"] is not None:
            props["fe_concentration"] = Quantity(
                value=run["fe_m"], unit="mol/L", raw_unit_str="M"
            )
        if run["i_dep_ma_cm2"] is not None:
            props["deposition_current_density"] = Quantity(
                value=run["i_dep_ma_cm2"], unit="mA/cm2", raw_unit_str="mA/cm2"
            )
        if run["t_dep_s"] is not None:
            props["deposition_time"] = Quantity(
                value=run["t_dep_s"], unit="s", raw_unit_str="s"
            )
        if run["water_ml"] is not None:
            props["water_volume"] = Quantity(
                value=run["water_ml"], unit="mL", raw_unit_str="mL"
            )
        if run["ni_vol_ml"] is not None:
            props["ni_electrolyte_volume"] = Quantity(
                value=run["ni_vol_ml"], unit="mL", raw_unit_str="mL"
            )
        if run["fe_vol_ml"] is not None:
            props["fe_electrolyte_volume"] = Quantity(
                value=run["fe_vol_ml"], unit="mL", raw_unit_str="mL"
            )
        if run["pump_flow_ml_min"] is not None:
            props["pump_flow_rate"] = Quantity(
                value=run["pump_flow_ml_min"], unit="mL/min", raw_unit_str="mL/min"
            )

        metrics = _parse_cell_metrics(cp_txt, lpr_txt)
        if "avg_deposition_potential_v" in metrics:
            avg_v, ci_v = metrics["avg_deposition_potential_v"]
            unc = (
                Uncertainty(
                    kind="interval",
                    low=round(avg_v - abs(ci_v), 6),
                    high=round(avg_v + abs(ci_v), 6),
                    method="95% CI",
                )
                if ci_v is not None and math.isfinite(ci_v)
                else None
            )
            props["avg_deposition_potential"] = Quantity(
                value=avg_v, unit="V", raw_unit_str="V", uncertainty=unc
            )

        title = f"SDL Thin-Film Campaign 1 RUN {seq:02d} (Grid {run['grid_row']}x{run['grid_col']})"
        desc = (
            f"Ni={run['ni_m']} M, Fe={run['fe_m']} M, i_dep={run['i_dep_ma_cm2']} mA/cm2, "
            f"t_dep={run['t_dep_s']} s; {run['gantry_cmds']} gantry moves, {run['pump_ops']} syringe-pump strokes "
            f"({wall_s:.0f} s total runtime)"
        )

        exp_rec = new_record(
            self.source_id,
            self.dataset_id,
            f"{campaign_id}:run:{seq:02d}",
            Experiment(title=title, description=desc),
            license=self.source.license,
            origin="real",
            text=f"{title} — {desc}",
            properties=props,
            tags=[
                f"campaign:{campaign_id}",
                f"run:{run_id}",
                f"timestamp_utc:{start_iso}",
                "event_kind:sdl_run_execution",
                "actor:sdl_gantry_and_syringe_pumps",
            ],
            provenance=Provenance(
                agent=AgentRef(type="robot", id="sdl-thinfilm-workcell", name="Thin-Film SDL Gantry/Pump"),
                recorded_utc=start_iso,
                source_url=URL,
                source_file_sha256=f_sha,
            ),
        )
        out = [exp_rec]

        if "polarization_resistance_ohm" in metrics:
            rp_ohm, _ = metrics["polarization_resistance_ohm"]
            obs_props: dict[str, Quantity] = {}
            if "ocp_potential_v" in metrics:
                ocp_v, _ = metrics["ocp_potential_v"]
                obs_props["open_circuit_potential"] = Quantity(
                    value=ocp_v, unit="V", raw_unit_str="V"
                )
            if "avg_deposition_potential" in props:
                obs_props["avg_deposition_potential"] = props["avg_deposition_potential"]

            obs_rec = new_record(
                self.source_id,
                self.dataset_id,
                f"{campaign_id}:run:{seq:02d}:lpr_cell1",
                Observation(
                    property="polarization_resistance",
                    value=Quantity(value=rp_ohm, unit="Ohm", raw_unit_str="Ohm"),
                    method="linear_polarization_resistance_cell1",
                ),
                license=self.source.license,
                origin="real",
                parent_id=exp_rec.record_id,
                text=(
                    f"LPR Cell 1 polarization resistance = {rp_ohm} Ohm after {title}"
                ),
                properties=obs_props,
                tags=[
                    f"campaign:{campaign_id}",
                    f"run:{run_id}",
                    f"timestamp_utc:{end_iso}",
                    "event_kind:sdl_lpr_characterization",
                    "actor:sdl_potentiostat_cell1",
                ],
                provenance=Provenance(
                    agent=AgentRef(type="instrument", id="sdl-potentiostat-cell1", name="LPR Potentiostat Cell 1"),
                    recorded_utc=end_iso,
                    source_url=URL,
                    source_file_sha256=f_sha,
                ),
            )
            out.append(obs_rec)
        return out


CONNECTOR = SDLThinFilmLogs
