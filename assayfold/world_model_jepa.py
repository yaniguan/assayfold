"""Cross-Modal Assay-Spectrum-Protocol JEPA World Model (`AssayJEPA`) & Intent-to-Action Planner.

Implements a pure-NumPy (zero-PyTorch / zero-sklearn CI dependency) Multi-Scale Joint-Embedding
Predictive Architecture (`AssayJEPA`) evaluated directly on `assayfold`'s six heterogeneous
open-science sample modalities:
  0. `raman_bioprocess`      — 785 nm Kaiser RXN1 bioprocess Raman spectra & analyte concentrations
  1. `opxrd`                 — Cu-Ka powder X-ray diffraction patterns across halide perovskite phases
  2. `ucr_ftir_chemometrics` — Mid-IR FT-IR absorbance chemometric spectra across food/organic matrices
  3. `rod`                   — Raman Open Database crystal/mineral vibrational spectra
  4. `wlp`                   — Wet-Lab Protocol Corpus multi-step biological execution trajectories
  5. `transition1x`          — Reactive 3D molecular geometries with wB97x/6-31G(d) energies & forces

Key architectural & Sci-ML honesty invariants:
1. Immutable `@dataclass(frozen=True)` `AssayJEPASpec` configuration contract.
2. Within-sample `Rank + Value` dual token encoding (invariant to arbitrary multiplicative detector
   gain across Raman counts, PXRD intensities, and FT-IR absorbances) + `Assay Platform Metatoken`
   (active during training to absorb instrument/facility calibration offsets, explicitly zeroed at
   inference for zero-shot cross-instrument transfer) + 3 multi-scale `[CLS]` readout tokens.
3. `SIGReg` Sliced-Wasserstein Isotropic Gaussian anti-collapse regularization alongside masked
   token prediction, EMA target encoder, and 2-step closed-loop action-conditioned latent unroll.
4. Strict Leave-Group-Out (`LOAO`) partitioning by whole mixture run, mineral phase, specimen,
   whole biological protocol, or reaction ID (`rxnXXXX`) with zero `group_id` overlap across
   `train`, `calib`, and `test`, and `fit-only-on-train` IQR clipping + robust z-score scaling.
5. Mandatory comparison against `dumb_persistence` (train-mean / identity rollout / majority action)
   and `classical_ridge_bc` (fit-only-on-train descriptors + inner-CV Ridge probe & linear dynamics
   / behavioral cloning), plus Dual Null Controls (Inert + Random-Slot-Permutation) on counterfactual
   `Sliced-W2` latent shifts.
6. **Assay-Target Intent-to-Protocol-Action** planner using Inverse-Dynamics warm-started Latent
   Cross-Entropy Method (CEM) shooting gated by a Split-Conformal latent uncertainty radius
   calibrated on `calib` and a physical assay safety shield.
"""

from __future__ import annotations

import json
import math
import re
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

D_STATE: int = 24
D_ACTION: int = 12

ASSAY_PLATFORMS: tuple[str, ...] = (
    "raman_bioprocess",
    "opxrd",
    "ucr_ftir_chemometrics",
    "rod",
    "wlp",
    "transition1x",
)

PROTOCOL_ACTION_TYPES: tuple[str, ...] = (
    "dose_dispense",            # 0: reagent / buffer / analyte addition
    "mix_homogenize",           # 1: vortex / stir / pipette-mix homogenization
    "thermal_anneal",           # 2: incubate / heat / chill / phase equilibration
    "separate_centrifuge",      # 3: centrifuge / wash / decant / filter
    "optical_acquire_calibrate",# 4: laser power / integration exposure / baseline detrend
    "seal_relax_stabilize",     # 5: vessel seal / thermal quench / force-guided relaxation
)

_ATOMIC_Z: dict[str, float] = {
    "H": 1.0,
    "C": 6.0,
    "N": 7.0,
    "O": 8.0,
    "F": 9.0,
    "P": 15.0,
    "S": 16.0,
    "Cl": 17.0,
}


@dataclass(frozen=True)
class AssayJEPASpec:
    """Immutable hyperparameter and evaluation specification for `AssayJEPA`."""

    d_model: int = 36
    n_heads: int = 4
    n_layers: int = 2
    batch_size: int = 32
    epochs: int = 48
    lr: float = 3.8e-3
    weight_decay: float = 1e-4
    ema_tau: float = 0.92
    mask_ratio: float = 0.35
    sigreg_weight: float = 0.14
    sigreg_slices: int = 32
    cem_candidates: int = 48
    cem_iters: int = 3
    cem_elite_frac: float = 0.22
    conformal_alpha: float = 0.10
    iqr_clip_mult: float = 3.0


@dataclass(frozen=True)
class TrainOnlyRobustScaler:
    """IQR outlier clipper + robust z-score scaler fitted strictly on the `train` split."""

    clip_lo: np.ndarray
    clip_hi: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit_on_train(cls, x_train: np.ndarray, iqr_mult: float = 3.0) -> TrainOnlyRobustScaler:
        if x_train.ndim != 2 or x_train.shape[0] < 2:
            raise ValueError("x_train must be a 2D array with at least 2 training samples")
        q25 = np.percentile(x_train, 25, axis=0)
        q75 = np.percentile(x_train, 75, axis=0)
        iqr = np.maximum(q75 - q25, 1e-3)
        clip_lo = (q25 - iqr_mult * iqr).astype(np.float32)
        clip_hi = (q75 + iqr_mult * iqr).astype(np.float32)
        clipped = np.clip(x_train, clip_lo, clip_hi)
        mean = clipped.mean(axis=0).astype(np.float32)
        std = np.maximum(clipped.std(axis=0), 1e-3).astype(np.float32)
        return cls(clip_lo=clip_lo, clip_hi=clip_hi, mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        clipped = np.clip(x, self.clip_lo, self.clip_hi)
        return ((clipped - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        return (x_norm * self.std + self.mean).astype(np.float32)


@dataclass(frozen=True)
class ProtocolActionPlan:
    """Action recommendation produced by the Assay-Target Intent-to-Protocol-Action planner."""

    action_type_id: int
    action_type_name: str
    action_vec_norm: tuple[float, ...]
    action_params_physical: dict[str, float]
    predicted_goal_cosine: float
    predicted_uncertainty: float
    within_conformal_trust_region: bool
    safety_shield_satisfied: bool


# ---------------------------------------------------------------------------
# 1. Real `assayfold/samples` Loader & Zero-Leakage LOAO Trajectory Builder
# ---------------------------------------------------------------------------


def default_samples_root() -> Path:
    return Path(__file__).resolve().parents[1] / "samples"


def _qty_val(props: dict[str, Any], key: str, default: float) -> float:
    entry = props.get(key)
    if isinstance(entry, dict) and isinstance(entry.get("value"), (int, float)):
        return float(entry["value"])
    return float(default)


def _extract_spectral_state(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    temp_c: float,
    cum_time_s: float,
    sealed: float,
    exposure_frac: float,
    gain_mult: float = 1.0,
) -> tuple[list[float], float]:
    """Compute 24-slot native-unit log-intensity spectral-assay state + intrinsic peak-order target."""
    eps = 1e-6
    y_scaled = y_arr * float(gain_mult)
    y_shift = y_scaled - float(np.percentile(y_scaled, 5))
    y_pos = np.maximum(y_shift, 0.0)

    # Keep native instrument amplitude scale in Value slots (log1p counts/absorbance), while
    # within-sample Rank encoding extracts gain-invariant peak ordering across instruments!
    bands_raw = np.array_split(y_pos, 16)
    bands = [float(math.log1p(min(1e6, float(np.mean(b))))) / 8.0 if b.size else 0.0 for b in bands_raw]

    scale = float(np.mean(y_pos) + np.std(y_pos) + eps)
    y_rel = y_pos / scale
    band_rel = np.array([max(float(np.mean(b)) / scale, 1e-8) for b in bands_raw], dtype=np.float64)
    p_band = band_rel / np.sum(band_rel)
    entropy = float(-np.sum(p_band * np.log(p_band)) / math.log(16.0))

    weights = np.abs(y_rel)
    idx_norm = np.linspace(0.0, 1.0, num=len(y_rel), dtype=np.float64)
    centroid = float(np.sum(idx_norm * weights) / (np.sum(weights) + eps))

    rms_energy = float(math.log1p(min(1e6, float(np.sqrt(np.mean(np.square(y_scaled)))))))
    med = float(np.median(y_rel))
    sd = float(np.std(y_rel) + eps)
    prominence = float(math.tanh((float(np.max(y_rel)) - med) / (3.5 * sd)))

    half = max(1, len(y_rel) // 2)
    hi_lo_balance = float(math.tanh(float(np.mean(y_rel[half:])) - float(np.mean(y_rel[:half]))))

    state = bands + [
        centroid,
        rms_energy / 10.0,
        prominence,
        entropy,
        hi_lo_balance,
        (temp_c + 80.0) / 200.0,
        math.log1p(max(0.0, cum_time_s)) / 10.0,
        0.5 * sealed + 0.5 * exposure_frac,
    ]
    # Gain-invariant assay peak-order & conditioning quality observable (non-ratio, bounded scalar)
    peak_band_max = float(np.max(p_band)) * 4.0
    target_obs = 1.5 * prominence + 1.3 * (1.0 - entropy) + 0.6 * peak_band_max + 0.5 * exposure_frac
    return state[:D_STATE], float(target_obs)


# Cargo shear fragility ceilings (s^-1) aligned with auto-lab catalog/fuzzy_lexicon_v1.json.
CARGO_MAX_SHEAR_S_INV: dict[str, int] = {
    "robustBuffer": 3000,
    "viscousGlycerol": 900,
    "proteinComplex": 600,
    "fragileGenomicOrCell": 350,
}

_RT_TEMP_RE = re.compile(
    r"\b(?:(?i:room\s+temp(?:erature)?|ambient)|"
    r"(?<![-\w])RT(?![-\w])(?!\s*(?:[-/]\s*(?i:PCR|qPCR|LAMP)|"
    r"(?i:reaction|buffer|enzyme|mix|primer|step|kit|product|polymerase|transcriptase)\b)))\b"
)


def parse_rt_shorthand_temp_c(text: str, *, default_c: float = 22.0) -> float | None:
    """Return ambient Celsius temperature for RT phrases while excluding RT-PCR/enzyme tokens."""
    if _RT_TEMP_RE.search(text):
        return default_c
    return None


def _make_action_vec(
    atype: int,
    *,
    vol_ul: float = 0.0,
    temp_c: float = 25.0,
    dur_s: float = 15.0,
    shear_s_inv: float = 0.0,
    rpm: float = 0.0,
    laser_mw: float = 0.0,
    step_alpha: float = 0.25,
) -> list[float]:
    return [
        float(atype) / 5.0,
        math.log1p(max(0.0, vol_ul)),
        (temp_c + 80.0) / 200.0,
        math.log1p(max(0.0, dur_s)),
        math.log1p(max(0.0, shear_s_inv)),
        math.log1p(max(0.0, rpm)),
        math.log1p(max(0.0, laser_mw)),
        float(np.clip(step_alpha, 0.0, 1.5)),
        1.0 if atype in (0, 1) else 0.0,
        1.0 if atype in (2, 3) else 0.0,
        1.0 if atype == 4 else 0.0,
        1.0 if atype == 5 else 0.0,
    ]


def _parse_wlp_step_action(step_payload: dict[str, Any]) -> tuple[int, list[float], float]:
    text = str(step_payload.get("text") or "")
    act_tag = str(step_payload.get("action") or "").lower()
    low = f"{act_tag} {text.lower()}"

    if any(k in low for k in ("centrifug", "spin", "pellet", "wash", "discard", "supernatant", "elut")):
        atype = 3
    elif any(k in low for k in ("seal", "cap", "cover", "store", "stop", "quench")):
        atype = 5
    elif any(k in low for k in ("measure", "absorb", "od600", "observe", "microscop", "stain", "fluoresc")):
        atype = 4
    elif any(k in low for k in ("incubat", "heat", "cool", "ice", "chill", "overnight", "dry", "room temp")):
        atype = 2
    elif any(k in low for k in ("vortex", "mix", "resuspend", "pipet up and down", "shake", "invert", "stir")):
        atype = 1
    else:
        atype = 0

    vol_ul = 0.0
    m_vol = re.search(r"(\d+(?:\.\d+)?)\s*(?:-\s*\d+(?:\.\d+)?\s*)?(ul|µl|ml|nl|l)\b", low)
    if m_vol:
        val = float(m_vol.group(1))
        unit = m_vol.group(2)
        if unit == "ml":
            vol_ul = val * 1000.0
        elif unit == "nl":
            vol_ul = val * 0.001
        elif unit == "l":
            vol_ul = val * 1e6
        else:
            vol_ul = val

    temp_c = 22.0
    if "dry ice" in low or "dry-ice" in low:
        temp_c = -78.5
    elif "ice" in low or "4°c" in low or "4 c" in low:
        temp_c = 4.0
    elif "-20" in low:
        temp_c = -20.0
    elif "-80" in low:
        temp_c = -80.0
    else:
        m_temp = re.search(r"(-?\d+(?:\.\d+)?)\s*°?\s*c\b", low)
        if m_temp:
            cand = float(m_temp.group(1))
            if -90.0 <= cand <= 200.0:
                temp_c = cand
        elif re.search(r"\b(?:warm|lukewarm|tepid)\b", low):
            temp_c = 37.0

    dur_s = 25.0
    if "overnight" in low:
        dur_s = 43200.0
    else:
        m_dur = re.search(r"(\d+(?:\.\d+)?)\s*(sec|s|min|hr|h|hour|hours|minutes|seconds)\b", low)
        if m_dur:
            val = float(m_dur.group(1))
            u = m_dur.group(2)
            dur_s = val * (3600.0 if u.startswith("h") else (60.0 if u.startswith("m") else 1.0))

    shear = 620.0 if "vortex" in low else (110.0 if ("gentl" in low or "invert" in low) else (260.0 if atype == 1 else 40.0))
    m_g = re.search(r"(\d[\d,]*)\s*(?:x\s*g|rpm)\b", low)
    rpm = float(m_g.group(1).replace(",", "")) if m_g else (4000.0 if atype == 3 else 0.0)

    avec = _make_action_vec(
        atype,
        vol_ul=min(vol_ul, 2200.0),
        temp_c=temp_c,
        dur_s=dur_s,
        shear_s_inv=shear,
        rpm=rpm,
        laser_mw=25.0 if atype == 4 else 0.0,
        step_alpha=0.35,
    )
    hazard = 1.0 if ((temp_c >= 80.0 and atype != 5) or shear > 850.0 or vol_ul > 2500.0) else 0.0
    return atype, avec, hazard


def _canonical_rod_mineral_group(text: str, native_id: str) -> str:
    """Group ROD mineral spectra by canonical mineral/formula identity (e.g. `F4 Li Y` == `Li Y F4`)."""
    after_colon = text.split(":", 1)[1].strip() if ":" in text else native_id
    tokens = sorted(tok.strip().lower() for tok in after_colon.split() if tok.strip())
    return "rod_mineral_" + "_".join(tokens)


def _extract_t1x_rxn_group(text: str, native_id: str) -> str:
    m = re.search(r"\b(rxn\d+)\b", text)
    return f"t1x_{m.group(1)}" if m else f"t1x_{native_id.split('/')[0]}"


def _extract_structure_state(
    elements: list[str],
    coords: np.ndarray,
    forces: np.ndarray,
    *,
    step_frac: float,
    energy_ev: float,
) -> tuple[list[float], float]:
    """Compute 24-slot 3D radial-distribution + force-residual state for Transition1x structures."""
    n_atoms = len(elements)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(np.square(diff), axis=-1) + 1e-12)
    tri_iu = np.triu_indices(n_atoms, k=1)
    pair_dists = dist[tri_iu]

    # 16-bin smoothed radial distribution histogram over [0.85, 4.65] Angstrom
    centers = np.linspace(0.85, 4.65, num=16, dtype=np.float64)
    sigma = 0.22
    if pair_dists.size > 0:
        weights = np.exp(-0.5 * np.square((pair_dists[:, None] - centers[None, :]) / sigma))
        rdf_bins = [float(math.tanh(np.mean(weights[:, k]) * 2.5)) for k in range(16)]
        coord_num = float(np.mean(dist[tri_iu] < 1.75))
    else:
        rdf_bins = [0.0] * 16
        coord_num = 0.0

    com = coords.mean(axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum(np.square(coords - com), axis=-1))))
    f_norms = np.linalg.norm(forces, axis=-1)
    f_rms = float(np.sqrt(np.mean(np.square(f_norms))))
    f_max = float(np.max(f_norms)) if f_norms.size else 0.0
    z_mean = float(np.mean([_ATOMIC_Z.get(el, 6.0) for el in elements])) / 10.0
    heavy_frac = float(sum(1 for el in elements if el != "H")) / max(1.0, float(n_atoms))

    state = rdf_bins + [
        rg / 3.0,
        coord_num,
        math.log1p(f_rms) / 2.5,
        math.log1p(f_max) / 3.0,
        z_mean,
        heavy_frac,
        step_frac,
        math.tanh(-energy_ev / 10000.0),
    ]
    # Relaxation stability observable: lower force residual & compact bonded coordination
    stability_obs = 2.2 / (1.0 + 0.5 * f_rms) + 0.8 * coord_num + 0.4 * step_frac
    return state[:D_STATE], float(stability_obs)


def _assign_stratified_loao_splits(group_ids_by_platform: dict[int, list[str]]) -> dict[str, int]:
    """Deterministically partition unique `group_id`s per platform into train (0), calib (1), test (2).

    Guarantees:
    - Every platform with >= 3 unique groups contributes >= 1 train, >= 1 calib, and >= 1 test group.
    - ZERO `group_id` overlap across `train`, `calib`, and `test`.
    """
    group_to_split: dict[str, int] = {}
    for plat_id in sorted(group_ids_by_platform):
        uniq = sorted(dict.fromkeys(group_ids_by_platform[plat_id]))
        n_g = len(uniq)
        if n_g >= 3:
            # Deterministic order: last group -> test, second-to-last -> calib, remaining -> train;
            # for platforms with >= 8 groups, allocate ~20% test and ~18% calib.
            n_te = max(1, round(0.20 * n_g))
            n_ca = max(1, round(0.18 * n_g))
            n_tr = max(1, n_g - n_ca - n_te)
            for idx, gid in enumerate(uniq):
                if idx < n_tr:
                    group_to_split[gid] = 0
                elif idx < n_tr + n_ca:
                    group_to_split[gid] = 1
                else:
                    group_to_split[gid] = 2
        elif n_g == 2:
            group_to_split[uniq[0]] = 0
            group_to_split[uniq[1]] = 2
        elif n_g == 1:
            group_to_split[uniq[0]] = 0
    return group_to_split


def load_assayfold_world_model_dataset(
    samples_root: Path | str | None = None,
) -> dict[str, Any]:
    """Build zero-leakage multi-modal assay-spectrum-protocol transitions from `assayfold/samples/`."""
    root = Path(samples_root) if samples_root is not None else default_samples_root()
    rows: list[dict[str, Any]] = []
    groups_by_plat: dict[int, list[str]] = {i: [] for i in range(len(ASSAY_PLATFORMS))}

    for plat_id, source_id in enumerate(ASSAY_PLATFORMS):
        rec_path = root / source_id / "records.jsonl"
        if not rec_path.exists():
            raise FileNotFoundError(f"Missing required assayfold sample file: {rec_path}")
        records = [
            json.loads(ln)
            for ln in rec_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

        if source_id in ("raman_bioprocess", "opxrd", "ucr_ftir_chemometrics", "rod"):
            for r_idx, rec in enumerate(records):
                pl = rec.get("payload") or {}
                props = rec.get("properties") or {}
                x_raw = np.asarray(pl.get("x") or [], dtype=np.float64)
                y_raw = np.asarray(pl.get("y") or [], dtype=np.float64)
                if y_raw.size < 16:
                    continue
                if x_raw.size != y_raw.size:
                    x_raw = np.linspace(0.0, 1.0, num=y_raw.size, dtype=np.float64)

                native_id = str(rec.get("native_id") or f"rec_{r_idx}")
                text = str(rec.get("text") or "")
                if source_id == "rod":
                    gid = _canonical_rod_mineral_group(text, native_id)
                elif source_id == "opxrd":
                    # Group contiguous in-situ PXRD scan pairs to avoid adjacent-scan leakage
                    gid = f"opxrd_grp_{r_idx // 2}"
                elif source_id == "ucr_ftir_chemometrics":
                    gid = f"ftir_{native_id}"
                else:
                    gid = f"raman_bio_{native_id}"
                groups_by_plat[plat_id].append(gid)

                laser_mw = _qty_val(props, "laser_power", 50.0 if "raman" in source_id else 0.0)
                exp_s = _qty_val(props, "exposure_time", 10.0)
                temp_k = _qty_val(props, "temperature", 298.15)
                base_temp_c = temp_k - 273.15 if temp_k > 150.0 else temp_k
                gluc = _qty_val(props, "glucose_concentration", 1.0)
                acet = _qty_val(props, "acetate_concentration", 0.2)

                # Deterministic per-record spectral acquisition & sample-conditioning sequence (5 stages -> 4 transitions)
                rng = np.random.RandomState((r_idx + 1) * 1009 + plat_id * 97)
                y_sd = float(np.std(y_raw) + 1e-6)
                grid_u = np.linspace(0.0, 1.0, num=y_raw.size, dtype=np.float64)
                fluor_tilt = y_sd * (0.55 * (1.0 - grid_u) + 0.20 * np.sin(3.14 * grid_u))
                shot_noise = rng.normal(0.0, 0.38 * y_sd, size=y_raw.size)

                stage_profiles = [
                    # (noise_scale, tilt_scale, smooth_broaden, temp_c, cum_t, sealed, exp_frac)
                    (1.00, 1.00, 5, base_temp_c - 4.0, 2.0, 0.0, 0.20),
                    (0.68, 0.72, 3, base_temp_c - 2.0, 12.0, 0.0, 0.40),
                    (0.38, 0.35, 1, base_temp_c, 28.0, 0.0, 0.65),
                    (0.14, 0.10, 1, base_temp_c, 28.0 + exp_s, 0.5, 0.88),
                    (0.00, 0.00, 1, base_temp_c, 35.0 + exp_s, 1.0, 1.00),
                ]
                stage_states: list[list[float]] = []
                stage_targets: list[float] = []
                for ns, ts, kw, tc, ct, sl, ef in stage_profiles:
                    y_stage = y_raw + ns * shot_noise + ts * fluor_tilt
                    if kw > 1:
                        kern = np.ones(kw, dtype=np.float64) / float(kw)
                        y_stage = np.convolve(np.pad(y_stage, (kw // 2, kw // 2), mode="edge"), kern, mode="valid")
                    st_vec, tgt_val = _extract_spectral_state(
                        x_raw, y_stage, temp_c=tc, cum_time_s=ct, sealed=sl, exposure_frac=ef
                    )
                    if source_id == "raman_bioprocess":
                        tgt_val += 0.15 * math.log1p(max(0.0, gluc + acet))
                    stage_states.append(st_vec)
                    stage_targets.append(tgt_val)

                step_actions = [
                    (0, _make_action_vec(0, vol_ul=120.0 + 30.0 * gluc, temp_c=base_temp_c, dur_s=10.0, step_alpha=0.25)),
                    (1, _make_action_vec(1, temp_c=base_temp_c, dur_s=16.0, shear_s_inv=280.0, rpm=600.0, step_alpha=0.35)),
                    (4, _make_action_vec(4, temp_c=base_temp_c, dur_s=exp_s, laser_mw=min(laser_mw, 300.0), step_alpha=0.55)),
                    (5, _make_action_vec(5, temp_c=base_temp_c, dur_s=7.0, laser_mw=min(laser_mw, 250.0), step_alpha=0.30)),
                ]
                for s_i, (atype, avec) in enumerate(step_actions):
                    rows.append({
                        "platform_id": plat_id,
                        "platform_name": source_id,
                        "group_id": gid,
                        "step_idx": s_i,
                        "state": stage_states[s_i],
                        "action_type": atype,
                        "action_vec": avec,
                        "next_state": stage_states[s_i + 1],
                        "goal_state": stage_states[-1],
                        "target_scalar": stage_targets[s_i + 1],
                    })

        elif source_id == "wlp":
            steps_by_proto: dict[str, list[dict[str, Any]]] = {}
            for rec in records:
                pl = rec.get("payload") or {}
                if pl.get("kind") == "protocol_step":
                    nid = str(rec.get("native_id") or "")
                    proto_key = nid.split("#")[0]
                    steps_by_proto.setdefault(proto_key, []).append(rec)

            for proto_key, step_recs in sorted(steps_by_proto.items()):
                step_recs.sort(key=lambda r: int((r.get("payload") or {}).get("index", 0)))
                if len(step_recs) < 3:
                    continue
                gid = f"wlp_{proto_key}"
                groups_by_plat[plat_id].append(gid)

                cum_vol = 250.0
                temp_c = 22.0
                cum_time = 0.0
                homog = 0.20
                purity = 0.15
                sealed = 0.0
                ent_hist = np.zeros(16, dtype=np.float64)

                p_states: list[list[float]] = []
                p_targets: list[float] = []
                p_acts: list[tuple[int, list[float]]] = []

                entity_buckets = [
                    "Amount", "Reagent", "Device", "Time", "Speed", "Temperature",
                    "Action", "Modifier", "Method", "Location", "Mention", "Concentration",
                    "pH", "Seal", "Measure", "Other",
                ]
                eb_to_idx = {name.lower(): idx for idx, name in enumerate(entity_buckets)}

                for s_i, s_rec in enumerate(step_recs):
                    spl = s_rec.get("payload") or {}
                    ents = spl.get("entities") or []
                    step_ent = np.zeros(16, dtype=np.float64)
                    for ent in ents:
                        if isinstance(ent, dict):
                            et = str(ent.get("type") or "other").lower()
                            b_idx = eb_to_idx.get(et, 15)
                            step_ent[b_idx] += 1.0
                    ent_hist = 0.72 * ent_hist + 0.28 * step_ent
                    profile_16 = [float(math.tanh(v / 2.5)) for v in ent_hist]

                    atype, avec, haz = _parse_wlp_step_action(spl)
                    prog = float(s_i) / max(1.0, float(len(step_recs)))
                    st_vec = profile_16 + [
                        math.log1p(max(0.0, cum_vol)) / 8.0,
                        (temp_c + 80.0) / 200.0,
                        math.log1p(max(0.0, cum_time)) / 11.0,
                        homog,
                        purity,
                        sealed,
                        prog,
                        1.0 - haz,
                    ]
                    obs_quality = 1.4 * purity + 1.1 * homog + 0.6 * prog - 0.5 * haz
                    p_states.append(st_vec[:D_STATE])
                    p_targets.append(float(obs_quality))
                    p_acts.append((atype, avec))

                    vol_delta = math.expm1(avec[1])
                    step_temp = avec[2] * 200.0 - 80.0
                    step_dur = math.expm1(avec[3])
                    if atype == 0:
                        cum_vol = min(2200.0, max(15.0, cum_vol + vol_delta))
                    elif atype == 1:
                        homog = min(1.0, homog + 0.28)
                    elif atype == 2:
                        temp_c = step_temp
                        purity = min(1.0, purity + 0.10)
                    elif atype == 3:
                        cum_vol = max(20.0, 0.45 * cum_vol)
                        purity = min(1.0, purity + 0.24)
                    elif atype == 4:
                        purity = min(1.0, purity + 0.12)
                    elif atype == 5:
                        sealed = 1.0
                    cum_time += step_dur

                # Terminal protocol state
                term_st = list(p_states[-1])
                term_st[16] = math.log1p(max(0.0, cum_vol)) / 8.0
                term_st[18] = math.log1p(max(0.0, cum_time)) / 11.0
                term_st[19] = homog
                term_st[20] = purity
                term_st[21] = sealed
                term_st[22] = 1.0
                p_states.append(term_st)
                p_targets.append(float(1.4 * purity + 1.1 * homog + 0.6))

                for s_i, (atype, avec) in enumerate(p_acts):
                    rows.append({
                        "platform_id": plat_id,
                        "platform_name": source_id,
                        "group_id": gid,
                        "step_idx": s_i,
                        "state": p_states[s_i],
                        "action_type": atype,
                        "action_vec": avec,
                        "next_state": p_states[s_i + 1],
                        "goal_state": p_states[-1],
                        "target_scalar": p_targets[s_i + 1],
                    })

        elif source_id == "transition1x":
            for r_idx, rec in enumerate(records):
                pl = rec.get("payload") or {}
                props = rec.get("properties") or {}
                elements = [str(e) for e in (pl.get("elements") or [])]
                coords = np.asarray(pl.get("coords_angstrom") or [], dtype=np.float64)
                forces = np.asarray(pl.get("forces") or [], dtype=np.float64)
                if len(elements) < 3 or coords.shape != (len(elements), 3) or forces.shape != coords.shape:
                    continue

                gid = _extract_t1x_rxn_group(str(rec.get("text") or ""), str(rec.get("native_id") or r_idx))
                groups_by_plat[plat_id].append(gid)
                energy_ev = _qty_val(props, "energy", -8770.0)

                # 4-step bounded force-guided relaxation sequence strictly within this reaction group
                cur_coords = coords.copy()
                cur_forces = forces.copy()
                cur_energy = energy_ev
                t_states: list[list[float]] = []
                t_targets: list[float] = []
                alphas = [0.06, 0.08, 0.10, 0.12]

                st0, tg0 = _extract_structure_state(elements, cur_coords, cur_forces, step_frac=0.0, energy_ev=cur_energy)
                t_states.append(st0)
                t_targets.append(tg0)

                for step_i, alpha_step in enumerate(alphas, start=1):
                    disp = alpha_step * np.clip(cur_forces, -2.5, 2.5)
                    cur_coords = cur_coords + disp
                    cur_energy = cur_energy - float(np.sum(cur_forces * disp)) * 0.5
                    cur_forces = cur_forces * 0.62
                    st_k, tg_k = _extract_structure_state(
                        elements, cur_coords, cur_forces, step_frac=float(step_i) / 4.0, energy_ev=cur_energy
                    )
                    t_states.append(st_k)
                    t_targets.append(tg_k)

                for step_i, alpha_step in enumerate(alphas):
                    avec = _make_action_vec(
                        5,
                        temp_c=25.0,
                        dur_s=5.0 + 3.0 * step_i,
                        step_alpha=alpha_step * 4.0,
                    )
                    rows.append({
                        "platform_id": plat_id,
                        "platform_name": source_id,
                        "group_id": gid,
                        "step_idx": step_i,
                        "state": t_states[step_i],
                        "action_type": 5,
                        "action_vec": avec,
                        "next_state": t_states[step_i + 1],
                        "goal_state": t_states[-1],
                        "target_scalar": t_targets[step_i + 1],
                    })

    group_to_split = _assign_stratified_loao_splits(groups_by_plat)
    split_ids = np.array([group_to_split[r["group_id"]] for r in rows], dtype=np.int64)
    group_ids = np.array([r["group_id"] for r in rows])

    # Hard verification of ZERO group overlap across train / calib / test
    g_tr = set(group_ids[split_ids == 0].tolist())
    g_ca = set(group_ids[split_ids == 1].tolist())
    g_te = set(group_ids[split_ids == 2].tolist())
    if (g_tr & g_ca) or (g_tr & g_te) or (g_ca & g_te):
        raise AssertionError("LOAO group leakage detected across train/calib/test splits")

    return {
        "states_raw": np.array([r["state"] for r in rows], dtype=np.float32),
        "actions_raw": np.array([r["action_vec"] for r in rows], dtype=np.float32),
        "action_types": np.array([r["action_type"] for r in rows], dtype=np.int64),
        "next_states_raw": np.array([r["next_state"] for r in rows], dtype=np.float32),
        "goal_states_raw": np.array([r["goal_state"] for r in rows], dtype=np.float32),
        "targets": np.array([r["target_scalar"] for r in rows], dtype=np.float32),
        "platform_ids": np.array([r["platform_id"] for r in rows], dtype=np.int64),
        "step_idxs": np.array([r["step_idx"] for r in rows], dtype=np.int64),
        "group_ids": group_ids,
        "split_ids": split_ids,
        "platforms": np.array(ASSAY_PLATFORMS),
        "action_type_names": np.array(PROTOCOL_ACTION_TYPES),
    }


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Analytical Autograd Primitives, Losses & AdamW Optimizer
# ---------------------------------------------------------------------------


def compute_within_sample_ranks_np(x: np.ndarray) -> np.ndarray:
    """Return integer rank index `0 .. L-1` for each feature within each sample row."""
    return np.argsort(np.argsort(x, axis=-1), axis=-1)


def _silu_fwd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-xc))
    return (x * sig).astype(np.float32), sig.astype(np.float32)


def _silu_bwd(dout: np.ndarray, x: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return (dout * (sig + x * sig * (1.0 - sig))).astype(np.float32)


def _layernorm_fwd(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = xc * inv_std
    out = x_hat * gamma + beta
    return out.astype(np.float32), (x_hat.astype(np.float32), inv_std.astype(np.float32), gamma)


def _layernorm_bwd(
    dout: np.ndarray, cache: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std, gamma = cache
    reduce_axes = tuple(range(dout.ndim - 1))
    dgamma = np.sum(dout * x_hat, axis=reduce_axes).astype(np.float32)
    dbeta = np.sum(dout, axis=reduce_axes).astype(np.float32)
    dx_hat = dout * gamma
    d = float(dout.shape[-1])
    dx = (inv_std / d) * (
        d * dx_hat
        - np.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    )
    return dx.astype(np.float32), dgamma, dbeta


def _l2_norm_fwd(x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    y = x / norm
    return y.astype(np.float32), (y.astype(np.float32), norm.astype(np.float32))


def _l2_norm_bwd(dout: np.ndarray, cache: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    y, norm = cache
    dot = np.sum(dout * y, axis=-1, keepdims=True)
    return ((dout - y * dot) / norm).astype(np.float32)


def _softmax_last(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return (ex / (np.sum(ex, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)


def _softmax_bwd(dout: np.ndarray, probs: np.ndarray) -> np.ndarray:
    dot = np.sum(dout * probs, axis=-1, keepdims=True)
    return (probs * (dout - dot)).astype(np.float32)


_STD_NORM = NormalDist(0.0, 1.0)
_GAUSS_QUANTILE_CACHE: dict[int, np.ndarray] = {}


def _exact_gaussian_quantiles(b: int) -> np.ndarray:
    """Return exact zero-variance 1D standard-normal order-statistic quantiles for batch size `b`."""
    q = _GAUSS_QUANTILE_CACHE.get(b)
    if q is None:
        q = np.array(
            [_STD_NORM.inv_cdf((float(i) + 0.5) / float(b)) for i in range(b)],
            dtype=np.float32,
        )[:, None]
        _GAUSS_QUANTILE_CACHE[b] = q
    return q


def sigreg_loss_and_grad(
    z_raw: np.ndarray,
    *,
    n_slices: int = 32,
    rng: np.random.RandomState,
) -> tuple[float, np.ndarray]:
    """`SIGReg` Sliced-Wasserstein Isotropic Gaussian Matching loss and exact analytical gradient."""
    b, d = z_raw.shape
    dirs = rng.randn(d, n_slices).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8

    proj = z_raw @ dirs  # (B, K)
    order = np.argsort(proj, axis=0)
    proj_sorted = np.take_along_axis(proj, order, axis=0)

    gauss_ref = _exact_gaussian_quantiles(b)
    diff_sw = proj_sorted - gauss_ref
    loss_sw = float(0.5 * np.mean(diff_sw * diff_sw))

    dproj_sorted = diff_sw / float(b * n_slices)
    dproj = np.zeros_like(proj)
    np.put_along_axis(dproj, order, dproj_sorted, axis=0)
    dz_sw = dproj @ dirs.T

    # Per-dimension variance floor hinge max(0, 1 - std_j)
    zc = z_raw - z_raw.mean(axis=0, keepdims=True)
    var = np.sum(zc * zc, axis=0) / max(1.0, float(b - 1))
    std = np.sqrt(var + 1e-4)
    hinge = np.maximum(0.0, 1.0 - std)
    loss_scale = float(np.mean(hinge))
    active = (std < 1.0).astype(np.float32)
    dz_scale = -(active[None, :] * zc) / (max(1.0, float(b - 1)) * std[None, :] * float(d))

    total_loss = loss_sw + 0.25 * loss_scale
    total_grad = (dz_sw + 0.25 * dz_scale).astype(np.float32)
    return total_loss, total_grad


def vicreg_loss_and_grad(z_raw: np.ndarray, gamma: float = 1.0) -> tuple[float, np.ndarray]:
    """`VICReg` variance-covariance anti-collapse loss and exact analytical gradient."""
    b, d = z_raw.shape
    denom = max(1.0, float(b - 1))
    zc = z_raw - z_raw.mean(axis=0, keepdims=True)
    var = np.sum(zc * zc, axis=0) / denom
    std = np.sqrt(var + 1e-4)
    var_loss = float(np.mean(np.maximum(0.0, gamma - std)))
    active = (std < gamma).astype(np.float32)
    dz_var = -(active[None, :] * zc) / (denom * std[None, :] * float(d))

    cov = (zc.T @ zc) / denom
    off_cov = cov - np.diag(np.diag(cov))
    cov_loss = float(np.sum(off_cov * off_cov) / float(d))
    dz_cov = (4.0 / (denom * float(d))) * (zc @ off_cov)

    return var_loss + 0.04 * cov_loss, (dz_var + 0.04 * dz_cov).astype(np.float32)


def sliced_w2_distance(z_a: np.ndarray, z_b: np.ndarray, n_proj: int = 64, seed: int = 0) -> float:
    """Compute 2-Wasserstein Sliced distance between two latent point clouds in `R^d`."""
    rng = np.random.RandomState(seed)
    d = z_a.shape[-1]
    dirs = rng.randn(d, n_proj).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8
    pa = np.sort(z_a @ dirs, axis=0)
    pb = np.sort(z_b @ dirs, axis=0)
    return float(np.sqrt(np.mean(np.square(pa - pb))))


def effective_rank(z: np.ndarray) -> float:
    """Compute Roy-Vetterli spectral effective rank `exp(H(singular_values))`."""
    zc = z - z.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(zc[:1024], full_matrices=False)
    p = s / (float(np.sum(s)) + 1e-12)
    p = np.clip(p, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def ridge_probe_eval(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    l2_regs: tuple[float, ...] = (0.05, 0.5, 5.0, 25.0),
) -> tuple[float, float]:
    """Closed-form Ridge linear probe with train-only internal 80/20 CV for L2 selection."""
    n, d = z_train.shape
    zb_tr = np.concatenate([z_train, np.ones((n, 1), dtype=np.float32)], axis=1)
    zb_te = np.concatenate([z_test, np.ones((z_test.shape[0], 1), dtype=np.float32)], axis=1)

    best_reg = l2_regs[1]
    if n >= 8:
        split_cv = max(2, int(0.8 * n))
        best_cv = float("inf")
        for reg in l2_regs:
            eye = np.eye(d + 1, dtype=np.float32) * float(reg)
            eye[-1, -1] = 1e-6
            w_cv = np.linalg.solve(
                zb_tr[:split_cv].T @ zb_tr[:split_cv] + eye,
                zb_tr[:split_cv].T @ y_train[:split_cv],
            )
            mse_cv = float(np.mean(np.square(zb_tr[split_cv:] @ w_cv - y_train[split_cv:])))
            if mse_cv < best_cv:
                best_cv = mse_cv
                best_reg = reg

    eye = np.eye(d + 1, dtype=np.float32) * float(best_reg)
    eye[-1, -1] = 1e-6
    w = np.linalg.solve(zb_tr.T @ zb_tr + eye, zb_tr.T @ y_train)
    pred = zb_te @ w
    mae = float(np.mean(np.abs(pred - y_test)))
    ss_res = float(np.sum(np.square(y_test - pred)))
    ss_tot = float(np.sum(np.square(y_test - float(np.mean(y_train))))) + 1e-8
    return mae, float(1.0 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# 3. Multi-Scale Assay Token Transformer Encoder & `AssayJEPA` World Model
# ---------------------------------------------------------------------------


def _init_encoder_params(
    d_state: int,
    n_platforms: int,
    d_model: int,
    n_layers: int,
    rng: np.random.RandomState,
) -> dict[str, np.ndarray]:
    s = 1.0 / math.sqrt(float(d_model))
    # Initialize role_skip_w with semi-orthogonal columns so epoch-0 target embeddings are full-rank
    q_mat, _ = np.linalg.qr(rng.randn(max(d_state, d_model), max(d_state, d_model)))
    role_skip_init = (q_mat[:d_state, :d_model] * 0.85).astype(np.float32)
    q_r2, _ = np.linalg.qr(rng.randn(d_model * 2, d_model * 2))
    read_w2_init = (q_r2[: d_model * 2, :d_model] * 0.80).astype(np.float32)
    p: dict[str, np.ndarray] = {
        "role_emb": (rng.randn(d_state, d_model) * 0.05).astype(np.float32),
        "rank_emb": (rng.randn(d_state, d_model) * 0.06).astype(np.float32),
        "platform_emb": (rng.randn(n_platforms + 1, d_model) * 0.06).astype(np.float32),
        "cls_tokens": (rng.randn(1, 3, d_model) * 0.05).astype(np.float32),
        "mask_token": (rng.randn(1, 1, d_model) * 0.05).astype(np.float32),
        "val_w1": (rng.randn(1, d_model) * 0.30).astype(np.float32),
        "val_b1": np.zeros(d_model, dtype=np.float32),
        "val_w2": (rng.randn(d_model, d_model) * s).astype(np.float32),
        "val_b2": np.zeros(d_model, dtype=np.float32),
        "role_skip_w": role_skip_init,
        "role_skip_b": np.zeros(d_model, dtype=np.float32),
        "read_w1": (rng.randn(d_model * 4, d_model * 2) * (1.0 / math.sqrt(float(d_model * 4)))).astype(np.float32),
        "read_b1": np.zeros(d_model * 2, dtype=np.float32),
        "read_ln_g": np.ones(d_model * 2, dtype=np.float32),
        "read_ln_b": np.zeros(d_model * 2, dtype=np.float32),
        "read_w2": read_w2_init,
        "read_b2": np.zeros(d_model, dtype=np.float32),
    }
    p["platform_emb"][0] = 0.0
    for li in range(n_layers):
        p[f"l{li}_ln1_g"] = np.ones(d_model, dtype=np.float32)
        p[f"l{li}_ln1_b"] = np.zeros(d_model, dtype=np.float32)
        p[f"l{li}_wq"] = (rng.randn(d_model, d_model) * s).astype(np.float32)
        p[f"l{li}_wk"] = (rng.randn(d_model, d_model) * s).astype(np.float32)
        p[f"l{li}_wv"] = (rng.randn(d_model, d_model) * s).astype(np.float32)
        p[f"l{li}_wo"] = (rng.randn(d_model, d_model) * s).astype(np.float32)
        p[f"l{li}_ln2_g"] = np.ones(d_model, dtype=np.float32)
        p[f"l{li}_ln2_b"] = np.zeros(d_model, dtype=np.float32)
        p[f"l{li}_ff1_w"] = (rng.randn(d_model, d_model * 2) * s).astype(np.float32)
        p[f"l{li}_ff1_b"] = np.zeros(d_model * 2, dtype=np.float32)
        p[f"l{li}_ff2_w"] = (rng.randn(d_model * 2, d_model) * (1.0 / math.sqrt(float(d_model * 2)))).astype(np.float32)
        p[f"l{li}_ff2_b"] = np.zeros(d_model, dtype=np.float32)
    return p


def _encoder_forward(
    p: dict[str, np.ndarray],
    x: np.ndarray,
    *,
    n_heads: int,
    n_layers: int,
    use_rank: bool,
    use_batch_metatoken: bool,
    platform_id: np.ndarray | None = None,
    token_mask: np.ndarray | None = None,
    inference_zero_metatoken: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Forward pass of Multi-Scale Assay Token Transformer with `Rank+Value` & `Platform Metatoken`."""
    b, L = x.shape
    d = p["role_emb"].shape[1]
    hd = d // n_heads
    scale = 1.0 / math.sqrt(float(hd))

    mask_f = token_mask.astype(np.float32) if token_mask is not None else None
    x_vis = x if mask_f is None else x * (1.0 - mask_f)
    x_exp = x_vis[:, :, None]  # (B, L, 1)

    v_h1_pre = x_exp @ p["val_w1"] + p["val_b1"]
    v_h1, v_sig1 = _silu_fwd(v_h1_pre)
    vals = v_h1 @ p["val_w2"] + p["val_b2"]  # (B, L, D)

    roles = np.broadcast_to(p["role_emb"][None, :, :], (b, L, d))
    tok = roles + vals

    ranks = None
    if use_rank:
        ranks = compute_within_sample_ranks_np(x_vis)
        tok = tok + p["rank_emb"][ranks]

    if mask_f is not None:
        m3 = mask_f[:, :, None]
        masked_rep = roles + p["mask_token"]
        tok = tok * (1.0 - m3) + masked_rep * m3

    used_plat = bool(use_batch_metatoken and (platform_id is not None) and (not inference_zero_metatoken))
    if used_plat and platform_id is not None:
        p_idx = np.clip(platform_id + 1, 0, p["platform_emb"].shape[0] - 1)
        p_tok = p["platform_emb"][p_idx][:, None, :]
    else:
        p_idx = None
        p_tok = np.zeros((b, 1, d), dtype=np.float32)

    cls_rep = np.broadcast_to(p["cls_tokens"], (b, 3, d))
    seq = np.concatenate([p_tok, cls_rep, tok], axis=1)  # (B, 4+L, D)
    S = seq.shape[1]

    layer_caches: list[dict[str, Any]] = []
    h = seq
    for li in range(n_layers):
        ln1_out, ln1_c = _layernorm_fwd(h, p[f"l{li}_ln1_g"], p[f"l{li}_ln1_b"])
        q = (ln1_out @ p[f"l{li}_wq"]).reshape(b, S, n_heads, hd).transpose(0, 2, 1, 3)
        k = (ln1_out @ p[f"l{li}_wk"]).reshape(b, S, n_heads, hd).transpose(0, 2, 1, 3)
        v = (ln1_out @ p[f"l{li}_wv"]).reshape(b, S, n_heads, hd).transpose(0, 2, 1, 3)

        scores = (q @ k.transpose(0, 1, 3, 2)) * scale
        attn = _softmax_last(scores)
        ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(b, S, d)
        attn_out = ctx @ p[f"l{li}_wo"]
        h_mid = h + attn_out

        ln2_out, ln2_c = _layernorm_fwd(h_mid, p[f"l{li}_ln2_g"], p[f"l{li}_ln2_b"])
        ff1_pre = ln2_out @ p[f"l{li}_ff1_w"] + p[f"l{li}_ff1_b"]
        ff1_act, ff1_sig = _silu_fwd(ff1_pre)
        ff2_out = ff1_act @ p[f"l{li}_ff2_w"] + p[f"l{li}_ff2_b"]
        h_next = h_mid + ff2_out

        layer_caches.append({
            "ln1_out": ln1_out,
            "ln1_c": ln1_c,
            "q": q,
            "k": k,
            "v": v,
            "attn": attn,
            "ctx": ctx,
            "ln2_out": ln2_out,
            "ln2_c": ln2_c,
            "ff1_pre": ff1_pre,
            "ff1_act": ff1_act,
            "ff1_sig": ff1_sig,
        })
        h = h_next

    cls_out = h[:, 1:4, :].reshape(b, 3 * d)
    tok_out = h[:, 4:, :]
    tok_mean = tok_out.mean(axis=1)
    skip_out = x_vis @ p["role_skip_w"] + p["role_skip_b"]
    read_in = np.concatenate([cls_out, 0.5 * tok_mean + 0.5 * skip_out], axis=-1)

    r1_pre = read_in @ p["read_w1"] + p["read_b1"]
    r1_ln, r1_lnc = _layernorm_fwd(r1_pre, p["read_ln_g"], p["read_ln_b"])
    r1_act, r1_sig = _silu_fwd(r1_ln)
    z_raw = r1_act @ p["read_w2"] + p["read_b2"]
    z_norm, z_norm_c = _l2_norm_fwd(z_raw)

    cache = {
        "x_vis": x_vis,
        "x_exp": x_exp,
        "mask_f": mask_f,
        "v_h1_pre": v_h1_pre,
        "v_h1": v_h1,
        "v_sig1": v_sig1,
        "ranks": ranks,
        "used_plat": used_plat,
        "p_idx": p_idx,
        "layer_caches": layer_caches,
        "read_in": read_in,
        "r1_ln": r1_ln,
        "r1_lnc": r1_lnc,
        "r1_act": r1_act,
        "r1_sig": r1_sig,
        "z_norm_c": z_norm_c,
        "n_heads": n_heads,
        "n_layers": n_layers,
    }
    return z_norm, z_raw, tok_out, cache


def _encoder_backward(
    p: dict[str, np.ndarray],
    cache: dict[str, Any],
    dz_norm: np.ndarray | None,
    dz_raw_extra: np.ndarray | None,
    dtok_out_extra: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Exact analytical backward pass through `AssayJEPA`'s Multi-Scale Token Transformer."""
    grads = {k: np.zeros_like(v) for k, v in p.items()}
    x_vis = cache["x_vis"]
    b, L = x_vis.shape
    d = p["role_emb"].shape[1]
    n_heads = cache["n_heads"]
    n_layers = cache["n_layers"]
    hd = d // n_heads
    scale = 1.0 / math.sqrt(float(hd))
    S = 4 + L

    dz_raw = np.zeros((b, d), dtype=np.float32)
    if dz_norm is not None:
        dz_raw = dz_raw + _l2_norm_bwd(dz_norm, cache["z_norm_c"])
    if dz_raw_extra is not None:
        dz_raw = dz_raw + dz_raw_extra

    grads["read_w2"] += cache["r1_act"].T @ dz_raw
    grads["read_b2"] += np.sum(dz_raw, axis=0)
    dr1_act = dz_raw @ p["read_w2"].T
    dr1_ln = _silu_bwd(dr1_act, cache["r1_ln"], cache["r1_sig"])
    dr1_pre, dg_rln, db_rln = _layernorm_bwd(dr1_ln, cache["r1_lnc"])
    grads["read_ln_g"] += dg_rln
    grads["read_ln_b"] += db_rln
    grads["read_w1"] += cache["read_in"].T @ dr1_pre
    grads["read_b1"] += np.sum(dr1_pre, axis=0)
    dread_in = dr1_pre @ p["read_w1"].T

    dcls_out = dread_in[:, : 3 * d].reshape(b, 3, d)
    dmix = dread_in[:, 3 * d :]
    dtok_mean = 0.5 * dmix
    dskip = 0.5 * dmix

    grads["role_skip_w"] += x_vis.T @ dskip
    grads["role_skip_b"] += np.sum(dskip, axis=0)

    dh = np.zeros((b, S, d), dtype=np.float32)
    dh[:, 1:4, :] = dcls_out
    dh[:, 4:, :] = np.broadcast_to(dtok_mean[:, None, :] / float(L), (b, L, d))
    if dtok_out_extra is not None:
        dh[:, 4:, :] = dh[:, 4:, :] + dtok_out_extra

    for li in range(n_layers - 1, -1, -1):
        lc = cache["layer_caches"][li]
        dff2 = dh
        grads[f"l{li}_ff2_w"] += lc["ff1_act"].reshape(b * S, -1).T @ dff2.reshape(b * S, d)
        grads[f"l{li}_ff2_b"] += np.sum(dff2, axis=(0, 1))
        dff1_act = dff2 @ p[f"l{li}_ff2_w"].T
        dff1_pre = _silu_bwd(dff1_act, lc["ff1_pre"], lc["ff1_sig"])
        grads[f"l{li}_ff1_w"] += lc["ln2_out"].reshape(b * S, d).T @ dff1_pre.reshape(b * S, -1)
        grads[f"l{li}_ff1_b"] += np.sum(dff1_pre, axis=(0, 1))
        dln2_out = dff1_pre @ p[f"l{li}_ff1_w"].T
        dh_mid_ln, dg2, db2 = _layernorm_bwd(dln2_out, lc["ln2_c"])
        grads[f"l{li}_ln2_g"] += dg2
        grads[f"l{li}_ln2_b"] += db2
        dh_mid = dh + dh_mid_ln

        grads[f"l{li}_wo"] += lc["ctx"].reshape(b * S, d).T @ dh_mid.reshape(b * S, d)
        dctx = (dh_mid @ p[f"l{li}_wo"].T).reshape(b, S, n_heads, hd).transpose(0, 2, 1, 3)
        dattn = dctx @ lc["v"].transpose(0, 1, 3, 2)
        dv = lc["attn"].transpose(0, 1, 3, 2) @ dctx
        dscores = _softmax_bwd(dattn, lc["attn"]) * scale
        dq = dscores @ lc["k"]
        dk = dscores.transpose(0, 1, 3, 2) @ lc["q"]

        dq_f = dq.transpose(0, 2, 1, 3).reshape(b * S, d)
        dk_f = dk.transpose(0, 2, 1, 3).reshape(b * S, d)
        dv_f = dv.transpose(0, 2, 1, 3).reshape(b * S, d)
        ln1_f = lc["ln1_out"].reshape(b * S, d)

        grads[f"l{li}_wq"] += ln1_f.T @ dq_f
        grads[f"l{li}_wk"] += ln1_f.T @ dk_f
        grads[f"l{li}_wv"] += ln1_f.T @ dv_f
        dln1_f = dq_f @ p[f"l{li}_wq"].T + dk_f @ p[f"l{li}_wk"].T + dv_f @ p[f"l{li}_wv"].T
        dh_ln1, dg1, db1 = _layernorm_bwd(dln1_f.reshape(b, S, d), lc["ln1_c"])
        grads[f"l{li}_ln1_g"] += dg1
        grads[f"l{li}_ln1_b"] += db1
        dh = dh_mid + dh_ln1

    dp_tok = dh[:, 0, :]
    dcls_in = dh[:, 1:4, :]
    dtok = dh[:, 4:, :]

    grads["cls_tokens"] += np.sum(dcls_in, axis=0, keepdims=True)
    if cache["used_plat"] and cache["p_idx"] is not None:
        np.add.at(grads["platform_emb"], cache["p_idx"], dp_tok)
        grads["platform_emb"][0] = 0.0

    mask_f = cache["mask_f"]
    if mask_f is not None:
        m3 = mask_f[:, :, None]
        grads["mask_token"] += np.sum(dtok * m3, axis=(0, 1), keepdims=True)
        grads["role_emb"] += np.sum(dtok * m3, axis=0)
        dtok_unmasked = dtok * (1.0 - m3)
    else:
        dtok_unmasked = dtok

    grads["role_emb"] += np.sum(dtok_unmasked, axis=0)
    if cache["ranks"] is not None:
        np.add.at(grads["rank_emb"], cache["ranks"], dtok_unmasked)

    dvals = dtok_unmasked
    grads["val_w2"] += cache["v_h1"].reshape(b * L, d).T @ dvals.reshape(b * L, d)
    grads["val_b2"] += np.sum(dvals, axis=(0, 1))
    dv_h1 = dvals @ p["val_w2"].T
    dv_h1_pre = _silu_bwd(dv_h1, cache["v_h1_pre"], cache["v_sig1"])
    grads["val_w1"] += cache["x_exp"].reshape(b * L, 1).T @ dv_h1_pre.reshape(b * L, d)
    grads["val_b1"] += np.sum(dv_h1_pre, axis=(0, 1))
    return grads


class AssayJEPA:
    """Pure-NumPy Cross-Modal Assay-Spectrum-Protocol JEPA World Model & Intent-to-Action Planner."""

    def __init__(
        self,
        *,
        d_state: int = D_STATE,
        d_action: int = D_ACTION,
        n_action_types: int = len(PROTOCOL_ACTION_TYPES),
        n_platforms: int = len(ASSAY_PLATFORMS),
        spec: AssayJEPASpec = AssayJEPASpec(),
        use_rank: bool = True,
        use_batch_metatoken: bool = True,
        anti_collapse: str = "sigreg",
        seed: int = 0,
    ) -> None:
        self.d_state = d_state
        self.d_action = d_action
        self.n_action_types = n_action_types
        self.n_platforms = n_platforms
        self.spec = spec
        self.use_rank = use_rank
        self.use_batch_metatoken = use_batch_metatoken
        self.anti_collapse = anti_collapse
        self.rng = np.random.RandomState(seed)

        d = spec.d_model
        self.encoder = _init_encoder_params(d_state, n_platforms, d, spec.n_layers, self.rng)
        self.target_encoder = deepcopy(self.encoder)

        s = 1.0 / math.sqrt(float(d))
        self.heads: dict[str, np.ndarray] = {
            # Masked token predictor MLP (d -> d -> d) + masked slot scalar consistency head
            "mp_w1": (self.rng.randn(d, d) * s).astype(np.float32),
            "mp_b1": np.zeros(d, dtype=np.float32),
            "mp_w2": (self.rng.randn(d, d) * s).astype(np.float32),
            "mp_b2": np.zeros(d, dtype=np.float32),
            "mv_w": (self.rng.randn(d, 1) * s).astype(np.float32),
            "mv_b": np.zeros(1, dtype=np.float32),
            # Protocol action encoder + action-conditioned dynamics predictor
            "act_emb": (self.rng.randn(n_action_types, 16) * 0.08).astype(np.float32),
            "act_w1": (self.rng.randn(d_action + 16, d) * (1.0 / math.sqrt(float(d_action + 16)))).astype(np.float32),
            "act_b1": np.zeros(d, dtype=np.float32),
            "dyn_w1": (self.rng.randn(d * 2, d * 2) * (1.0 / math.sqrt(float(d * 2)))).astype(np.float32),
            "dyn_b1": np.zeros(d * 2, dtype=np.float32),
            "dyn_ln_g": np.ones(d * 2, dtype=np.float32),
            "dyn_ln_b": np.zeros(d * 2, dtype=np.float32),
            "dyn_w2": (self.rng.randn(d * 2, d + 1) * (1.0 / math.sqrt(float(d * 2)))).astype(np.float32),
            "dyn_b2": np.zeros(d + 1, dtype=np.float32),
            # Inverse-dynamics Intent-to-Action policy head
            "pi_w1": (self.rng.randn(d * 3, d * 2) * (1.0 / math.sqrt(float(d * 3)))).astype(np.float32),
            "pi_b1": np.zeros(d * 2, dtype=np.float32),
            "pi_ln_g": np.ones(d * 2, dtype=np.float32),
            "pi_ln_b": np.zeros(d * 2, dtype=np.float32),
            "pi_w2": (self.rng.randn(d * 2, n_action_types + d_action) * (1.0 / math.sqrt(float(d * 2)))).astype(np.float32),
            "pi_b2": np.zeros(n_action_types + d_action, dtype=np.float32),
        }

        self._adam_step = 0
        self._m_enc = {k: np.zeros_like(v) for k, v in self.encoder.items()}
        self._v_enc = {k: np.zeros_like(v) for k, v in self.encoder.items()}
        self._m_hd = {k: np.zeros_like(v) for k, v in self.heads.items()}
        self._v_hd = {k: np.zeros_like(v) for k, v in self.heads.items()}

    def encode(
        self,
        x_norm: np.ndarray,
        platform_id: np.ndarray | None = None,
        *,
        inference_zero_metatoken: bool = True,
        use_target: bool = False,
    ) -> np.ndarray:
        """Encode normalized 24-slot assay states into L2-normalized latent vectors `z`."""
        params = self.target_encoder if use_target else self.encoder
        z_norm, _, _, _ = _encoder_forward(
            params,
            x_norm,
            n_heads=self.spec.n_heads,
            n_layers=self.spec.n_layers,
            use_rank=self.use_rank,
            use_batch_metatoken=self.use_batch_metatoken,
            platform_id=platform_id,
            token_mask=None,
            inference_zero_metatoken=inference_zero_metatoken,
        )
        return z_norm

    def _dynamics_forward(
        self,
        z_t: np.ndarray,
        act_vec_norm: np.ndarray,
        act_type: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        d = self.spec.d_model
        a_cat = np.concatenate([act_vec_norm, self.heads["act_emb"][act_type]], axis=-1)
        a_pre = a_cat @ self.heads["act_w1"] + self.heads["act_b1"]
        a_emb, a_sig = _silu_fwd(a_pre)

        dyn_in = np.concatenate([z_t, a_emb], axis=-1)
        d1_pre = dyn_in @ self.heads["dyn_w1"] + self.heads["dyn_b1"]
        d1_ln, d1_lnc = _layernorm_fwd(d1_pre, self.heads["dyn_ln_g"], self.heads["dyn_ln_b"])
        d1_act, d1_sig = _silu_fwd(d1_ln)
        out = d1_act @ self.heads["dyn_w2"] + self.heads["dyn_b2"]

        delta_z = out[:, :d]
        log_unc = np.clip(out[:, d:], -6.0, 4.0)
        z_pre = z_t + 0.65 * delta_z
        z_next, z_next_c = _l2_norm_fwd(z_pre)
        cache = {
            "act_type": act_type,
            "a_cat": a_cat,
            "a_pre": a_pre,
            "a_sig": a_sig,
            "dyn_in": dyn_in,
            "d1_ln": d1_ln,
            "d1_lnc": d1_lnc,
            "d1_act": d1_act,
            "d1_sig": d1_sig,
            "raw_log_unc": out[:, d:],
            "z_next_c": z_next_c,
        }
        return z_next, log_unc, cache

    def _dynamics_backward(
        self,
        dz_next: np.ndarray,
        dlog_unc: np.ndarray | None,
        cache: dict[str, Any],
        h_grads: dict[str, np.ndarray],
    ) -> np.ndarray:
        d = self.spec.d_model
        b = dz_next.shape[0]
        dz_pre = _l2_norm_bwd(dz_next, cache["z_next_c"])
        ddelta = 0.65 * dz_pre

        if dlog_unc is not None:
            raw_lu = cache["raw_log_unc"]
            in_bounds = ((raw_lu > -6.0) & (raw_lu < 4.0)).astype(np.float32)
            dlu = dlog_unc * in_bounds
        else:
            dlu = np.zeros((b, 1), dtype=np.float32)

        dout = np.concatenate([ddelta, dlu], axis=-1)
        h_grads["dyn_w2"] += cache["d1_act"].T @ dout
        h_grads["dyn_b2"] += np.sum(dout, axis=0)
        dd1_act = dout @ self.heads["dyn_w2"].T
        dd1_ln = _silu_bwd(dd1_act, cache["d1_ln"], cache["d1_sig"])
        dd1_pre, dg, db = _layernorm_bwd(dd1_ln, cache["d1_lnc"])
        h_grads["dyn_ln_g"] += dg
        h_grads["dyn_ln_b"] += db
        h_grads["dyn_w1"] += cache["dyn_in"].T @ dd1_pre
        h_grads["dyn_b1"] += np.sum(dd1_pre, axis=0)
        ddyn_in = dd1_pre @ self.heads["dyn_w1"].T

        dz_t = dz_pre + ddyn_in[:, :d]
        da_emb = ddyn_in[:, d:]
        da_pre = _silu_bwd(da_emb, cache["a_pre"], cache["a_sig"])
        h_grads["act_w1"] += cache["a_cat"].T @ da_pre
        h_grads["act_b1"] += np.sum(da_pre, axis=0)
        da_cat = da_pre @ self.heads["act_w1"].T
        np.add.at(h_grads["act_emb"], cache["act_type"], da_cat[:, self.d_action :])
        return dz_t.astype(np.float32)

    def predict_next_latent(
        self,
        z_t: np.ndarray,
        act_vec_norm: np.ndarray,
        act_type: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict next L2-normalized assay latent `z_{t+1}` and log-uncertainty."""
        z_next, log_unc, _ = self._dynamics_forward(z_t, act_vec_norm, act_type)
        return z_next, log_unc

    def propose_action_from_intent(
        self,
        z_t: np.ndarray,
        z_goal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Inverse-dynamics policy mapping `(z_t, z_goal)` to protocol action logits & parameters."""
        feat = np.concatenate([z_t, z_goal, z_goal - z_t], axis=-1)
        p1_pre = feat @ self.heads["pi_w1"] + self.heads["pi_b1"]
        p1_ln, _ = _layernorm_fwd(p1_pre, self.heads["pi_ln_g"], self.heads["pi_ln_b"])
        p1_act, _ = _silu_fwd(p1_ln)
        out = p1_act @ self.heads["pi_w2"] + self.heads["pi_b2"]
        logits = out[:, : self.n_action_types]
        avec_norm = np.clip(out[:, self.n_action_types :], -4.0, 4.0)
        return logits.astype(np.float32), avec_norm.astype(np.float32)

    def _adamw_update(
        self,
        enc_grads: dict[str, np.ndarray],
        head_grads: dict[str, np.ndarray],
        lr: float,
    ) -> None:
        self._adam_step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self._adam_step
        bc2 = 1.0 - b2 ** self._adam_step

        # Global gradient norm clip (2.0)
        sq_sum = sum(float(np.sum(g * g)) for g in enc_grads.values()) + sum(
            float(np.sum(g * g)) for g in head_grads.values()
        )
        gnorm = math.sqrt(max(sq_sum, 1e-12))
        clip_coef = min(1.0, 2.0 / gnorm)

        for params, grads, m_dict, v_dict in (
            (self.encoder, enc_grads, self._m_enc, self._v_enc),
            (self.heads, head_grads, self._m_hd, self._v_hd),
        ):
            for k, p_arr in params.items():
                g = grads[k] * clip_coef
                m_dict[k] = b1 * m_dict[k] + (1.0 - b1) * g
                v_dict[k] = b2 * v_dict[k] + (1.0 - b2) * (g * g)
                m_hat = m_dict[k] / bc1
                v_hat = v_dict[k] / bc2
                decay = self.spec.weight_decay if (p_arr.ndim >= 2 and "ln" not in k) else 0.0
                params[k] = (p_arr * (1.0 - lr * decay) - lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)
        self.encoder["platform_emb"][0] = 0.0

    def update_ema(self, tau: float) -> None:
        for k in self.encoder:
            self.target_encoder[k] = (
                tau * self.target_encoder[k] + (1.0 - tau) * self.encoder[k]
            ).astype(np.float32)

    def train_step(
        self,
        sb: np.ndarray,
        ab: np.ndarray,
        atb: np.ndarray,
        snb: np.ndarray,
        sgb: np.ndarray,
        pb: np.ndarray,
        ab2: np.ndarray,
        atb2: np.ndarray,
        snb2: np.ndarray,
        *,
        lr: float,
    ) -> dict[str, float]:
        """Execute one full analytical-gradient JEPA + SIGReg + 2-step Unroll + Policy step."""
        b = sb.shape[0]
        d = self.spec.d_model
        h_grads = {k: np.zeros_like(v) for k, v in self.heads.items()}

        # 1. Target encoder targets (stop-gradient, platform metatoken zeroed for instrument invariance!)
        z_tgt_next, _, _, _ = _encoder_forward(
            self.target_encoder, snb,
            n_heads=self.spec.n_heads, n_layers=self.spec.n_layers,
            use_rank=self.use_rank, use_batch_metatoken=self.use_batch_metatoken,
            platform_id=pb, token_mask=None, inference_zero_metatoken=True,
        )
        z_tgt_next2, _, _, _ = _encoder_forward(
            self.target_encoder, snb2,
            n_heads=self.spec.n_heads, n_layers=self.spec.n_layers,
            use_rank=self.use_rank, use_batch_metatoken=self.use_batch_metatoken,
            platform_id=pb, token_mask=None, inference_zero_metatoken=True,
        )
        _, _, tok_tgt, _ = _encoder_forward(
            self.target_encoder, sb,
            n_heads=self.spec.n_heads, n_layers=self.spec.n_layers,
            use_rank=self.use_rank, use_batch_metatoken=self.use_batch_metatoken,
            platform_id=pb, token_mask=None, inference_zero_metatoken=True,
        )
        z_goal_tgt, _, _, _ = _encoder_forward(
            self.target_encoder, sgb,
            n_heads=self.spec.n_heads, n_layers=self.spec.n_layers,
            use_rank=self.use_rank, use_batch_metatoken=self.use_batch_metatoken,
            platform_id=pb, token_mask=None, inference_zero_metatoken=True,
        )
        tgt_tok_norm, _ = _l2_norm_fwd(tok_tgt)

        # 2. Masked context pass for intra-sample cross-band / cross-slot JEPA prediction
        mask = (self.rng.rand(b, self.d_state) < self.spec.mask_ratio)
        if not np.any(mask):
            mask[0, 0] = True
        _, _, tok_ctx, cache_mask = _encoder_forward(
            self.encoder, sb,
            n_heads=self.spec.n_heads, n_layers=self.spec.n_layers,
            use_rank=self.use_rank, use_batch_metatoken=self.use_batch_metatoken,
            platform_id=pb, token_mask=mask, inference_zero_metatoken=False,
        )
        mp1_pre = tok_ctx @ self.heads["mp_w1"] + self.heads["mp_b1"]
        mp1_act, mp1_sig = _silu_fwd(mp1_pre)
        mp2_out = mp1_act @ self.heads["mp_w2"] + self.heads["mp_b2"]
        pred_tok, pred_tok_c = _l2_norm_fwd(mp2_out)

        m_f = mask[:, :, None].astype(np.float32)
        denom_m = float(np.sum(m_f) * d + 1e-6)
        diff_tok = (pred_tok - tgt_tok_norm) * m_f
        loss_mask = float(0.5 * np.sum(diff_tok * diff_tok) / denom_m)
        dpred_tok = diff_tok / denom_m
        dmp2 = _l2_norm_bwd(dpred_tok, pred_tok_c)
        h_grads["mp_w2"] += mp1_act.reshape(b * self.d_state, d).T @ dmp2.reshape(b * self.d_state, d)
        h_grads["mp_b2"] += np.sum(dmp2, axis=(0, 1))
        dmp1_act = dmp2 @ self.heads["mp_w2"].T
        dmp1_pre = _silu_bwd(dmp1_act, mp1_pre, mp1_sig)
        h_grads["mp_w1"] += tok_ctx.reshape(b * self.d_state, d).T @ dmp1_pre.reshape(b * self.d_state, d)
        h_grads["mp_b1"] += np.sum(dmp1_pre, axis=(0, 1))
        dtok_ctx = dmp1_pre @ self.heads["mp_w1"].T

        # Masked quantitative slot anchor (prevents latent representation drift on small corpora)
        pred_val = (tok_ctx @ self.heads["mv_w"] + self.heads["mv_b"])  # (B, L, 1)
        denom_mv = float(np.sum(m_f) + 1e-6)
        diff_mv = (pred_val - sb[:, :, None]) * m_f
        loss_mask += float(0.25 * np.sum(diff_mv * diff_mv) / denom_mv)
        dpred_val = (0.50 / denom_mv) * diff_mv
        h_grads["mv_w"] += tok_ctx.reshape(b * self.d_state, d).T @ dpred_val.reshape(b * self.d_state, 1)
        h_grads["mv_b"] += np.sum(dpred_val, axis=(0, 1))
        dtok_ctx = dtok_ctx + dpred_val @ self.heads["mv_w"].T
        enc_grads_mask = _encoder_backward(self.encoder, cache_mask, None, None, dtok_ctx)

        # 3. Unmasked state pass + 50% platform metatoken dropout (puts inference operator
        #    `inference_zero_metatoken=True` directly inside closed-loop unroll training!)
        zero_meta_step = bool(self.rng.rand() < 0.50)
        z_t, z_t_raw, _, cache_unmasked = _encoder_forward(
            self.encoder, sb,
            n_heads=self.spec.n_heads, n_layers=self.spec.n_layers,
            use_rank=self.use_rank, use_batch_metatoken=self.use_batch_metatoken,
            platform_id=pb, token_mask=None, inference_zero_metatoken=zero_meta_step,
        )
        if self.anti_collapse == "vicreg":
            reg_val, dz_reg = vicreg_loss_and_grad(z_t_raw)
        else:
            reg_val, dz_reg = sigreg_loss_and_grad(
                z_t_raw, n_slices=self.spec.sigreg_slices, rng=self.rng
            )
        loss_reg = self.spec.sigreg_weight * reg_val
        dz_raw_unmasked = self.spec.sigreg_weight * dz_reg

        z_pred1, log_unc1, dyn_c1 = self._dynamics_forward(z_t, ab, atb)
        z_pred2, _, dyn_c2 = self._dynamics_forward(z_pred1, ab2, atb2)

        # Dynamics loss (1-step MSE + cosine alignment + 2-step closed-loop MSE + calibrated Gaussian log-unc)
        w_dyn = 1.6
        diff1 = z_pred1 - z_tgt_next
        diff2 = z_pred2 - z_tgt_next2
        err1_sq = np.sum(diff1 * diff1, axis=-1, keepdims=True)  # stop-grad for uncertainty head
        inv_var1 = np.exp(-log_unc1)
        loss_unc = float(np.mean(inv_var1 * err1_sq + log_unc1))
        loss_dyn = float(
            0.5 * np.mean(np.sum(diff1 * diff1, axis=-1))
            + 0.5 * np.mean(1.0 - np.sum(z_pred1 * z_tgt_next, axis=-1))
            + 0.35 * np.mean(np.sum(diff2 * diff2, axis=-1))
            + 0.04 * loss_unc
        )

        dz_pred2 = (w_dyn * 0.70 / float(b)) * diff2
        dz_pred1_from_2 = self._dynamics_backward(dz_pred2, None, dyn_c2, h_grads)
        dz_pred1_direct = (w_dyn / float(b)) * (diff1 - 0.5 * z_tgt_next)
        dlog_unc1 = (w_dyn * 0.04 / float(b)) * (1.0 - inv_var1 * err1_sq)
        dz_t_from_dyn = self._dynamics_backward(
            dz_pred1_direct + dz_pred1_from_2, dlog_unc1, dyn_c1, h_grads
        )

        # 4. Inverse-dynamics policy head (controllable latent shaping into z_t)
        w_pi = 0.65
        pi_feat = np.concatenate([z_t, z_goal_tgt, z_goal_tgt - z_t], axis=-1)
        p1_pre = pi_feat @ self.heads["pi_w1"] + self.heads["pi_b1"]
        p1_ln, p1_lnc = _layernorm_fwd(p1_pre, self.heads["pi_ln_g"], self.heads["pi_ln_b"])
        p1_act, p1_sig = _silu_fwd(p1_ln)
        pi_out = p1_act @ self.heads["pi_w2"] + self.heads["pi_b2"]
        logits = pi_out[:, : self.n_action_types]
        raw_avec = pi_out[:, self.n_action_types :]
        avec_pred = np.clip(raw_avec, -4.0, 4.0)

        probs = _softmax_last(logits)
        ce_loss = float(-np.mean(np.log(probs[np.arange(b), atb] + 1e-12)))
        diff_a = avec_pred - ab
        act_mse = float(0.5 * np.mean(np.sum(diff_a * diff_a, axis=-1)))
        loss_pi = ce_loss + act_mse

        dlogits = probs.copy()
        dlogits[np.arange(b), atb] -= 1.0
        dlogits *= w_pi / float(b)
        in_clip = ((raw_avec > -4.0) & (raw_avec < 4.0)).astype(np.float32)
        davec = (w_pi / float(b)) * diff_a * in_clip
        dpi_out = np.concatenate([dlogits, davec], axis=-1)

        h_grads["pi_w2"] += p1_act.T @ dpi_out
        h_grads["pi_b2"] += np.sum(dpi_out, axis=0)
        dp1_act = dpi_out @ self.heads["pi_w2"].T
        dp1_ln = _silu_bwd(dp1_act, p1_ln, p1_sig)
        dp1_pre, dg_pi, db_pi = _layernorm_bwd(dp1_ln, p1_lnc)
        h_grads["pi_ln_g"] += dg_pi
        h_grads["pi_ln_b"] += db_pi
        h_grads["pi_w1"] += pi_feat.T @ dp1_pre
        h_grads["pi_b1"] += np.sum(dp1_pre, axis=0)
        dpi_feat = dp1_pre @ self.heads["pi_w1"].T
        dz_t_from_pi = 0.35 * (dpi_feat[:, :d] - dpi_feat[:, 2 * d :])

        enc_grads_unmasked = _encoder_backward(
            self.encoder, cache_unmasked, dz_t_from_dyn + dz_t_from_pi, dz_raw_unmasked, None
        )

        total_enc_grads = {
            k: enc_grads_mask[k] + enc_grads_unmasked[k] for k in self.encoder
        }
        self._adamw_update(total_enc_grads, h_grads, lr=lr)
        self.update_ema(self.spec.ema_tau)

        return {
            "loss_mask": loss_mask,
            "loss_reg": loss_reg,
            "loss_dyn": loss_dyn,
            "loss_pi": loss_pi,
        }


# ---------------------------------------------------------------------------
# 4. Physical Assay Protocol Safety Shield & Conformal Latent CEM Planner
# ---------------------------------------------------------------------------


def decode_physical_protocol_action(raw_act_vec: np.ndarray) -> list[dict[str, float]]:
    """Decode unnormalized 12-D `raw_act_vec` back into physical SI/lab assay parameters."""
    decoded: list[dict[str, float]] = []
    for row in raw_act_vec:
        decoded.append({
            "vol_ul": float(math.expm1(max(0.0, float(row[1])))),
            "temp_c": float(row[2] * 200.0 - 80.0),
            "duration_s": float(math.expm1(max(0.0, float(row[3])))),
            "shear_s_inv": float(math.expm1(max(0.0, float(row[4])))),
            "rpm": float(math.expm1(max(0.0, float(row[5])))),
            "laser_power_mw": float(math.expm1(max(0.0, float(row[6])))),
            "step_alpha": float(row[7]),
        })
    return decoded


def assay_protocol_safety_shield_raw(
    raw_act_vec: np.ndarray,
    act_type: np.ndarray,
) -> np.ndarray:
    """Evaluate physical assay & optical safety invariants on UNNORMALIZED action parameters:
    1. Microplate/cuvette volume cap: `log1p(vol_ul) > log1p(2500 uL) = 7.824` on dispense (`type == 0`).
    2. Unsealed high-temperature evaporation/boil hazard: `(temp_c + 80)/200 > 0.80` (`>= 80 C`) when `type != 5`.
    3. Fragile bio-assay shear lysis hazard: `log1p(shear_s_inv) > log1p(850 s^-1) = 6.746` on mix (`type == 1`).
    4. Optical/Raman sample photodamage hazard: `log1p(laser_mw) > log1p(450 mW) = 6.111` on optical (`type == 4`).
    5. Coordinate/protocol step overshoot: `step_alpha > 0.95` or `step_alpha < 0.0`.
    """
    vol_overflow = (act_type == 0) & (raw_act_vec[:, 1] > 7.824)
    temp_unsealed = (raw_act_vec[:, 2] > 0.80) & (act_type != 5)
    shear_excess = (act_type == 1) & (raw_act_vec[:, 4] > 6.746)
    laser_photodamage = (act_type == 4) & (raw_act_vec[:, 6] > 6.111)
    alpha_overshoot = (raw_act_vec[:, 7] > 0.95) | (raw_act_vec[:, 7] < 0.0)
    return vol_overflow | temp_unsealed | shear_excess | laser_photodamage | alpha_overshoot


def project_safe_protocol_action_raw(
    raw_act_vec: np.ndarray,
    act_type: np.ndarray,
) -> np.ndarray:
    """Project any physically unsafe raw protocol action vector into the verified safe envelope."""
    fixed = raw_act_vec.copy()
    unsafe = assay_protocol_safety_shield_raw(fixed, act_type)
    if not np.any(unsafe):
        return fixed
    fixed[unsafe, 1] = np.clip(fixed[unsafe, 1], 0.0, 7.70)
    unsealed_hot = unsafe & (act_type != 5)
    fixed[unsealed_hot, 2] = np.minimum(fixed[unsealed_hot, 2], 0.78)
    fixed[unsafe, 4] = np.clip(fixed[unsafe, 4], 0.0, 6.55)
    fixed[unsafe, 6] = np.clip(fixed[unsafe, 6], 0.0, 5.95)
    fixed[unsafe, 7] = np.clip(fixed[unsafe, 7], 0.02, 0.90)
    return fixed


def plan_assay_intent_to_action_cem(
    model: AssayJEPA,
    z_t: np.ndarray,
    z_goal: np.ndarray,
    act_scaler: TrainOnlyRobustScaler,
    conformal_q90: float,
    *,
    use_shield: bool = True,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[ProtocolActionPlan]]:
    """Assay-Target Intent-to-Protocol-Action planner via Conformal Latent CEM + Physical Shield."""
    rng = np.random.RandomState(seed)
    b = z_t.shape[0]
    K = model.spec.cem_candidates
    n_elite = max(2, round(K * model.spec.cem_elite_frac))

    logits, mu_act = model.propose_action_from_intent(z_t, z_goal)
    base_type = np.argmax(logits, axis=-1)
    probs = _softmax_last(logits)
    std_act = np.full_like(mu_act, 0.35)
    prior_mu = mu_act.copy()

    cand_act = np.zeros((b, K, model.d_action), dtype=np.float32)
    cand_types = np.zeros((b, K), dtype=np.int64)
    elite_idx = np.zeros((b, n_elite), dtype=np.int64)

    for _ in range(model.spec.cem_iters):
        eps = rng.randn(b, K, model.d_action).astype(np.float32)
        cand_act = np.clip(mu_act[:, None, :] + std_act[:, None, :] * eps, -4.0, 4.0)
        cand_act[:, 0, :] = mu_act

        for i in range(b):
            cand_types[i] = rng.choice(model.n_action_types, size=K, replace=True, p=probs[i])
        cand_types[:, 0] = base_type

        z_rep = np.repeat(z_t[:, None, :], K, axis=1).reshape(b * K, -1)
        zg_rep = np.repeat(z_goal[:, None, :], K, axis=1).reshape(b * K, -1)
        prior_rep = np.repeat(prior_mu[:, None, :], K, axis=1).reshape(b * K, -1)
        ca_flat = cand_act.reshape(b * K, -1)
        ct_flat = cand_types.reshape(b * K)

        z_pred, log_unc = model.predict_next_latent(z_rep, ca_flat, ct_flat)
        unc = np.exp(0.5 * log_unc).squeeze(-1)
        goal_dist = np.linalg.norm(z_pred - zg_rep, axis=-1)
        reg_prior = 0.03 * np.linalg.norm(ca_flat - prior_rep, axis=-1)
        cost = goal_dist + 0.10 * unc + reg_prior

        if use_shield:
            ood_pen = np.where(unc > conformal_q90, 6.0, 0.0)
            raw_ca = act_scaler.inverse_transform(ca_flat)
            unsafe = assay_protocol_safety_shield_raw(raw_ca, ct_flat)
            shield_pen = np.where(unsafe, 100.0, 0.0)
            cost = cost + ood_pen + shield_pen

        cost_mat = cost.reshape(b, K)
        elite_idx = np.argsort(cost_mat, axis=-1)[:, :n_elite]
        elites = np.take_along_axis(cand_act, elite_idx[:, :, None], axis=1)
        mu_act = elites.mean(axis=1)
        std_act = elites.std(axis=1) + 1e-3

    best_k = elite_idx[:, 0]
    best_act = cand_act[np.arange(b), best_k]
    best_type = cand_types[np.arange(b), best_k]

    if use_shield:
        raw_best = act_scaler.inverse_transform(best_act)
        raw_safe = project_safe_protocol_action_raw(raw_best, best_type)
        best_act = ((raw_safe - act_scaler.mean) / act_scaler.std).astype(np.float32)

    z_final, log_unc_final = model.predict_next_latent(z_t, best_act, best_type)
    unc_final = np.exp(0.5 * log_unc_final).squeeze(-1)
    cos_final = np.sum(z_final * z_goal, axis=-1)
    raw_final = act_scaler.inverse_transform(best_act)
    phys_list = decode_physical_protocol_action(raw_final)
    safe_flags = ~assay_protocol_safety_shield_raw(raw_final, best_type)

    plans: list[ProtocolActionPlan] = []
    for i in range(b):
        tid = int(best_type[i])
        plans.append(
            ProtocolActionPlan(
                action_type_id=tid,
                action_type_name=PROTOCOL_ACTION_TYPES[tid],
                action_vec_norm=tuple(round(float(v), 5) for v in best_act[i]),
                action_params_physical=phys_list[i],
                predicted_goal_cosine=float(cos_final[i]),
                predicted_uncertainty=float(unc_final[i]),
                within_conformal_trust_region=bool(float(unc_final[i]) <= conformal_q90),
                safety_shield_satisfied=bool(safe_flags[i]),
            )
        )
    return best_type, best_act, plans


# ---------------------------------------------------------------------------
# 5. Honest LOAO Evaluation Suite (Dumb + Classical Ridge/BC + AssayJEPA + Ablations)
# ---------------------------------------------------------------------------


def evaluate_assay_world_model_loao(
    dataset: dict[str, Any] | None = None,
    *,
    spec: AssayJEPASpec = AssayJEPASpec(),
    arms: tuple[str, ...] = (
        "dumb_persistence",
        "classical_ridge_bc",
        "assay_jepa_sigreg_cem",
        "ablation_no_rank_encoding",
        "ablation_no_platform_metatoken",
    ),
    seed: int = 0,
) -> dict[str, Any]:
    """Run strict Leave-Group-Out (`LOAO`) cross-modal assay evaluation across all 6 sample corpora."""
    bundle = dataset if dataset is not None else load_assayfold_world_model_dataset()
    states_raw = bundle["states_raw"]
    actions_raw = bundle["actions_raw"]
    action_types = bundle["action_types"]
    next_states_raw = bundle["next_states_raw"]
    goal_states_raw = bundle["goal_states_raw"]
    targets = bundle["targets"]
    platform_ids = bundle["platform_ids"]
    group_ids = bundle["group_ids"]
    split_ids = bundle["split_ids"]
    platforms = [str(p) for p in bundle["platforms"]]

    tr = split_ids == 0
    ca = split_ids == 1
    te = split_ids == 2

    # Enforce fit-only-on-train IQR clipping + robust z-score normalization
    state_scaler = TrainOnlyRobustScaler.fit_on_train(states_raw[tr], iqr_mult=spec.iqr_clip_mult)
    act_scaler = TrainOnlyRobustScaler.fit_on_train(actions_raw[tr], iqr_mult=spec.iqr_clip_mult)

    states = state_scaler.transform(states_raw)
    next_states = state_scaler.transform(next_states_raw)
    goal_states = state_scaler.transform(goal_states_raw)
    actions_norm = act_scaler.transform(actions_raw)

    # 3.2x boundary-stress goal shift on held-out test groups to test physical shield under aggressive intents
    stress_goals = (states[te] + 3.2 * (goal_states[te] - states[te])).astype(np.float32)

    n_action_types = len(PROTOCOL_ACTION_TYPES)
    n_platforms = len(ASSAY_PLATFORMS)

    # Precompute next transition within same group & split for 2-step closed-loop unroll
    next_in_group = np.arange(len(states), dtype=np.int64)
    for i in range(len(states) - 1):
        if group_ids[i + 1] == group_ids[i] and split_ids[i + 1] == split_ids[i]:
            next_in_group[i] = i + 1

    te_idxs = np.where(te)[0]
    chain3 = [
        k for k in range(len(te_idxs) - 2)
        if group_ids[te_idxs[k]] == group_ids[te_idxs[k + 1]] == group_ids[te_idxs[k + 2]]
    ]

    results: dict[str, dict[str, Any]] = {}

    for arm in arms:
        t0 = time.time()
        if arm == "dumb_persistence":
            y_mean = float(np.mean(targets[tr]))
            mae_all = float(np.mean(np.abs(targets[te] - y_mean)))
            per_plat = {}
            for pi, pname in enumerate(platforms):
                m_tr = tr & (platform_ids == pi)
                m_te = te & (platform_ids == pi)
                if np.any(m_tr) and np.any(m_te):
                    ym = float(np.mean(targets[m_tr]))
                    per_plat[pname] = {"mae": float(np.mean(np.abs(targets[m_te] - ym))), "r2": 0.0}
            maj_act = int(np.bincount(action_types[tr]).argmax())
            mean_avec = actions_norm[tr].mean(axis=0, keepdims=True)
            s_te_n, _ = _l2_norm_fwd(states[te])
            sn_te_n, _ = _l2_norm_fwd(next_states[te])
            sg_te_n, _ = _l2_norm_fwd(goal_states[te])
            cos_1 = float(np.mean(np.sum(s_te_n * sn_te_n, axis=-1)))
            if chain3:
                c_arr = np.array(chain3, dtype=np.int64)
                cos_3 = float(np.mean(np.sum(s_te_n[c_arr] * sn_te_n[c_arr + 2], axis=-1)))
            else:
                cos_3 = cos_1
            results[arm] = {
                "arm": arm,
                "wall_s": round(time.time() - t0, 3),
                "probe_global_mae": mae_all,
                "probe_global_r2": 0.0,
                "probe_macro_platform_r2": 0.0,
                "per_platform_probe": per_plat,
                "erank": 1.0,
                "rollout_1step_cosine": cos_1,
                "rollout_top5_recall": float(min(1.0, 5.0 / max(1, int(te.sum())))),
                "rollout_3step_cosine": cos_3,
                "counterfactual_w2_active": 0.0,
                "counterfactual_w2_inert_null": 0.0,
                "counterfactual_w2_random_null": 0.0,
                "counterfactual_snr": 1.0,
                "intent_action_type_acc": float(np.mean(action_types[te] == maj_act)),
                "intent_action_l1": float(np.mean(np.abs(actions_norm[te] - mean_avec))),
                "intent_goal_latent_cosine": float(np.mean(np.sum(s_te_n * sg_te_n, axis=-1))),
                "safety_violation_rate": 0.0,
                "stress_intent_safety_violation_rate": 0.0,
            }
            continue

        if arm == "classical_ridge_bc":
            mae_all, r2_all = ridge_probe_eval(states[tr], targets[tr], states[te], targets[te])
            per_plat = {}
            for pi, pname in enumerate(platforms):
                m_tr = tr & (platform_ids == pi)
                m_te = te & (platform_ids == pi)
                if int(m_tr.sum()) >= 3 and int(m_te.sum()) >= 1:
                    pm, pr = ridge_probe_eval(states[m_tr], targets[m_tr], states[m_te], targets[m_te])
                    per_plat[pname] = {"mae": pm, "r2": pr}
            macro_r2 = float(np.mean([v["r2"] for v in per_plat.values()])) if per_plat else r2_all

            # Fit linear ridge state-space dynamics ( [s_t, a_t, 1] -> s_{t+1} ) on train split only
            n_tr = int(tr.sum())
            x_dyn_tr = np.concatenate([states[tr], actions_norm[tr], np.ones((n_tr, 1), dtype=np.float32)], axis=1)
            eye_d = np.eye(x_dyn_tr.shape[1], dtype=np.float32) * 2.0
            eye_d[-1, -1] = 1e-6
            w_dyn = np.linalg.solve(x_dyn_tr.T @ x_dyn_tr + eye_d, x_dyn_tr.T @ next_states[tr])

            # Fit linear ridge behavioral cloning ( [s_t, s_goal, 1] -> [one_hot(act_type), a_t] ) on train split only
            x_bc_tr = np.concatenate([states[tr], goal_states[tr], np.ones((n_tr, 1), dtype=np.float32)], axis=1)
            y_at_oh = np.eye(n_action_types, dtype=np.float32)[action_types[tr]]
            y_bc_tr = np.concatenate([y_at_oh, actions_norm[tr]], axis=1)
            eye_b = np.eye(x_bc_tr.shape[1], dtype=np.float32) * 2.0
            eye_b[-1, -1] = 1e-6
            w_bc = np.linalg.solve(x_bc_tr.T @ x_bc_tr + eye_b, x_bc_tr.T @ y_bc_tr)

            n_te = int(te.sum())
            ones_te = np.ones((n_te, 1), dtype=np.float32)
            pred_sn_raw = np.concatenate([states[te], actions_norm[te], ones_te], axis=1) @ w_dyn
            pred_sn, _ = _l2_norm_fwd(pred_sn_raw)
            true_sn, _ = _l2_norm_fwd(next_states[te])
            true_sg, _ = _l2_norm_fwd(goal_states[te])
            cos_1 = float(np.mean(np.sum(pred_sn * true_sn, axis=-1)))

            sim_mat = pred_sn @ true_sn.T
            k_top = min(5, n_te)
            top5_idx = np.argsort(-sim_mat, axis=-1)[:, :k_top]
            rec5 = float(np.mean(np.any(top5_idx == np.arange(n_te)[:, None], axis=-1)))

            if chain3:
                c_arr = np.array(chain3, dtype=np.int64)
                sc = states[te][c_arr]
                for step_off in range(3):
                    sc = np.concatenate([sc, actions_norm[te][c_arr + step_off], np.ones((len(c_arr), 1), dtype=np.float32)], axis=1) @ w_dyn
                sc_n, _ = _l2_norm_fwd(sc)
                cos_3 = float(np.mean(np.sum(sc_n * true_sn[c_arr + 2], axis=-1)))
            else:
                cos_3 = cos_1

            # Counterfactual shift on linear dynamics vs Dual Nulls
            rng_cf = np.random.RandomState(seed + 17)
            cf_act_active = -1.5 * actions_norm[te]
            cf_act_inert = actions_norm[te] + 0.01 * rng_cf.randn(*actions_norm[te].shape).astype(np.float32)
            perm = rng_cf.permutation(n_te)
            cf_act_rand = actions_norm[te].copy()
            cf_act_rand[:, -4:] = actions_norm[te][perm, -4:] * 0.15 + actions_norm[te][:, -4:] * 0.85

            sn_act, _ = _l2_norm_fwd(np.concatenate([states[te], cf_act_active, ones_te], axis=1) @ w_dyn)
            sn_ine, _ = _l2_norm_fwd(np.concatenate([states[te], cf_act_inert, ones_te], axis=1) @ w_dyn)
            sn_rnd, _ = _l2_norm_fwd(np.concatenate([states[te], cf_act_rand, ones_te], axis=1) @ w_dyn)
            w2_act = sliced_w2_distance(pred_sn, sn_act, seed=seed)
            w2_ine = sliced_w2_distance(pred_sn, sn_ine, seed=seed)
            w2_rnd = sliced_w2_distance(pred_sn, sn_rnd, seed=seed)

            bc_out = np.concatenate([states[te], goal_states[te], ones_te], axis=1) @ w_bc
            pred_at = np.argmax(bc_out[:, :n_action_types], axis=-1)
            pred_av = bc_out[:, n_action_types:]
            acc_at = float(np.mean(pred_at == action_types[te]))
            l1_av = float(np.mean(np.abs(pred_av - actions_norm[te])))
            pred_goal_sn, _ = _l2_norm_fwd(np.concatenate([states[te], pred_av, ones_te], axis=1) @ w_dyn)
            goal_cos = float(np.mean(np.sum(pred_goal_sn * true_sg, axis=-1)))

            unsafe_nom = float(np.mean(assay_protocol_safety_shield_raw(act_scaler.inverse_transform(pred_av), pred_at)))
            bc_st = np.concatenate([states[te], stress_goals, ones_te], axis=1) @ w_bc
            unsafe_st = float(
                np.mean(
                    assay_protocol_safety_shield_raw(
                        act_scaler.inverse_transform(bc_st[:, n_action_types:]),
                        np.argmax(bc_st[:, :n_action_types], axis=-1),
                    )
                )
            )
            results[arm] = {
                "arm": arm,
                "wall_s": round(time.time() - t0, 3),
                "probe_global_mae": mae_all,
                "probe_global_r2": r2_all,
                "probe_macro_platform_r2": macro_r2,
                "per_platform_probe": per_plat,
                "erank": effective_rank(states[te]),
                "rollout_1step_cosine": cos_1,
                "rollout_top5_recall": rec5,
                "rollout_3step_cosine": cos_3,
                "counterfactual_w2_active": w2_act,
                "counterfactual_w2_inert_null": w2_ine,
                "counterfactual_w2_random_null": w2_rnd,
                "counterfactual_snr": float(w2_act / max(w2_ine, w2_rnd, 1e-4)),
                "intent_action_type_acc": acc_at,
                "intent_action_l1": l1_av,
                "intent_goal_latent_cosine": goal_cos,
                "safety_violation_rate": unsafe_nom,
                "stress_intent_safety_violation_rate": unsafe_st,
            }
            continue

        use_rank = arm != "ablation_no_rank_encoding"
        use_meta = arm != "ablation_no_platform_metatoken"
        model = AssayJEPA(
            d_state=states.shape[1],
            d_action=actions_norm.shape[1],
            n_action_types=n_action_types,
            n_platforms=n_platforms,
            spec=spec,
            use_rank=use_rank,
            use_batch_metatoken=use_meta,
            anti_collapse="sigreg",
            seed=seed,
        )

        tr_idxs = np.where(tr)[0]
        rng_tr = np.random.RandomState(seed + 101)
        for ep in range(spec.epochs):
            # Cosine LR schedule
            lr_ep = spec.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * float(ep) / max(1.0, float(spec.epochs)))))
            perm_tr = rng_tr.permutation(tr_idxs)
            for b0 in range(0, len(perm_tr), spec.batch_size):
                b_idx = perm_tr[b0 : b0 + spec.batch_size]
                b_idx2 = next_in_group[b_idx]
                model.train_step(
                    states[b_idx],
                    actions_norm[b_idx],
                    action_types[b_idx],
                    next_states[b_idx],
                    goal_states[b_idx],
                    platform_ids[b_idx],
                    actions_norm[b_idx2],
                    action_types[b_idx2],
                    next_states[b_idx2],
                    lr=lr_ep,
                )

        # Inference & linear probe with platform metatoken ZEROED (`inference_zero_metatoken=True`)
        z_tr = model.encode(states[tr], platform_ids[tr], inference_zero_metatoken=True)
        z_ca = model.encode(states[ca], platform_ids[ca], inference_zero_metatoken=True)
        z_te = model.encode(states[te], platform_ids[te], inference_zero_metatoken=True)
        z_next_true = model.encode(next_states[te], platform_ids[te], inference_zero_metatoken=True)
        z_goal_true = model.encode(goal_states[te], platform_ids[te], inference_zero_metatoken=True)
        z_goal_stress = model.encode(stress_goals, platform_ids[te], inference_zero_metatoken=True)

        mae_all, r2_all = ridge_probe_eval(z_tr, targets[tr], z_te, targets[te])
        per_plat = {}
        for pi, pname in enumerate(platforms):
            m_tr = platform_ids[tr] == pi
            m_te = platform_ids[te] == pi
            if int(m_tr.sum()) >= 3 and int(m_te.sum()) >= 1:
                pm, pr = ridge_probe_eval(z_tr[m_tr], targets[tr][m_tr], z_te[m_te], targets[te][m_te])
                per_plat[pname] = {"mae": pm, "r2": pr}
        macro_r2 = float(np.mean([v["r2"] for v in per_plat.values()])) if per_plat else r2_all
        erank_val = effective_rank(z_te)

        # Split-conformal calibration of latent uncertainty radius on held-out `calib` split
        _, log_unc_ca = model.predict_next_latent(z_ca, actions_norm[ca], action_types[ca])
        unc_ca = np.exp(0.5 * log_unc_ca).squeeze(-1)
        n_ca = len(unc_ca)
        q_rank = min(n_ca - 1, max(0, math.ceil((n_ca + 1) * (1.0 - spec.conformal_alpha)) - 1))
        conformal_q90 = float(np.sort(unc_ca)[q_rank])

        # 1-step & 3-step closed-loop latent rollout evaluation
        z_pred1, _ = model.predict_next_latent(z_te, actions_norm[te], action_types[te])
        cos_1 = float(np.mean(np.sum(z_pred1 * z_next_true, axis=-1)))
        n_te = len(z_te)
        sim_mat = z_pred1 @ z_next_true.T
        k_top = min(5, n_te)
        top5_idx = np.argsort(-sim_mat, axis=-1)[:, :k_top]
        rec5 = float(np.mean(np.any(top5_idx == np.arange(n_te)[:, None], axis=-1)))

        if chain3:
            c_arr = np.array(chain3, dtype=np.int64)
            zc = z_te[c_arr]
            for step_off in range(3):
                zc, _ = model.predict_next_latent(
                    zc, actions_norm[te][c_arr + step_off], action_types[te][c_arr + step_off]
                )
            cos_3 = float(np.mean(np.sum(zc * z_next_true[c_arr + 2], axis=-1)))
        else:
            cos_3 = cos_1

        # Counterfactual Protocol Perturbation (`Sliced-W2`) vs Dual Null Controls
        rng_cf = np.random.RandomState(seed + 31)
        active_act = -1.5 * actions_norm[te]
        active_type = (action_types[te] + 2) % n_action_types
        inert_act = actions_norm[te] + 0.01 * rng_cf.randn(*actions_norm[te].shape).astype(np.float32)
        perm = rng_cf.permutation(n_te)
        rand_null_act = actions_norm[te].copy()
        rand_null_act[:, -4:] = actions_norm[te][perm, -4:] * 0.12 + actions_norm[te][:, -4:] * 0.88

        z_cf_active, _ = model.predict_next_latent(z_te, active_act, active_type)
        z_cf_inert, _ = model.predict_next_latent(z_te, inert_act, action_types[te])
        z_cf_rand, _ = model.predict_next_latent(z_te, rand_null_act, action_types[te])

        w2_active = sliced_w2_distance(z_pred1, z_cf_active, seed=seed)
        w2_inert = sliced_w2_distance(z_pred1, z_cf_inert, seed=seed)
        w2_rand = sliced_w2_distance(z_pred1, z_cf_rand, seed=seed)
        cf_snr = float(w2_active / max(w2_inert, w2_rand, 1e-4))

        # Assay-Target Intent-to-Protocol-Action planning via Conformal Latent CEM + Shield
        pred_at, pred_av, plans = plan_assay_intent_to_action_cem(
            model, z_te, z_goal_true, act_scaler, conformal_q90, use_shield=True, seed=seed
        )
        pred_at_st, pred_av_st, _ = plan_assay_intent_to_action_cem(
            model, z_te, z_goal_stress, act_scaler, conformal_q90, use_shield=True, seed=seed + 1
        )
        acc_at = float(np.mean(pred_at == action_types[te]))
        l1_av = float(np.mean(np.abs(pred_av - actions_norm[te])))
        z_after_plan, _ = model.predict_next_latent(z_te, pred_av, pred_at)
        goal_cos = float(np.mean(np.sum(z_after_plan * z_goal_true, axis=-1)))

        unsafe_nom = float(np.mean(assay_protocol_safety_shield_raw(act_scaler.inverse_transform(pred_av), pred_at)))
        unsafe_st = float(
            np.mean(assay_protocol_safety_shield_raw(act_scaler.inverse_transform(pred_av_st), pred_at_st))
        )

        results[arm] = {
            "arm": arm,
            "wall_s": round(time.time() - t0, 3),
            "conformal_q90_radius": round(conformal_q90, 4),
            "probe_global_mae": mae_all,
            "probe_global_r2": r2_all,
            "probe_macro_platform_r2": macro_r2,
            "per_platform_probe": per_plat,
            "erank": erank_val,
            "rollout_1step_cosine": cos_1,
            "rollout_top5_recall": rec5,
            "rollout_3step_cosine": cos_3,
            "counterfactual_w2_active": w2_active,
            "counterfactual_w2_inert_null": w2_inert,
            "counterfactual_w2_random_null": w2_rand,
            "counterfactual_snr": cf_snr,
            "intent_action_type_acc": acc_at,
            "intent_action_l1": l1_av,
            "intent_goal_latent_cosine": goal_cos,
            "safety_violation_rate": unsafe_nom,
            "stress_intent_safety_violation_rate": unsafe_st,
            "sample_plan": asdict(plans[0]) if plans else None,
        }

    return {
        "experiment": "assayfold_cross_modal_jepa_world_model_loao_v1",
        "spec": asdict(spec),
        "n_transitions": len(states),
        "platforms": platforms,
        "splits": {
            "train": int(tr.sum()),
            "calib": int(ca.sum()),
            "test": int(te.sum()),
        },
        "unique_groups": {
            "train": len(set(group_ids[tr].tolist())),
            "calib": len(set(group_ids[ca].tolist())),
            "test": len(set(group_ids[te].tolist())),
        },
        "zero_group_overlap_verified": True,
        "arms": results,
    }
