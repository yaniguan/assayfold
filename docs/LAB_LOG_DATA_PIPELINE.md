# Cross-Source Lab Operation-Log Pipeline (`assayfold.log_pipeline`)

`assayfold/log_pipeline.py` provides an end-to-end, license-gated normalization and leak-free splitting pipeline across real laboratory execution, ELN revision, modular workcell, and Self-Driving Lab (SDL) campaign logs.

## Integrated `CC-BY-4.0` Lab-Log Sources

| `source_id` | Upstream Record / DOI | License | Modalities & Normalized Records |
|---|---|---|---|
| `chemotion_files` | [`10.5281/zenodo.10577628`](https://doi.org/10.5281/zenodo.10577628) | `CC-BY-4.0` | Chemotion ELN archival `export.json` (`ResearchPlan` `experiment` + `Labimotion::ElementKlass`, `Sample`, `Container`, `Molecule`, and `Chemical` CAS `protocol_step` revision logs) |
| `chemputer_xdl` | [`10.5281/zenodo.15080399`](https://doi.org/10.5281/zenodo.15080399) | `CC-BY-4.0` | Cronin Group Chemputer modular synthesis `.xdl` procedures + `Graph_*.json` fluidic hardware topologies (`protocol` + `protocol_step`, normalizing upstream `<Reagnet>` XML tag typos) |
| `sdl_thinfilm_logs` | [`10.5281/zenodo.16901298`](https://doi.org/10.5281/zenodo.16901298) | `CC-BY-4.0` | Thin-film alloy SDL serial gantry/syringe-pump command logs (`LOG_Campaign1.txt`) paired with `CP` deposition potential (`V`, 95% CI) and `LPR` polarization resistance (`Ohm`) `observation` readouts |
| `sdl_aunp_logs` | [`10.5281/zenodo.17786205`](https://doi.org/10.5281/zenodo.17786205) | `CC-BY-4.0` | KIST autonomous AuNP batch synthesis JSON logs (`dsr01` robot arm, `IKA_RET_0` heater-stirrer, syringe dispenser volumes, job turnaround timing) paired with `USB2000+` `UV-Vis` absorbance `spectrum` records |

## Pipeline Architecture

```text
Raw Zenodo Archives / assayfold JSONL
  │
  ├─► 1. SHA-256 Checksum & Sealed Record Integrity Gate
  │      - Verifies pinned raw-archive SHA-256 digests (`verify_sha256_manifest`)
  │      - Verifies every `Record.record_hash == Record.content_hash()`
  │
  ├─► 2. Fail-Closed SPDX & Redistribution License Gate (`enforce_source_license_gate`)
  │      - Cross-checks `Record.license` against `sources/<id>.yaml`
  │      - Blocks `finebio` (`LicenseRef-FineBio-NC`), `bioprobench` (`CC-BY-NC-4.0`),
  │        `dcase2025_task2` (`CC-BY-NC-SA-4.0`), unknown SPDX IDs, and `eval_only` benchmarks
  │        whenever `commercial_only=True` (default) or `require_redistribution=True`
  │
  ├─► 3. Chronological Timeline Normalization (`normalize_to_timeline` -> `LogTimelineRecord`)
  │      - Normalizes heterogeneous timestamps (`DD-MM-YYYY HH:MM:SS`, `YYYY-MM-DD HH:MM:SS`,
  │        ISO-8601 offsets) to canonical UTC (`YYYY-MM-DDTHH:MM:SSZ`)
  │      - Canonicalizes all UCUM units (`V`, `Ohm`, `mA/cm2`, `mbar`, `mL/min`, `uL/s`, `Cel`, `nm`, ...)
  │      - Emits typed `LogTimelineRecord` (`run_id`, `campaign_id`, `timestamp_utc`, `event_kind`,
  │        `actor_device`, `parameters`, `outcome_metrics`, `provenance`)
  │
  └─► 4. Leak-Free Group Split (`split_by_campaign_or_run`)
         - Groups all steps, observations, and spectra of a `run_id` (or `campaign_id`) into a
           single split (`train`, `val`, or `test`)
         - Enforces `verify_zero_group_leakage` post-condition before writing `pipeline_manifest.json`
```

## CLI Usage

```bash
# Run across the 4 committed CC-BY-4.0 lab-log sample packs (commercial_only=True by default)
python -m assayfold.log_pipeline --out-dir out/lab_logs

# Chronological campaign/run split with strict redistribution + no-share-alike enforcement
python -m assayfold.log_pipeline \
  --inputs samples/chemotion_files/records.jsonl \
           samples/chemputer_xdl/records.jsonl \
           samples/sdl_thinfilm_logs/records.jsonl \
           samples/sdl_aunp_logs/records.jsonl \
  --require-redistribution \
  --disallow-share-alike \
  --chronological \
  --out-dir out/lab_logs_chrono
```
