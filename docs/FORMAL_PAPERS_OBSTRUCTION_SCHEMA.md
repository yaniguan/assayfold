# Formal Papers (`v4.36.0`) Epistemic Obstruction Schema & Shard Connector

`assayfold/formal_papers_obstructions.py` extracts license-verified, statement-level pairs contrasting **deductively formalizable scientific statements** against **tacit hypothesis omissions, algebraic/sign discrepancies, missing background theory (`@[megatheorem]`), and empirical simulation or wet-lab scope boundaries** from [`google-deepmind/formal-papers`](https://github.com/google-deepmind/formal-papers) (`Apache-2.0`, Lean `v4.36.0`).

---

## 1. Deterministic 32-bit FNV-1a Shard Routing

The upstream static data endpoint (`https://google-deepmind.github.io/formal-papers/data/`) partitions all `24,205` released open-source packages across:
- `manifest.json` (build metadata, toolchain `leanprover/lean4:v4.36.0`, bucket counts)
- `catalog/c_{0..15}.json` (`16` contiguous catalog shards)
- `megatheorems.json` (`3,579` `@[megatheorem]` private Lean axioms across `PaperLib` and `TauCeti`)
- `abs/a_{bucket}.json` (`4,096` per-paper detail shards containing aligned TeX statements, `lean_decls`, `paperlib_imports`, `errata.items`, and `readme.raw_markdown`)

`fnv1a_bucket(paper_slug, buckets=4096)` computes the exact 32-bit FNV-1a hash over UTF-8 bytes:
- `FNV1A_32_OFFSET_BASIS = 2166136261`
- `FNV1A_32_PRIME = 16777619`
- `bucket = fnv1a_32(paper_slug) % 4096`

When `offline=True` or network access is unavailable, `FormalPapersShardClient.fetch_obstructions_with_fallback(...)` falls back deterministically to `assayfold/resources/formal_papers_obstructions_sample.jsonl` (`45` real `CC-BY-4.0` / `CC0-1.0` records across `40` `paper_slug` groups, `54.8 KiB < 60 KB`).

---

## 2. Five-Class Epistemic Obstruction Taxonomy

Every `FormalizabilityObstructionRecord` (`extra="forbid"`) exposes `.to_statement_tuple()` returning:
`(informal_tex, formalizability_stratum, obstruction_taxonomy, lean_decls, counterexample_or_scope_note)`

| `obstruction_taxonomy` | `formalizability_stratum` | Epistemic Meaning & Downstream Signal |
|---|---|---|
| `DEDUCTIVELY_FORMALIZABLE` | `STRATUM_0_DEDUCTIVE_LEAN` | Statement compiles in Lean `v4.36.0` with non-empty `lean_decls`, `0` paper errata, and strictly standard axioms (`propext`, `Classical.choice`, `Quot.sound`). |
| `TACIT_HYPOTHESIS_OMISSION` | `STRATUM_1A_TACIT_HYPOTHESIS` | Informal statement omitted tacit domain/regularity/finiteness assumptions or admits a formal Lean counterexample (`is_disproof`). Trains missing-hypothesis completion (`Try-Again`). |
| `ALGEBRAIC_OR_SIGN_DISCREPANCY` | `STRATUM_1B_ALGEBRAIC_DISCREPANCY` | Formalization note records concrete sign flips, constant factors, exponent/index typos, or flipped inequalities caught during Lean kernel checking. |
| `UNFORMALIZED_TEX_OR_MEGATHEOREM` | `STRATUM_2_UNFORMALIZED_OR_MEGATHEOREM` | Aligned TeX statement has `lean_decls = []` due to missing library theory or relies on unproved `@[megatheorem]` private axioms. |
| `EMPIRICAL_SIMULATION_OR_WETLAB_BOUNDARY` | `STRATUM_3_EMPIRICAL_BOUNDARY` | Statement reports Monte Carlo/trajectory simulations, numerical ODE/PDE runs, empirical motif frequencies, or wet-lab experimental outcomes that require physical or computational execution rather than deductive proof. |

---

## 3. Dual-Layer License Gate & `assayfold.schema.Record` Sealing

1. **Dual-License Verification (`check_dual_license_gate`)**: Both `wrapper_license` (`"Apache-2.0"`) and normalized `source_license` (`"CC-BY-4.0"`, `"CC0-1.0"`, `"CC-BY-3.0"`) must pass `assayfold.licenses.gate(spdx, purpose)` (`train_commercial`, `redistribute_sample`, `rag`, etc.). Non-commercial, unknown, or missing licenses fail closed.
2. **Ledger Record Conversion (`to_assayfold_record`)**: Wraps any `FormalizabilityObstructionRecord` into a content-addressed `assayfold.schema.Record` (`QAItem` payload with `record.record_hash == record.content_hash()` and `Provenance` linking the exact `google-deepmind/formal-papers-*` tag/path and upstream `arXiv` ID).

---

## 4. Leak-Free `paper_slug` Group Splitting

Multiple statements extracted from the same paper share custom TeX macros, standing definitions, and domain context. `split_by_paper_slug(records, ratios=(0.6, 0.2, 0.2), seed=0)` groups all records by `paper_slug` prior to stratified `(train, calib, test)` assignment and runs `verify_zero_slug_leakage(splits)` to guarantee pairwise disjoint `paper_slug` sets across all splits.

---

## 5. CLI Usage

```bash
# 1. Summarize the bundled 45-record CC-BY-4.0 / CC0-1.0 sample across all 5 strata
python -m assayfold.formal_papers_obstructions sample-stats
python -m assayfold.formal_papers_obstructions sample-stats --json

# 2. Compute deterministic 32-bit FNV-1a bucket and shard URL
python -m assayfold.formal_papers_obstructions bucket arxiv-2512.09374 --json

# 3. Produce a leak-free paper_slug-grouped (train, calib, test) split
python -m assayfold.formal_papers_obstructions split --seed 0 --ratios 0.6,0.2,0.2 --json

# 4. Fetch live shards (or use --offline fallback) and export JSONL
python -m assayfold.formal_papers_obstructions fetch --offline --json
```
