# Formal-Papers 7,838-Paper Precondition-Discovery Corpus (`v4.36.0`)

## Overview

`assayfold.precondition_pairs_harvester` builds a leak-free, dual-SPDX-gated scientific and mathematical **Precondition-Discovery** corpus across all **`7,838`** Auto-Lab utilizable `has_errata = 1` papers (`7,404` `is_disproof = 1`, `28,510` declared errata items across `3,509` 32-bit FNV-1a `abs/a_{bucket}.json` shards) plus **`600`** zero-errata `standard` deductive control papers from [`google-deepmind/formal-papers`](https://github.com/google-deepmind/formal-papers) (`v4.36.0`, `Apache-2.0`).

Rather than treating formalization errata merely as post-hoc notes, each substantive discrepancy is transformed into an epistemic precondition-discovery pair:

- **`prompt_claim`**: The unqualified scientific or mathematical claim stripped of all editorial meta-markers (`Source text:`, `errata`, `disproof`, `counterexample`, `Formalization Notes`, `*.tex` line citations, `arXiv:` IDs, and `Lean 4` module identifiers).
- **`verdict`**: `NEEDS_PRECONDITION` (for `has_errata = 1` statements requiring an omitted domain, boundary, sign/index, or physical guard) vs `VALID_AS_STATED` (for `standard`-axiom zero-errata Lean 4 theorems).
- **`surfaced_preconditions` & `precondition_guard_tags`**: Structured 12-class mathematical/physical guard annotations (`NONDEGENERACY_OR_NONZERO`, `POSITIVITY_OR_LOWER_BOUND`, `NONEMPTY_OR_CARDINALITY`, `SIGN_OR_PREFACTOR_GUARD`, `INDEX_OR_SUMMATION_BOUND`, `BOUNDARY_OR_DOMAIN_RESTRICTION`, `REGULARITY_CONTINUITY_LIPSCHITZ`, `CONVERGENCE_STABILITY_STEP_SIZE`, `ALGEBRAIC_ORDER_COMMUTATIVITY`, `QUANTIFIER_SCOPE_GUARD`, `DIMENSION_UNIT_SCALING_GUARD`, `PHYSICAL_THERMODYNAMIC_CONCENTRATION_GUARD`).
- **`counterexample_observation` & `formalization_repair`**: Concrete edge-case/carrier refutation witness and repaired Lean 4 hypothesis formulation (`lean_refs`).

---

## Exact Harvest Accounting & Integrity Checksums

The bundled digest [`assayfold/resources/formal_papers_7838_domain_digest.json`](../assayfold/resources/formal_papers_7838_domain_digest.json) records the full `3,586`-bucket harvest (`3,509` errata shards + `77` additional `standard`-control shards, with pinned `v4.36.0` `README.md` recovery for allowlist-rotated preprints):

| Metric | Value |
| :--- | ---: |
| Target `has_errata = 1` papers | `7,838` |
| Harvested `has_errata = 1` papers (`100.0%` coverage) | `7,838` |
| Formal disproof papers (`is_disproof = 1`) | `7,404` |
| Fail-closed `@[megatheorem]`-quarantined errata papers | `12` |
| Zero-errata `standard` deductive control papers | `600` |
| Fetched FNV-1a `abs/a_{bucket}.json` shards (`HTTP 200`) | `3,586` (`3,509` errata) |
| Manifest-declared errata item sum | `28,510` |
| Raw fetched JSON `errata.items` entries | `28,696` |
| Generic `Formalisation remark` intro headers skipped | `2,554` |
| Multi-numbered sub-items expanded from packed prose bodies | `+8,509` |
| Structured `NEEDS_PRECONDITION` pairs extracted | `34,802` |
| Clean `standard` `VALID_AS_STATED` control theorems | `1,763` |
| **Total verified corpus records** | **`36,565`** |
| Distinct arXiv primary categories covered | `51` |
| Manifest SHA-256 | `1e23d9cefa13f7f421a648382f9743135e6f0a735ae2c0460f847d70dd809b4b` |
| Harvested `precondition_discovery_7838.jsonl` SHA-256 | `166450c89f1d1a64df909ecf9717780948699a8fe81c09a43791d8293fa513c4` |

---

## Auto-Lab 5-Domain Breakdown & Fail-Closed Hygiene Gates

1. **Dual-Layer SPDX License Gate (`assayfold.licenses.gate`)**: Enforces `Apache-2.0` on the formalization wrapper and commercial-safe permissive SPDX licenses (`CC-BY-4.0`, `CC0-1.0`, `CC-BY-3.0`) on underlying preprints (`train_commercial`).
2. **Fail-Closed `@[megatheorem]` Quarantine**: All `12` errata papers carrying `axiom_tier == "megatheorems"` or `megatheorem_count > 0` (`50` pairs) are isolated into `quarantine_megatheorem` (`0` unproved external axioms in `train`, `val`, or `test`).
3. **`SplitGuard` Group-Disjoint Partition**: Stratified `80% train / 10% val / 10% test` split grouped strictly by `paper_slug` (`6,694` `train` / `838` `val` / `836` `test` / `12` `quarantine_megatheorem` paper slugs; **`0` cross-split `paper_slug` overlap**).
4. **Anti-Leak Editorial Scrubber**: Verified **`0` editorial meta-token leaks** across all `36,565` `prompt_claim` entries via `EDITORIAL_LEAK_RE`.

| Auto-Lab Scientific Domain Bucket | `has_errata=1` Papers | `standard` Control Papers | `train` (`NEEDS` / `VALID`) | `val` (`NEEDS` / `VALID`) | `test` (`NEEDS` / `VALID`) | Quarantined (`@[megatheorem]`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_chem_qbio_biophys` | `105` | `5` | `410` / `7` | `44` / `0` | `45` / `0` | `0` |
| `2_materials_condmat_fluid_comp` | `691` | `38` | `2,805` / `57` | `336` / `1` | `324` / `2` | `6` |
| `3_optimization_control_robotics` | `2,407` | `137` | `8,755` / `370` | `1,033` / `28` | `999` / `38` | `5` |
| `4_ml_conformal_stats_prob` | `2,263` | `174` | `8,112` / `426` | `940` / `59` | `1,066` / `63` | `17` |
| `5_formal_logic_verification_alg` | `2,372` | `246` | `7,986` / `558` | `972` / `81` | `925` / `73` | `22` |
| **Total** | **`7,838`** | **`600`** | **`28,068` / `1,418`** | **`3,325` / `169`** | **`3,359` / `176`** | **`50` (`12` papers)** |

---

## Programmatic Usage

```python
from assayfold.precondition_pairs_harvester import (
    FormalPapersPreconditionHarvester,
    load_formal_papers_7838_digest,
)

# Offline audit & curated CC-BY-4.0 / CC0-1.0 exemplars sealed as AssayFold QAItem Records
digest, exemplars = load_formal_papers_7838_digest()
records = [pair.to_assayfold_record() for pair in exemplars]

# Live FNV-1a shard fetch for any paper_slug (with pinned v4.36.0 fallback)
harvester = FormalPapersPreconditionHarvester()
pairs = harvester.fetch_paper_pairs("arxiv-2208.12543")
```
