# Universal Cross-Dataset Protocol DAG Compiler (`autolab-protocol-dag/v1`)

`assayfold.protocol_dag` lowers any protocol-bearing `assayfold` `Record` — across wet-lab biology (`wlp`, `protocols_io_open`, `protocols_io`, `finebio`, `bioprobench`), organic/materials synthesis (`ord`, `uspto`, `uspto_lowe`, `rgd1`, `chemputer_xdl`), electronic lab notebooks (`chemotion_files`), and self-driving lab campaigns (`sdl_aunp_logs`, `sdl_thinfilm_logs`, `alab`) — as well as unstructured supplementary-methods prose into a canonical, formally verified `ProtocolDAG` (`autolab-protocol-dag/v1`).

## Architecture Overview

```mermaid
flowchart LR
    A["assayfold Record / JSONL Corpus"] --> B["License & Benchmark Gate (SPDX + commercial_only)"]
    C["Unstructured Supplementary Methods"] --> D["LLMUnstructuredProtocolExtractor (OpenAI / Gemini / Anthropic / Discourse Fallback)"]
    B --> E["Corpus-Adaptive DAG Lowering + SSA Bernstein Hazard Builder"]
    D --> E
    E --> F["verify_assayfold_dag (UCUM + Rank Witness + Bernstein Confluence + Bellman-Ford)"]
    F -->|"Counterexamples (CEGAR <= max_repairs)"| D
    F -->|"ok = True"| G["Sealed ProtocolDAG (SHA-256, JSON / Mermaid / DOT)"]
```

## Corpus Lowering Matrix

| Corpus Family | `Record.kind` Pattern | Lowering Strategy | Parallelism Structure |
| :--- | :--- | :--- | :--- |
| `wlp`, `protocols_io_open`, `protocols_io` | `protocol` + child `protocol_step` | Orders steps, extracts UCUM quantities & brat `Location`/`Reagent`/`Action` spans, resolves `centrifuge` phase splits (`supernatant` / `pellet`) | Parallel stock reads & phase-split branches |
| `finebio` | `protocol` + timestamped `protocol_step` (`hand_label`) | Tracks `hand:left`, `hand:right`, and manipulated/affected vessels as explicit DAG resources | Bimanual concurrent left/right hand wavefronts |
| `ord`, `uspto`, `rgd1` | `reaction` | Independent reactant/agent stock preparation nodes (`Wavefront 0`) joining at `vessel:reactor` (`conditions` + `properties`) -> parallel `product:{k}` isolation | Fork-join reactant staging & multi-product isolation |
| `uspto_lowe` | `reaction` + patent experimental prose | Parallel reactant/solvent staging joined into clause-segmented synthesis, cooling, addition, filtration, and recrystallization workup steps | Multi-stage synthesis + workup DAG |
| `chemputer_xdl`, `chemotion_files`, `sdl_*`, `alab` | `protocol` / `experiment` + child `protocol_step` / `observation` / `spectrum` | Tracks `vessel`, `from_vessel -> to_vessel` fluidic transfers, synthesis run nodes, and parallel downstream analytical readouts | Multi-vessel fluidic & characterization fan-out |
| `bioprobench` | `qa_item` (`ORD`, `GEN`, `ERR`, `PQA`) | Enforces `CC-BY-NC-4.0` / `eval_only` gate first; lowers step lists or prose when `commercial_only=False` and `allow_eval_only=True` | Discourse-resolved step graph |

## LLM Non-Standard Input Adapter & CEGAR Loop

`LLMUnstructuredProtocolExtractor` supports pluggable structured JSON-schema providers (`"openai"`, `"gemini"`, `"anthropic"`, `"callable"`, and offline `"deterministic"`): HTTP providers have no default model: pass `model=...` (or `--model`) or set the `LLM_MODEL` environment variable.

1. **Retroactive Clause Inversion**: Correctly reorders all four English temporal clause geometries into causal execution order:
   - `Before X, Y` / `Prior to X, Y` $\implies Y \to X$
   - `After X, Y` / `Following X, Y` / `Once X, Y` $\implies X \to Y$
   - `X after Y` / `X following Y` / `X once Y` $\implies Y \to X$
   - `X before Y` / `X prior to Y` $\implies X \to Y$
2. **Parallel Branch & Phase-Split Preservation**: Clauses introduced by `"Meanwhile"`, `"Separately"`, `"In parallel"`, `"while ..."`, or targeting distinct vessels (`Tube A` vs `Tube B`, `phase:supernatant` vs `phase:pellet`) compile into concurrent `depth_layers` wavefronts rather than over-serialized chains.
3. **Shorthand Canonicalization & Loop Unrolling**: Maps `"RT"` $\to 25\text{ Cel}$, `"ice-bath"` / `"on ice"` $\to 0\text{ Cel}$, `"dry ice"` $\to -78\text{ Cel}$, `"overnight"` / `"O/N"` $\to 16\text{ h}$, and unrolls `"3x wash with 200 uL PBS"` into explicit sequential wash cycles.
4. **Fail-Closed Ambiguity Guard**: Refuses to hallucinate numbers for vague instructions (`"add some buffer"`, `"a splash of ethanol"`, `"incubate for a while"`), raising `VagueProtocolError`.
5. **CEGAR Verifier-Guided Repair**: Feeds machine-readable `DAGViolation` counterexamples back to the LLM / symbolic repair pass for up to `max_repairs` iterations, while strictly refusing to bypass `LICENSE_BLOCKED` or `VAGUE_QUANTITY` errors.

## Formal DAG Verification (`verify_assayfold_dag`)

Every compiled `ProtocolDAG` must satisfy six formal gates:

1. **SPDX & Commercial/Benchmark Policy Gate**: Delegates to `assayfold.licenses` (`finebio` `LicenseRef-FineBio-NC`, `bioprobench` `CC-BY-NC-4.0`, `non_commercial`, `eval_only`, and `canary` tags enforced fail-closed).
2. **UCUM Dimensional Consistency & Physical Bounds**: Every `Quantity` must resolve via `assayfold.units.to_code(..., strict=True)`, match its parameter slot's physical dimension (`volume`, `mass`, `temperature`, `time`, `acceleration`, `rotational_speed`, etc.), and satisfy Kelvin $T \ge 0$, non-negative extensive magnitudes, and $\text{pH} \in [0, 14]$.
3. **Topological Rank Acyclicity Certificate**: Verifies strict integer rank monotonicity $\tau(u) < \tau(v)$ for every edge $(u, v) \in E$.
4. **Bernstein `RAW` / `WAR` / `WAW` Hazard Completeness**: Verifies that every pair of distinct nodes sharing a resource $r$ where at least one writes $r$ is causally comparable ($v \in \text{Reach}(u)$ or $u \in \text{Reach}(v)$), while permitting concurrent `RAR` reads.
5. **Resource State Confluence**: Simulates lexicographically minimal and maximal Kahn topological schedules over `resource_preconditions` and `resource_effects`, certifying invariant satisfaction and identical terminal states across wavefront interleavings.
6. **Bellman-Ford Difference-Bound Schedule Witness**: Solves $t_{\text{start}}(v) - t_{\text{start}}(u) \in [\text{dur}(u) + \text{min\_lag}(u,v),\; \text{dur}(u) + \text{max\_lag}(u,v)]$ to emit a concrete timestamp schedule or detect infeasible deadline cycles.

## CLI Usage

```bash
# Scan and formally verify all 20 sample corpora in samples/*/records.jsonl
python -m assayfold.protocol_dag scan-samples

# Compile a specific corpus to canonical JSONL or Mermaid diagrams
python -m assayfold.protocol_dag compile-corpus samples/wlp/records.jsonl --format mermaid

# Compile messy non-standard supplementary-methods prose into a verified ProtocolDAG
python -m assayfold.protocol_dag compile-text "Add 20 uL enzyme to Tube A after incubating Tube A on an ice-bath for 15 min. Meanwhile, prepare 100 uL substrate in Tube B at RT."

# Verify a serialized ProtocolDAG under commercial training rules
python -m assayfold.protocol_dag verify path/to/dag.json --commercial-only
```
