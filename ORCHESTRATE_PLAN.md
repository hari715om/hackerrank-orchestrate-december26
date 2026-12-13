# HackerRank Orchestrate December 2026 — Execution & Architecture Plan

**Challenge:** Are the Campaigns Working?
**Current Time:** 2026-12-12 ~23:52 IST
**Submission Deadline:** 2026-12-13 18:00 IST (~18 hours remaining)
**AI Interview Window:** 2026-12-13 18:00–19:00 IST (30-minute interview, camera mandatory)

---

## Executive Summary

- **What we are building:** A hybrid deterministic + tool-driven multimodal AI campaign-planning agent (`code/main.py`) and a full-run automated evaluator (`code/evaluation/main.py`) that processes 500 marketing budget requests (`dataset/marketing_requests.csv`) across 30 client campaigns using 8 SQLite databases, 30 campaign briefs, and 88 media assets (60 `.jpg`, 28 `.mp4`).
- **Why we are building it:** Clients have fixed budgets, primary optimization objectives (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), secondary metric guardrails (`<=` or `>=` limits), strict `as_of` evidence cutoffs, scope/ad spend caps, creative/trafficking constraints, and A/B test questions. An effective agent must combine exact SQL/date-cutoff/math computation with genuine LLM/VLM reasoning over unstructured text (`question`, `ad_limits.reason`, `ab_tests`, `ad_copy`) and visual/video media (`dataset/media/`).
- **What the minimum successful submission looks like:**
  1. `output.csv` at repository root with exact 8-column header and 500 valid rows matching every `case_id` in `dataset/marketing_requests.csv`, strictly obeying `as_of` cutoffs, eligibility, spend caps, budget reconciliation, and compact single-line JSON formatting.
  2. `code.zip` containing runnable agent (`code/main.py`), evaluator (`code/evaluation/main.py`), tools, prompts, dependency manifest, solution `README.md`, scored agent traces, `evaluation/evaluation.md` (one verdict per scored `case_id`), and `evaluation/usage_report.md` (provider/model/calls/tokens/costs).
  3. `chat_transcript.zip` containing `log.txt` (formatted per `AGENTS.md`) and `agent-trace.zip` (exported coding-agent sessions per `agent_trace_instructions.md`).
- **Highest-risk areas:**
  1. **Temporal (`as_of`) & supersession leaks:** Ignoring `reported_on <= as_of` or `effective_on <= as_of`, or failing to pick the latest settled/signed record when multiple reports or `ad_limits` rows exist for the same `(delivery_id, event/metric)` or `(scope_id, ad_id)`.
  2. **Unstructured constraints hidden in text:** Operational rules, test prices, daily capacities, review durations, block-booking quotes, signed contribution terms, and creative crop/trafficking restrictions embedded in `ad_limits.reason`, `outcome_reports.measurement_definition`, and `question`.
  3. **API key & model budget / throughput:** No LLM API keys are currently set in environment variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`, etc. are unset); 500 cases + multimodal media require careful pre-caching of media descriptions, token budgeting, and async concurrency/checkpointing.
  4. **Deterministic vs LLM boundary:** Letting the LLM perform arithmetic, budget splits, or rate checks leads to hallucinated numbers or budget mismatches; conversely, pure regex/deterministic scripts violate challenge rules and lower scores.
  5. **Submission packaging & trace hygiene:** Missing `evaluation/evaluation.md` verdicts, missing scored agent traces, leaking credentials, or manually editing `output.csv`.
- **What should be implemented first:**
  1. Initialize `log.txt` per `AGENTS.md` and configure API credentials in environment (outside `code.zip`).
  2. Build the deterministic SQLite + brief evidence retriever (`as_of`-filtered, supersession-aware) and deterministic metric/constraint calculator, validated against all 37 cases in `dataset/sample_marketing_requests.csv` / `dataset/sample_output.csv`.
  3. Pre-index the 88 media assets once (extracting image visual details and key video frames/timestamps via `ffmpeg`/`PIL` + VLM) into a reusable local creative-inspection cache/tool.

---

## 1. Verified Problem Statement

Based on [problem_statement.md](problem_statement.md), [README.md](README.md), [SUBMISSION.md](SUBMISSION.md), [AGENTS.md](AGENTS.md), and [dataset/output_json.md](dataset/output_json.md):

1. **Problem:** Marketing agency budget-review decisioning across 30 client campaigns and 500 scored requests (`dataset/marketing_requests.csv`). Each request asks where to allocate a remaining budget (`budget_usd`), which ad variants and placements (`scope_id`) to fund, what creative edits or new creatives to recommend, what completed A/B comparisons support, and/or what future A/B tests to propose.
2. **Intended User:** Marketing agency account teams and their 30 brand clients (e.g., Starbucks, IKEA, Target, Cadbury, Postman, AT&T, Apple, Samsung, NVIDIA, Barnes & Noble, Ramp, CHAGEE, Stripe, Cursor, GitHub Copilot, etc.).
3. **Expected Agent Behavior:**
   - Retrieve campaign brief (`dataset/campaign_briefs/*.md`) via `campaign_id`, case scopes via `case_id`, deliveries via `scope_id`, ad catalog/creatives via `ad_id`, performance/secondary reports via `delivery_id`, ad limits via `(scope_id, ad_id)`, A/B tests via `delivery_id`, and video segment metrics via `delivery_id`.
   - Enforce `as_of` as the strict cutoff for all historical evidence (`delivery_date`, `reported_on`, `effective_on`). Pending reports (`count IS NULL` or `numerator IS NULL` with `settles_on > as_of`) cannot be treated as confirmed.
   - Inspect copy, images (`.jpg`), and videos (`.mp4`) + `video_segment_metrics` whenever creative details affect eligibility, placement rules, or test proposals. Cite exact timestamps, image details, or lines of copy.
   - Analyze completed A/B tests (`ab_tests.sqlite`) by checking what varied vs what was held fixed, pooling multi-delivery arms only when supported, and isolating credit only when a single variable changed.
   - Propose future A/B tests with clear arms, varied element, held-fixed factors, `decision_rule`, and (when prices/dates are given) `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline`.
   - Leave unsupported spending in `unallocated_budget_usd` and explain what evidence would change the plan.
4. **Constraints & Explicit Failure Conditions:**
   - Must read provided CSVs, SQLite files, briefs, and local media files.
   - Must NOT hardcode test labels or file-specific answers (verified in dataset: e.g., `case_37` and `case_526` share identical questions and `campaign_id`, but swap winning metrics between `ad_98` and `ad_97`).
   - Must NOT rely solely on deterministic/regex code (the prompt explicitly warns this decreases score).
   - Must NOT manually edit or patch `output.csv`; all fixes must be made in code and rerun.
   - Must NOT spend on `eligible = 0` scopes, violated `secondary_limit_pct`, or exceed `case_scopes.max_spend_usd`, `ad_limits.max_spend_usd`, `ad_limits.remaining_capacity`, or `budget_usd`.

---

## 2. Challenge Requirements Matrix

| ID | Requirement | Source | Priority | Implementation | Acceptance Criteria |
|---|---|---|---|---|---|
| R01 | Generate `output.csv` at repo root with exact 8 columns and 500 rows matching `marketing_requests.csv` `case_id`s | `problem_statement.md`, `SUBMISSION.md` | **P0** | `code/main.py` CSV writer (UTF-8, LF, compact JSON) | 500 rows + header; 100% `case_id` match; valid JSON arrays |
| R02 | Enforce `as_of` cutoff across reports, limits, and A/B tests | `AGENTS.md`, `problem_statement.md` | **P0** | Deterministic SQL/date filter `reported_on <= as_of` and `effective_on <= as_of` | Zero future-dated records cited or used in allocations |
| R03 | Enforce scope eligibility (`eligible == 1`), scope caps, ad caps, and budget conservation (`sum(alloc) + unallocated == budget_usd`) | `problem_statement.md`, `SUBMISSION.md` | **P0** | Deterministic optimizer + Pydantic post-check validator | 0/500 budget or cap violations |
| R04 | Build genuine AI agent with tools (brief, performance, creative inspection, A/B comparison) — not pure regex/deterministic script | Prompt, `problem_statement.md` | **P0** | LLM tool-calling / structured-reasoning agent with Python tools + VLM creative inspection | Agent traces show tool retrieval & LLM reasoning per case |
| R05 | Avoid hardcoded labels or file-specific answers | Prompt | **P0** | Data-driven queries & general reasoning prompts | Passes swapped/paired cases (e.g., `case_37` vs `case_526`) |
| R06 | Build & run Evaluator producing `code/evaluation/evaluation.md` with one verdict per scored `case_id` | `problem_statement.md`, `AGENTS.md` | **P0** | `code/evaluation/main.py` verifying evidence, reasoning, and decision constraints | 500 case verdicts in `evaluation/evaluation.md` |
| R07 | Generate `code/evaluation/usage_report.md` from final scored run | `problem_statement.md`, `SUBMISSION.md` | **P0** | Token/cost ledger middleware logging all LLM/VLM calls | Lists providers, models, call counts, input/output tokens, totals, averages, costs |
| R08 | Include scored agent traces inside `code.zip` | `AGENTS.md`, `SUBMISSION.md` | **P0** | Save per-case structured agent traces under `code/traces/` | Traces present for all 500 scored cases inside `code.zip` |
| R09 | Create `chat_transcript.zip` (`log.txt` + `agent-trace.zip`) at root | `SUBMISSION.md`, `AGENTS.md`, `agent_trace_instructions.md` | **P0** | Append-only `log.txt` + exported coding session traces | `python -m zipfile -l chat_transcript.zip` shows `log.txt` and `agent-trace.zip` at root |
| R10 | Handle all 3 objective types (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), `>=` & `<=` operators, block quotes, and uncertainty bounds | `marketing_requests.csv`, `sample_output.csv` | **P1** | Specialized deterministic calculators invoked by agent/context builder | 100% alignment on relevant `sample_output.csv` cases |
| R11 | Inspect local `.jpg` and `.mp4` assets (crops, scenes, timestamps, text overlays) + `video_segment_metrics` | `problem_statement.md`, `case_52`, `case_409`, `case_34` | **P1** | Pre-computed multimodal media index + on-demand crop/frame VLM tool | Exact timestamp/visual details cited accurately |
| R12 | Support `creative_recommendations_json`, `comparisons_json` (analyzed & proposed), `evidence_refs_json`, and `decision_metrics_json` (`confirmed`/`pending`/`unavailable`/`partial_window`/`projected`) | `dataset/output_json.md`, `sample_output.csv` | **P1** | Pydantic schemas matching `output_json.md` and `sample_output.csv` | Schema + semantic checks pass across all 37 sample cases |
| R13 | Solution `README.md` with single reproduction command, comparison & evaluator explanation, nondeterminism notes | `README.md`, `SUBMISSION.md` | **P2** | `code/README.md` | Clean extraction test in fresh directory succeeds |

---

## 3. Input/Output Specifications & Verified Dataset Analysis

### Input Files (`dataset/` — keep intact)
| File | Rows / Size | Key Schema & Verified Findings |
|---|---|---|
| `marketing_requests.csv` | 500 scored rows | `case_id`, `campaign_id` (30 distinct), `question`, `as_of`, `decision_deadline`, `budget_usd` (all > 0), `objective` (`cost_per_outcome`: 418, `net_value`: 52, `max_confirmed_outcomes`: 30), `success_event`, `outcome_value_usd` (36 populated), `incentive_cost_usd` (10 populated), `secondary_metric`, `secondary_operator` (`<=`: 490, `>=`: 10), `secondary_limit_pct`. |
| `sample_marketing_requests.csv` & `sample_output.csv` | 37 rows | Worked reference cases (`case_01`–`case_35`, `case_636`, `case_637`). 0 overlap with scored `case_id`s. Includes `budget_usd=0` (`case_34`), `>=` limits (`case_11`, `case_14`, `case_25`, `case_29`), `net_value` (`case_12`, `case_27`), creative/video edits (`case_01`, `case_30`, `case_32`, `case_33`, `case_34`, `case_636`, `case_637`). |
| `campaign_briefs/*.md` | 30 files | Brief per `campaign_id`: campaign summary, primary metric, qualifying outcome definition, total budget, testing allowance, decision deadline. |
| `case_scopes.sqlite` | 1,239 rows | 45 peer scopes (`case_id IS NULL`), remaining client scopes (1–4 per scored case; 1–3 eligible per scored case). Carries `eligible` (0/1), `max_spend_usd`, `country`, `region`, `audience`, `platform`, `channel`, `device`, `os`, `language`, `age_band`. |
| `ad_limits.sqlite` | 792 rows | `(scope_id, ad_id)` caps (`max_spend_usd`, `remaining_capacity`), `effective_on`, `reported_on`, `reason`. **Critical finding:** 194 `(scope_id, ad_id)` pairs have multiple rows (provisional vs signed vs future-dated revisions, plus structured test pricing/timing rules, crop clearances, and contribution terms inside `reason`). |
| `ads.sqlite` & `media/` | 221 ads; 88 files (22.33 MB) | 14 `peer` ads, 207 `campaign` ads; 8 text-only ads (`media_path == ''`); 60 `.jpg` and 28 `.mp4` files. |
| `delivery_report.sqlite` | 2,155 rows | `delivery_id`, `scope_id`, `delivery_date`, `impressions`, `clicks`, `interactions`, `video_starts`, `spend_usd`, `ad_id`. 10 `(scope_id, ad_id)` pairs have multiple deliveries. |
| `outcome_reports.sqlite` | 4,571 rows | 2,289 `funnel`, 2,282 `outcome` (62 NULL `count` with `settles_on`). 167 `(delivery_id, event)` pairs have multiple rows (e.g., early snapshot superseded by a later signed review with `measurement_definition`). 500/500 scored requests match `success_event` in `outcome_reports`. |
| `secondary_reports.sqlite` | 2,193 rows | 77 NULL `numerator` (pending with `settles_on`), 0 zero denominators. 76 `(delivery_id, metric)` pairs have multiple rows (e.g., pending report followed by settled report). 500/500 scored requests match `secondary_metric` in `secondary_reports`. |
| `ab_tests.sqlite` | 210 rows | 98 distinct `comparison_id`s; 14 `(comparison_id, arm_id)` pairs span >1 delivery (requires pooling checks). Contains `assignment_method`, `changed_element`, `held_fixed`, `reported_on`. |
| `video_segment_metrics.sqlite` | 594 rows | `segment_start_ms`, `segment_end_ms`, `playbacks_at_start`, `playbacks_at_end`, `cta_clicks`, `reported_on`. |

### Output Contract (`output.csv` & `output_json.md`)
- Header: `case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale`
- `_json` columns: compact single-line JSON array of objects (`[]` when empty; `null` for pending/undefined; numeric `0` for confirmed zero).
- Note on `decision_metrics_json`: `sample_output.csv` rows `case_02`–`case_637` include `"spend_usd"` and `"qualifying_outcomes"` alongside `"ad_variant_id"`, `"scope"`, `"primary"`, and `"secondary"`. Including these fields aids evaluator verification.

---

## 4. Problem Analysis: Deterministic vs. LLM Reasoning

1. **Where deterministic code MUST own truth:**
   - Filtering all tables by `as_of` (`delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`) and resolving superseding rows (latest valid `reported_on` / `effective_on` per key).
   - Metric calculations: `cost_per_outcome = spend_usd / qualifying_outcomes`, `secondary_rate = 100 * numerator / denominator`, `net_value` calculations, `>=` / `<=` limit checks, tolerance / sensitivity arithmetic (e.g., "+1 return", "1 fewer verified project", "best/worst-case bounds").
   - Allocation optimization & budget/cap enforcement: knapsack/greedy allocation maximizing objective subject to `eligible == 1`, `secondary_meets_limit == True`, `case_scopes.max_spend_usd`, `ad_limits.max_spend_usd`, `ad_limits.remaining_capacity`, minimum outcome thresholds, and `sum(allocations) + unallocated == budget_usd`.
   - Schema validation & exact CSV serialization.

2. **Where LLM + VLM reasoning IS genuinely required:**
   - **Parsing unstructured request & operational notes:** Extracting special rules from `question` and `ad_limits.reason` (e.g., minimum confirmed outcome gates like "Require at least 9 confirmed outcomes", indivisible block quotes vs divisible rollout, test budget/setup fees/daily capacity/review days, partial-adjudication bounds like `case_643`, specific `delivery_id` benchmark checks like `case_46`, and creative clearance rules like "top 76% of height" in `case_52`).
   - **Creative & multimodal analysis:** Inspecting `.jpg` images (and specific crop regions!), `.mp4` video scenes/timestamps + `video_segment_metrics`, and `ad_copy`/`cta` to determine placement eligibility, verify A/B treatment claims (`case_409`), identify peer-ad confounders (`case_33`), and draft concrete `creative_recommendations_json` + `comparisons_json`.
   - **Synthesizing A/B test evidence:** Interpreting `ab_tests.changed_element` vs `held_fixed` to identify confounded tests (`case_32` changed both flavor and cup count), deciding when multi-delivery arms can be pooled, and writing grounded `finding` / `decision_rule` / `rationale`.
   - **Traceable evidence attribution & explanation:** Producing concise, accurate `rationale` and `evidence_refs_json` citing exact `source_id`s (`case_*`, `scope_*`, `ad-limit_*`, `delivery_*`, `outcome-report_*`, `secondary-report_*`, `ab-test_*`, `video-segment_*`, `ad_*`).

3. **Single Agent with Tools vs. Multi-Agent:**
   - **Alternatives compared:**
     - *Option A (Pure deterministic + template):* Fast and cheap, **REJECTED** because it fails semantic creative/A/B/unstructured-note reasoning and is explicitly penalized by the challenge rules ("Avoid having just deterministic or regex based code since that would lead to decrease in the score").
     - *Option B (Multi-agent supervisor/worker per case):* Unnecessary token overhead (3x–5x calls per case × 500 cases = 1,500–2,500 calls) and higher failure surface under an 18-hour deadline.
     - *Option C (Recommended — Tool-Using Single ReAct/Structured Agent per Case + Deterministic Verification Loop + Pre-computed VLM Media Knowledge Base):* Clean, modular, explainable in the AI interview, token-efficient, and guarantees 100% arithmetic/budget accuracy via deterministic tools and post-validation.

---

## 5. Solution Architecture

### A. End-to-End Flow
1. **Offline Media Pre-Analyzer (`code/tools/media_analyzer.py`):** Runs once across the 88 unique assets in `dataset/media/` (`.jpg` via `PIL` + VLM; `.mp4` via `ffmpeg`/`ffprobe` keyframe extraction + `video_segment_metrics` alignment + VLM). Caches structured creative descriptors (objects, text overlays, timestamps, layout/crop zones) to `code/cache/media_index.json` (or computes live on demand if cache miss/crop check needed, e.g., `case_52` top-76% crop check).
2. **Case Context & Evidence Builder (`code/tools/evidence_db.py`):** For a given `case_id`, deterministically retrieves all scoped rows up to `as_of`, resolves latest superseded reports/limits, fetches linked `ads`, `ab_tests`, `video_segment_metrics`, campaign brief, and referenced peer deliveries.
3. **Agent Orchestrator (`code/agent/orchestrator.py`):** Runs a tool-enabled LLM agent per request with tools:
   - `get_campaign_brief(campaign_id)`
   - `query_case_evidence(case_id, as_of)`
   - `inspect_creative_asset(ad_id, crop_pct=None, timestamp_range=None)`
   - `analyze_ab_comparison(comparison_id, as_of)`
   - `compute_allocation_plan(constraints_json)` (deterministic solver + sensitivity/block/test-feasibility calculator)
   - `validate_case_output(case_plan_json)`
4. **Deterministic Verifier & Retry Loop (`code/agent/validator.py`):** Validates every Pydantic field, checks `sum(allocations) + unallocated == budget_usd`, verifies all cited `source_id`s exist in retrieved evidence with `date <= as_of`, verifies no `eligible=0` or failing secondary metric is funded. On failure, feeds exact error back to the agent (max 2 retries); if still invalid, falls back to deterministic allocation + structured explanation.
5. **Trace & Usage Logger (`code/utils/telemetry.py`):** Records per-case execution trace JSON (`code/traces/<case_id>.json`) and token/cost usage ledger (`code/cache/usage_ledger.jsonl`) for `evaluation/usage_report.md`.
6. **Full-Run Evaluator (`code/evaluation/main.py`):** Audits all 500 generated plans + traces across the 3 required pillars (**Evidence**, **Reasoning**, **Decision**) using deterministic checks + LLM-as-judge spot/semantic checks, writing `code/evaluation/evaluation.md`.

### B. Architecture Diagram

```mermaid
flowchart TD
    A["dataset/ Inputs<br/>(CSVs, 8 SQLites, 30 Briefs, 88 Media)"] --> B["Offline Media Pre-Analyzer<br/>(PIL + ffmpeg + VLM)"]
    B --> C["media_index.json Cache"]
    A --> D["Case Runner (code/main.py)<br/>Async Batch + Checkpoint"]
    D --> E["Agent Loop per case_id"]
    E <--> F["Tool: query_case_evidence<br/>(as_of cutoff + supersession)"]
    E <--> G["Tool: inspect_creative_asset<br/>(copy, image/crop, video frames)"]
    E <--> H["Tool: analyze_ab_comparison<br/>(arm pooling + confounders)"]
    E <--> I["Tool: compute_allocation_plan<br/>(deterministic math + solver)"]
    C --> G
    E --> J["Pydantic & Rule Validator<br/>(Budget, Caps, Eligibility, Citations)"]
    J -->|Invalid: Retry <= 2| E
    J -->|Valid| K["output.csv + traces/ + usage_ledger"]
    K --> L["Evaluator (code/evaluation/main.py)"]
    L --> M["evaluation/evaluation.md<br/>evaluation/usage_report.md"]
```

### C. Component Responsibilities

| Component | Responsibility | Input | Output | Failure Handling |
|---|---|---|---|---|
| `evidence_db.py` | SQLite queries, `as_of` filtering, supersession resolution | `case_id`, `as_of` | Normalized `CaseEvidence` object | Raise explicit missing-table/schema errors |
| `media_analyzer.py` | Image inspection, crop analysis, `ffmpeg` frame extraction + VLM description | `ad_id`, `media_path`, optional `crop_pct` | Structured creative metadata + timestamp map | Fallback to `ad_copy`/`cta`/`video_segment_metrics` if media missing |
| `calculator.py` | Exact primary/secondary metrics, sensitivity, block math, test cost/date feasibility, optimal allocation | Filtered metrics + parsed constraints | Exact `allocations`, `unallocated`, `decision_metrics`, feasibility flags | Zero-division -> `unavailable`; pending -> `null` |
| `orchestrator.py` | LLM tool loop, prompt orchestration, structured JSON synthesis | `MarketingRequest` + tools | `CasePlan` Pydantic model + trace | Retry on schema/rule error (max 2); deterministic fallback |
| `validator.py` | Cross-check allocations, budget sum, caps, `as_of` citations, JSON compactness | `CasePlan` + `CaseEvidence` | Pass/fail + actionable error list | Blocks invalid rows from hitting `output.csv` |
| `evaluation/main.py` | Score all 500 cases on Evidence, Reasoning, Decision; compile `usage_report.md` | `output.csv`, `traces/`, `dataset/` | `evaluation/evaluation.md`, `evaluation/usage_report.md` | Reports per-case FAIL with exact root cause |

### D. Technology Stack (Lightweight, Verified Available)
- **Python 3.12.8** (installed)
- **`sqlite3` + `csv` + `json` + `asyncio`** (stdlib — zero extra overhead)
- **`pydantic` 2.10.5** (installed — strict schema enforcement for all 5 JSON columns & tool payloads)
- **`openai` 1.60.0** / **`httpx` 0.28.1** (installed — async LLM/VLM API calls; OpenAI-compatible interface supports OpenAI, Gemini OpenAI endpoint, or OpenRouter without heavy SDK bloat)
- **`Pillow` (`PIL` 11.1.0)** (installed — image inspection & programmatic cropping like `case_52`'s top-76% check)
- **`ffmpeg` / `ffprobe`** (installed at `C:\ffmpeg\bin\` — extracting exact timestamp frames from `.mp4` creatives)
- **`unittest`** (stdlib) or **`pytest`** (note: `pytest` is not currently installed; stdlib `unittest` works immediately with zero installs, or `pytest` can be added to `requirements.txt` if needed).

*Avoided intentionally:* LangChain/LangGraph, FastAPI server, Docker, PostgreSQL, Redis, vector DBs — none are required for batch CLI execution over 500 cases and small local SQLite files.

---

## 6. Project Directory Structure & Implementation Roadmap

```text
code/
├── main.py                     # CLI entry point: runs agent on marketing_requests.csv -> ../output.csv
├── config.py                   # Model selection, API config (from env), pricing table, paths
├── requirements.txt            # Minimal runtime dependencies (pydantic, openai, httpx, pillow)
├── README.md                   # Setup, single run command, architecture, comparison/eval notes
├── tools/
│   ├── __init__.py
│   ├── evidence_db.py          # Deterministic SQLite & brief loader with as_of cutoff + supersession
│   ├── media_analyzer.py       # PIL + ffmpeg + VLM media inspection & local cache
│   └── calculator.py           # Exact metrics, net_value, block quotes, test feasibility, optimizer
├── agent/
│   ├── __init__.py
│   ├── schemas.py              # Pydantic models for output.csv JSON columns & tool I/O
│   ├── prompts.py              # System/task prompts for agent & media analyzer
│   ├── orchestrator.py         # Tool-calling agent loop + retry/fallback + trace capture
│   └── validator.py            # Deterministic post-checks against CaseEvidence & output contract
├── utils/
│   └── telemetry.py            # Token & cost tracker -> evaluation/usage_report.md
├── cache/                      # Precomputed media_index.json & checkpointed results (exclude secrets)
├── traces/                     # Per-case scored agent execution traces (included in code.zip)
├── tests/
│   └── test_suite.py           # Unit tests + 37-case sample_output.csv regression harness
└── evaluation/
    ├── main.py                 # Full-run evaluator across all 500 cases
    ├── evaluation.md           # Generated: 500 verdicts (Evidence, Reasoning, Decision)
    └── usage_report.md         # Generated: full-run token & cost report
```

### Implementation Status (Updated 2026-12-13 — Complete & Verified)

- **All Implementation & Execution Phases Completed:**
  - `log.txt`, `code/config.py`, `code/requirements.txt`, `code/.env.example`, `code/README.md`
  - `code/agent/schemas.py`, `prompts.py`, `validator.py`, `orchestrator.py`, `code/main.py`
  - `code/tools/evidence_db.py`, `calculator.py` (including multi-option bundle support `bundle_blocks_together` and `partial_window` worst-case bounds), `media_analyzer.py` (77 unique DB media assets pre-indexed in `code/cache/media_index.json`)
  - `code/utils/telemetry.py`, `code/evaluation/main.py`
  - **Unit & Regression Tests:** `python -m unittest discover -s code/tests -p "test_*.py" -v` → **5/5 tests passed (0.216s)**, including **37/37** exact `sample_output.csv` match on allocations, unallocated budget, and metrics.
  - **Live 37-Case Sample Validation:** **37/37** exact allocations, unallocated budget, and `decision_metrics_json` match; `0` fallbacks; `PASS=37, WARN=0, FAIL=0`.
  - **Live 500-Case Scored Run (`output.csv`):** 500 data rows + header (`1,352,148` bytes, `501` LF lines, zero CRLF), **500/500** traces in `code/traces/` with **`0` fallbacks**, **`PASS=500, WARN=0, FAIL=0`** in `code/evaluation/evaluation.md`, and **$1.2150** estimated cost across `878` calls (`9,879,769` total tokens) in `code/evaluation/usage_report.md`.
- **Remaining User Action:**
  - Refresh `agent-trace.zip` / `chat_transcript.zip` after closing this coding session (so the very last turn is captured in `transcript.jsonl`) and upload `code.zip`, `output.csv`, and `chat_transcript.zip` to HackerRank before 18:00 IST, followed by the 30-minute AI interview.

### Prioritized Implementation Roadmap (Critical Path Highlighted)

| # | Task | Files | Objective | Priority | Est. Effort | Verification |
|---|---|---|---|---|---|---|
| 1 | Session setup & `log.txt` init | `log.txt`, `code/config.py`, `code/requirements.txt` | Initialize `log.txt` per `AGENTS.md`; verify API key in env; define model & pricing config | **P0 (CP)** | 30m | `log.txt` format check; dry API ping |
| 2 | Evidence DB & `as_of` engine | `code/tools/evidence_db.py` | Load briefs + 8 SQLites; enforce `as_of` cutoff & supersession rules | **P0 (CP)** | 1.5h | Unit tests on `case_01`–`case_35`, `case_50`, `case_409`, `case_643` |
| 3 | Deterministic calculator & optimizer | `code/tools/calculator.py` | Exact metrics, `net_value`, block quotes, test cost/date math, budget solver | **P0 (CP)** | 2.0h | Verify allocations & metrics match all 37 `sample_output.csv` rows |
| 4 | Media pre-analyzer & crop/frame tool | `code/tools/media_analyzer.py` | Extract frames (`ffmpeg`), inspect/crop images (`PIL`), cache 88 media descriptions | **P1 (CP)** | 1.5h | Verify timestamps on Starbucks/CHAGEE & crop check on Amul/IKEA |
| 5 | Schemas, prompts & agent orchestrator | `code/agent/schemas.py`, `prompts.py`, `orchestrator.py` | Tool-calling agent producing validated JSON + traces + token logs | **P0 (CP)** | 2.5h | Run on all 37 sample cases; inspect traces & accuracy |
| 6 | Validator & CLI pipeline | `code/agent/validator.py`, `code/main.py` | Async checkpointed runner for 500 cases -> `output.csv` | **P0 (CP)** | 1.5h | Checksum/header/JSON/budget audit on 37 samples, then 500 scored |
| 7 | Evaluator & usage report | `code/evaluation/main.py`, `code/utils/telemetry.py` | Audit Evidence/Reasoning/Decision for all 500 cases + cost report | **P0 (CP)** | 1.5h | Verify 500 verdicts in `evaluation.md` and totals in `usage_report.md` |
| 8 | Failure fixing & edge-case tuning | `calculator.py`, `prompts.py`, `validator.py` | Fix any evaluator FAILs or borderline cases; rerun `code/main.py` | **P1** | 2.0h | Zero P0/P1 failures in `evaluation.md` |
| 9 | Docs, packaging & clean-room test | `code/README.md`, `code.zip`, `chat_transcript.zip` | Package archives, extract `code.zip` to temp dir & verify reproducibility | **P0 (CP)** | 1.5h | Clean extract test + zip structure inspection |

*(CP = Critical Path; total estimated effort ~14h inside an ~18h window, leaving ~4h buffer for API latency, debugging, upload, and AI interview prep.)*

---

## 7. Testing & Evaluation Strategy

### Minimum Pass Gate Before Submission
1. **Sample Regression (37/37):** On `sample_marketing_requests.csv` vs `sample_output.csv`:
   - 100% exact `allocations_json` match (ad_variant_id, scope_id, allocation_usd) and `unallocated_budget_usd` match.
   - 100% exact primary/secondary values, statuses (`confirmed`/`pending`/`unavailable`), and `meets_limit` booleans.
   - Semantic match on creative recommendations and A/B comparisons (`case_01`, `case_30`, `case_32`, `case_33`, `case_34`, `case_636`, `case_637`).
2. **Scored CSV Integrity (500/500):**
   - Exact header, 500 data rows, 1:1 `case_id` coverage, UTF-8 with LF line endings, valid single-line JSON arrays.
   - 0 budget/cap/eligibility/secondary-limit violations.
   - Every cited `source_id` exists and has `date <= as_of`.
3. **Evaluator Pass Rate:** Run `code/evaluation/main.py` across all 500 scored traces; resolve every FAIL before finalizing `output.csv`.

### Key Test Matrix

| Test ID | Scenario | Expected Behavior |
|---|---|---|
| T01 | Temporal cutoff (`case_50`, `case_59`, `case_409`) | Future `reported_on`/`effective_on` (`> as_of`) completely excluded |
| T02 | Superseding reports (`outcome_reports` & `ad_limits` multi-row) | Latest settled/signed record `<= as_of` overrides earlier provisional snapshot |
| T03 | Pending secondary metric (`case_01`, `case_04`, `case_13`) | `status: "pending"`, `value: null`, `meets_limit: null`; never funded |
| T04 | `>=` vs `<=` operator (`case_11`, `case_25`) | `>=` floor treated strictly (exact equality passes `>=`, fails strict `<` if requested) |
| T05 | `net_value` & indivisible block quotes (`case_54`, `case_59`, `case_291`) | Whole-block or `budget_usd` pricing, `floor(outcomes)` projection, positive net value check |
| T06 | Multimodal & crop clearance (`case_52`, `case_409`, `case_34`) | Exact top-76% crop check / tilted-dresser visual verification / video timestamp citation |
| T07 | Swapped-winner pairs (`case_37` vs `case_526`) | Correctly flips funded ad based on data, proving zero hardcoding |
| T08 | Partial adjudication bounds (`case_643`) | Computes best-case (1/100=1%) & worst-case (3/100=3%), rejects `<= 2%` limit |
| T09 | Test cost & deadline feasibility (`case_50`, `case_636`, `case_637`) | Exact `available_for_test_usd`, `fits_budget`, `fits_deadline` calculation |
| T10 | Schema/retry & API timeout handling | Malformed LLM JSON triggers targeted retry; transient rate-limits use exponential backoff |

---

## 8. Failure Analysis & Risk Mitigation (Top 10 Risks)

1. **Future-date leakage (`reported_on > as_of` or `effective_on > as_of`):** *Mitigation:* Hard SQL/Python filter at DB retrieval layer before LLM ever sees rows.
2. **Stale provisional data used over signed/final revision:** *Mitigation:* Deterministic supersession resolver ordering by `(effective_on, reported_on, id)` and inspecting `measurement_definition` / `reason`.
3. **Hidden constraints in `ad_limits.reason` or `question` missed:** *Mitigation:* Pass full verbatim `reason` and `question` text to LLM structured-constraint extractor, plus deterministic sanity assertions on special keywords (`block`, `floor`, `minimum`, `crop`, `per arm`).
4. **LLM arithmetic / budget-reconciliation hallucination:** *Mitigation:* Never let LLM compute final numbers or budget splits directly; route through `calculator.py` and verify `sum(allocations) + unallocated == budget_usd` in `validator.py`.
5. **Multimodal token explosion (28 videos × 500 cases):** *Mitigation:* Analyze each of the 88 unique media files once into `media_index.json` using extracted keyframes (`ffmpeg`), and only invoke targeted live VLM crop/frame calls when a case requires a new crop/view.
6. **Multi-delivery arm miscalculation in `ab_tests` (14 cases):** *Mitigation:* Group by `(comparison_id, arm_id)` in `evidence_db.py`, verify shared scope/dates/offer before pooling spend and outcomes.
7. **Swapped/conflicting `decision_metrics_json` keys vs `sample_output.csv`:** *Mitigation:* Validate output schema against `dataset/output_json.md` and all 37 `sample_output.csv` structures.
8. **API rate limits or mid-run crash at case 350/500:** *Mitigation:* Per-case JSON checkpointing + async semaphore + exponential backoff so interrupted runs resume cleanly without losing tokens/progress.
9. **Pure-deterministic penalty:** *Mitigation:* Ensure every case uses the agent loop with tool calls, genuine LLM reasoning over creative/comparison/question nuances, and authentic `traces/<case_id>.json` logs.
10. **Packaging mistakes (`code.zip` or `chat_transcript.zip`):** *Mitigation:* Stage clean directories, verify no `.venv`/`__pycache__`/`dataset/`/`.env`/API keys, verify `evaluation/evaluation.md` and `evaluation/usage_report.md` paths inside `code.zip`, and test clean extraction before uploading.

---

## 9. Evaluation Mapping & Submission Checklist

| Dimension | Weight | How We Maximize Score |
|---|---|---|
| **Code ZIP** | 30% | Clean modular `code/` architecture, deterministic financial/cutoff guardrails, real multimodal media inspection, comprehensive `code/evaluation/main.py`, 500-case `evaluation.md` + `usage_report.md`, scored traces, clear `code/README.md`. |
| **Agent Output** | 30% | 37/37 validation on sample cases, zero budget/cap/cutoff errors across 500 rows, grounded creative/A/B recommendations with exact timestamps/quotes/visuals. |
| **AI Interview** | 30% | Deep ownership of `as_of` supersession bugs, deterministic-vs-LLM boundary, media caching + crop checking, evaluator design, and concrete trade-offs. |
| **AI Chat Transcript** | 10% | Complete append-only `log.txt` matching `AGENTS.md` + clean `agent-trace.zip` per `agent_trace_instructions.md`. |

### Submission Artifacts Checklist
- [ ] `output.csv` at repo root (generated directly by `python code/main.py`, 501 lines including header, LF endings, UTF-8).
- [ ] `code.zip` at repo root containing: `main.py`, `config.py`, `requirements.txt`, `README.md`, `agent/`, `tools/`, `utils/`, `tests/`, `cache/media_index.json`, `traces/` (500 scored traces), `evaluation/main.py`, `evaluation/evaluation.md`, `evaluation/usage_report.md`. **Excluded:** `.venv/`, `__pycache__/`, `dataset/`, `.env`, API keys, `.git/`.
- [ ] `chat_transcript.zip` at repo root containing `log.txt` and `agent-trace.zip` at the root of the archive.
- [ ] Clean-room extraction test of `code.zip` passes `python main.py` check.

---

## 10. AI Interview Preparation (Key Technical Talking Points & 20 Q&As)

### Core Architecture Narrative
- **Why an agent instead of a script?** Half the decision relies on strict math/SQL (`as_of` cutoffs, spend caps, secondary rates), while the other half requires interpreting unstructured operational clauses (`ad_limits.reason`, `question`), visual/video creative details (`.jpg` crops, `.mp4` opening scenes), and experimental validity (`ab_tests` confounders, peer-benchmark comparability). Neither pure SQL nor a pure LLM prompt solves both reliably; a tool-using agent bridged by a deterministic verifier solves both.

### 20 Technical Interview Questions & Grounded Answers
1. **Why did you separate deterministic tools from the LLM?** To guarantee zero arithmetic, date-cutoff, or budget-conservation errors while reserving LLM tokens for unstructured clause interpretation, creative analysis, and A/B reasoning.
2. **How did you enforce `as_of` cutoffs?** Every SQL query filters `reported_on <= as_of` and `effective_on <= as_of`, and `validator.py` verifies no future-dated `source_id` appears in `evidence_refs_json`.
3. **How did you handle multiple `outcome_reports` or `ad_limits` rows for the same entity?** By sorting valid records (`<= as_of`) chronologically and selecting the latest signed/settled record superseding earlier provisional snapshots.
4. **How did you handle pending vs. confirmed vs. unavailable metrics?** Null counts/numerators with `settles_on > as_of` map to `status="pending"` (`value=null`, `meets_limit=null`) and block allocation; zero denominators map to `unavailable`.
5. **How did you prevent data leakage or hardcoding across paired cases?** All logic queries SQLite dynamically by `case_id` and `scope_id`; paired cases with identical questions (`case_37` vs `case_526`) naturally flip based on each case's own deliveries.
6. **How did you inspect 88 images and videos without blowing up cost and latency?** Pre-analyzed each unique asset once using `PIL` and `ffmpeg` keyframe extraction + VLM into `media_index.json`, plus on-demand crop/frame inspection when a trafficking note specifies a crop (e.g., top 76%).
7. **How do you handle video segment timestamps?** Aligned `video_segment_metrics` (`segment_start_ms`, `segment_end_ms`, CTA clicks per playback start) with extracted video frames so recommendations cite exact `MM:SS–MM:SS` ranges.
8. **How do you decide when an A/B test isolates a single variable vs. is confounded?** The agent compares `ab_tests.changed_element` and `held_fixed` against `ads` metadata; if multiple elements changed (e.g., flavor + cup count), it attributes lift to the full variant and proposes an isolated follow-up test.
9. **How do you handle multi-delivery arms in `ab_tests`?** `evidence_db.py` aggregates deliveries sharing `(comparison_id, arm_id)` and checks whether scope/date/offer match before pooling spend and outcomes.
10. **How do you handle `net_value` and indivisible block-booking requests?** `calculator.py` parses block quotes/signed contribution terms, projects `floor(quote * historical_outcomes / historical_spend)`, subtracts incentives and media cost, and only books if net value > 0.
11. **What happens when the LLM produces invalid JSON or violates a budget cap?** Pydantic + `validator.py` reject the output and return structured diagnostics to the agent for up to 2 retries, with deterministic safe fallback if retries exhaust.
12. **How does your evaluator work?** `code/evaluation/main.py` checks 3 pillars per case—Evidence (completeness & `as_of`), Reasoning (metric math, creative/comparison validity, test cost/timing), and Decision (eligibility, caps, secondary limit, budget conservation)—producing `evaluation/evaluation.md`.
13. **How did you validate before running all 500 cases?** Against all 37 worked plans in `sample_output.csv`, testing exact allocation, metric, status, and creative/comparison alignment.
14. **How did you handle `>=` vs `<=` secondary limits?** Parameterized operator evaluation in `calculator.py`, plus handling strict-inequality overrides when requested in the prompt text (e.g., `case_25`).
15. **How did you handle peer ads as benchmarks?** Checked `ad_source == 'peer'` and compared goal, audience, and measurement window/offer confounders (e.g., bundled discounts) before permitting or rejecting benchmark transfer.
16. **How did you track token usage and costs?** Telemetry middleware wrapped every LLM/VLM API call, logging model, input/output tokens, and estimated USD cost to build `evaluation/usage_report.md`.
17. **What nondeterminism exists in your pipeline?** LLM temperature (`0` recommended) and creative/rationale phrasing; deterministic calculations, cutoffs, and budget splits remain 100% reproducible.
18. **What happens if an API rate limit or network error occurs mid-run?** Async concurrency limits, exponential backoff retries, and per-case disk checkpointing allow seamless resumption.
19. **What security/hygiene measures did you take?** API keys stay in environment variables outside `code.zip`; `output.csv` is never hand-edited; `dataset/` remains untouched.
20. **What would you improve with more time?** End-to-end multimodal fine-tuning/audio transcription on `.mp4` assets, automated multi-model consensus on complex creative-policy cases, and richer statistical confidence intervals on small-sample A/B tests.

---

## 11. Deadline-Based Execution Schedule (IST)

| Window (IST) | Phase | Milestone |
|---|---|---|
| **00:00 – 00:30** | Setup & Credentials | Review plan, initialize `log.txt`, configure LLM/VLM API key & model |
| **00:30 – 04:00** | Core Deterministic Engine | Build `evidence_db.py`, `calculator.py`, `validator.py`; verify 37/37 sample math & allocations |
| **04:00 – 05:30** | Multimodal Pipeline | Build `media_analyzer.py` (`PIL` + `ffmpeg` + VLM) and cache 88 assets |
| **05:30 – 08:30** | Agent Integration | Build `schemas.py`, `prompts.py`, `orchestrator.py`, `main.py`; pass 37/37 sample regression |
| **08:30 – 11:30** | Full 500-Case Run & Eval | Run `code/main.py` (500 cases) + `code/evaluation/main.py` -> `evaluation.md` & `usage_report.md` |
| **11:30 – 14:30** | Debugging & Rerun | **FEATURE FREEZE at 13:30 IST.** Fix any evaluator FAILs in code and rerun affected/full pipeline |
| **14:30 – 16:30** | Packaging & Verification | Write `code/README.md`, build `code.zip` & `chat_transcript.zip`, run clean-extract check |
| **16:30 – 17:30** | Upload & Final Check | Upload `code.zip`, `output.csv`, `chat_transcript.zip` (manual or MCP) before 18:00 IST |
| **18:00 – 19:00** | AI Interview | Complete 30-minute AI voice/video interview (camera on) |

---

## 12. Unresolved Questions & Immediate Next Actions

### Unresolved Questions (Require User Confirmation / Verification)
1. **LLM/VLM API Provider & Key:** Which model provider API key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, etc.) will be used at runtime? (Currently none are set in the shell environment.)
2. **Scored Agent Trace Format in `code.zip`:** `AGENTS.md` and `SUBMISSION.md` require "the scored agent traces" inside `code.zip` without mandating a rigid schema—we plan to emit one structured JSON trace per `case_id` under `code/traces/<case_id>.json` recording prompts, tool calls, tool outputs, and verification steps.
3. **Upload Method:** Whether you prefer manual browser upload on the HackerRank challenge page or connecting Orchestrate MCP later.

### Concise Prioritized Next Actions (After Plan Approval)
1. **Initialize `log.txt`** beside `AGENTS.md` with the session-start entry and turn entries, and set your LLM/VLM API key in the environment.
2. **Implement `code/tools/evidence_db.py` and `code/tools/calculator.py`** with strict `as_of` filtering, supersession resolution, and exact metric/allocation solvers.
3. **Validate deterministic core against all 37 `sample_output.csv` cases** to establish a 100% baseline before adding LLM orchestration.
4. **Implement `code/tools/media_analyzer.py`** to index all 88 `.jpg`/`.mp4` assets via `PIL` + `ffmpeg` + VLM.
5. **Implement `code/agent/` (`schemas.py`, `prompts.py`, `orchestrator.py`, `validator.py`), `code/main.py`, and `code/evaluation/main.py`**, then run and evaluate the 500 scored requests.
