# Are the Campaigns Working? — Campaign Agent & Evaluator

Hybrid deterministic + tool-using multimodal AI agent for HackerRank Orchestrate (December 2026).

## Architecture Overview

- **`tools/evidence_db.py`**: Loads the 30 campaign briefs (`dataset/campaign_briefs/*.md`) and 8 SQLite databases (`dataset/*.sqlite`), enforcing strict `as_of` temporal cutoffs (`delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`) and latest-record supersession resolution.
- **`tools/calculator.py`**: Deterministic computation of primary metrics (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), secondary metric limit checks (`<=` / `>=`, strict inequalities, partial-adjudication `partial_window` worst-case bounds), indivisible block quotes, multi-option fixed-price bundles, multi-delivery arm pooling, sensitivity stress tests, A/B test cost/deadline feasibility, and budget-constrained allocation solving.
- **`tools/media_analyzer.py`**: Uses `Pillow` (including programmatic region cropping such as top-76% clearance checks) and `ffmpeg`/`ffprobe` keyframe extraction + VLM analysis to inspect all unique creative assets (`dataset/media/`), caching 77 asset descriptors to `code/cache/media_index.json`.
- **`agent/orchestrator.py` & `agent/validator.py`**: Tool-calling LLM agent (`get_case_evidence`, `inspect_creative_asset`, `analyze_ab_comparison`, `solve_budget_and_metrics`) with Free-Tier rate pacing and per-model RPD/503 fallback across authorized Gemini models (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.1-flash-lite-preview`, `gemini-3-flash-preview`, `gemini-3.8-flash`). Emits structured `AgentDecisionDraft` JSON validated against `CaseEvidence` (budget conservation, eligibility, spend caps, secondary limits, `as_of` citations, creative-gate sanity, and rationale numeric/ad consistency) with automatic error-feedback retries.
- **`evaluation/main.py` & `utils/telemetry.py`**: Full-run evaluator checking Evidence, Reasoning, and Decision for every scored `case_id` (`evaluation/evaluation.md`: 500/500 PASS, 0 WARN, 0 FAIL) and compiling full-run token/cost metrics (`evaluation/usage_report.md`).

## Setup

1. Python 3.12+ and `ffmpeg`/`ffprobe` on `PATH` (for `.mp4` keyframe extraction).
2. Install dependencies:
   ```bash
   pip install -r code/requirements.txt
   ```
3. Configure an LLM/VLM API key in your environment or a local `.env` file (never commit or include `.env` in `code.zip`):
   ```bash
   # OpenAI
   export OPENAI_API_KEY="sk-..."
   # Or Gemini (OpenAI-compatible endpoint)
   export GEMINI_API_KEY="..."
   # Optional model overrides:
   # export AGENT_MODEL="gpt-4o-mini"
   # export VISION_MODEL="gpt-4o-mini"
   ```

## Reproduce `output.csv` and Evaluation Reports

Run from the repository root:

```bash
# 1. Run unit & deterministic regression tests (37 sample cases + scored edge cases + mocked E2E)
python -m unittest discover -s code/tests -p "test_*.py" -v

# 2. Generate output.csv at repository root (also writes evaluation/usage_report.md and traces/)
python code/main.py

# 3. Run full evaluator across all 500 scored cases -> code/evaluation/evaluation.md
python code/evaluation/main.py
```

## How Comparisons and Evaluator Decisions Work

- **A/B Comparisons (`ab_tests.sqlite`)**: `analyze_ab_comparison` pools deliveries belonging to the same `(comparison_id, arm_id)` up to `as_of` and exposes `assignment_method`, `changed_element`, and `held_fixed`. The agent credits a specific creative element only when the comparison isolated that single change; confounded tests attribute lift to the full variant as tested and propose a controlled follow-up test. When test pricing/capacity/review days are provided in `question` or `ad_limits.reason`, `compute_test_feasibility` computes `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` deterministically.
- **Evaluator (`evaluation/main.py`)**: Reviews every row of `output.csv` and its trace in `code/traces/<case_id>.json` across three axes:
  1. **Evidence**: Verifies brief/scope retrieval, `get_case_evidence` execution, non-empty citations, and zero post-`as_of` leakage.
  2. **Reasoning**: Cross-checks `decision_metrics_json` statuses against `EvidenceStore`, verifies analyzed `comparison_id` validity, and checks proposed test `fits_budget` consistency.
  3. **Decision**: Enforces budget conservation, scope eligibility, scope/ad spend caps, and secondary metric limits.

## Cost & Nondeterminism Notes

- Running at `temperature=0.0` (`LLM_TEMPERATURE=0.0`) minimizes variance in structured constraint extraction and narrative phrasing, while all arithmetic, `as_of` cutoffs, and budget allocations are 100% deterministic via `calculator.py` and `validator.py`.
- Pre-indexing the 88 unique media assets once in `code/cache/media_index.json` avoids repeating VLM calls across 500 requests, keeping token costs predictable. Exact per-run counts and USD estimates are recorded in `evaluation/usage_report.md`.
