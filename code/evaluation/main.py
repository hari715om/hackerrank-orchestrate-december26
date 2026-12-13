"""Full-run evaluator checking Evidence, Reasoning, and Decision for every scored case."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import EVAL_DIR, MARKETING_REQUESTS_CSV, OUTPUT_CSV_PATH, TRACES_DIR
from agent.schemas import CasePlan, MarketingRequest, ParsedCaseConstraints
from agent.validator import validate_case_plan
from tools.calculator import evaluate_candidates
from tools.evidence_db import EvidenceStore, load_requests_csv


@dataclass
class CaseVerdict:
    case_id: str
    verdict: str  # PASS | WARN | FAIL
    evidence_status: str
    reasoning_status: str
    decision_status: str
    tools_used: list[str]
    notes: list[str]


def _check_future_id_leakage(plan: CasePlan, store: EvidenceStore, req: MarketingRequest) -> list[str]:
    """Ensure no cited source_id in evidence_refs or text belongs to a post-cutoff record."""
    leaks: list[str] = []
    ev = store.get_case_evidence(req)
    for ref in plan.evidence_refs_json:
        if ref.source_id not in ev.valid_source_ids:
            leaks.append(f"source_id '{ref.source_id}' not valid by as_of={req.as_of}")
    # Also scan rationale for explicit report/limit IDs that exist in DB after as_of
    for rid in re.findall(r"\b(?:outcome-report|secondary-report|ad-limit|ab-test|delivery)_\d+\b", plan.rationale):
        if rid not in ev.valid_source_ids:
            leaks.append(f"rationale references '{rid}' which is not valid by as_of={req.as_of}")
    return leaks


def evaluate_single_case(
    req: MarketingRequest,
    raw_row: dict[str, str] | None,
    store: EvidenceStore,
    traces_dir: Path,
) -> CaseVerdict:
    """Audit one generated output row and its agent trace across Evidence, Reasoning, and Decision."""
    if raw_row is None:
        return CaseVerdict(
            case_id=req.case_id,
            verdict="FAIL",
            evidence_status="FAIL",
            reasoning_status="FAIL",
            decision_status="FAIL",
            tools_used=[],
            notes=["Missing output row for case_id in output.csv"],
        )

    notes: list[str] = []
    ev = store.get_case_evidence(req)

    # Load trace first so evaluator can inspect tool calls and extracted constraints
    trace_path = traces_dir / f"{req.case_id}.json"
    tools_used: list[str] = []
    fallback_used = False
    constraints = ParsedCaseConstraints()
    if trace_path.exists():
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        tools_used = [tc["tool"] for tc in trace.get("tool_calls", [])]
        fallback_used = bool(trace.get("fallback_used", False))
        if trace.get("final_constraints"):
            constraints = ParsedCaseConstraints.model_validate(trace["final_constraints"])
    else:
        notes.append("Missing agent trace file")

    cands = evaluate_candidates(ev, constraints)

    # Parse CasePlan from CSV row
    try:
        plan = CasePlan(
            case_id=raw_row["case_id"],
            allocations_json=json.loads(raw_row["allocations_json"]),
            unallocated_budget_usd=float(raw_row["unallocated_budget_usd"]),
            decision_metrics_json=json.loads(raw_row["decision_metrics_json"]),
            creative_recommendations_json=json.loads(raw_row["creative_recommendations_json"]),
            comparisons_json=json.loads(raw_row["comparisons_json"]),
            evidence_refs_json=json.loads(raw_row["evidence_refs_json"]),
            rationale=raw_row["rationale"],
        )
    except Exception as exc:
        return CaseVerdict(
            case_id=req.case_id,
            verdict="FAIL",
            evidence_status="FAIL",
            reasoning_status="FAIL",
            decision_status="FAIL",
            tools_used=[],
            notes=[f"Invalid CSV/JSON schema: {exc}"],
        )

    # 1. Evidence check
    ev_errors: list[str] = []
    if not plan.evidence_refs_json:
        ev_errors.append("Empty evidence_refs_json")
    ev_errors.extend(_check_future_id_leakage(plan, store, req))
    ev_status = "FAIL" if ev_errors else "PASS"
    notes.extend(ev_errors)

    # 2. Reasoning check
    rs_errors: list[str] = []
    rs_warns: list[str] = []
    dm_map = {(d.ad_variant_id, d.scope.scope_id): d for d in plan.decision_metrics_json}
    for cand in cands:
        dm = dm_map.get((cand.ad_id, cand.scope_id))
        if dm is None:
            rs_warns.append(f"Missing decision_metric entry for ({cand.ad_id}, {cand.scope_id})")
            continue
        if dm.primary.status != cand.primary_status:
            rs_errors.append(
                f"Primary status mismatch ({cand.ad_id}, {cand.scope_id}): {dm.primary.status} != {cand.primary_status}"
            )
        if dm.secondary.status != cand.secondary_status:
            rs_errors.append(
                f"Secondary status mismatch ({cand.ad_id}, {cand.scope_id}): {dm.secondary.status} != {cand.secondary_status}"
            )

    for cp in plan.comparisons_json:
        if cp.status == "analyzed":
            if not cp.comparison_id or cp.comparison_id not in ev.ab_tests:
                rs_errors.append(f"Analyzed comparison_id '{cp.comparison_id}' invalid at as_of")
            if not cp.finding:
                rs_errors.append(f"Analyzed comparison '{cp.comparison_id}' missing finding")
        elif cp.status == "proposed":
            if cp.comparison_id is not None:
                rs_errors.append("Proposed comparison must have comparison_id=null")
            if not cp.decision_rule:
                rs_errors.append("Proposed comparison missing decision_rule")
            if cp.estimated_cost_usd is not None and cp.available_for_test_usd is not None and cp.fits_budget is not None:
                expected_fit = float(cp.available_for_test_usd) >= float(cp.estimated_cost_usd) - 1e-9
                if cp.fits_budget != expected_fit:
                    rs_errors.append("Proposed test fits_budget inconsistent with estimated_cost_usd vs available_for_test_usd")

    if fallback_used:
        rs_warns.append("Deterministic fallback used (LLM draft failed/unavailable)")

    rs_status = "FAIL" if rs_errors else ("WARN" if rs_warns else "PASS")
    notes.extend(rs_errors)
    notes.extend(rs_warns)

    # 3. Decision check (strict budget, eligibility, caps, secondary limit)
    dec_errors = validate_case_plan(plan, ev, cands, constraints)
    dec_status = "FAIL" if dec_errors else "PASS"
    notes.extend(dec_errors)

    if "FAIL" in (ev_status, rs_status, dec_status):
        overall = "FAIL"
    elif "WARN" in (ev_status, rs_status, dec_status):
        overall = "WARN"
    else:
        overall = "PASS"

    return CaseVerdict(
        case_id=req.case_id,
        verdict=overall,
        evidence_status=ev_status,
        reasoning_status=rs_status,
        decision_status=dec_status,
        tools_used=tools_used,
        notes=notes,
    )


def run_evaluation(
    requests_csv: Path = MARKETING_REQUESTS_CSV,
    output_csv: Path = OUTPUT_CSV_PATH,
    traces_dir: Path = TRACES_DIR,
    report_path: Path = EVAL_DIR / "evaluation.md",
) -> list[CaseVerdict]:
    """Evaluate all requests in requests_csv against output_csv and traces, writing evaluation.md."""
    store = EvidenceStore()
    requests = load_requests_csv(requests_csv)

    if not output_csv.exists():
        raise FileNotFoundError(f"Output CSV not found: {output_csv}")

    with output_csv.open("r", encoding="utf-8", newline="") as fh:
        rows_by_id = {r["case_id"]: r for r in csv.DictReader(fh)}

    verdicts = [evaluate_single_case(req, rows_by_id.get(req.case_id), store, traces_dir) for req in requests]

    n_total = len(verdicts)
    n_pass = sum(1 for v in verdicts if v.verdict == "PASS")
    n_warn = sum(1 for v in verdicts if v.verdict == "WARN")
    n_fail = sum(1 for v in verdicts if v.verdict == "FAIL")

    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Evaluated requests:** {n_total}",
        f"- **PASS:** {n_pass}",
        f"- **WARN:** {n_warn}",
        f"- **FAIL:** {n_fail}",
        f"- **Pass/Warn-Free Rate:** {(100.0 * n_pass / max(1, n_total)):.2f}%",
        "",
        "## Per-Case Verdicts",
        "",
        "| Case ID | Verdict | Evidence | Reasoning | Decision | Tools Used | Reason / Notes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for v in verdicts:
        tools_str = ", ".join(v.tools_used) if v.tools_used else "none"
        note_str = "; ".join(v.notes) if v.notes else "All evidence, cutoff, reasoning, and limit checks passed."
        note_str = note_str.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{v.case_id}` | **{v.verdict}** | {v.evidence_status} | {v.reasoning_status} | {v.decision_status} | `{tools_str}` | {note_str} |"
        )

    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return verdicts


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated output.csv and agent traces.")
    parser.add_argument("--requests", type=Path, default=MARKETING_REQUESTS_CSV)
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV_PATH)
    parser.add_argument("--traces", type=Path, default=TRACES_DIR)
    parser.add_argument("--report", type=Path, default=EVAL_DIR / "evaluation.md")
    args = parser.parse_args()

    verdicts = run_evaluation(args.requests, args.output, args.traces, args.report)
    n_pass = sum(1 for v in verdicts if v.verdict == "PASS")
    n_warn = sum(1 for v in verdicts if v.verdict == "WARN")
    n_fail = sum(1 for v in verdicts if v.verdict == "FAIL")
    print(f"Evaluated {len(verdicts)} cases -> PASS={n_pass}, WARN={n_warn}, FAIL={n_fail}. Report: {args.report}")


if __name__ == "__main__":
    main()
