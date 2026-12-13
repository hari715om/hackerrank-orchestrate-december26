"""Deterministic metric calculations, sensitivity bounds, test feasibility, and budget allocation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from agent.schemas import (
    AllocationItem,
    DecisionMetricItem,
    ParsedCaseConstraints,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
    TestSpec,
)
from tools.evidence_db import CaseEvidence


def clean_num(val: float) -> float | int:
    """Format whole numbers as int for cleaner JSON matching sample_output.csv."""
    if abs(val - round(val)) < 1e-9:
        return int(round(val))
    return round(val, 2)


def check_secondary_limit(value: float, operator: str, limit: float, strict: bool = False) -> bool:
    """Evaluate secondary metric constraint."""
    if operator == "<=":
        return value < limit if strict else value <= limit
    return value > limit if strict else value >= limit


@dataclass
class CandidateEvaluation:
    """Computed metrics & eligibility for one (scope_id, ad_id) pair."""

    scope_id: str
    ad_id: str
    scope: dict[str, Any]
    delivery_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int | None
    primary_status: str
    primary_value: float | None
    primary_unit: str
    secondary_status: str
    secondary_value: float | None
    secondary_num: int | None
    secondary_den: int | None
    meets_limit: bool | None
    effective_cap_usd: float
    eligible_for_funding: bool
    disqualification_reasons: list[str]
    net_value_per_dollar: float | None = None
    projected_block_outcomes: int | None = None
    projected_block_net_value: float | None = None
    block_price_usd: float | None = None
    outcome_report_ids: list[str] = None  # type: ignore[assignment]
    secondary_report_ids: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.outcome_report_ids is None:
            self.outcome_report_ids = []
        if self.secondary_report_ids is None:
            self.secondary_report_ids = []


def evaluate_candidates(
    ev: CaseEvidence,
    constraints: ParsedCaseConstraints | None = None,
) -> list[CandidateEvaluation]:
    """Deterministically compute metrics and caps for every (scope_id, ad_id) in CaseEvidence."""
    c = constraints or ParsedCaseConstraints()
    req = ev.request
    scope_map = {s["scope_id"]: s for s in ev.scopes}

    # Group visible deliveries by (scope_id, ad_id)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in ev.deliveries:
        grouped.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

    # Also ensure partial_audit or block_quotes can be matched cleanly
    block_map: dict[tuple[str | None, str], Any] = {}
    for bq in c.block_quotes:
        block_map[(bq.scope_id, bq.ad_id)] = bq

    candidates: list[CandidateEvaluation] = []
    for (sid, aid), dels in sorted(grouped.items()):
        scope = scope_map[sid]
        dels_sorted = sorted(dels, key=lambda x: x["delivery_id"])
        total_spend = sum(float(d["spend_usd"]) for d in dels_sorted)

        # Aggregate outcome reports for success_event
        out_counts: list[int | None] = []
        out_rids: list[str] = []
        has_pending_outcome = False
        has_missing_outcome = False
        for d in dels_sorted:
            rep = ev.outcome_reports_by_delivery.get(d["delivery_id"], {}).get(req.success_event)
            if rep is None:
                has_missing_outcome = True
            else:
                out_rids.append(rep["report_id"])
                if rep["count"] is None:
                    has_pending_outcome = True
                else:
                    out_counts.append(int(rep["count"]))

        if has_missing_outcome and not out_counts and not has_pending_outcome:
            q_outcomes = None
            p_status = "unavailable"
        elif has_pending_outcome or (has_missing_outcome and len(out_counts) < len(dels_sorted)):
            q_outcomes = None
            p_status = "pending"
        else:
            q_outcomes = sum(x for x in out_counts if x is not None)
            p_status = "confirmed"

        # Aggregate secondary reports for secondary_metric
        sec_nums: list[int] = []
        sec_dens: list[int] = []
        sec_rids: list[str] = []
        has_pending_sec = False
        has_missing_sec = False
        for d in dels_sorted:
            srep = ev.secondary_reports_by_delivery.get(d["delivery_id"], {}).get(req.secondary_metric)
            if srep is None:
                has_missing_sec = True
            else:
                sec_rids.append(srep["report_id"])
                if srep["numerator"] is None or srep["denominator"] is None:
                    has_pending_sec = True
                else:
                    sec_nums.append(int(srep["numerator"]))
                    sec_dens.append(int(srep["denominator"]))

        if has_pending_sec:
            s_status = "pending"
            s_val = None
            s_num = None
            s_den = sec_dens[0] if len(sec_dens) == 1 else (sum(sec_dens) if sec_dens else None)
            meets = None
        elif has_missing_sec or not sec_dens or sum(sec_dens) == 0:
            s_status = "unavailable"
            s_val = None
            s_num = None
            s_den = None
            meets = None
        else:
            s_status = "confirmed"
            s_num = sum(sec_nums)
            s_den = sum(sec_dens)
            s_val = round(100.0 * s_num / s_den, 2)
            meets = check_secondary_limit(
                100.0 * s_num / s_den,
                req.secondary_operator,
                req.secondary_limit_pct,
                strict=c.strict_secondary_inequality,
            )

        # Apply partial-audit worst-case override if present (e.g. case_642/643)
        if c.partial_audit and c.partial_audit.ad_id == aid and (
            c.partial_audit.scope_id is None or c.partial_audit.scope_id == sid
        ):
            pa = c.partial_audit
            best_rate = round(100.0 * pa.observed_bad_count / pa.total_cohort, 2)
            worst_rate = round(100.0 * (pa.observed_bad_count + pa.unresolved_count) / pa.total_cohort, 2)
            limit_to_check = pa.worst_case_limit_pct if pa.worst_case_limit_pct is not None else req.secondary_limit_pct
            worst_passes = check_secondary_limit(worst_rate, req.secondary_operator, limit_to_check)
            s_status = "partial_window"
            s_val = best_rate
            s_num = pa.observed_bad_count
            s_den = pa.total_cohort
            meets = worst_passes

        # Compute primary metric according to objective
        p_val: float | None = None
        p_unit = "USD"
        nv_per_dollar: float | None = None
        proj_outcomes: int | None = None
        proj_nv: float | None = None
        block_price: float | None = None

        bq = block_map.get((sid, aid)) or block_map.get((None, aid))
        signed_contrib = c.signed_contributions_per_ad.get(aid)

        if req.objective == "cost_per_outcome":
            p_unit = "USD"
            if p_status == "confirmed" and q_outcomes is not None:
                if q_outcomes > 0:
                    p_val = round(total_spend / q_outcomes, 2)
                else:
                    p_status = "unavailable"
                    p_val = None
        elif req.objective == "max_confirmed_outcomes":
            p_unit = "count"
            if p_status == "confirmed" and q_outcomes is not None:
                if bq is not None and total_spend > 0:
                    block_price = bq.block_price_usd
                    proj_outcomes = math.floor((bq.block_price_usd / total_spend) * q_outcomes)
                    p_val = float(q_outcomes)
                else:
                    p_val = float(q_outcomes)
        elif req.objective == "net_value":
            p_unit = "USD"
            if p_status == "confirmed" and q_outcomes is not None:
                incentive = req.incentive_cost_usd or 0.0
                if bq is not None and total_spend > 0:
                    block_price = bq.block_price_usd
                    proj_outcomes = math.floor(bq.block_price_usd * (q_outcomes / total_spend))
                    contrib = (
                        bq.signed_contribution_per_outcome_usd
                        if bq.signed_contribution_per_outcome_usd is not None
                        else (signed_contrib if signed_contrib is not None else (req.outcome_value_usd or 0.0))
                    )
                    proj_nv = round(proj_outcomes * (contrib - incentive) - bq.block_price_usd, 2)
                    p_val = proj_nv
                    nv_per_dollar = proj_nv / bq.block_price_usd if bq.block_price_usd > 0 else 0.0
                else:
                    unit_val = (
                        signed_contrib
                        if signed_contrib is not None
                        else ((req.outcome_value_usd or 0.0) - incentive)
                    )
                    hist_nv = q_outcomes * unit_val - total_spend
                    p_val = round(hist_nv, 2)
                    nv_per_dollar = hist_nv / total_spend if total_spend > 0 else 0.0

        # Determine effective spend cap at (scope_id, ad_id)
        disq: list[str] = []
        scope_cap = float(scope["max_spend_usd"]) if scope["max_spend_usd"] is not None else float(req.budget_usd)
        if not scope["eligible"]:
            disq.append("scope_ineligible")
            scope_cap = 0.0
        elif scope["max_spend_usd"] is not None and float(scope["max_spend_usd"]) <= 0:
            disq.append("scope_cap_zero")
            scope_cap = 0.0

        ad_cap = float("inf")
        active_lim = ev.active_ad_limits.get((sid, aid))
        if active_lim is not None:
            if active_lim["max_spend_usd"] is not None:
                ad_cap = min(ad_cap, float(active_lim["max_spend_usd"]))
            if active_lim["remaining_capacity"] is not None and int(active_lim["remaining_capacity"]) == 0:
                ad_cap = 0.0
                disq.append("ad_remaining_capacity_zero")
            if ad_cap <= 0:
                disq.append("ad_limit_zero")

        eff_cap = min(scope_cap, ad_cap, float(req.budget_usd))

        if aid in c.excluded_ad_ids:
            disq.append("excluded_by_creative_or_placement_rule")
        if c.required_creative_ad_ids and aid not in c.required_creative_ad_ids:
            disq.append("missing_required_creative_element")
        if p_status != "confirmed":
            disq.append(f"primary_{p_status}")
        if s_status != "confirmed":
            disq.append(f"secondary_{s_status}")
        elif meets is False:
            disq.append("secondary_limit_failed")
        if c.min_confirmed_outcomes is not None and (q_outcomes is None or q_outcomes < c.min_confirmed_outcomes):
            disq.append(f"below_min_confirmed_outcomes_{c.min_confirmed_outcomes}")
        if req.objective == "net_value":
            if nv_per_dollar is not None and nv_per_dollar <= 0:
                disq.append("non_positive_net_value")
            if proj_nv is not None and proj_nv <= 0:
                disq.append("non_positive_projected_net_value")
        if bq is not None and bq.block_price_usd > eff_cap:
            disq.append("block_price_exceeds_cap")

        elig = (len(disq) == 0) and (eff_cap > 0)

        candidates.append(
            CandidateEvaluation(
                scope_id=sid,
                ad_id=aid,
                scope=scope,
                delivery_ids=[d["delivery_id"] for d in dels_sorted],
                spend_usd=round(total_spend, 2),
                qualifying_outcomes=q_outcomes,
                primary_status=p_status,
                primary_value=p_val,
                primary_unit=p_unit,
                secondary_status=s_status,
                secondary_value=s_val,
                secondary_num=s_num,
                secondary_den=s_den,
                meets_limit=meets,
                effective_cap_usd=round(eff_cap, 2),
                eligible_for_funding=elig,
                disqualification_reasons=disq,
                net_value_per_dollar=nv_per_dollar,
                projected_block_outcomes=proj_outcomes,
                projected_block_net_value=proj_nv,
                block_price_usd=block_price,
                outcome_report_ids=out_rids,
                secondary_report_ids=sec_rids,
            )
        )
    return candidates


def _rank_key(cand: CandidateEvaluation, objective: str) -> tuple[Any, ...]:
    """Deterministic ranking key (smaller sorts first)."""
    if objective == "cost_per_outcome":
        # Exact ratio for tie-breaking precision before rounding
        exact_cpo = (cand.spend_usd / cand.qualifying_outcomes) if cand.qualifying_outcomes else float("inf")
        return (exact_cpo, -float(cand.qualifying_outcomes or 0), cand.ad_id, cand.scope_id)
    if objective == "net_value":
        if cand.projected_block_net_value is not None:
            return (-cand.projected_block_net_value, -(cand.net_value_per_dollar or 0.0), cand.ad_id, cand.scope_id)
        return (-(cand.net_value_per_dollar or -1e9), -(cand.primary_value or -1e9), cand.ad_id, cand.scope_id)
    # max_confirmed_outcomes
    if cand.projected_block_outcomes is not None:
        return (-cand.projected_block_outcomes, cand.spend_usd, cand.ad_id, cand.scope_id)
    exact_cpo = (cand.spend_usd / cand.qualifying_outcomes) if cand.qualifying_outcomes else float("inf")
    return (-float(cand.qualifying_outcomes or 0), exact_cpo, cand.ad_id, cand.scope_id)


def solve_allocations(
    ev: CaseEvidence,
    candidates: list[CandidateEvaluation],
    constraints: ParsedCaseConstraints | None = None,
) -> tuple[list[AllocationItem], float | int]:
    """Optimally allocate budget across eligible candidates obeying scope/ad caps and block rules."""
    c = constraints or ParsedCaseConstraints()
    req = ev.request
    budget = float(req.budget_usd)
    if budget <= 0:
        return [], 0

    eligible = [cand for cand in candidates if cand.eligible_for_funding]
    if not eligible:
        return [], clean_num(budget)

    eligible.sort(key=lambda x: _rank_key(x, req.objective))

    # Multi-option fixed-price bundle mode (e.g., two-market fixed-price bundle / multi-block rollout)
    if c.bundle_blocks_together and c.block_quotes:
        cand_by_pair = {(cand.scope_id, cand.ad_id): cand for cand in eligible}
        allocs: list[AllocationItem] = []
        rem_budget = budget
        for bq in c.block_quotes:
            matched = cand_by_pair.get((bq.scope_id, bq.ad_id)) if bq.scope_id else next(
                (cand for cand in eligible if cand.ad_id == bq.ad_id), None
            )
            if matched is None:
                continue
            amt = float(bq.block_price_usd)
            if amt <= rem_budget + 1e-6 and amt <= matched.effective_cap_usd + 1e-6 and amt > 0:
                allocs.append(
                    AllocationItem(
                        ad_variant_id=matched.ad_id,
                        scope=ScopeRef(scope_id=matched.scope_id),
                        allocation_usd=clean_num(amt),
                    )
                )
                rem_budget = round(rem_budget - amt, 2)
        if allocs:
            return allocs, clean_num(max(0.0, rem_budget))
        return [], clean_num(budget)

    # Indivisible single-block or full-budget reservation mode
    if c.indivisible_block_mode or c.full_budget_single_choice_mode:
        chosen = eligible[0]
        amt = chosen.block_price_usd if chosen.block_price_usd is not None else chosen.effective_cap_usd
        if amt <= budget and amt <= chosen.effective_cap_usd and amt > 0:
            allocs = [
                AllocationItem(
                    ad_variant_id=chosen.ad_id,
                    scope=ScopeRef(scope_id=chosen.scope_id),
                    allocation_usd=clean_num(amt),
                )
            ]
            return allocs, clean_num(round(budget - amt, 2))
        return [], clean_num(budget)

    # Standard continuous/greedy allocation across ranked (scope_id, ad_id) pairs
    # Allows multiple ads in one scope up to scope.max_spend_usd if top ad is capped by ad_limits
    scope_remaining: dict[str, float] = {}
    for s in ev.scopes:
        if s["eligible"]:
            scope_remaining[s["scope_id"]] = (
                float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else budget
            )
        else:
            scope_remaining[s["scope_id"]] = 0.0

    rem_budget = budget
    allocs: list[AllocationItem] = []

    for cand in eligible:
        if rem_budget <= 1e-6:
            break
        s_rem = scope_remaining.get(cand.scope_id, 0.0)
        if s_rem <= 1e-6:
            continue
        alloc = min(rem_budget, s_rem, cand.effective_cap_usd)
        if alloc <= 1e-6:
            continue
        alloc = round(alloc, 2)
        allocs.append(
            AllocationItem(
                ad_variant_id=cand.ad_id,
                scope=ScopeRef(scope_id=cand.scope_id),
                allocation_usd=clean_num(alloc),
            )
        )
        rem_budget = round(rem_budget - alloc, 2)
        scope_remaining[cand.scope_id] = round(s_rem - alloc, 2)

    return allocs, clean_num(max(0.0, rem_budget))


def build_decision_metrics(
    ev: CaseEvidence,
    candidates: list[CandidateEvaluation],
) -> list[DecisionMetricItem]:
    """Convert CandidateEvaluation list into DecisionMetricItem objects matching output_json.md."""
    req = ev.request
    items: list[DecisionMetricItem] = []
    for cand in candidates:
        items.append(
            DecisionMetricItem(
                ad_variant_id=cand.ad_id,
                scope=ScopeRef(scope_id=cand.scope_id),
                spend_usd=clean_num(cand.spend_usd),
                qualifying_outcomes=cand.qualifying_outcomes,
                primary=PrimaryMetric(
                    name=req.objective,
                    value=clean_num(cand.primary_value) if cand.primary_value is not None else None,
                    unit=cand.primary_unit,
                    status=cand.primary_status,  # type: ignore[arg-type]
                ),
                secondary=SecondaryMetric(
                    name=req.secondary_metric,
                    value=clean_num(cand.secondary_value) if cand.secondary_value is not None else None,
                    unit="percent",
                    status=cand.secondary_status,  # type: ignore[arg-type]
                    operator=req.secondary_operator,
                    limit=clean_num(req.secondary_limit_pct),
                    meets_limit=cand.meets_limit,
                ),
            )
        )
    return items


def compute_test_feasibility(spec: TestSpec, available_budget_usd: float) -> dict[str, Any]:
    """Deterministically compute A/B test cost and timeline feasibility."""
    result: dict[str, Any] = {"available_for_test_usd": clean_num(available_budget_usd)}
    if spec.arm_media_usd is not None:
        est_cost = 2.0 * spec.arm_media_usd + (spec.setup_fee_usd or 0.0)
        result["estimated_cost_usd"] = clean_num(est_cost)
        result["fits_budget"] = available_budget_usd >= est_cost - 1e-9
        result["budget_delta_usd"] = clean_num(available_budget_usd - est_cost)

    if (
        spec.start_date
        and spec.sample_per_arm is not None
        and spec.daily_cap_per_arm is not None
        and spec.daily_cap_per_arm > 0
        and spec.review_days is not None
    ):
        delivery_days = math.ceil(spec.sample_per_arm / spec.daily_cap_per_arm)
        start_d = date.fromisoformat(spec.start_date)
        result_d = start_d + timedelta(days=delivery_days + spec.review_days)
        result["delivery_days"] = delivery_days
        result["result_date"] = result_d.isoformat()
        if spec.test_result_deadline:
            ddl_d = date.fromisoformat(spec.test_result_deadline)
            result["fits_deadline"] = result_d <= ddl_d
    return result


def compute_sensitivity(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: float,
    delta_bad: int = 1,
) -> dict[str, Any]:
    """Compute stress-test rate and max tolerable bad events under secondary limit."""
    new_rate = round(100.0 * (numerator + delta_bad) / denominator, 2)
    passes_after_delta = check_secondary_limit(new_rate, operator, limit_pct)
    max_bad = math.floor(limit_pct * denominator / 100.0) if operator == "<=" else None
    additional_tolerable = max(0, max_bad - numerator) if max_bad is not None else None
    return {
        "current_rate_pct": round(100.0 * numerator / denominator, 2),
        "stressed_rate_pct": new_rate,
        "passes_after_delta": passes_after_delta,
        "max_tolerable_events": max_bad,
        "additional_tolerable_events": additional_tolerable,
    }
