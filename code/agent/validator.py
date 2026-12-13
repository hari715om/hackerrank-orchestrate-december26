"""Deterministic post-validation of CasePlan against CaseEvidence and output contract."""

from __future__ import annotations

import re

from agent.schemas import CasePlan, ParsedCaseConstraints
from tools.calculator import CandidateEvaluation
from tools.evidence_db import CaseEvidence


def validate_case_plan(
    plan: CasePlan,
    ev: CaseEvidence,
    candidates: list[CandidateEvaluation],
    constraints: ParsedCaseConstraints | None = None,
) -> list[str]:
    """Return a list of validation errors; empty list means valid."""
    errors: list[str] = []
    req = ev.request
    scope_map = {s["scope_id"]: s for s in ev.scopes}
    cand_map = {(c.scope_id, c.ad_id): c for c in candidates}

    if plan.case_id != req.case_id:
        errors.append(f"case_id mismatch: {plan.case_id} != {req.case_id}")

    # 1. Budget conservation
    total_alloc = sum(float(a.allocation_usd) for a in plan.allocations_json)
    unalloc = float(plan.unallocated_budget_usd)
    if unalloc < -1e-6:
        errors.append(f"unallocated_budget_usd is negative: {unalloc}")
    if abs((total_alloc + unalloc) - float(req.budget_usd)) > 0.02:
        errors.append(
            f"Budget mismatch: allocations({total_alloc}) + unallocated({unalloc}) != budget({req.budget_usd})"
        )

    # 2. Scope eligibility, spend caps, ad limits, and secondary limit compliance
    spend_by_scope: dict[str, float] = {}
    spend_by_pair: dict[tuple[str, str], float] = {}
    for a in plan.allocations_json:
        amt = float(a.allocation_usd)
        sid = a.scope.scope_id
        aid = a.ad_variant_id
        if amt <= 0:
            errors.append(f"Non-positive allocation {amt} for ({aid}, {sid})")
        scope = scope_map.get(sid)
        if scope is None:
            errors.append(f"Allocated unknown scope_id {sid} not belonging to {req.case_id}")
            continue
        if not scope["eligible"]:
            errors.append(f"Allocated to ineligible scope {sid} (eligible=0)")

        spend_by_scope[sid] = spend_by_scope.get(sid, 0.0) + amt
        spend_by_pair[(sid, aid)] = spend_by_pair.get((sid, aid), 0.0) + amt

        cand = cand_map.get((sid, aid))
        if cand is None:
            errors.append(f"Allocated ({aid}, {sid}) with no visible delivery/metrics by {req.as_of}")
        else:
            if cand.primary_status != "confirmed":
                errors.append(f"Allocated ({aid}, {sid}) whose primary status is '{cand.primary_status}'")
            if cand.secondary_status != "confirmed":
                errors.append(f"Allocated ({aid}, {sid}) whose secondary status is '{cand.secondary_status}'")
            elif cand.meets_limit is not True:
                errors.append(f"Allocated ({aid}, {sid}) that fails secondary limit ({cand.secondary_value}%)")

    for sid, sp in spend_by_scope.items():
        scope = scope_map.get(sid)
        if scope and scope["max_spend_usd"] is not None:
            cap = float(scope["max_spend_usd"])
            if sp > cap + 0.02:
                errors.append(f"Scope {sid} spend {sp} exceeds max_spend_usd {cap}")

    for (sid, aid), sp in spend_by_pair.items():
        lim = ev.active_ad_limits.get((sid, aid))
        if lim is not None:
            if lim["remaining_capacity"] is not None and int(lim["remaining_capacity"]) == 0:
                errors.append(f"({aid}, {sid}) has remaining_capacity=0 in {lim['limit_id']}")
            if lim["max_spend_usd"] is not None and sp > float(lim["max_spend_usd"]) + 0.02:
                errors.append(f"({aid}, {sid}) spend {sp} exceeds ad_limit {lim['max_spend_usd']}")

    # 3. Evidence citations & as_of enforcement
    if not plan.evidence_refs_json:
        errors.append("evidence_refs_json must not be empty")
    for ref in plan.evidence_refs_json:
        if ref.source_id not in ev.valid_source_ids:
            errors.append(f"Invalid or post-cutoff source_id in evidence_refs_json: '{ref.source_id}'")

    for cr in plan.creative_recommendations_json:
        if cr.source_id and cr.source_id not in ev.valid_source_ids:
            errors.append(f"Invalid or post-cutoff source_id in creative_recommendations_json: '{cr.source_id}'")

    for cp in plan.comparisons_json:
        if cp.status == "analyzed":
            if not cp.comparison_id or cp.comparison_id not in ev.ab_tests:
                errors.append(f"Analyzed comparison_id '{cp.comparison_id}' not found in visible ab_tests by {req.as_of}")
        if cp.status == "proposed" and cp.comparison_id is not None:
            errors.append(f"Proposed comparison must have comparison_id=null, got '{cp.comparison_id}'")

    # 4. Guard against unintended global creative exclusions/requirements
    if constraints is not None:
        elig_scope_ids = {s["scope_id"] for s in ev.scopes if s["eligible"]}
        elig_delivered_ads = {d["ad_id"] for d in ev.deliveries if d["scope_id"] in elig_scope_ids}
        if constraints.required_creative_ad_ids:
            valid_req = [aid for aid in constraints.required_creative_ad_ids if aid in elig_delivered_ads]
            if not valid_req:
                errors.append(
                    f"required_creative_ad_ids {constraints.required_creative_ad_ids} has no deliveries in eligible scopes {sorted(elig_scope_ids)}"
                )

        if constraints.excluded_ad_ids:
            q_low = req.question.lower()
            has_creative_gate = any(
                kw in q_low
                for kw in (
                    "placement review",
                    "placement approval",
                    "placement sign-off",
                    "trafficking",
                    "artwork",
                    "storefront",
                    "signed placement crop",
                    "without sound",
                    "thumbnail",
                    "inventory reservation",
                    "inventory-approved",
                    "shipped creative",
                    "live production",
                    "dealer-calendar",
                )
            ) or any(len(lim.get("reason", "")) > 80 for lim in ev.active_ad_limits.values())
            if not has_creative_gate:
                for aid in constraints.excluded_ad_ids:
                    for c in candidates:
                        if c.ad_id == aid and c.scope["eligible"] and c.meets_limit is True and c.primary_status == "confirmed":
                            errors.append(
                                f"Do not put {aid} in excluded_ad_ids when no creative/placement gate exists; "
                                f"scope-specific failures and ad_limits are handled automatically."
                            )
                            break

    if not plan.rationale.strip():
        errors.append("rationale must be non-empty")
    else:
        rat_low = plan.rationale.lower()
        for a in plan.allocations_json:
            aid_norm = a.ad_variant_id.lower()
            aid_spaced = aid_norm.replace("_", " ")
            if aid_norm not in rat_low and aid_spaced not in rat_low:
                errors.append(
                    f"rationale must accurately cite funded ad '{a.ad_variant_id}' (${a.allocation_usd} in {a.scope.scope_id})"
                )
            elif re.search(rf"\b(?:{aid_norm}|{aid_spaced})\b[^.]*\b(?:excluded|not funded)\b", rat_low) and not re.search(
                rf"\b(?:allocated|funded|fund|book|reserve|keep|select|use)\b[^.]*\b(?:{aid_norm}|{aid_spaced})\b|\b(?:{aid_norm}|{aid_spaced})\b[^.]*\b(?:allocated|funded|fund|book|reserve|keep|select|use|receives|gets)\b",
                rat_low,
            ):
                errors.append(
                    f"rationale describes funded '{a.ad_variant_id}' as excluded without stating its allocation"
                )
        if unalloc > 0.01:
            full_b = int(round(float(req.budget_usd)))
            if re.search(rf"\b(?:full|entire|all)\s+\$?{full_b}\b", rat_low):
                errors.append(
                    f"rationale contradicts unallocated_budget_usd={unalloc} by claiming full ${full_b} was allocated"
                )
        # Flag explicit "remaining $X ... unallocated" or "$X remains unallocated" contradictions
        post_test_rem = None
        for cp in plan.comparisons_json:
            if cp.status == "proposed" and cp.estimated_cost_usd is not None and cp.available_for_test_usd is not None:
                post_test_rem = float(cp.available_for_test_usd) - float(cp.estimated_cost_usd)
        for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:remains?\s+)?unallocated|\bunallocated\s+(?:budget\s+)?(?:is\s+|of\s+)?\$(\d+(?:\.\d+)?)", rat_low):
            val = float(m.group(1) or m.group(2))
            if abs(val - unalloc) > 0.05 and (post_test_rem is None or abs(val - post_test_rem) > 0.05):
                errors.append(
                    f"rationale claims ${val} unallocated, contradicting unallocated_budget_usd={unalloc}"
                )

    return errors
