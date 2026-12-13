"""Tool-calling LLM agent orchestrator with deterministic verification, retries, and trace capture."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

from config import TRACES_DIR, RuntimeConfig
from agent.prompts import SYSTEM_PROMPT, build_case_user_prompt
from agent.schemas import (
    AgentDecisionDraft,
    CasePlan,
    ComparisonItem,
    EvidenceRefItem,
    MarketingRequest,
    ParsedCaseConstraints,
)
from agent.validator import validate_case_plan
from tools.calculator import (
    CandidateEvaluation,
    build_decision_metrics,
    clean_num,
    compute_sensitivity,
    compute_test_feasibility,
    evaluate_candidates,
    solve_allocations,
)
from tools.evidence_db import CaseEvidence, EvidenceStore
from tools.media_analyzer import MediaAnalyzer
from utils.telemetry import TelemetryLogger


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_case_evidence",
            "description": (
                "Retrieve the campaign brief, all case scopes (eligible and ineligible), visible deliveries up to as_of, "
                "active and scheduled ad_limits, outcome/secondary reports, A/B test links, video segment metrics, and peer ads."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "include_peer_ads": {"type": "boolean", "default": True},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_creative_asset",
            "description": (
                "Inspect an ad's copy, CTA, and visual/video media details. Optionally specify crop_top_pct (e.g. 76) "
                "to inspect a cropped image region, or timestamp_range_ms to focus on a video segment."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string"},
                    "crop_top_pct": {"type": ["number", "null"]},
                    "timestamp_range_ms": {
                        "type": ["array", "null"],
                        "items": {"type": "integer"},
                    },
                },
                "required": ["ad_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_ab_comparison",
            "description": (
                "Analyze a completed A/B test by comparison_id up to as_of. Returns arm deliveries, "
                "pooled spend/outcomes/secondary rates per arm, changed_element, held_fixed, and assignment_method."
            ),
            "parameters": {
                "type": "object",
                "properties": {"comparison_id": {"type": "string"}},
                "required": ["comparison_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_budget_and_metrics",
            "description": (
                "Deterministically compute candidate metrics, secondary limit checks, optimal budget allocations, "
                "unallocated budget, sensitivity bounds, and proposed A/B test cost/deadline feasibility using parsed constraints."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "parsed_constraints": {
                        "type": "object",
                        "description": "ParsedCaseConstraints fields extracted from question and ad_limits.reason.",
                    }
                },
                "required": ["parsed_constraints"],
            },
        },
    },
]


def _strip_json_fences(raw: str) -> str:
    """Strip optional markdown ```json ... ``` wrappers from model output."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _serialize_case_evidence(ev: CaseEvidence, include_peer_ads: bool = True) -> dict[str, Any]:
    """Serialize CaseEvidence cleanly for LLM tool output."""
    deliveries_view = []
    for d in ev.deliveries:
        did = d["delivery_id"]
        deliveries_view.append(
            {
                **d,
                "outcomes": list(ev.outcome_reports_by_delivery.get(did, {}).values()),
                "secondary_reports": list(ev.secondary_reports_by_delivery.get(did, {}).values()),
                "video_segments": ev.video_segments_by_delivery.get(did, []),
            }
        )

    ads_view = {
        aid: {
            "ad_id": a["ad_id"],
            "ad_source": a["ad_source"],
            "brand": a["brand"],
            "ad_copy": a["ad_copy"],
            "cta": a["cta"],
            "media_path": a["media_path"],
        }
        for aid, a in ev.ads_by_id.items()
        if include_peer_ads or a["ad_source"] == "campaign"
    }

    return {
        "campaign_brief": ev.brief.get("text", ""),
        "scopes": ev.scopes,
        "ads": ads_view,
        "active_ad_limits": list(ev.active_ad_limits.values()),
        "scheduled_future_limits_visible_by_as_of": ev.scheduled_future_limits,
        "deliveries": deliveries_view,
        "ab_test_ids_visible": sorted(ev.ab_tests.keys()),
        "referenced_or_peer_deliveries": ev.referenced_deliveries if include_peer_ads else {},
    }


def _analyze_ab_comparison_tool(ev: CaseEvidence, store: EvidenceStore, comparison_id: str) -> dict[str, Any]:
    rows = ev.ab_tests.get(comparison_id)
    if not rows:
        return {"error": f"Comparison {comparison_id} not visible by {ev.request.as_of}"}

    arms_data: dict[str, dict[str, Any]] = {}
    for row in rows:
        arm_id = row["arm_id"]
        did = row["delivery_id"]
        bundle = store.get_delivery_bundle(did, ev.request.as_of)
        arm = arms_data.setdefault(
            arm_id,
            {
                "arm_id": arm_id,
                "deliveries": [],
                "ad_ids": set(),
                "scope_ids": set(),
                "total_spend_usd": 0.0,
                "total_outcomes": 0,
                "has_pending_outcome": False,
                "sec_num": 0,
                "sec_den": 0,
                "has_pending_sec": False,
                "assignment_methods": [],
                "changed_elements": [],
                "held_fixed": [],
                "report_ids": [],
            },
        )
        arm["assignment_methods"].append(row["assignment_method"])
        arm["changed_elements"].append(row["changed_element"])
        arm["held_fixed"].append(row["held_fixed"])
        if bundle:
            d = bundle["delivery"]
            arm["deliveries"].append(did)
            arm["ad_ids"].add(d["ad_id"])
            arm["scope_ids"].add(d["scope_id"])
            arm["total_spend_usd"] += float(d["spend_usd"])

            out = bundle["outcomes"].get(ev.request.success_event)
            if out:
                arm["report_ids"].append(out["report_id"])
                if out["count"] is None:
                    arm["has_pending_outcome"] = True
                else:
                    arm["total_outcomes"] += int(out["count"])

            sec = bundle["secondary"].get(ev.request.secondary_metric)
            if sec:
                arm["report_ids"].append(sec["report_id"])
                if sec["numerator"] is None or sec["denominator"] is None:
                    arm["has_pending_sec"] = True
                else:
                    arm["sec_num"] += int(sec["numerator"])
                    arm["sec_den"] += int(sec["denominator"])

    formatted_arms = []
    for arm_id, a in sorted(arms_data.items()):
        cpo = (
            round(a["total_spend_usd"] / a["total_outcomes"], 2)
            if (not a["has_pending_outcome"] and a["total_outcomes"] > 0)
            else None
        )
        sec_pct = (
            round(100.0 * a["sec_num"] / a["sec_den"], 2)
            if (not a["has_pending_sec"] and a["sec_den"] > 0)
            else None
        )
        formatted_arms.append(
            {
                "arm_id": arm_id,
                "deliveries": a["deliveries"],
                "ad_ids": sorted(a["ad_ids"]),
                "scope_ids": sorted(a["scope_ids"]),
                "pooled_spend_usd": round(a["total_spend_usd"], 2),
                "pooled_qualifying_outcomes": None if a["has_pending_outcome"] else a["total_outcomes"],
                "pooled_cost_per_outcome_usd": cpo,
                "pooled_secondary_num": None if a["has_pending_sec"] else a["sec_num"],
                "pooled_secondary_den": None if a["has_pending_sec"] else a["sec_den"],
                "pooled_secondary_pct": sec_pct,
                "assignment_method": a["assignment_methods"][0],
                "changed_element": a["changed_elements"][0],
                "held_fixed": a["held_fixed"][0],
                "report_ids": a["report_ids"],
            }
        )
    return {"comparison_id": comparison_id, "arms": formatted_arms}


def build_deterministic_fallback_plan(
    ev: CaseEvidence,
    constraints: ParsedCaseConstraints | None = None,
) -> tuple[CasePlan, list[CandidateEvaluation]]:
    """Safe deterministic fallback when LLM is unavailable or fails validation."""
    cands = evaluate_candidates(ev, constraints)
    allocs, unalloc = solve_allocations(ev, cands, constraints)
    dms = build_decision_metrics(ev, cands)

    refs: list[EvidenceRefItem] = [
        EvidenceRefItem(
            source_id=ev.request.case_id,
            detail=(
                f"Objective {ev.request.objective}, budget ${clean_num(ev.request.budget_usd)}, "
                f"cutoff {ev.request.as_of}, secondary {ev.request.secondary_metric} "
                f"{ev.request.secondary_operator} {clean_num(ev.request.secondary_limit_pct)}%."
            ),
        )
    ]
    seen = {ev.request.case_id}
    for s in ev.scopes:
        if s["scope_id"] not in seen:
            seen.add(s["scope_id"])
            refs.append(
                EvidenceRefItem(
                    source_id=s["scope_id"],
                    detail=f"{s['region']} (eligible={s['eligible']}, cap={s['max_spend_usd']}).",
                )
            )
    for c in cands:
        for rid in c.outcome_report_ids + c.secondary_report_ids:
            if rid not in seen:
                seen.add(rid)
                refs.append(EvidenceRefItem(source_id=rid, detail=f"Report for {c.ad_id} in {c.scope_id}."))

    if allocs:
        summary = ", ".join(f"{a.ad_variant_id} in {a.scope.scope_id} (${a.allocation_usd})" for a in allocs)
        rationale = f"Allocate {summary} based on settled performance within secondary limits up to cutoff {ev.request.as_of}; ${unalloc} remains unallocated."
    else:
        rationale = f"Leave full ${unalloc} unallocated because no eligible placement meets all settled criteria by {ev.request.as_of}."

    plan = CasePlan(
        case_id=ev.request.case_id,
        allocations_json=allocs,
        unallocated_budget_usd=unalloc,
        decision_metrics_json=dms,
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=refs,
        rationale=rationale,
    )
    return plan, cands


class CampaignAgentOrchestrator:
    """Runs the tool-using LLM agent for a single MarketingRequest and writes execution trace."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        store: EvidenceStore,
        media: MediaAnalyzer,
        telemetry: TelemetryLogger,
        traces_dir: Path = TRACES_DIR,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.media = media
        self.telemetry = telemetry
        self.traces_dir = traces_dir
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self._rate_locks: dict[str, asyncio.Lock] = {}
        self._last_req_ts: dict[str, float] = {}
        self._exhausted_models: set[str] = set()

    def _select_model(self, ev: CaseEvidence) -> str:
        """Route complex A/B/block/creative-clearance/audit cases to complex_model when distinct."""
        if self.cfg.complex_model == self.cfg.agent_model:
            return self.cfg.agent_model
        q_low = ev.request.question.lower()
        has_ab = bool(ev.ab_tests)
        has_vseg = bool(ev.video_segments_by_delivery)
        has_special_clause = any(
            kw in q_low
            for kw in (
                "no partial",
                "full-budget",
                "worst-case",
                "trafficking note",
                "signed storefront",
                "placement approval requires",
                "propose",
                "follow-up",
                "isolate",
                "test slot",
                "report by",
                "settled count of zero",
            )
        )
        has_long_limit_note = any(len(lim.get("reason", "")) > 95 for lim in ev.all_visible_ad_limits)
        if has_ab or has_vseg or has_special_clause or has_long_limit_note:
            return self.cfg.complex_model
        return self.cfg.agent_model

    async def _pace_model(self, model: str) -> None:
        lock = self._rate_locks.setdefault(model, asyncio.Lock())
        is_heavy_gemini = (
            self.cfg.provider == "gemini"
            and "lite" not in model.lower()
            and model == self.cfg.complex_model
        )
        min_gap = 12.5 if is_heavy_gemini else self.cfg.min_request_interval_s
        async with lock:
            now = time.monotonic()
            last = self._last_req_ts.get(model, 0.0)
            wait = min_gap - (now - last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_req_ts[model] = time.monotonic()

    async def run_case(self, client: Any, req: MarketingRequest) -> tuple[CasePlan, dict[str, Any]]:
        """Execute tool-calling agent + deterministic verification for one request."""
        ev = self.store.get_case_evidence(req)
        chosen_model = self._select_model(ev)
        trace: dict[str, Any] = {
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "as_of": req.as_of,
            "model": chosen_model,
            "tool_calls": [],
            "validation_attempts": [],
            "fallback_used": False,
        }

        # Pre-fetch deterministic baseline evidence & metrics so the agent can act in 1-2 turns
        baseline_evidence = _serialize_case_evidence(ev, include_peer_ads=True)
        baseline_cands = evaluate_candidates(ev, ParsedCaseConstraints())
        baseline_allocs, baseline_unalloc = solve_allocations(ev, baseline_cands, ParsedCaseConstraints())
        baseline_ab = {
            cid: _analyze_ab_comparison_tool(ev, self.store, cid)
            for cid in sorted(ev.ab_tests.keys())
        }
        baseline_sens = {
            f"{cand.ad_id}@{cand.scope_id}": compute_sensitivity(
                cand.secondary_num,
                cand.secondary_den,
                req.secondary_operator,
                req.secondary_limit_pct,
                delta_bad=1,
            )
            for cand in baseline_cands
            if cand.secondary_num is not None and cand.secondary_den
        }
        # Include any already-cached media descriptions for ads in this case
        cached_media = {
            aid: self.media.get_cached(ad["media_path"])
            for aid, ad in ev.ads_by_id.items()
            if ad.get("media_path") and self.media.get_cached(ad["media_path"]) is not None
        }
        initial_context = {
            "evidence": baseline_evidence,
            "baseline_allocations": [a.model_dump() for a in baseline_allocs],
            "baseline_unallocated_usd": baseline_unalloc,
            "baseline_decision_metrics": [d.model_dump() for d in build_decision_metrics(ev, baseline_cands)],
            "baseline_sensitivity_plus_one": baseline_sens,
            "visible_ab_comparisons": baseline_ab,
            "cached_media_descriptions": cached_media,
        }

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    build_case_user_prompt(req)
                    + "\n\nPre-loaded as_of-filtered evidence & baseline calculations:\n"
                    + json.dumps(initial_context, ensure_ascii=False)
                ),
            },
        ]

        last_constraints = ParsedCaseConstraints()
        last_cands = evaluate_candidates(ev, last_constraints)
        plan: CasePlan | None = None

        max_turns = 10
        validation_retries = 0

        for turn_idx in range(max_turns):
            resp, active_model = await self._chat_with_backoff(client, messages, req.case_id, model=chosen_model)
            chosen_model = active_model
            trace["model"] = active_model
            msg = resp.choices[0].message

            if msg.tool_calls:
                if hasattr(msg, "model_dump"):
                    messages.append(msg.model_dump(exclude_none=True))
                else:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in msg.tool_calls
                            ],
                        }
                    )
                for tc in msg.tool_calls:
                    fname = tc.function.name
                    try:
                        fargs = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        fargs = {}

                    tool_out, last_constraints, last_cands = await self._dispatch_tool(
                        client, ev, fname, fargs, last_constraints, last_cands
                    )
                    trace["tool_calls"].append(
                        {"turn": turn_idx, "tool": fname, "args": fargs}
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(tool_out, ensure_ascii=False),
                        }
                    )
                continue

            # Final JSON synthesis attempt
            raw_content = _strip_json_fences(msg.content or "")
            messages.append({"role": "assistant", "content": raw_content})
            try:
                draft = AgentDecisionDraft.model_validate_json(raw_content)
                last_constraints = draft.parsed_constraints
                last_cands = evaluate_candidates(ev, last_constraints)
                allocs, unalloc = solve_allocations(ev, last_cands, last_constraints)
                dms = build_decision_metrics(ev, last_cands)

                # Attach any extra per-candidate fields (forecasts, sensitivity) if provided
                if draft.decision_metric_extras:
                    dm_by_key = {f"{d.ad_variant_id}@{d.scope.scope_id}": d for d in dms}
                    for key, extras in draft.decision_metric_extras.items():
                        if key in dm_by_key and isinstance(extras, dict):
                            for ek, ev_val in extras.items():
                                setattr(dm_by_key[key], ek, ev_val)

                # Attach deterministic test feasibility on proposed comparisons only when prices/deadlines exist
                comps = list(draft.comparisons_json)
                if last_constraints.test_spec:
                    feas = compute_test_feasibility(last_constraints.test_spec, float(unalloc))
                    for cp in comps:
                        if cp.status == "proposed":
                            if "estimated_cost_usd" in feas:
                                cp.estimated_cost_usd = feas["estimated_cost_usd"]
                                cp.available_for_test_usd = feas["available_for_test_usd"]
                                cp.fits_budget = feas["fits_budget"]
                            else:
                                cp.estimated_cost_usd = None
                                cp.available_for_test_usd = None
                                cp.fits_budget = None
                            if "fits_deadline" in feas:
                                cp.fits_deadline = feas["fits_deadline"]
                            else:
                                cp.fits_deadline = None
                else:
                    for cp in comps:
                        cp.estimated_cost_usd = None
                        cp.available_for_test_usd = None
                        cp.fits_budget = None
                        cp.fits_deadline = None

                candidate_plan = CasePlan(
                    case_id=req.case_id,
                    allocations_json=allocs,
                    unallocated_budget_usd=unalloc,
                    decision_metrics_json=dms,
                    creative_recommendations_json=draft.creative_recommendations_json,
                    comparisons_json=comps,
                    evidence_refs_json=draft.evidence_refs_json,
                    rationale=draft.rationale,
                )
                errs = validate_case_plan(candidate_plan, ev, last_cands, last_constraints)
                trace["validation_attempts"].append({"turn": turn_idx, "errors": errs})
                if not errs:
                    plan = candidate_plan
                    break
                err_msg = (
                    "Validation failed with these exact errors. Fix them and return the corrected JSON object.\n"
                    f"Note: deterministic solver produced allocations={json.dumps([a.model_dump() for a in allocs])}, "
                    f"unallocated_budget_usd={unalloc}.\n- "
                    + "\n- ".join(errs)
                )
            except Exception as exc:
                trace["validation_attempts"].append({"turn": turn_idx, "errors": [str(exc)]})
                err_msg = f"JSON schema parsing failed: {exc}. Return ONLY valid JSON matching AgentDecisionDraft."

            validation_retries += 1
            if validation_retries > 2:
                break
            messages.append({"role": "user", "content": err_msg})

        if plan is None:
            trace["fallback_used"] = True
            plan, last_cands = build_deterministic_fallback_plan(ev, last_constraints)

        trace["final_constraints"] = last_constraints.model_dump()
        trace["final_plan"] = plan.model_dump()
        trace_path = self.traces_dir / f"{req.case_id}.json"
        trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
        return plan, trace

    def _next_available_model(self, preferred: str) -> str:
        """Pick preferred model unless its daily quota is exhausted, then fall back across configured models."""
        candidates = [preferred, *self.cfg.fallback_models]
        for m in candidates:
            if m not in self._exhausted_models:
                return m
        return preferred

    async def _chat_with_backoff(
        self,
        client: Any,
        messages: list[dict[str, Any]],
        case_id: str,
        *,
        model: str | None = None,
    ) -> tuple[Any, str]:
        target_model = self._next_available_model(model or self.cfg.agent_model)
        delay = 2.0
        last_exc: Exception | None = None
        attempt = 0
        switches = 0
        while attempt <= self.cfg.max_retries:
            try:
                await self._pace_model(target_model)
                kwargs: dict[str, Any] = {
                    "model": target_model,
                    "messages": messages,
                    "tools": TOOL_DEFINITIONS,
                    "tool_choice": "auto",
                    "temperature": self.cfg.temperature,
                    "timeout": self.cfg.request_timeout_s,
                }
                resp = await client.chat.completions.create(**kwargs)
                usage = resp.usage
                self.telemetry.record_call(
                    phase="agent_reasoning",
                    case_id=case_id,
                    provider=self.cfg.provider,
                    model=target_model,
                    input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                )
                return resp, target_model
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                status_code = getattr(exc, "status_code", None)
                if status_code in (400, 401, 403, 404):
                    break
                # Detect daily quota (RPD) exhaustion or repeated 503 unavailability -> switch to next fallback model
                if "PerDay" in err_str or "per day" in err_str.lower() or (status_code == 503 and attempt >= 2):
                    if "PerDay" in err_str or "per day" in err_str.lower():
                        self._exhausted_models.add(target_model)
                    nxt = next((m for m in [self.cfg.agent_model, *self.cfg.fallback_models] if m != target_model and m not in self._exhausted_models), None)
                    if nxt and switches < 6:
                        target_model = nxt
                        switches += 1
                        continue
                    if "PerDay" in err_str or "per day" in err_str.lower():
                        break
                if attempt < self.cfg.max_retries:
                    wait_s = delay
                    m = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
                    if m:
                        wait_s = max(wait_s, float(m.group(1)) + 1.0)
                    await asyncio.sleep(wait_s)
                    delay = min(60.0, delay * 2.0)
                attempt += 1
        raise RuntimeError(f"LLM API failed for {case_id} after retries: {last_exc}")

    async def _dispatch_tool(
        self,
        client: Any,
        ev: CaseEvidence,
        fname: str,
        fargs: dict[str, Any],
        constraints: ParsedCaseConstraints,
        cands: list[CandidateEvaluation],
    ) -> tuple[dict[str, Any], ParsedCaseConstraints, list[CandidateEvaluation]]:
        if fname == "get_case_evidence":
            return (
                _serialize_case_evidence(ev, include_peer_ads=bool(fargs.get("include_peer_ads", True))),
                constraints,
                cands,
            )

        if fname == "inspect_creative_asset":
            ad_id = str(fargs.get("ad_id", ""))
            ad = ev.ads_by_id.get(ad_id) or self.store.ad_by_id.get(ad_id)
            if not ad:
                return {"error": f"Unknown ad_id {ad_id}"}, constraints, cands
            crop_pct = fargs.get("crop_top_pct")
            ts_range = fargs.get("timestamp_range_ms")
            media_info = await self.media.analyze_asset(
                client,
                ad["media_path"],
                case_id=ev.request.case_id,
                segment_timestamps_ms=ts_range,
                crop_top_pct=crop_pct,
            )
            # Include any visible video segment metrics for deliveries using this ad
            vsegs = [
                {
                    "delivery_id": d["delivery_id"],
                    "segments": ev.video_segments_by_delivery.get(d["delivery_id"], []),
                }
                for d in ev.deliveries
                if d["ad_id"] == ad_id and ev.video_segments_by_delivery.get(d["delivery_id"])
            ]
            return (
                {
                    "ad_id": ad_id,
                    "ad_source": ad["ad_source"],
                    "brand": ad["brand"],
                    "ad_copy": ad["ad_copy"],
                    "cta": ad["cta"],
                    "media_path": ad["media_path"],
                    "media_analysis": media_info,
                    "video_segment_metrics": vsegs,
                },
                constraints,
                cands,
            )

        if fname == "analyze_ab_comparison":
            comp_id = str(fargs.get("comparison_id", ""))
            return _analyze_ab_comparison_tool(ev, self.store, comp_id), constraints, cands

        if fname == "solve_budget_and_metrics":
            raw_c = fargs.get("parsed_constraints", {})
            try:
                new_constraints = ParsedCaseConstraints.model_validate(raw_c or {})
            except Exception as exc:
                return {"error": f"Invalid parsed_constraints payload: {exc}"}, constraints, cands
            new_cands = evaluate_candidates(ev, new_constraints)
            allocs, unalloc = solve_allocations(ev, new_cands, new_constraints)
            dms = build_decision_metrics(ev, new_cands)

            sens_map: dict[str, Any] = {}
            for cand in new_cands:
                if cand.secondary_num is not None and cand.secondary_den:
                    sens_map[f"{cand.ad_id}@{cand.scope_id}"] = compute_sensitivity(
                        cand.secondary_num,
                        cand.secondary_den,
                        ev.request.secondary_operator,
                        ev.request.secondary_limit_pct,
                        delta_bad=1,
                    )

            test_feas = (
                compute_test_feasibility(new_constraints.test_spec, float(unalloc))
                if new_constraints.test_spec
                else None
            )

            out = {
                "allocations_json": [a.model_dump() for a in allocs],
                "unallocated_budget_usd": unalloc,
                "decision_metrics_json": [d.model_dump() for d in dms],
                "candidate_diagnostics": [
                    {
                        "ad_id": c.ad_id,
                        "scope_id": c.scope_id,
                        "eligible_for_funding": c.eligible_for_funding,
                        "effective_cap_usd": c.effective_cap_usd,
                        "disqualification_reasons": c.disqualification_reasons,
                        "net_value_per_dollar": round(c.net_value_per_dollar, 4)
                        if c.net_value_per_dollar is not None
                        else None,
                        "projected_block_outcomes": c.projected_block_outcomes,
                        "projected_block_net_value": c.projected_block_net_value,
                        "outcome_report_ids": c.outcome_report_ids,
                        "secondary_report_ids": c.secondary_report_ids,
                    }
                    for c in new_cands
                ],
                "sensitivity_plus_one_bad_event": sens_map,
                "test_feasibility": test_feas,
            }
            return out, new_constraints, new_cands

        return {"error": f"Unknown tool {fname}"}, constraints, cands
