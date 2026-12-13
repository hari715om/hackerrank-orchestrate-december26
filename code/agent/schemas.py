"""Pydantic schemas for requests, parsed constraints, tool outputs, and output.csv rows."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float | int


class PrimaryMetric(BaseModel):
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float | int
    meets_limit: bool | None


class DecisionMetricItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | int | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendationItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str


class CasePlan(BaseModel):
    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float | int
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str


class BlockQuoteOption(BaseModel):
    ad_id: str
    scope_id: str | None = None
    block_price_usd: float
    signed_contribution_per_outcome_usd: float | None = None
    source_id: str | None = None


class TestSpec(BaseModel):
    arm_media_usd: float | None = None
    setup_fee_usd: float = 0.0
    sample_per_arm: int | None = None
    daily_cap_per_arm: int | None = None
    review_days: int | None = None
    start_date: str | None = None
    test_result_deadline: str | None = None
    talent_clearance_date: str | None = None


class PartialAuditCohort(BaseModel):
    ad_id: str
    scope_id: str | None = None
    total_cohort: int
    adjudicated_count: int
    unresolved_count: int
    observed_bad_count: int
    worst_case_limit_pct: float | None = None


class ParsedCaseConstraints(BaseModel):
    """Structured operational constraints extracted from question + ad_limits.reason."""

    min_confirmed_outcomes: int | None = None
    indivisible_block_mode: bool = False
    full_budget_single_choice_mode: bool = False
    bundle_blocks_together: bool = False
    strict_secondary_inequality: bool = False
    excluded_ad_ids: list[str] = Field(default_factory=list)
    required_creative_ad_ids: list[str] = Field(default_factory=list)
    signed_contributions_per_ad: dict[str, float] = Field(default_factory=dict)
    block_quotes: list[BlockQuoteOption] = Field(default_factory=list)
    test_spec: TestSpec | None = None
    partial_audit: PartialAuditCohort | None = None
    conditional_test_if_zero_outcomes_ad: str | None = None
    referenced_delivery_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_collections(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        for k in ("excluded_ad_ids", "required_creative_ad_ids", "block_quotes", "referenced_delivery_ids", "notes"):
            if data.get(k) is None:
                data[k] = []
        if data.get("signed_contributions_per_ad") is None:
            data["signed_contributions_per_ad"] = {}
        for bk in ("indivisible_block_mode", "full_budget_single_choice_mode", "bundle_blocks_together", "strict_secondary_inequality"):
            if data.get(bk) is None:
                data[bk] = False
        return data


class AgentDecisionDraft(BaseModel):
    """Structured final response produced by the LLM agent."""

    parsed_constraints: ParsedCaseConstraints = Field(default_factory=ParsedCaseConstraints)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str
    decision_metric_extras: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_null_draft_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if data.get("parsed_constraints") is None:
            data["parsed_constraints"] = {}
        for k in ("creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
            if data.get(k) is None:
                data[k] = []
        if data.get("decision_metric_extras") is None:
            data["decision_metric_extras"] = {}
        return data
