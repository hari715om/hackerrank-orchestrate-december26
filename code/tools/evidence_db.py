"""Deterministic evidence retrieval from CSVs, campaign briefs, and 8 SQLite databases."""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import BRIEFS_DIR, SQLITE_FILES
from agent.schemas import MarketingRequest


def _opt_float(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def load_requests_csv(path: Path) -> list[MarketingRequest]:
    """Load marketing requests CSV into validated MarketingRequest models."""
    rows: list[MarketingRequest] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append(
                MarketingRequest(
                    case_id=raw["case_id"],
                    campaign_id=raw["campaign_id"],
                    question=raw["question"],
                    as_of=raw["as_of"],
                    decision_deadline=raw["decision_deadline"],
                    budget_usd=float(raw["budget_usd"]),
                    objective=raw["objective"],  # type: ignore[arg-type]
                    success_event=raw["success_event"],
                    outcome_value_usd=_opt_float(raw.get("outcome_value_usd")),
                    incentive_cost_usd=_opt_float(raw.get("incentive_cost_usd")),
                    secondary_metric=raw["secondary_metric"],
                    secondary_operator=raw["secondary_operator"],  # type: ignore[arg-type]
                    secondary_limit_pct=float(raw["secondary_limit_pct"]),
                )
            )
    return rows


def load_campaign_briefs() -> dict[str, dict[str, str]]:
    """Index all campaign_briefs/*.md by campaign_id."""
    briefs: dict[str, dict[str, str]] = {}
    for md_path in sorted(BRIEFS_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        match = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
        if not match:
            continue
        cid = match.group(1).strip()
        title_line = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else md_path.stem
        briefs[cid] = {
            "campaign_id": cid,
            "title": title_line,
            "file_name": md_path.name,
            "text": text,
        }
    return briefs


@dataclass
class CaseEvidence:
    """All as_of-filtered evidence for a single MarketingRequest."""

    request: MarketingRequest
    brief: dict[str, str]
    scopes: list[dict[str, Any]]
    ads_by_id: dict[str, dict[str, Any]]
    campaign_peer_ads: list[dict[str, Any]]
    deliveries: list[dict[str, Any]]
    active_ad_limits: dict[tuple[str, str], dict[str, Any]]
    all_visible_ad_limits: list[dict[str, Any]]
    scheduled_future_limits: list[dict[str, Any]]
    outcome_reports_by_delivery: dict[str, dict[str, dict[str, Any]]]
    secondary_reports_by_delivery: dict[str, dict[str, dict[str, Any]]]
    ab_tests: dict[str, list[dict[str, Any]]]
    video_segments_by_delivery: dict[str, list[dict[str, Any]]]
    referenced_deliveries: dict[str, dict[str, Any]] = field(default_factory=dict)
    valid_source_ids: dict[str, str] = field(default_factory=dict)


class EvidenceStore:
    """In-memory indexed store over the 8 SQLite files and 30 campaign briefs."""

    def __init__(self) -> None:
        self.briefs = load_campaign_briefs()
        self.case_scopes: list[dict[str, Any]] = self._read_table("case_scopes", "case_scopes")
        self.ad_limits: list[dict[str, Any]] = self._read_table("ad_limits", "ad_limits")
        self.ads: list[dict[str, Any]] = self._read_table("ads", "ads")
        self.deliveries: list[dict[str, Any]] = self._read_table("delivery_report", "delivery_report")
        self.outcome_reports: list[dict[str, Any]] = self._read_table("outcome_reports", "outcome_reports")
        self.secondary_reports: list[dict[str, Any]] = self._read_table("secondary_reports", "secondary_reports")
        self.ab_tests: list[dict[str, Any]] = self._read_table("ab_tests", "ab_tests")
        self.video_segments: list[dict[str, Any]] = self._read_table("video_segment_metrics", "video_segment_metrics")

        # Build fast lookup indices
        self.scopes_by_case: dict[str, list[dict[str, Any]]] = {}
        self.scope_by_id: dict[str, dict[str, Any]] = {}
        for row in self.case_scopes:
            self.scope_by_id[row["scope_id"]] = row
            if row["case_id"]:
                self.scopes_by_case.setdefault(row["case_id"], []).append(row)

        self.ad_by_id: dict[str, dict[str, Any]] = {r["ad_id"]: r for r in self.ads}
        self.ads_by_campaign: dict[str, list[dict[str, Any]]] = {}
        for r in self.ads:
            self.ads_by_campaign.setdefault(r["campaign_id"], []).append(r)

        self.delivery_by_id: dict[str, dict[str, Any]] = {r["delivery_id"]: r for r in self.deliveries}
        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = {}
        self.deliveries_by_ad: dict[str, list[dict[str, Any]]] = {}
        for r in self.deliveries:
            self.deliveries_by_scope.setdefault(r["scope_id"], []).append(r)
            self.deliveries_by_ad.setdefault(r["ad_id"], []).append(r)

        self.limits_by_scope: dict[str, list[dict[str, Any]]] = {}
        for r in self.ad_limits:
            self.limits_by_scope.setdefault(r["scope_id"], []).append(r)

        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = {}
        for r in self.outcome_reports:
            self.outcomes_by_delivery.setdefault(r["delivery_id"], []).append(r)

        self.secondary_by_delivery: dict[str, list[dict[str, Any]]] = {}
        for r in self.secondary_reports:
            self.secondary_by_delivery.setdefault(r["delivery_id"], []).append(r)

        self.ab_by_delivery: dict[str, list[dict[str, Any]]] = {}
        self.ab_by_comp: dict[str, list[dict[str, Any]]] = {}
        for r in self.ab_tests:
            self.ab_by_delivery.setdefault(r["delivery_id"], []).append(r)
            self.ab_by_comp.setdefault(r["comparison_id"], []).append(r)

        self.vseg_by_delivery: dict[str, list[dict[str, Any]]] = {}
        for r in self.video_segments:
            self.vseg_by_delivery.setdefault(r["delivery_id"], []).append(r)

    @staticmethod
    def _read_table(db_key: str, table_name: str) -> list[dict[str, Any]]:
        conn = sqlite3.connect(SQLITE_FILES[db_key])
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(f'SELECT * FROM "{table_name}"').fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def _latest_outcomes_for_delivery(self, delivery_id: str, as_of: str) -> dict[str, dict[str, Any]]:
        """Return latest visible outcome/funnel report per event on or before as_of."""
        best: dict[str, dict[str, Any]] = {}
        for row in self.outcomes_by_delivery.get(delivery_id, []):
            if row["reported_on"] > as_of:
                continue
            ev = row["event"]
            prev = best.get(ev)
            if prev is None or (row["reported_on"], row["report_id"]) > (prev["reported_on"], prev["report_id"]):
                best[ev] = row
        return best

    def _latest_secondary_for_delivery(self, delivery_id: str, as_of: str) -> dict[str, dict[str, Any]]:
        """Return latest visible secondary report per metric on or before as_of."""
        best: dict[str, dict[str, Any]] = {}
        for row in self.secondary_by_delivery.get(delivery_id, []):
            if row["reported_on"] > as_of:
                continue
            m = row["metric"]
            prev = best.get(m)
            if prev is None or (row["reported_on"], row["report_id"]) > (prev["reported_on"], prev["report_id"]):
                best[m] = row
        return best

    def get_delivery_bundle(self, delivery_id: str, as_of: str) -> dict[str, Any] | None:
        """Fetch a single delivery with its scope, ad, and as_of-filtered reports."""
        d = self.delivery_by_id.get(delivery_id)
        if not d or d["delivery_date"] > as_of:
            return None
        return {
            "delivery": d,
            "scope": self.scope_by_id.get(d["scope_id"]),
            "ad": self.ad_by_id.get(d["ad_id"]),
            "outcomes": self._latest_outcomes_for_delivery(delivery_id, as_of),
            "secondary": self._latest_secondary_for_delivery(delivery_id, as_of),
            "video_segments": [
                v for v in self.vseg_by_delivery.get(delivery_id, []) if v["reported_on"] <= as_of
            ],
        }

    def get_case_evidence(self, req: MarketingRequest) -> CaseEvidence:
        """Assemble complete as_of-filtered evidence bundle for one MarketingRequest."""
        as_of = req.as_of
        brief = self.briefs.get(req.campaign_id, {"campaign_id": req.campaign_id, "title": "", "text": ""})
        scopes = sorted(self.scopes_by_case.get(req.case_id, []), key=lambda s: s["scope_id"])
        scope_ids = {s["scope_id"] for s in scopes}

        valid_source_ids: dict[str, str] = {
            req.case_id: f"case request cutoff {as_of}",
            req.campaign_id: "campaign brief",
        }
        for s in scopes:
            valid_source_ids[s["scope_id"]] = f"scope ({s['region']}, eligible={s['eligible']})"

        # Visible deliveries in case scopes
        deliveries: list[dict[str, Any]] = []
        for sid in sorted(scope_ids):
            for d in self.deliveries_by_scope.get(sid, []):
                if d["delivery_date"] <= as_of:
                    deliveries.append(d)
                    valid_source_ids[d["delivery_id"]] = f"delivery on {d['delivery_date']}"

        # Visible ad_limits in case scopes
        all_visible_limits: list[dict[str, Any]] = []
        active_limits: dict[tuple[str, str], dict[str, Any]] = {}
        scheduled_future_limits: list[dict[str, Any]] = []
        for sid in sorted(scope_ids):
            for lim in self.limits_by_scope.get(sid, []):
                if lim["reported_on"] > as_of:
                    continue
                all_visible_limits.append(lim)
                valid_source_ids[lim["limit_id"]] = f"ad_limit reported {lim['reported_on']}, effective {lim['effective_on']}"
                key = (lim["scope_id"], lim["ad_id"])
                if lim["effective_on"] <= as_of:
                    prev = active_limits.get(key)
                    if prev is None or (lim["effective_on"], lim["reported_on"], lim["limit_id"]) > (
                        prev["effective_on"],
                        prev["reported_on"],
                        prev["limit_id"],
                    ):
                        active_limits[key] = lim
                else:
                    scheduled_future_limits.append(lim)

        # Reports and video segments per delivery
        outcomes_by_del: dict[str, dict[str, dict[str, Any]]] = {}
        secondary_by_del: dict[str, dict[str, dict[str, Any]]] = {}
        vsegs_by_del: dict[str, list[dict[str, Any]]] = {}
        comp_ids: set[str] = set()

        for d in deliveries:
            did = d["delivery_id"]
            outs = self._latest_outcomes_for_delivery(did, as_of)
            outcomes_by_del[did] = outs
            for o in outs.values():
                valid_source_ids[o["report_id"]] = f"outcome/funnel report {o['reported_on']}"

            secs = self._latest_secondary_for_delivery(did, as_of)
            secondary_by_del[did] = secs
            for sr in secs.values():
                valid_source_ids[sr["report_id"]] = f"secondary report {sr['reported_on']}"

            vsegs = [v for v in self.vseg_by_delivery.get(did, []) if v["reported_on"] <= as_of]
            if vsegs:
                vsegs.sort(key=lambda x: x["segment_start_ms"])
                vsegs_by_del[did] = vsegs
                for v in vsegs:
                    valid_source_ids[v["segment_report_id"]] = f"video segment {v['reported_on']}"

            for ab in self.ab_by_delivery.get(did, []):
                if ab["reported_on"] <= as_of:
                    comp_ids.add(ab["comparison_id"])

        # A/B tests linked to case deliveries
        ab_tests: dict[str, list[dict[str, Any]]] = {}
        for cid in sorted(comp_ids):
            rows = [r for r in self.ab_by_comp.get(cid, []) if r["reported_on"] <= as_of]
            if rows:
                ab_tests[cid] = sorted(rows, key=lambda x: (x["arm_id"], x["delivery_id"]))
                valid_source_ids[cid] = f"ab_test reported {rows[0]['reported_on']}"
                for r in rows:
                    if r["delivery_id"] not in valid_source_ids:
                        bundle = self.get_delivery_bundle(r["delivery_id"], as_of)
                        if bundle:
                            valid_source_ids[r["delivery_id"]] = f"ab_test delivery {bundle['delivery']['delivery_date']}"
                            for o in bundle["outcomes"].values():
                                valid_source_ids[o["report_id"]] = f"outcome report {o['reported_on']}"
                            for sr in bundle["secondary"].values():
                                valid_source_ids[sr["report_id"]] = f"secondary report {sr['reported_on']}"

        # Referenced delivery IDs in question (e.g., delivery_1963) + peer ads for campaign
        referenced_deliveries: dict[str, dict[str, Any]] = {}
        for ref_did in re.findall(r"\bdelivery_\d+\b", req.question):
            bundle = self.get_delivery_bundle(ref_did, as_of)
            if bundle:
                referenced_deliveries[ref_did] = bundle
                valid_source_ids[ref_did] = f"referenced delivery {bundle['delivery']['delivery_date']}"
                if bundle["scope"]:
                    valid_source_ids[bundle["scope"]["scope_id"]] = "referenced scope"
                if bundle["ad"]:
                    valid_source_ids[bundle["ad"]["ad_id"]] = "referenced ad"
                for o in bundle["outcomes"].values():
                    valid_source_ids[o["report_id"]] = f"referenced outcome {o['reported_on']}"
                for sr in bundle["secondary"].values():
                    valid_source_ids[sr["report_id"]] = f"referenced secondary {sr['reported_on']}"

        campaign_ads = self.ads_by_campaign.get(req.campaign_id, [])
        peer_ads = [a for a in campaign_ads if a["ad_source"] == "peer"]
        for pa in peer_ads:
            valid_source_ids[pa["ad_id"]] = f"peer ad ({pa['brand']})"
            for pd in self.deliveries_by_ad.get(pa["ad_id"], []):
                if pd["delivery_date"] <= as_of and pd["delivery_id"] not in referenced_deliveries:
                    bundle = self.get_delivery_bundle(pd["delivery_id"], as_of)
                    if bundle:
                        referenced_deliveries[pd["delivery_id"]] = bundle
                        valid_source_ids[pd["delivery_id"]] = f"peer delivery {pd['delivery_date']}"
                        if bundle["scope"]:
                            valid_source_ids[bundle["scope"]["scope_id"]] = "peer scope"
                        for o in bundle["outcomes"].values():
                            valid_source_ids[o["report_id"]] = f"peer outcome {o['reported_on']}"
                        for sr in bundle["secondary"].values():
                            valid_source_ids[sr["report_id"]] = f"peer secondary {sr['reported_on']}"

        ads_by_id: dict[str, dict[str, Any]] = {}
        for a in campaign_ads:
            ads_by_id[a["ad_id"]] = a
            valid_source_ids[a["ad_id"]] = f"{a['ad_source']} ad ({a['brand']})"
        for d in deliveries:
            if d["ad_id"] in self.ad_by_id:
                ads_by_id[d["ad_id"]] = self.ad_by_id[d["ad_id"]]
                valid_source_ids[d["ad_id"]] = f"ad ({self.ad_by_id[d['ad_id']]['brand']})"

        return CaseEvidence(
            request=req,
            brief=brief,
            scopes=scopes,
            ads_by_id=ads_by_id,
            campaign_peer_ads=peer_ads,
            deliveries=deliveries,
            active_ad_limits=active_limits,
            all_visible_ad_limits=all_visible_limits,
            scheduled_future_limits=scheduled_future_limits,
            outcome_reports_by_delivery=outcomes_by_del,
            secondary_reports_by_delivery=secondary_by_del,
            ab_tests=ab_tests,
            video_segments_by_delivery=vsegs_by_del,
            referenced_deliveries=referenced_deliveries,
            valid_source_ids=valid_source_ids,
        )
