"""Unit and regression tests for deterministic evidence_db and calculator."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import MARKETING_REQUESTS_CSV, SAMPLE_OUTPUT_CSV, SAMPLE_REQUESTS_CSV
from agent.schemas import BlockQuoteOption, ParsedCaseConstraints, PartialAuditCohort, TestSpec
from tools.calculator import (
    build_decision_metrics,
    compute_sensitivity,
    compute_test_feasibility,
    evaluate_candidates,
    solve_allocations,
)
from tools.evidence_db import EvidenceStore, load_requests_csv


class TestCoreDeterministic(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = EvidenceStore()
        cls.sample_reqs = load_requests_csv(SAMPLE_REQUESTS_CSV)
        with SAMPLE_OUTPUT_CSV.open("r", encoding="utf-8") as fh:
            cls.sample_outs = {r["case_id"]: r for r in csv.DictReader(fh)}

    def test_all_37_samples_allocations_and_metrics(self) -> None:
        self.assertEqual(len(self.sample_reqs), 37)
        failures: list[str] = []

        for req in self.sample_reqs:
            ev = self.store.get_case_evidence(req)
            cands = evaluate_candidates(ev)
            allocs, unalloc = solve_allocations(ev, cands)
            dms = build_decision_metrics(ev, cands)

            expected = self.sample_outs[req.case_id]
            exp_allocs = sorted(
                (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                for a in json.loads(expected["allocations_json"])
            )
            got_allocs = sorted(
                (a.ad_variant_id, a.scope.scope_id, float(a.allocation_usd))
                for a in allocs
            )
            exp_unalloc = float(expected["unallocated_budget_usd"])

            if got_allocs != exp_allocs or abs(float(unalloc) - exp_unalloc) > 1e-6:
                failures.append(
                    f"{req.case_id} alloc mismatch: got={got_allocs} unalloc={unalloc} vs exp={exp_allocs} unalloc={exp_unalloc}"
                )

            exp_dms = {
                (d["ad_variant_id"], d["scope"]["scope_id"]): d
                for d in json.loads(expected["decision_metrics_json"])
            }
            got_dms = {(d.ad_variant_id, d.scope.scope_id): d for d in dms}

            for key, ed in exp_dms.items():
                gd = got_dms.get(key)
                if gd is None:
                    failures.append(f"{req.case_id} missing decision_metric for {key}")
                    continue
                if gd.primary.status != ed["primary"]["status"]:
                    failures.append(f"{req.case_id} {key} primary status {gd.primary.status} != {ed['primary']['status']}")
                if ed["primary"]["value"] is not None and gd.primary.value is not None:
                    if abs(float(gd.primary.value) - float(ed["primary"]["value"])) > 0.02:
                        failures.append(f"{req.case_id} {key} primary val {gd.primary.value} != {ed['primary']['value']}")
                if gd.secondary.status != ed["secondary"]["status"]:
                    failures.append(f"{req.case_id} {key} sec status {gd.secondary.status} != {ed['secondary']['status']}")
                if gd.secondary.meets_limit != ed["secondary"]["meets_limit"]:
                    failures.append(f"{req.case_id} {key} meets_limit {gd.secondary.meets_limit} != {ed['secondary']['meets_limit']}")
                if ed["secondary"]["value"] is not None and gd.secondary.value is not None:
                    if abs(float(gd.secondary.value) - float(ed["secondary"]["value"])) > 0.02:
                        failures.append(f"{req.case_id} {key} sec val {gd.secondary.value} != {ed['secondary']['value']}")

        self.assertEqual(failures, [], "\n" + "\n".join(failures))

    def test_test_feasibility_math(self) -> None:
        # Matches ad-limit_10 pattern in case_50
        spec = TestSpec(
            arm_media_usd=22.0,
            setup_fee_usd=6.0,
            sample_per_arm=15,
            daily_cap_per_arm=18,
            review_days=2,
            start_date="2026-01-28",
            test_result_deadline="2026-01-31",
        )
        res = compute_test_feasibility(spec, available_budget_usd=51.0)
        self.assertEqual(res["estimated_cost_usd"], 50)
        self.assertTrue(res["fits_budget"])
        self.assertEqual(res["delivery_days"], 1)
        self.assertEqual(res["result_date"], "2026-01-31")
        self.assertTrue(res["fits_deadline"])

    def test_sensitivity_math(self) -> None:
        # Matches case_25: 47/50 verified = 94% (>= 94% floor); 1 fewer -> 92%
        s = compute_sensitivity(numerator=1, denominator=20, operator="<=", limit_pct=8.0, delta_bad=1)
        self.assertEqual(s["current_rate_pct"], 5.0)
        self.assertEqual(s["stressed_rate_pct"], 10.0)
        self.assertFalse(s["passes_after_delta"])
        self.assertEqual(s["max_tolerable_events"], 1)
        self.assertEqual(s["additional_tolerable_events"], 0)

    def test_scored_edge_cases_deterministic_math(self) -> None:
        scored = {r.case_id: r for r in load_requests_csv(MARKETING_REQUESTS_CSV)}

        # 1. Temporal cutoff & supersession (case_409: as_of=2026-01-29 excludes 2026-01-30 limits)
        ev409 = self.store.get_case_evidence(scored["case_409"])
        self.assertEqual(ev409.active_ad_limits[("scope_1281", "ad_213")]["limit_id"], "ad-limit_897")
        self.assertNotIn("ad-limit_894", ev409.valid_source_ids)
        self.assertEqual(
            ev409.outcome_reports_by_delivery["delivery_2238"]["confirmed_eligible_kit_request"]["report_id"],
            "outcome-report_5260",
        )

        # 2. Swapped-winner paired cases (case_37 vs case_526)
        ev37 = self.store.get_case_evidence(scored["case_37"])
        a37, _ = solve_allocations(ev37, evaluate_candidates(ev37))
        ev526 = self.store.get_case_evidence(scored["case_526"])
        a526, _ = solve_allocations(ev526, evaluate_candidates(ev526))
        self.assertEqual(a37[0].ad_variant_id, "ad_98")
        self.assertEqual(a526[0].ad_variant_id, "ad_97")

        # 3. Indivisible block quotes (case_54: ad_41=$150 vs ad_42=$71)
        ev54 = self.store.get_case_evidence(scored["case_54"])
        c54 = ParsedCaseConstraints(
            indivisible_block_mode=True,
            block_quotes=[
                BlockQuoteOption(ad_id="ad_41", scope_id="scope_336", block_price_usd=150.0),
                BlockQuoteOption(ad_id="ad_42", scope_id="scope_336", block_price_usd=71.0),
            ],
        )
        cands54 = evaluate_candidates(ev54, c54)
        a54, u54 = solve_allocations(ev54, cands54, c54)
        self.assertEqual(len(a54), 1)
        self.assertEqual(a54[0].ad_variant_id, "ad_41")
        self.assertEqual(a54[0].allocation_usd, 150)
        self.assertEqual(u54, 10)

        # 4. Partial adjudication worst-case bounds (case_643: 1 observed + 2 unresolved = 3% > 2% limit)
        ev643 = self.store.get_case_evidence(scored["case_643"])
        c643 = ParsedCaseConstraints(
            partial_audit=PartialAuditCohort(
                ad_id="ad_191",
                scope_id="scope_1464",
                total_cohort=100,
                adjudicated_count=98,
                unresolved_count=2,
                observed_bad_count=1,
                worst_case_limit_pct=2.0,
            )
        )
        cands643 = {c.ad_id: c for c in evaluate_candidates(ev643, c643)}
        self.assertFalse(cands643["ad_191"].eligible_for_funding)
        self.assertFalse(cands643["ad_191"].meets_limit)

        # 5. Multi-delivery pooling in same (scope_id, ad_id) (case_58)
        ev58 = self.store.get_case_evidence(scored["case_58"])
        cands58 = {(c.scope_id, c.ad_id): c for c in evaluate_candidates(ev58)}
        pooled = cands58[("scope_241", "ad_184")]
        self.assertEqual(len(pooled.delivery_ids), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
