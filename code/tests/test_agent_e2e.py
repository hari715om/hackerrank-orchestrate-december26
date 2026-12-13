"""Mocked end-to-end tests for orchestrator tool calls, validation retries, fallback, CSV writer, and evaluator."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import SAMPLE_REQUESTS_CSV, RuntimeConfig
from agent.orchestrator import CampaignAgentOrchestrator
from evaluation.main import run_evaluation
from main import write_plans_csv
from tools.evidence_db import EvidenceStore, load_requests_csv
from tools.media_analyzer import MediaAnalyzer
from utils.telemetry import TelemetryLogger, write_usage_report


class _FakeToolCall:
    def __init__(self, tc_id: str, name: str, arguments: dict) -> None:
        self.id = tc_id
        self.function = SimpleNamespace(name=name, arguments=json.dumps(arguments))


class _FakeClient:
    """Simulates a 3-turn tool-calling conversation (evidence -> solve -> bad citation retry -> valid draft)."""

    def __init__(self) -> None:
        self.turn = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.turn += 1
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50)
        if self.turn == 1:
            msg = SimpleNamespace(
                content="",
                tool_calls=[_FakeToolCall("tc_1", "get_case_evidence", {"include_peer_ads": True})],
            )
        elif self.turn == 2:
            msg = SimpleNamespace(
                content="",
                tool_calls=[
                    _FakeToolCall("tc_2", "analyze_ab_comparison", {"comparison_id": "ab-test_01"}),
                    _FakeToolCall("tc_3", "solve_budget_and_metrics", {"parsed_constraints": {}}),
                ],
            )
        elif self.turn == 3:
            # Intentionally return an invalid future/unknown source_id to verify validator retry!
            bad_draft = {
                "parsed_constraints": {},
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [{"source_id": "nonexistent_future_report_9999", "detail": "bad"}],
                "rationale": "Bad citation test.",
            }
            msg = SimpleNamespace(content=json.dumps(bad_draft), tool_calls=None)
        else:
            good_draft = {
                "parsed_constraints": {},
                "creative_recommendations_json": [
                    {
                        "ad_variant_id": "ad_13",
                        "element": "video opening",
                        "proposed_change": "Open with the phone shot and Order ahead in the app.",
                        "reference": "00:03–00:04",
                        "source_id": "video-segment_02",
                    }
                ],
                "comparisons_json": [
                    {
                        "status": "analyzed",
                        "comparison_id": "ab-test_01",
                        "arms": ["arm_01", "arm_02"],
                        "varied": ["video vs text"],
                        "held_fixed": ["copy", "CTA", "audience"],
                        "finding": "Video $6/order failed 12% uninstall limit; text $9/order passed at 4%.",
                    }
                ],
                "evidence_refs_json": [
                    {"source_id": "case_01", "detail": "$180 budget, 10% uninstall ceiling"},
                    {"source_id": "ab-test_01", "detail": "Boston video vs text test"},
                ],
                "rationale": "Book Boston text ad_12 ($55) and Seattle video ad_13 ($110); leave $15 unallocated.",
            }
            msg = SimpleNamespace(content=json.dumps(good_draft), tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


class TestAgentE2EMocked(unittest.TestCase):
    def test_orchestrator_retry_csv_eval_and_usage(self) -> None:
        store = EvidenceStore()
        case_01 = [r for r in load_requests_csv(SAMPLE_REQUESTS_CSV) if r.case_id == "case_01"][0]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = RuntimeConfig(
                provider="mock",
                api_key="mock-key",
                base_url=None,
                agent_model="gpt-4o-mini",
                complex_model="gpt-4o-mini",
                fallback_models=(),
                vision_model="gpt-4o-mini",
                eval_model="gpt-4o-mini",
                max_concurrency=1,
                min_request_interval_s=0.0,
                request_timeout_s=10.0,
                max_retries=1,
                temperature=0.0,
            )
            telemetry = TelemetryLogger(ledger_path=tmp_path / "usage.jsonl")
            media = MediaAnalyzer(cfg, telemetry, index_path=tmp_path / "media_index.json")
            orch = CampaignAgentOrchestrator(cfg, store, media, telemetry, traces_dir=tmp_path / "traces")
            client = _FakeClient()

            plan, trace = asyncio.run(orch.run_case(client, case_01))
            self.assertFalse(trace["fallback_used"])
            self.assertEqual(len(trace["validation_attempts"]), 2)
            self.assertTrue(len(trace["validation_attempts"][0]["errors"]) > 0)
            self.assertEqual(trace["validation_attempts"][1]["errors"], [])
            self.assertEqual(plan.unallocated_budget_usd, 15)

            req_csv = tmp_path / "req.csv"
            with SAMPLE_REQUESTS_CSV.open("r", encoding="utf-8") as src:
                lines = src.read().splitlines()
            req_csv.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8", newline="\n")

            out_csv = tmp_path / "out.csv"
            write_plans_csv([plan], out_csv)

            eval_md = tmp_path / "evaluation.md"
            verdicts = run_evaluation(
                requests_csv=req_csv,
                output_csv=out_csv,
                traces_dir=tmp_path / "traces",
                report_path=eval_md,
            )
            self.assertEqual(len(verdicts), 1)
            self.assertEqual(verdicts[0].verdict, "PASS")

            usage_md = tmp_path / "usage_report.md"
            write_usage_report(usage_md, num_requests=1, ledger_path=tmp_path / "usage.jsonl")
            self.assertIn("gpt-4o-mini", usage_md.read_text(encoding="utf-8"))
            self.assertIn("case_01", eval_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
