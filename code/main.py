"""CLI entry point to run the campaign agent on marketing_requests.csv -> output.csv."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import (
    CACHE_DIR,
    EVAL_DIR,
    MARKETING_REQUESTS_CSV,
    OUTPUT_CSV_PATH,
    SAMPLE_REQUESTS_CSV,
    TRACES_DIR,
    get_runtime_config,
)
from agent.orchestrator import CampaignAgentOrchestrator, build_deterministic_fallback_plan
from agent.schemas import CasePlan
from tools.evidence_db import EvidenceStore, load_requests_csv
from tools.media_analyzer import MediaAnalyzer
from utils.telemetry import TelemetryLogger, write_usage_report

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _serialize_comparison(c: Any) -> dict[str, Any]:
    d = c.model_dump()
    for opt_k in ("finding", "decision_rule", "estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
        if d.get(opt_k) is None:
            d.pop(opt_k, None)
    return d


def _serialize_creative(c: Any) -> dict[str, Any]:
    d = c.model_dump()
    for opt_k in ("reference", "reason", "source_id"):
        if d.get(opt_k) is None:
            d.pop(opt_k, None)
    return d


def write_plans_csv(plans: list[CasePlan], out_path: Path) -> None:
    """Write CasePlan records to UTF-8 LF CSV with compact single-line JSON fields."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(OUTPUT_COLUMNS)
        for p in plans:
            writer.writerow(
                [
                    p.case_id,
                    json.dumps([x.model_dump() for x in p.allocations_json], separators=(",", ":"), ensure_ascii=False),
                    p.unallocated_budget_usd,
                    json.dumps([x.model_dump() for x in p.decision_metrics_json], separators=(",", ":"), ensure_ascii=False),
                    json.dumps(
                        [_serialize_creative(x) for x in p.creative_recommendations_json],
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        [_serialize_comparison(x) for x in p.comparisons_json],
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ),
                    json.dumps([x.model_dump() for x in p.evidence_refs_json], separators=(",", ":"), ensure_ascii=False),
                    p.rationale,
                ]
            )


async def run_pipeline(
    input_csv: Path,
    output_csv: Path,
    *,
    limit: int | None = None,
    resume: bool = True,
    preindex_media: bool = True,
) -> list[CasePlan]:
    cfg = get_runtime_config()
    if cfg.provider == "unconfigured" or not cfg.api_key:
        raise RuntimeError(
            "No LLM API key found. Set OPENAI_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY "
            "in the environment or in a local .env file (excluded from submission)."
        )

    from openai import AsyncOpenAI

    store = EvidenceStore()
    requests = load_requests_csv(input_csv)
    if limit is not None:
        requests = requests[:limit]

    telemetry = TelemetryLogger()
    if not resume:
        telemetry.reset()

    media = MediaAnalyzer(cfg, telemetry)
    if preindex_media:
        vsegs_by_ad: dict[str, list[int]] = {}
        for d in store.deliveries:
            segs = store.vseg_by_delivery.get(d["delivery_id"], [])
            if segs:
                pts = vsegs_by_ad.setdefault(d["ad_id"], [])
                for s in segs:
                    pts.extend([s["segment_start_ms"] + 200, (s["segment_start_ms"] + s["segment_end_ms"]) // 2])
        vsegs_by_ad = {k: sorted(set(v))[:7] for k, v in vsegs_by_ad.items()}
        await media.preindex_all_media(store.ads, video_segments_by_ad=vsegs_by_ad)

    orch = CampaignAgentOrchestrator(cfg, store, media, telemetry)
    client = AsyncOpenAI(api_key=cfg.api_key, base_url=cfg.base_url)

    checkpoint_dir = CACHE_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(max(1, cfg.max_concurrency))
    plans_by_id: dict[str, CasePlan] = {}

    async def _process(req_item: Any) -> None:
        cp_path = checkpoint_dir / f"{req_item.case_id}.json"
        if resume and cp_path.exists():
            plans_by_id[req_item.case_id] = CasePlan.model_validate_json(cp_path.read_text(encoding="utf-8"))
            return
        async with sem:
            plan, _ = await orch.run_case(client, req_item)
            cp_path.write_text(plan.model_dump_json(), encoding="utf-8", newline="\n")
            plans_by_id[req_item.case_id] = plan

    await asyncio.gather(*(_process(r) for r in requests))
    await client.close()

    ordered_plans = [plans_by_id[r.case_id] for r in requests]
    write_plans_csv(ordered_plans, output_csv)
    write_usage_report(EVAL_DIR / "usage_report.md", num_requests=len(ordered_plans))
    return ordered_plans


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HackerRank Orchestrate campaign agent.")
    parser.add_argument("--input", type=Path, default=MARKETING_REQUESTS_CSV)
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV_PATH)
    parser.add_argument("--sample", action="store_true", help="Run on sample_marketing_requests.csv instead.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of requests for smoke testing.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore checkpoints and reset usage ledger.")
    parser.add_argument("--skip-media-preindex", action="store_true", help="Skip pre-indexing all 88 media files.")
    args = parser.parse_args()

    in_path = SAMPLE_REQUESTS_CSV if args.sample else args.input
    out_path = (CACHE_DIR / "sample_run_output.csv") if args.sample else args.output
    plans = asyncio.run(
        run_pipeline(
            in_path,
            out_path,
            limit=args.limit,
            resume=not args.no_resume,
            preindex_media=not args.skip_media_preindex,
        )
    )
    print(f"Wrote {len(plans)} campaign plans to {out_path}")


if __name__ == "__main__":
    main()
