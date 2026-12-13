"""Token usage, cost tracking, and usage_report.md generation."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import CACHE_DIR, USAGE_LEDGER_PATH, estimate_cost_usd


@dataclass
class UsageEvent:
    timestamp: str
    phase: str
    case_id: str | None
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class TelemetryLogger:
    """Thread-safe JSONL token/cost logger."""

    def __init__(self, ledger_path: Path = USAGE_LEDGER_PATH) -> None:
        self.ledger_path = ledger_path
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def reset(self) -> None:
        """Clear previous run ledger before a fresh full-dataset run."""
        with self._lock:
            if self.ledger_path.exists():
                self.ledger_path.unlink()

    def record_call(
        self,
        *,
        phase: str,
        case_id: str | None,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> UsageEvent:
        cost = estimate_cost_usd(model, input_tokens, output_tokens)
        ev = UsageEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            phase=phase,
            case_id=case_id,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost,
        )
        line = json.dumps(ev.__dict__, ensure_ascii=False)
        with self._lock:
            with self.ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
        return ev

    def load_events(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        events: list[dict[str, Any]] = []
        with self.ledger_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        return events


def write_usage_report(
    report_path: Path,
    num_requests: int,
    ledger_path: Path = USAGE_LEDGER_PATH,
) -> None:
    """Compile evaluation/usage_report.md from the usage ledger."""
    logger = TelemetryLogger(ledger_path)
    events = logger.load_events()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    by_model: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "in_tokens": 0, "out_tokens": 0, "cost": 0.0}
    )
    by_phase: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "in_tokens": 0, "out_tokens": 0, "cost": 0.0}
    )

    total_calls = 0
    total_in = 0
    total_out = 0
    total_cost = 0.0

    for ev in events:
        key = (ev["provider"], ev["model"])
        m = by_model[key]
        m["calls"] += 1
        m["in_tokens"] += int(ev["input_tokens"])
        m["out_tokens"] += int(ev["output_tokens"])
        m["cost"] += float(ev["estimated_cost_usd"])

        p = by_phase[ev["phase"]]
        p["calls"] += 1
        p["in_tokens"] += int(ev["input_tokens"])
        p["out_tokens"] += int(ev["output_tokens"])
        p["cost"] += float(ev["estimated_cost_usd"])

        total_calls += 1
        total_in += int(ev["input_tokens"])
        total_out += int(ev["output_tokens"])
        total_cost += float(ev["estimated_cost_usd"])

    total_tokens = total_in + total_out
    denom = max(1, num_requests)
    avg_tokens = total_tokens / denom
    avg_cost = total_cost / denom

    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Scored requests in run:** {num_requests}",
        f"- **Total model calls:** {total_calls}",
        f"- **Total input tokens:** {total_in:,}",
        f"- **Total output tokens:** {total_out:,}",
        f"- **Total tokens:** {total_tokens:,}",
        f"- **Average tokens per request:** {avg_tokens:,.2f}",
        f"- **Estimated total cost (USD):** ${total_cost:.4f}",
        f"- **Estimated cost per request (USD):** ${avg_cost:.6f}",
        "",
        "## Breakdown by Provider and Model",
        "",
        "| Provider | Model | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    if by_model:
        for (prov, mod), stats in sorted(by_model.items()):
            tot = stats["in_tokens"] + stats["out_tokens"]
            lines.append(
                f"| {prov} | `{mod}` | {stats['calls']} | {stats['in_tokens']:,} | {stats['out_tokens']:,} | {tot:,} | ${stats['cost']:.4f} |"
            )
    else:
        lines.append("| (none) | (none) | 0 | 0 | 0 | 0 | $0.0000 |")

    lines.extend(
        [
            "",
            "## Breakdown by Pipeline Phase",
            "",
            "| Phase | Model Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    if by_phase:
        for phase, stats in sorted(by_phase.items()):
            tot = stats["in_tokens"] + stats["out_tokens"]
            lines.append(
                f"| {phase} | {stats['calls']} | {stats['in_tokens']:,} | {stats['out_tokens']:,} | {tot:,} | ${stats['cost']:.4f} |"
            )
    else:
        lines.append("| (none) | 0 | 0 | 0 | 0 | $0.0000 |")

    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
