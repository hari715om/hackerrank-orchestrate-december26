"""Configuration, paths, model pricing, and environment loading for the campaign agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = REPO_ROOT / "code"
DATASET_DIR = REPO_ROOT / "dataset"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"
CACHE_DIR = CODE_DIR / "cache"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"

OUTPUT_CSV_PATH = REPO_ROOT / "output.csv"
MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV = DATASET_DIR / "sample_output.csv"
MEDIA_INDEX_PATH = CACHE_DIR / "media_index.json"
USAGE_LEDGER_PATH = CACHE_DIR / "usage_ledger.jsonl"

SQLITE_FILES = {
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ads": DATASET_DIR / "ads.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}


def load_dotenv_if_present() -> None:
    """Load key=value pairs from repo-root .env or code/.env without overwriting existing env vars."""
    for candidate in (REPO_ROOT / ".env", CODE_DIR / ".env"):
        if not candidate.is_file():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


# USD per 1M tokens (input, output) for usage cost estimation
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite-preview": (0.10, 0.40),
    "gemini-3-flash-preview": (0.15, 0.60),
    "gemini-3.7-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.15, 0.60),
    "gemma-4-31b-it": (0.05, 0.15),
    "gemini-flash-latest": (0.15, 0.60),
}


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime model and concurrency settings resolved from environment variables."""

    provider: str
    api_key: str
    base_url: str | None
    agent_model: str
    complex_model: str
    fallback_models: tuple[str, ...]
    vision_model: str
    eval_model: str
    max_concurrency: int
    min_request_interval_s: float
    request_timeout_s: float
    max_retries: int
    temperature: float


def get_runtime_config() -> RuntimeConfig:
    """Resolve provider credentials and model defaults from environment."""
    load_dotenv_if_present()

    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()

    if not provider:
        if openai_key:
            provider = "openai"
        elif gemini_key:
            provider = "gemini"
        elif openrouter_key:
            provider = "openrouter"
        else:
            provider = "unconfigured"

    if provider == "gemini":
        api_key = gemini_key
        base_url = os.environ.get(
            "LLM_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        default_model = "gemini-3.5-flash-lite"
        default_complex = "gemini-3.5-flash-lite"
    elif provider == "openrouter":
        api_key = openrouter_key
        base_url = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
        default_model = "openai/gpt-4o-mini"
        default_complex = "openai/gpt-4o-mini"
    else:
        api_key = openai_key
        base_url = os.environ.get("LLM_BASE_URL") or None
        default_model = "gpt-4o-mini"
        default_complex = "gpt-4o-mini"

    agent_model = os.environ.get("AGENT_MODEL", default_model)
    complex_model = os.environ.get("COMPLEX_MODEL", default_complex)
    vision_model = os.environ.get("VISION_MODEL", agent_model)
    eval_model = os.environ.get("EVAL_MODEL", agent_model)
    if provider == "gemini":
        default_fallbacks = (
            "gemini-3.1-flash-lite",
            "gemini-3.1-flash-lite-preview",
            "gemini-3-flash-preview",
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemma-4-31b-it",
        )
    else:
        default_fallbacks = ()

    return RuntimeConfig(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        agent_model=agent_model,
        complex_model=complex_model,
        fallback_models=default_fallbacks,
        vision_model=vision_model,
        eval_model=eval_model,
        max_concurrency=int(os.environ.get("MAX_CONCURRENCY", "3")),
        min_request_interval_s=float(os.environ.get("MIN_REQUEST_INTERVAL_S", "1.2")),
        request_timeout_s=float(os.environ.get("REQUEST_TIMEOUT_S", "60")),
        max_retries=int(os.environ.get("MAX_RETRIES", "6")),
        temperature=float(os.environ.get("LLM_TEMPERATURE", "0.0")),
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call based on published token pricing."""
    normalized = model.split("/")[-1]
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(normalized, (0.50, 1.50))
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
