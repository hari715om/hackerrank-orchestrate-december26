"""Multimodal image and video creative inspection using PIL, ffmpeg/ffprobe, and VLM."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

from config import DATASET_DIR, MEDIA_INDEX_PATH, RuntimeConfig
from utils.telemetry import TelemetryLogger


def _encode_pil_jpeg_b64(img: Image.Image, max_dim: int = 1024) -> str:
    """Resize preserving aspect ratio and encode PIL image as base64 JPEG."""
    rgb = img.convert("RGB")
    rgb.thumbnail((max_dim, max_dim))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def inspect_image_geometry(media_path: Path, crop_top_pct: float | None = None) -> dict[str, Any]:
    """Return image dimensions and base64 payload (optionally cropped to top X% height)."""
    with Image.open(media_path) as img:
        w, h = img.size
        full_b64 = _encode_pil_jpeg_b64(img)
        result: dict[str, Any] = {"width": w, "height": h, "full_b64": full_b64}
        if crop_top_pct is not None and 0 < crop_top_pct < 100:
            cut_y = int(round(h * (crop_top_pct / 100.0)))
            top_img = img.crop((0, 0, w, cut_y))
            bot_img = img.crop((0, cut_y, w, h))
            result["crop_top_pct"] = crop_top_pct
            result["crop_y_px"] = cut_y
            result["top_b64"] = _encode_pil_jpeg_b64(top_img)
            result["bottom_b64"] = _encode_pil_jpeg_b64(bot_img)
        return result


def get_video_duration_ms(media_path: Path) -> int | None:
    """Probe video duration in milliseconds using ffprobe."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
        ).strip()
        return int(round(float(out) * 1000))
    except Exception:
        return None


def extract_video_keyframes(
    media_path: Path,
    timestamps_ms: list[int] | None = None,
) -> list[tuple[int, str]]:
    """Extract JPEG frames at specified timestamps (ms) using ffmpeg."""
    dur_ms = get_video_duration_ms(media_path) or 8000
    if not timestamps_ms:
        # Sample evenly across the video plus early opening shots (0s, 1.5s, 3s, 5s, ...)
        candidates = [200, 1500, 3000, 4500, 6500, 9000, 12000]
        timestamps_ms = [t for t in candidates if t < dur_ms]
        if dur_ms > 1000 and (dur_ms - 500) not in timestamps_ms:
            timestamps_ms.append(max(500, dur_ms - 500))
        timestamps_ms = sorted(set(timestamps_ms))[:7]

    frames: list[tuple[int, str]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, ts_ms in enumerate(timestamps_ms):
            ts_sec = max(0.0, ts_ms / 1000.0)
            out_jpg = Path(tmpdir) / f"frame_{idx}.jpg"
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts_sec:.3f}",
                "-i",
                str(media_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(out_jpg),
            ]
            try:
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=True)
                if out_jpg.exists():
                    with Image.open(out_jpg) as img:
                        frames.append((ts_ms, _encode_pil_jpeg_b64(img, max_dim=768)))
            except Exception:
                continue
    return frames


class MediaAnalyzer:
    """Manages local media_index.json cache and live VLM creative inspection."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        telemetry: TelemetryLogger,
        index_path: Path = MEDIA_INDEX_PATH,
    ) -> None:
        self.cfg = cfg
        self.telemetry = telemetry
        self.index_path = index_path
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = self._load_cache()
        self._rate_lock = asyncio.Lock()
        self._last_req_ts = 0.0

    async def _pace(self) -> None:
        async with self._rate_lock:
            now = time.monotonic()
            wait = self.cfg.min_request_interval_s - (now - self._last_req_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_req_ts = time.monotonic()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.index_path.exists():
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        return {}

    def _save_cache(self) -> None:
        self.index_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
            newline="\n",
        )

    def get_cached(self, media_rel_path: str) -> dict[str, Any] | None:
        return self._cache.get(media_rel_path)

    async def analyze_asset(
        self,
        client: Any,
        media_rel_path: str,
        *,
        case_id: str | None = None,
        segment_timestamps_ms: list[int] | None = None,
        crop_top_pct: float | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Analyze an image or video asset with VLM and cache results."""
        if not media_rel_path:
            return {"type": "text_only", "summary": "No media attachment (text-only ad)."}

        cache_key = (
            f"{media_rel_path}::crop_top={crop_top_pct}" if crop_top_pct is not None else media_rel_path
        )
        if not force_refresh and cache_key in self._cache:
            return self._cache[cache_key]

        abs_path = DATASET_DIR / media_rel_path
        if not abs_path.exists():
            return {"type": "missing", "media_path": media_rel_path, "error": "File not found on disk."}

        ext = abs_path.suffix.lower()
        content_parts: list[dict[str, Any]] = []

        if ext in (".jpg", ".jpeg", ".png", ".webp"):
            geom = inspect_image_geometry(abs_path, crop_top_pct=crop_top_pct)
            if crop_top_pct is not None and "top_b64" in geom:
                prompt = (
                    f"Inspect this ad image ({media_rel_path}, {geom['width']}x{geom['height']}). "
                    f"Image 1 is the FULL image. Image 2 is ONLY the TOP {crop_top_pct}% crop (height 0..{geom['crop_y_px']}px). "
                    f"Image 3 is ONLY the BOTTOM {100 - crop_top_pct}% excluded region. "
                    "Return strict JSON with keys: visual_summary, on_screen_text_all, objects_and_people, "
                    "top_crop_contains, excluded_bottom_contains, notable_addresses_disclaimers_or_demos."
                )
                content_parts = [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{geom['full_b64']}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{geom['top_b64']}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{geom['bottom_b64']}"}},
                ]
            else:
                prompt = (
                    f"Inspect this marketing ad image ({media_rel_path}, {geom['width']}x{geom['height']}). "
                    "Describe every visual detail that could affect campaign eligibility, regional relevance, "
                    "product demo clarity, cup/item counts, safety warnings, or A/B creative comparisons. "
                    "Return strict JSON with keys: visual_summary, on_screen_text, objects_and_people, "
                    "scene_setting, notable_details_or_addresses."
                )
                content_parts = [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{geom['full_b64']}"}},
                ]
            asset_type = "image"
            extra_meta = {"width": geom["width"], "height": geom["height"]}
        else:
            dur_ms = get_video_duration_ms(abs_path)
            frames = extract_video_keyframes(abs_path, timestamps_ms=segment_timestamps_ms)
            ts_labels = ", ".join(f"{t/1000.0:.2f}s" for t, _ in frames)
            prompt = (
                f"Inspect these chronological keyframes extracted from marketing video {media_rel_path} "
                f"(duration ~{(dur_ms or 0)/1000.0:.2f}s) at timestamps [{ts_labels}]. "
                "For each timestamp/scene, describe what viewers see, any on-screen text/CTA/phone UI/product demo, "
                "and what changes from the opening hook to later scenes. "
                "Return strict JSON with keys: visual_summary, opening_scene_0_to_3s, "
                "scenes (list of {timestamp_sec, visual, on_screen_text}), key_demo_or_cta_moment."
            )
            content_parts = [{"type": "text", "text": prompt}]
            for ts_ms, b64 in frames:
                content_parts.append({"type": "text", "text": f"Frame at {ts_ms/1000.0:.2f}s:"})
                content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            asset_type = "video"
            extra_meta = {"duration_ms": dur_ms, "sampled_timestamps_ms": [t for t, _ in frames]}

        delay = 1.5
        last_exc: Exception | None = None
        resp = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                await self._pace()
                resp = await client.chat.completions.create(
                    model=self.cfg.vision_model,
                    messages=[{"role": "user", "content": content_parts}],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    timeout=self.cfg.request_timeout_s,
                )
                break
            except Exception as exc:
                last_exc = exc
                status_code = getattr(exc, "status_code", None)
                if status_code in (400, 401, 403, 404):
                    break
                if attempt < self.cfg.max_retries:
                    wait_s = delay
                    m = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
                    if m:
                        wait_s = max(wait_s, float(m.group(1)) + 1.0)
                    await asyncio.sleep(wait_s)
                    delay = min(60.0, delay * 2.0)
        if resp is None:
            raise RuntimeError(f"Vision API failed for {media_rel_path}: {last_exc}")

        usage = resp.usage
        self.telemetry.record_call(
            phase="media_vision",
            case_id=case_id,
            provider=self.cfg.provider,
            model=self.cfg.vision_model,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )
        raw_text = (resp.choices[0].message.content or "{}").strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`").removeprefix("json").strip()
        parsed = json.loads(raw_text)
        entry = {"type": asset_type, "media_path": media_rel_path, **extra_meta, **parsed}
        self._cache[cache_key] = entry
        self._save_cache()
        return entry

    async def preindex_all_media(
        self,
        ads: list[dict[str, Any]],
        video_segments_by_ad: dict[str, list[int]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Pre-index all unique media files referenced in ads.sqlite."""
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.cfg.api_key, base_url=self.cfg.base_url)
        unique_paths: dict[str, list[int] | None] = {}
        for ad in ads:
            mp = ad["media_path"]
            if mp and mp not in unique_paths:
                unique_paths[mp] = (video_segments_by_ad or {}).get(ad["ad_id"])

        sem = asyncio.Semaphore(max(1, min(4, self.cfg.max_concurrency)))

        async def _run_one(mp: str, ts: list[int] | None) -> None:
            if mp in self._cache:
                return
            async with sem:
                await self.analyze_asset(client, mp, segment_timestamps_ms=ts)

        await asyncio.gather(*(_run_one(mp, ts) for mp, ts in unique_paths.items()))
        await client.close()
        return self._cache
