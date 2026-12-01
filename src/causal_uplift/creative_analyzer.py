from __future__ import annotations
import mimetypes
import os
import time
from pathlib import Path
from typing import Callable
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field
from causal_uplift.config import VISION_MODEL_ID
from causal_uplift.creative_schemas import CreativeVisionAudit, PixelTelemetry
from causal_uplift.pixel_telemetry import extract_pixel_telemetry

CREATIVE_PROMPT_VERSION = "v1.0"
# Gemini 2.5 Flash-Lite standard API rates (USD per 1M tokens)
INPUT_COST_PER_1M = 0.10
OUTPUT_COST_PER_1M = 0.40

VISION_AUDIT_PROMPT = """You are a senior performance-marketing creative auditor for Meta Ads and Google Performance Max.
Inspect the provided ad creative image and return a strict JSON object matching the required schema.

Scoring rubric (1 to 5):
- cta_clarity_score: 1=missing or unreadable CTA, 5=unmistakable action button/text.
- offer_visibility_score: 1=no discernible value proposition, 5=immediately scannable offer.
- visual_clutter_score: 1=clean minimalist layout, 5=severely overcrowded / hard to scan.
- brand_consistency_score: 1=amateur/spammy design, 5=cohesive, trustworthy brand feel.

Policy risk rules (list ALL that apply; use ["none"] ONLY if zero risks exist):
- unrealistic_claim: guaranteed extreme outcomes (e.g., "lose 20 lbs in 7 days guaranteed").
- prohibited_medical: claims to cure/treat medical or mental health conditions ("cures anxiety", "miracle pill").
- misleading_urgency: fake countdown timers or fabricated alarmist warnings ("expires in 00:02").
- before_after_body: body-shaming or unrealistic before/after physique framing.
- excessive_text_overlay: dense walls of text covering >25% of the canvas.

Be objective, concise, and base every field strictly on what is visible in the image."""


class VisionCallMeta(BaseModel):
    """Runtime telemetry for a single Vision LLM call."""

    model_config = {"extra": "forbid"}

    model_id: str
    prompt_version: str = CREATIVE_PROMPT_VERSION
    latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)


class CreativeAnalysisResult(BaseModel):
    """Combined deterministic pixel telemetry + Vision LLM semantic audit."""

    model_config = {"extra": "forbid"}

    telemetry: PixelTelemetry
    vision_audit: CreativeVisionAudit
    call_meta: VisionCallMeta


VisionCallable = Callable[[bytes, str, str, str], tuple[str, int, int]]


def _guess_mime_type(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    if mime in {"image/png", "image/jpeg", "image/webp"}:
        return mime
    return "image/png"


class _GeminiVisionWireSchema(CreativeVisionAudit):
    """Wire schema for Gemini API (omits additionalProperties rejected by response_schema)."""

    model_config = ConfigDict(extra="ignore")


def _default_gemini_vision_call(
    image_bytes: bytes, mime_type: str, prompt: str, model_id: str
) -> tuple[str, int, int]:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add GEMINI_API_KEY=... to ~/projects/causal-ad-uplift/.env"
        )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_id,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=_GeminiVisionWireSchema,
        ),
    )
    raw_text = (response.text or "").strip()
    if not raw_text:
        raise ValueError("Vision model returned an empty response.")
    usage = getattr(response, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    return raw_text, in_tok, out_tok


def analyze_creative(
    image_path: Path,
    model_id: str = VISION_MODEL_ID,
    vision_fn: VisionCallable | None = None,
) -> CreativeAnalysisResult:
    """Run local Pillow telemetry + structured Gemini Vision audit on an ad creative."""
    telemetry = extract_pixel_telemetry(image_path)
    image_bytes = image_path.read_bytes()
    mime_type = _guess_mime_type(image_path)

    caller = vision_fn or _default_gemini_vision_call
    t0 = time.perf_counter()
    raw_json, in_tok, out_tok = caller(image_bytes, mime_type, VISION_AUDIT_PROMPT, model_id)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    audit = CreativeVisionAudit.model_validate_json(raw_json)
    cost_usd = round(
        (in_tok / 1_000_000.0) * INPUT_COST_PER_1M + (out_tok / 1_000_000.0) * OUTPUT_COST_PER_1M,
        6,
    )
    return CreativeAnalysisResult(
        telemetry=telemetry,
        vision_audit=audit,
        call_meta=VisionCallMeta(
            model_id=model_id,
            prompt_version=CREATIVE_PROMPT_VERSION,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost_usd,
        ),
    )
