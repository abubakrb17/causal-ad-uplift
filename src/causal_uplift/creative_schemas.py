from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field

PlacementSpec = Literal[
    "square_1x1",
    "meta_feed_4x5",
    "meta_story_9x16",
    "pmax_landscape_191x1",
]

HookType = Literal[
    "discount_offer",
    "problem_solution",
    "social_proof",
    "product_showcase",
    "urgency_scarcity",
    "unclear",
]

PolicyRisk = Literal[
    "unrealistic_claim",
    "before_after_body",
    "misleading_urgency",
    "prohibited_medical",
    "excessive_text_overlay",
    "none",
]


class PixelTelemetry(BaseModel):
    """Deterministic image-quality and placement-spec metrics computed locally via Pillow/NumPy."""

    model_config = {"extra": "forbid"}

    filename: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    aspect_ratio: float = Field(gt=0.0)
    matched_placements: list[PlacementSpec]
    mean_brightness: float = Field(ge=0.0, le=255.0)
    rms_contrast: float = Field(ge=0.0)
    sharpness_laplacian: float = Field(ge=0.0)
    edge_density: float = Field(ge=0.0, le=1.0)
    file_size_kb: float = Field(ge=0.0)


class CreativeVisionAudit(BaseModel):
    """Strict structured semantic audit returned by the Multimodal Vision LLM."""

    model_config = {"extra": "forbid"}

    headline_text: str = Field(description="Primary headline extracted from the ad image, or 'None'")
    hook_type: HookType
    cta_text: str = Field(description="Call-to-action button/text extracted from the image, or 'None'")
    cta_clarity_score: int = Field(ge=1, le=5, description="1=missing/unclear, 5=unmistakable CTA")
    offer_visibility_score: int = Field(ge=1, le=5, description="1=no clear offer, 5=immediately scannable")
    visual_clutter_score: int = Field(ge=1, le=5, description="1=clean minimalist, 5=severely overcrowded")
    brand_consistency_score: int = Field(ge=1, le=5, description="1=amateur/inconsistent, 5=polished brand feel")
    estimated_text_coverage_pct: float = Field(ge=0.0, le=100.0)
    policy_risks: list[PolicyRisk] = Field(min_length=1)
    target_audience_fit: str = Field(min_length=5, max_length=240)
    improvement_actions: list[str] = Field(min_length=1, max_length=3)
    rationale: str = Field(min_length=10, max_length=400)
