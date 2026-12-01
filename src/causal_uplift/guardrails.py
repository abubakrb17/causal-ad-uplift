from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from causal_uplift.creative_analyzer import CreativeAnalysisResult
from causal_uplift.creative_schemas import PolicyRisk

LaunchDecision = Literal["APPROVED", "NEEDS_REVISION", "REJECTED"]
ViolationSeverity = Literal["HARD_BLOCK", "SOFT_WARN"]
ViolationSource = Literal["pixel_telemetry", "vision_audit"]

HARD_POLICY_RISKS: frozenset[PolicyRisk] = frozenset({
    "unrealistic_claim",
    "before_after_body",
    "misleading_urgency",
    "prohibited_medical",
})
SOFT_POLICY_RISKS: frozenset[PolicyRisk] = frozenset({"excessive_text_overlay"})


class GuardrailThresholds(BaseModel):
    """Explicit, versionable thresholds for deterministic ad-creative gating."""

    model_config = ConfigDict(extra="forbid")

    min_sharpness_laplacian: float = Field(default=20.0, ge=0.0)
    min_rms_contrast: float = Field(default=15.0, ge=0.0)
    min_brightness: float = Field(default=20.0, ge=0.0, le=255.0)
    max_brightness: float = Field(default=240.0, ge=0.0, le=255.0)
    max_text_coverage_pct: float = Field(default=25.0, ge=0.0, le=100.0)
    max_visual_clutter_score: int = Field(default=3, ge=1, le=5)
    min_cta_clarity_score: int = Field(default=3, ge=1, le=5)
    min_offer_visibility_score: int = Field(default=3, ge=1, le=5)
    min_approval_score: float = Field(default=70.0, ge=0.0, le=100.0)


class GuardrailViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    severity: ViolationSeverity
    source: ViolationSource
    message: str


class CreativeGuardrailVerdict(BaseModel):
    """Deterministic launch decision and scoring breakdown for an ad creative."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    decision: LaunchDecision
    launch_eligible: bool
    raw_quality_score: float = Field(ge=0.0, le=100.0)
    readiness_score: float = Field(ge=0.0, le=100.0)
    quality_multiplier: float = Field(ge=0.0, le=1.15)
    matched_placements: list[str]
    hard_blocks: list[GuardrailViolation]
    soft_warnings: list[GuardrailViolation]


def _compute_raw_quality_score(result: CreativeAnalysisResult) -> float:
    tel = result.telemetry
    aud = result.vision_audit

    # 70 pts from structured semantic quality
    semantic_pts = (
        (aud.cta_clarity_score / 5.0) * 20.0
        + (aud.offer_visibility_score / 5.0) * 20.0
        + (aud.brand_consistency_score / 5.0) * 15.0
        + ((6 - aud.visual_clutter_score) / 5.0) * 15.0
    )

    # 30 pts from deterministic pixel spec & readability
    placement_pts = 10.0 if tel.matched_placements else 0.0
    contrast_pts = 10.0 if tel.rms_contrast >= 25.0 else (5.0 if tel.rms_contrast >= 15.0 else 0.0)
    sharp_pts = (
        5.0 if tel.sharpness_laplacian >= 50.0 else (2.5 if tel.sharpness_laplacian >= 20.0 else 0.0)
    )
    text_pts = (
        5.0
        if aud.estimated_text_coverage_pct <= 25.0
        else (2.5 if aud.estimated_text_coverage_pct <= 35.0 else 0.0)
    )
    return round(min(100.0, max(0.0, semantic_pts + placement_pts + contrast_pts + sharp_pts + text_pts)), 1)


def evaluate_creative_guardrails(
    result: CreativeAnalysisResult,
    thresholds: GuardrailThresholds | None = None,
) -> CreativeGuardrailVerdict:
    """Apply deterministic technical and compliance guardrails to a multimodal audit."""
    thr = thresholds or GuardrailThresholds()
    tel = result.telemetry
    aud = result.vision_audit

    hard_blocks: list[GuardrailViolation] = []
    soft_warnings: list[GuardrailViolation] = []

    # --- 1. Deterministic Pixel Telemetry Checks ---
    if not tel.matched_placements:
        hard_blocks.append(
            GuardrailViolation(
                code="NO_MATCHED_PLACEMENT",
                severity="HARD_BLOCK",
                source="pixel_telemetry",
                message=f"Dimensions {tel.width}x{tel.height} (ratio {tel.aspect_ratio}) match no supported ad placement.",
            )
        )
    if tel.sharpness_laplacian < thr.min_sharpness_laplacian:
        hard_blocks.append(
            GuardrailViolation(
                code="SEVERE_BLUR",
                severity="HARD_BLOCK",
                source="pixel_telemetry",
                message=f"Laplacian sharpness {tel.sharpness_laplacian:.1f} is below hard floor {thr.min_sharpness_laplacian:.1f}.",
            )
        )
    if tel.rms_contrast < thr.min_rms_contrast:
        soft_warnings.append(
            GuardrailViolation(
                code="LOW_CONTRAST",
                severity="SOFT_WARN",
                source="pixel_telemetry",
                message=f"RMS contrast {tel.rms_contrast:.1f} is below readability floor {thr.min_rms_contrast:.1f}.",
            )
        )
    if tel.mean_brightness < thr.min_brightness or tel.mean_brightness > thr.max_brightness:
        soft_warnings.append(
            GuardrailViolation(
                code="EXTREME_BRIGHTNESS",
                severity="SOFT_WARN",
                source="pixel_telemetry",
                message=f"Mean brightness {tel.mean_brightness:.1f} is outside [{thr.min_brightness:.0f}, {thr.max_brightness:.0f}].",
            )
        )

    # --- 2. Semantic Compliance & Quality Checks ---
    active_risks = [r for r in aud.policy_risks if r != "none"]
    for risk in active_risks:
        if risk in HARD_POLICY_RISKS:
            hard_blocks.append(
                GuardrailViolation(
                    code=f"POLICY_{risk.upper()}",
                    severity="HARD_BLOCK",
                    source="vision_audit",
                    message=f"Hard platform ad-policy risk detected: '{risk}'.",
                )
            )
        elif risk in SOFT_POLICY_RISKS:
            soft_warnings.append(
                GuardrailViolation(
                    code=f"POLICY_{risk.upper()}",
                    severity="SOFT_WARN",
                    source="vision_audit",
                    message=f"Delivery-throttling policy warning detected: '{risk}'.",
                )
            )

    if aud.estimated_text_coverage_pct > thr.max_text_coverage_pct:
        soft_warnings.append(
            GuardrailViolation(
                code="HIGH_TEXT_COVERAGE",
                severity="SOFT_WARN",
                source="vision_audit",
                message=f"Estimated text overlay {aud.estimated_text_coverage_pct:.0f}% exceeds {thr.max_text_coverage_pct:.0f}% guideline.",
            )
        )
    if aud.visual_clutter_score > thr.max_visual_clutter_score:
        soft_warnings.append(
            GuardrailViolation(
                code="HIGH_VISUAL_CLUTTER",
                severity="SOFT_WARN",
                source="vision_audit",
                message=f"Visual clutter score {aud.visual_clutter_score}/5 exceeds limit {thr.max_visual_clutter_score}/5.",
            )
        )
    if aud.cta_clarity_score < thr.min_cta_clarity_score:
        soft_warnings.append(
            GuardrailViolation(
                code="WEAK_CTA",
                severity="SOFT_WARN",
                source="vision_audit",
                message=f"CTA clarity score {aud.cta_clarity_score}/5 is below minimum {thr.min_cta_clarity_score}/5.",
            )
        )
    if aud.offer_visibility_score < thr.min_offer_visibility_score:
        soft_warnings.append(
            GuardrailViolation(
                code="WEAK_OFFER",
                severity="SOFT_WARN",
                source="vision_audit",
                message=f"Offer visibility score {aud.offer_visibility_score}/5 is below minimum {thr.min_offer_visibility_score}/5.",
            )
        )

    # --- 3. Deterministic Verdict & Lift Multiplier ---
    raw_score = _compute_raw_quality_score(result)
    if hard_blocks:
        decision: LaunchDecision = "REJECTED"
        readiness = 0.0
        multiplier = 0.0
    elif soft_warnings or raw_score < thr.min_approval_score:
        decision = "NEEDS_REVISION"
        readiness = raw_score
        multiplier = 0.0
    else:
        decision = "APPROVED"
        readiness = raw_score
        # Maps approved 70..100 readiness cleanly to 0.915..1.050 lift adjustment
        multiplier = round(0.60 + 0.45 * (readiness / 100.0), 3)

    return CreativeGuardrailVerdict(
        filename=tel.filename,
        decision=decision,
        launch_eligible=(decision == "APPROVED"),
        raw_quality_score=raw_score,
        readiness_score=readiness,
        quality_multiplier=multiplier,
        matched_placements=list(tel.matched_placements),
        hard_blocks=hard_blocks,
        soft_warnings=soft_warnings,
    )
