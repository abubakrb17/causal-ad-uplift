import numpy as np
import pytest
from causal_uplift.allocator import allocate_campaign_budget
from causal_uplift.config import CampaignEconomics
from causal_uplift.creative_analyzer import CreativeAnalysisResult, VisionCallMeta
from causal_uplift.creative_schemas import CreativeVisionAudit, PixelTelemetry
from causal_uplift.guardrails import evaluate_creative_guardrails


def _make_analysis(
    filename: str = "clean.png",
    placements: list[str] | None = None,
    rms_contrast: float = 42.0,
    sharpness: float = 800.0,
    brightness: float = 110.0,
    cta_score: int = 5,
    offer_score: int = 5,
    clutter_score: int = 1,
    brand_score: int = 5,
    text_pct: float = 18.0,
    policy_risks: list[str] | None = None,
) -> CreativeAnalysisResult:
    tel = PixelTelemetry(
        filename=filename,
        width=1080,
        height=1080,
        aspect_ratio=1.0,
        matched_placements=["square_1x1"] if placements is None else placements,
        mean_brightness=brightness,
        rms_contrast=rms_contrast,
        sharpness_laplacian=sharpness,
        edge_density=0.08,
        file_size_kb=45.0,
    )
    aud = CreativeVisionAudit(
        headline_text="25% OFF AUTUMN ESSENTIALS",
        hook_type="discount_offer",
        cta_text="SHOP NOW",
        cta_clarity_score=cta_score,
        offer_visibility_score=offer_score,
        visual_clutter_score=clutter_score,
        brand_consistency_score=brand_score,
        estimated_text_coverage_pct=text_pct,
        policy_risks=["none"] if policy_risks is None else policy_risks,
        target_audience_fit="Menswear shoppers responding to seasonal discounts.",
        improvement_actions=["Test lifestyle photography variant."],
        rationale="Clear visual hierarchy and scannable promotional offer.",
    )
    meta = VisionCallMeta(
        model_id="mock-vision",
        latency_ms=120.0,
        input_tokens=400,
        output_tokens=150,
        estimated_cost_usd=0.0001,
    )
    return CreativeAnalysisResult(telemetry=tel, vision_audit=aud, call_meta=meta)


def test_guardrails_approve_clean_creative() -> None:
    v = evaluate_creative_guardrails(_make_analysis("clean_1x1.png"))
    assert v.decision == "APPROVED"
    assert v.launch_eligible is True
    assert v.raw_quality_score == 100.0
    assert v.readiness_score == 100.0
    assert v.quality_multiplier == pytest.approx(1.05)
    assert v.hard_blocks == [] and v.soft_warnings == []


def test_guardrails_route_soft_issues_to_needs_revision() -> None:
    res = _make_analysis(
        "soft_warn.png",
        rms_contrast=10.0,
        clutter_score=4,
        text_pct=35.0,
        policy_risks=["excessive_text_overlay"],
    )
    v = evaluate_creative_guardrails(res)
    codes = {w.code for w in v.soft_warnings}
    assert v.decision == "NEEDS_REVISION"
    assert v.launch_eligible is False
    assert v.quality_multiplier == 0.0
    assert v.readiness_score == v.raw_quality_score
    assert v.hard_blocks == []
    assert {"LOW_CONTRAST", "HIGH_VISUAL_CLUTTER", "HIGH_TEXT_COVERAGE", "POLICY_EXCESSIVE_TEXT_OVERLAY"} <= codes


def test_guardrails_hard_block_policy_even_if_none_present() -> None:
    res = _make_analysis(
        "medical_violation.png",
        policy_risks=["none", "prohibited_medical", "unrealistic_claim"],
    )
    v = evaluate_creative_guardrails(res)
    codes = {b.code for b in v.hard_blocks}
    assert v.decision == "REJECTED"
    assert v.launch_eligible is False
    assert v.raw_quality_score > 80.0
    assert v.readiness_score == 0.0
    assert v.quality_multiplier == 0.0
    assert {"POLICY_PROHIBITED_MEDICAL", "POLICY_UNREALISTIC_CLAIM"} == codes


def test_guardrails_hard_block_bad_pixels() -> None:
    res = _make_analysis("blurry_banner.png", placements=[], sharpness=4.5)
    v = evaluate_creative_guardrails(res)
    codes = {b.code for b in v.hard_blocks}
    assert v.decision == "REJECTED"
    assert v.readiness_score == 0.0
    assert {"NO_MATCHED_PLACEMENT", "SEVERE_BLUR"} == codes


def test_allocator_prioritizes_top_creative_spills_over_and_blocks_ineligible() -> None:
    top_v = evaluate_creative_guardrails(_make_analysis("top_1x1.png"))
    mid_v = evaluate_creative_guardrails(_make_analysis("mid_4x5.png", cta_score=4, offer_score=4))
    bad_v = evaluate_creative_guardrails(
        _make_analysis("blocked.png", policy_risks=["prohibited_medical"])
    )
    assert top_v.quality_multiplier > mid_v.quality_multiplier > 0.0

    # 10 customers with descending CATE; econ: $0.20 cost, $2.00/visit -> base breakeven = 0.10
    cate = np.array([0.25, 0.22, 0.20, 0.18, 0.16, 0.14, 0.05, 0.04, 0.02, -0.01])
    econ = CampaignEconomics(
        contact_cost_usd=0.20,
        gross_margin_rate=0.40,
        avg_order_value_usd=100.0,
        visit_to_conversion_rate=0.05,
    )
    plan = allocate_campaign_budget(
        model_name="DR-Learner",
        cate=cate,
        verdicts=[bad_v, mid_v, top_v],
        outcome="visit",
        econ=econ,
        budget_cap_usd=1.00,  # max 5 contacts
        max_impressions_per_creative={"top_1x1.png": 3},
    )
    by_name = {r.filename: r for r in plan.creative_allocations}
    assert plan.launch_status == "READY_TO_LAUNCH"
    assert plan.total_targeted == 5
    assert plan.total_spend_usd == pytest.approx(1.00)
    assert by_name["top_1x1.png"].assigned_customers == 3
    assert by_name["mid_4x5.png"].assigned_customers == 2
    assert by_name["blocked.png"].assigned_customers == 0
    assert by_name["blocked.png"].allocated_budget_usd == 0.0
    assert "POLICY_PROHIBITED_MEDICAL" in by_name["blocked.png"].block_reason


def test_allocator_kill_switches_and_holdout_validation() -> None:
    clean_v = evaluate_creative_guardrails(_make_analysis("clean.png"))
    bad_v = evaluate_creative_guardrails(_make_analysis("bad.png", placements=[], sharpness=2.0))
    econ = CampaignEconomics(
        contact_cost_usd=0.20,
        gross_margin_rate=0.40,
        avg_order_value_usd=100.0,
        visit_to_conversion_rate=0.05,
    )

    # 1. No approved creatives -> HALTED_NO_APPROVED_CREATIVES
    halted_creative = allocate_campaign_budget(
        model_name="DR-Learner",
        cate=np.array([0.30, 0.25]),
        verdicts=[bad_v],
        outcome="visit",
        econ=econ,
    )
    assert halted_creative.launch_status == "HALTED_NO_APPROVED_CREATIVES"
    assert halted_creative.total_targeted == 0 and halted_creative.total_spend_usd == 0.0

    # 2. All CATEs below breakeven -> HALTED_NO_PROFITABLE_AUDIENCE
    halted_aud = allocate_campaign_budget(
        model_name="DR-Learner",
        cate=np.array([0.01, 0.02, -0.05]),
        verdicts=[clean_v],
        outcome="visit",
        econ=econ,
    )
    assert halted_aud.launch_status == "HALTED_NO_PROFITABLE_AUDIENCE"
    assert halted_aud.total_targeted == 0 and halted_aud.total_spend_usd == 0.0

    # 3. Holdout RCT profit check (4 targeted: 2 treated with Y=1, 2 control with Y=0 -> ATE=1.0)
    plan_eval = allocate_campaign_budget(
        model_name="DR-Learner",
        cate=np.array([0.30, 0.25, 0.22, 0.20]),
        verdicts=[clean_v],
        outcome="visit",
        econ=econ,
        y_eval=np.array([1, 1, 0, 0]),
        t_eval=np.array([1, 1, 0, 0]),
    )
    assert plan_eval.holdout_empirical_ate == pytest.approx(1.0)
    # 4 * 1.0 * $2.00 - 4 * $0.20 = $7.20
    assert plan_eval.holdout_realized_profit_usd == pytest.approx(7.20)
