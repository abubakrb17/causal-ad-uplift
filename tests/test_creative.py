import json
from pathlib import Path
import pytest
from PIL import Image, ImageDraw, ImageFilter
from pydantic import ValidationError
from causal_uplift.creative_analyzer import (
    INPUT_COST_PER_1M,
    OUTPUT_COST_PER_1M,
    analyze_creative,
)
from causal_uplift.creative_schemas import CreativeVisionAudit
from causal_uplift.pixel_telemetry import extract_pixel_telemetry, match_placements


def _make_test_png(path: Path, size: tuple[int, int] = (1080, 1080), blur: bool = False) -> Path:
    img = Image.new("RGB", size, "#0F172A")
    draw = ImageDraw.Draw(img)
    w, h = size
    draw.rectangle((w // 6, h // 6, w * 5 // 6, h * 5 // 6), fill="#F8FAFC", outline="#FACC15", width=8)
    draw.rectangle((w // 3, h // 3, w * 2 // 3, h * 2 // 3), fill="#1E293B")
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=8))
    img.save(path)
    return path


def _valid_audit_dict(**overrides) -> dict:
    payload = {
        "headline_text": "25% OFF YOUR FIRST ORDER",
        "hook_type": "discount_offer",
        "cta_text": "SHOP NOW",
        "cta_clarity_score": 5,
        "offer_visibility_score": 5,
        "visual_clutter_score": 1,
        "brand_consistency_score": 5,
        "estimated_text_coverage_pct": 16.0,
        "policy_risks": ["none"],
        "target_audience_fit": "High-intent menswear shoppers responding to first-order discounts.",
        "improvement_actions": ["Add a subtle lifestyle product photo behind the headline."],
        "rationale": "Clean high-contrast layout with an unmistakable offer and CTA button.",
    }
    payload.update(overrides)
    return payload


def test_match_placements_respects_ratios_and_min_resolution() -> None:
    assert match_placements(1080, 1080) == ["square_1x1"]
    assert match_placements(1080, 1350) == ["meta_feed_4x5"]
    assert match_placements(1080, 1920) == ["meta_story_9x16"]
    assert match_placements(1200, 628) == ["pmax_landscape_191x1"]
    assert match_placements(500, 500) == []  # below 600px minimum width/height
    assert match_placements(1200, 300) == []  # non-standard 4:1 aspect ratio


def test_pixel_telemetry_detects_blur_and_flat_contrast(tmp_path: Path) -> None:
    crisp_path = _make_test_png(tmp_path / "crisp.png", (1080, 1080), blur=False)
    blur_path = _make_test_png(tmp_path / "blur.png", (1080, 1080), blur=True)
    flat_path = tmp_path / "flat.png"
    Image.new("RGB", (1080, 1080), "#808080").save(flat_path)

    crisp = extract_pixel_telemetry(crisp_path)
    blurred = extract_pixel_telemetry(blur_path)
    flat = extract_pixel_telemetry(flat_path)

    assert crisp.matched_placements == ["square_1x1"]
    assert crisp.rms_contrast > 40.0
    assert crisp.sharpness_laplacian > 100.0
    assert blurred.sharpness_laplacian < crisp.sharpness_laplacian * 0.25
    assert flat.rms_contrast == pytest.approx(0.0)


def test_pixel_telemetry_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_pixel_telemetry(tmp_path / "does_not_exist.png")


def test_analyze_creative_offline_combines_telemetry_schema_and_cost(tmp_path: Path) -> None:
    img_path = _make_test_png(tmp_path / "offer.png", (1080, 1080))
    captured: dict = {}

    def fake_vision(image_bytes: bytes, mime_type: str, prompt: str, model_id: str):
        captured["len"] = len(image_bytes)
        captured["mime"] = mime_type
        captured["model"] = model_id
        return json.dumps(_valid_audit_dict()), 1000, 500

    res = analyze_creative(img_path, model_id="mock-vision", vision_fn=fake_vision)
    expected_cost = round(
        (1000 / 1_000_000.0) * INPUT_COST_PER_1M + (500 / 1_000_000.0) * OUTPUT_COST_PER_1M,
        6,
    )
    assert captured["len"] > 0 and captured["mime"] == "image/png"
    assert res.telemetry.matched_placements == ["square_1x1"]
    assert res.vision_audit.cta_clarity_score == 5
    assert res.call_meta.model_id == "mock-vision"
    assert res.call_meta.estimated_cost_usd == pytest.approx(expected_cost)


def test_creative_vision_audit_enforces_strict_contract() -> None:
    with pytest.raises(ValidationError):
        CreativeVisionAudit.model_validate(_valid_audit_dict(hallucinated_field="nope"))
    with pytest.raises(ValidationError):
        CreativeVisionAudit.model_validate(_valid_audit_dict(cta_clarity_score=6))
    with pytest.raises(ValidationError):
        CreativeVisionAudit.model_validate(_valid_audit_dict(policy_risks=["made_up_risk"]))
