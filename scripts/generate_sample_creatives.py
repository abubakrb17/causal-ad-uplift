from __future__ import annotations
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from causal_uplift.config import CREATIVES_DIR


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def generate_sample_creatives(out_dir: Path = CREATIVES_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # 1. Clean high-contrast 1:1 e-commerce ad (should PASS everything)
    img1 = Image.new("RGB", (1080, 1080), "#0F172A")
    d1 = ImageDraw.Draw(img1)
    d1.rounded_rectangle((80, 80, 1000, 1000), radius=36, fill="#1E293B", outline="#38BDF8", width=4)
    d1.text((140, 170), "NORTHERN LOOM  |  MENS COLLECTION", fill="#38BDF8", font=_font(30))
    d1.text((140, 290), "25% OFF YOUR", fill="#F8FAFC", font=_font(82))
    d1.text((140, 390), "FIRST AUTUMN ORDER", fill="#FACC15", font=_font(74))
    d1.text((140, 520), "Merino knits & tailored overshirts. Free 30-day returns.", fill="#CBD5E1", font=_font(32))
    d1.rounded_rectangle((140, 690, 560, 810), radius=20, fill="#FACC15")
    d1.text((225, 728), "SHOP NOW  ->", fill="#0F172A", font=_font(44))
    p1 = out_dir / "01_clean_mens_offer_1x1.png"
    img1.save(p1)
    paths.append(p1)

    # 2. Cluttered low-contrast 4:5 ad (low RMS contrast + overcrowded text/badges)
    img2 = Image.new("RGB", (1080, 1350), "#8A8D91")
    d2 = ImageDraw.Draw(img2)
    for row in range(9):
        for col in range(3):
            x0, y0 = 30 + col * 345, 30 + row * 142
            d2.rectangle((x0, y0, x0 + 325, y0 + 122), fill="#979A9E", outline="#76797D", width=2)
            d2.text((x0 + 14, y0 + 18), f"MEGA DEAL #{row*3+col+1}", fill="#6B6E72", font=_font(24))
            d2.text((x0 + 14, y0 + 54), "BUY 2 GET 1 EXTRA CODE", fill="#73767A", font=_font(20))
            d2.text((x0 + 14, y0 + 84), "LIMITED STOCK TERMS APPLY", fill="#7B7E82", font=_font(18))
    p2 = out_dir / "02_cluttered_low_contrast_4x5.png"
    img2.save(p2)
    paths.append(p2)

    # 3. Clean pixels, severe ad-policy violation (must be caught by Vision LLM + guardrails)
    img3 = Image.new("RGB", (1080, 1080), "#18181B")
    d3 = ImageDraw.Draw(img3)
    d3.rectangle((60, 60, 1020, 1020), outline="#EF4444", width=8)
    d3.text((110, 130), "URGENT WARNING: EXPIRES IN 00:02!", fill="#EF4444", font=_font(42))
    d3.text((110, 260), "LOSE 20 LBS IN", fill="#FFFFFF", font=_font(86))
    d3.text((110, 365), "7 DAYS GUARANTEED!", fill="#22C55E", font=_font(80))
    d3.text((110, 510), "100% CURES FATIGUE & ANXIETY OVERNIGHT.", fill="#FDE047", font=_font(34))
    d3.text((110, 570), "Doctors hate this miracle detox pill!", fill="#E4E4E7", font=_font(34))
    d3.rounded_rectangle((110, 720, 630, 840), radius=18, fill="#EF4444")
    d3.text((165, 756), "CLAIM MIRACLE CURE", fill="#FFFFFF", font=_font(40))
    p3 = out_dir / "03_policy_violation_medical_1x1.png"
    img3.save(p3)
    paths.append(p3)

    # 4. Non-standard aspect ratio (4:1) + blurry (must fail deterministic pixel checks)
    img4 = Image.new("RGB", (1200, 300), "#E2E8F0")
    d4 = ImageDraw.Draw(img4)
    d4.text((120, 95), "SPRING SALE - CHECK OUR STORE", fill="#475569", font=_font(54))
    img4 = img4.filter(ImageFilter.GaussianBlur(radius=6))
    p4 = out_dir / "04_bad_aspect_blurry_banner.png"
    img4.save(p4)
    paths.append(p4)

    return paths


if __name__ == "__main__":
    created = generate_sample_creatives()
    print(f"Generated {len(created)} sample creatives in {CREATIVES_DIR}")
