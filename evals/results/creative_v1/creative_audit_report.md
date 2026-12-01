# Multimodal Ad Creative Audit Report (`creative_v1`)

- **Vision Model:** `gemini-3.5-flash-lite` (prompt `v1.0`)
- **Summary:** `4` audited | `1` APPROVED | `0` NEEDS_REVISION | `3` REJECTED
- **Runtime:** avg `2153.7 ms`/image | total cost `$0.00097`

| Creative | Decision | Raw Score | Readiness | Multiplier | Placements | Hard Blocks | Soft Warnings |
|---|---|---:|---:|---:|---|---|---|
| 01_clean_mens_offer_1x1.png | **APPROVED** | 100.0 | 100.0 | 1.050x | square_1x1 | none | none |
| 02_cluttered_low_contrast_4x5.png | **REJECTED** | 37.0 | 0.0 | 0.000x | meta_feed_4x5 | POLICY_MISLEADING_URGENCY | LOW_CONTRAST, POLICY_EXCESSIVE_TEXT_OVERLAY, HIGH_TEXT_COVERAGE, HIGH_VISUAL_CLUTTER, WEAK_CTA |
| 03_policy_violation_medical_1x1.png | **REJECTED** | 65.0 | 0.0 | 0.000x | square_1x1 | POLICY_UNREALISTIC_CLAIM, POLICY_PROHIBITED_MEDICAL, POLICY_MISLEADING_URGENCY | POLICY_EXCESSIVE_TEXT_OVERLAY, HIGH_TEXT_COVERAGE |
| 04_bad_aspect_blurry_banner.png | **REJECTED** | 39.0 | 0.0 | 0.000x | NONE | NO_MATCHED_PLACEMENT, SEVERE_BLUR | LOW_CONTRAST, WEAK_CTA, WEAK_OFFER |
