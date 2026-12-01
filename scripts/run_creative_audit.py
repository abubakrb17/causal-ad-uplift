from __future__ import annotations
import argparse
import json
from pathlib import Path
from causal_uplift.config import CREATIVES_DIR, EVAL_RESULTS_DIR, VISION_MODEL_ID
from causal_uplift.creative_analyzer import CREATIVE_PROMPT_VERSION, analyze_creative
from causal_uplift.guardrails import evaluate_creative_guardrails


def run_creative_audit(
    creatives_dir: Path = CREATIVES_DIR,
    out_dir: Path = EVAL_RESULTS_DIR / "creative_v1",
    model_id: str = VISION_MODEL_ID,
) -> dict:
    image_paths = sorted(
        p for p in creatives_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No creative images found in {creatives_dir}")

    records: list[dict] = []
    for path in image_paths:
        analysis = analyze_creative(path, model_id=model_id)
        verdict = evaluate_creative_guardrails(analysis)
        records.append({
            "telemetry": analysis.telemetry.model_dump(mode="json"),
            "vision_audit": analysis.vision_audit.model_dump(mode="json"),
            "call_meta": analysis.call_meta.model_dump(mode="json"),
            "verdict": verdict.model_dump(mode="json"),
        })

    decisions = [r["verdict"]["decision"] for r in records]
    total_cost = round(sum(r["call_meta"]["estimated_cost_usd"] for r in records), 6)
    avg_latency = round(
        sum(r["call_meta"]["latency_ms"] for r in records) / len(records), 1
    )

    payload = {
        "model_id": model_id,
        "prompt_version": CREATIVE_PROMPT_VERSION,
        "summary": {
            "total_creatives": len(records),
            "approved": decisions.count("APPROVED"),
            "needs_revision": decisions.count("NEEDS_REVISION"),
            "rejected": decisions.count("REJECTED"),
            "total_cost_usd": total_cost,
            "avg_latency_ms": avg_latency,
        },
        "creatives": records,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "creative_audit_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# Multimodal Ad Creative Audit Report (`creative_v1`)",
        "",
        f"- **Vision Model:** `{model_id}` (prompt `{CREATIVE_PROMPT_VERSION}`)",
        f"- **Summary:** `{len(records)}` audited | `{decisions.count('APPROVED')}` APPROVED | "
        f"`{decisions.count('NEEDS_REVISION')}` NEEDS_REVISION | `{decisions.count('REJECTED')}` REJECTED",
        f"- **Runtime:** avg `{avg_latency:.1f} ms`/image | total cost `${total_cost:.5f}`",
        "",
        "| Creative | Decision | Raw Score | Readiness | Multiplier | Placements | Hard Blocks | Soft Warnings |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for r in records:
        v = r["verdict"]
        places = ", ".join(v["matched_placements"]) or "NONE"
        hb = ", ".join(b["code"] for b in v["hard_blocks"]) or "none"
        sw = ", ".join(w["code"] for w in v["soft_warnings"]) or "none"
        lines.append(
            f"| {v['filename']} | **{v['decision']}** | {v['raw_quality_score']:.1f} | "
            f"{v['readiness_score']:.1f} | {v['quality_multiplier']:.3f}x | {places} | {hb} | {sw} |"
        )
    (out_dir / "creative_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ad creatives and persist report artifacts.")
    parser.add_argument("--creatives-dir", type=Path, default=CREATIVES_DIR)
    parser.add_argument("--out-dir", type=Path, default=EVAL_RESULTS_DIR / "creative_v1")
    parser.add_argument("--model-id", type=str, default=VISION_MODEL_ID)
    args = parser.parse_args()
    run_creative_audit(args.creatives_dir, args.out_dir, args.model_id)
    print(f"Saved creative audit artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()
