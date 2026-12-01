from __future__ import annotations
import json
import tempfile
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from causal_uplift.allocator import allocate_campaign_budget
from causal_uplift.config import CREATIVES_DIR, EVAL_RESULTS_DIR, VISION_MODEL_ID, CampaignEconomics
from causal_uplift.creative_analyzer import analyze_creative
from causal_uplift.data import FEATURE_COLS, load_hillstrom, prepare_binary_rct
from causal_uplift.guardrails import CreativeGuardrailVerdict, evaluate_creative_guardrails
from causal_uplift.learners import DRLearner, SLearner, TLearner, XLearner
from causal_uplift.metrics import compute_qini_curve, evaluate_uplift
from causal_uplift.policy import evaluate_profit_policy
from causal_uplift.segmentation import ControlBaselineModel, assign_quadrants, summarize_segments

st.set_page_config(
    page_title="Causal Ad Uplift & Creative Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Training S / T / X / DR meta-learners on Hillstrom RCT...")
def load_uplift_workspace(seed: int = 42) -> dict:
    df = load_hillstrom()
    rct = prepare_binary_rct(df, treatment_arm="Any E-Mail")
    strat = (
        rct["treatment"].astype(str)
        + "_"
        + rct["visit"].astype(str)
        + "_"
        + rct["conversion"].astype(str)
    )
    tr, te = train_test_split(rct, test_size=0.30, random_state=seed, stratify=strat)
    X_tr, X_te = tr[list(FEATURE_COLS)], te[list(FEATURE_COLS)]
    t_tr, y_tr = tr["treatment"].to_numpy(), tr["visit"].to_numpy()
    t_te, y_te = te["treatment"].to_numpy(), te["visit"].to_numpy()

    baseline = ControlBaselineModel(random_state=seed).fit(X_tr, t_tr, y_tr)
    base_prob = baseline.predict(X_te)

    preds: dict[str, np.ndarray] = {}
    metrics_rows: list[dict] = []
    for cls in (DRLearner, XLearner, SLearner, TLearner):
        model = cls(random_state=seed).fit(X_tr, t_tr, y_tr)
        cate = model.predict_cate(X_te)
        preds[model.name] = cate
        m = evaluate_uplift(model.name, y_te, t_te, cate, seed=seed)
        metrics_rows.append({
            "Model": m.model_name,
            "ATE": m.ate,
            "Qini Gain": m.qini_gain,
            "Qini Coef": m.qini_coef,
            "Uplift@20%": m.uplift_at_20,
            "Uplift@30%": m.uplift_at_30,
            "Decile Rho": m.decile_spearman,
        })

    return {
        "te": te,
        "y_te": y_te,
        "t_te": t_te,
        "base_prob": base_prob,
        "preds": preds,
        "metrics_df": pd.DataFrame(metrics_rows),
    }


@st.cache_data
def load_saved_artifacts() -> tuple[dict, list[dict]]:
    uplift_path = EVAL_RESULTS_DIR / "uplift_v1" / "uplift_benchmark_results.json"
    creative_path = EVAL_RESULTS_DIR / "creative_v1" / "creative_audit_results.json"
    uplift_json = json.loads(uplift_path.read_text(encoding="utf-8")) if uplift_path.exists() else {}
    creative_json = (
        json.loads(creative_path.read_text(encoding="utf-8")) if creative_path.exists() else {}
    )
    return uplift_json, creative_json.get("creatives", [])


def _init_creative_state(saved_creatives: list[dict]) -> None:
    if "creative_records" not in st.session_state:
        records = []
        for item in saved_creatives:
            fname = item["telemetry"]["filename"]
            img_path = CREATIVES_DIR / fname
            records.append({
                "image_bytes": img_path.read_bytes() if img_path.exists() else None,
                "telemetry": item["telemetry"],
                "vision_audit": item["vision_audit"],
                "call_meta": item["call_meta"],
                "verdict": item["verdict"],
            })
        st.session_state["creative_records"] = records


def _badge_color(decision: str) -> str:
    return {"APPROVED": "green", "NEEDS_REVISION": "orange", "REJECTED": "red"}.get(decision, "gray")


# --- Main Header & Sidebar ---
st.title("Causal Marketing Uplift & Multimodal Creative Studio")
st.caption(
    "Hillstrom 64k RCT Meta-Learners (S / T / X / DR) + Pillow Pixel Telemetry + "
    f"`{VISION_MODEL_ID}` Semantic Guardrails"
)

uplift_json, saved_creatives = load_saved_artifacts()
_init_creative_state(saved_creatives)
ws = load_uplift_workspace()

with st.sidebar:
    st.header("Campaign Controls")
    selected_model = st.selectbox(
        "Causal Meta-Learner",
        options=["DR-Learner", "X-Learner", "S-Learner", "T-Learner"],
        index=0,
    )
    contact_cost = st.slider("Contact / Impression Cost ($)", 0.05, 0.35, 0.20, 0.01)
    gross_margin = st.slider("Gross Margin Rate", 0.20, 0.65, 0.40, 0.05)
    avg_order_value = st.slider("Average Order Value ($)", 50.0, 200.0, 116.0, 2.0)
    visit_to_conv = st.slider("Visit → Conversion Rate", 0.03, 0.12, 0.06, 0.005)
    budget_cap = st.slider("Campaign Budget Cap ($)", 100.0, 3000.0, 400.0, 50.0)

econ = CampaignEconomics(
    contact_cost_usd=contact_cost,
    gross_margin_rate=gross_margin,
    avg_order_value_usd=avg_order_value,
    visit_to_conversion_rate=visit_to_conv,
)

cate = ws["preds"][selected_model]
y_te, t_te = ws["y_te"], ws["t_te"]
policy = evaluate_profit_policy(selected_model, y_te, t_te, cate, outcome="visit", econ=econ)

tab_uplift, tab_creative, tab_alloc = st.tabs([
    "1. Causal Uplift & Profit",
    "2. Multimodal Creative Audit",
    "3. Unified Budget Allocator",
])

# ==================== TAB 1: CAUSAL UPLIFT ====================
with tab_uplift:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Break-Even Visit Lift", f"{policy.breakeven_cate:+.2%}")
    k2.metric("Treat-All Net Profit", f"${policy.treat_all_profit_usd:+,.2f}")
    k3.metric(
        f"{selected_model} Ex-Ante Profit",
        f"${policy.threshold_profit_usd:+,.2f}",
        delta=f"${policy.profit_gain_vs_all_usd:+,.2f} vs Treat-All",
    )
    k4.metric("Targeted Holdout Share", f"{policy.threshold_target_frac:.1%}", f"{policy.threshold_n_targeted:,} users")

    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("Qini Curve (Holdout Visit Uplift)")
        curve = compute_qini_curve(y_te, t_te, cate)
        idx = np.linspace(0, len(curve.population_frac) - 1, 180, dtype=int)
        q_df = pd.DataFrame({
            "Population Targeted": np.concatenate([curve.population_frac[idx], curve.population_frac[idx]]),
            "Cumulative Incremental Visits": np.concatenate([curve.qini[idx], curve.random[idx]]),
            "Strategy": [selected_model] * len(idx) + ["Random Targeting"] * len(idx),
        })
        q_chart = (
            alt.Chart(q_df)
            .mark_line(strokeWidth=2.5)
            .encode(
                x=alt.X("Population Targeted:Q", axis=alt.Axis(format="%")),
                y="Cumulative Incremental Visits:Q",
                color=alt.Color("Strategy:N", scale=alt.Scale(range=["#0EA5E9", "#94A3B8"])),
                strokeDash=alt.condition(
                    alt.datum.Strategy == "Random Targeting", alt.value([5, 5]), alt.value([0])
                ),
            )
            .properties(height=300)
        )
        st.altair_chart(q_chart)

    with c_right:
        st.subheader("Net Profit Curve by Target Fraction")
        p_df = pd.DataFrame([
            {"Target Fraction": pt.target_frac, "Net Profit ($)": pt.net_profit_usd, "Empirical ATE": pt.empirical_ate}
            for pt in policy.curve
        ])
        line = (
            alt.Chart(p_df)
            .mark_line(point=True, color="#10B981", strokeWidth=2.5)
            .encode(
                x=alt.X("Target Fraction:Q", axis=alt.Axis(format="%")),
                y="Net Profit ($):Q",
                tooltip=["Target Fraction", "Net Profit ($)", "Empirical ATE"],
            )
        )
        zero_rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color="#EF4444").encode(y="y:Q")
        thr_rule = (
            alt.Chart(pd.DataFrame({"x": [policy.threshold_target_frac]}))
            .mark_rule(strokeDash=[3, 3], color="#F59E0B", strokeWidth=2)
            .encode(x="x:Q")
        )
        st.altair_chart((line + zero_rule + thr_rule).properties(height=300))

    st.subheader("4-Quadrant Audience Segmentation (Economic Break-Even Split)")
    segs, _ = assign_quadrants(cate, ws["base_prob"], persuadable_threshold=policy.breakeven_cate)
    seg_rows = summarize_segments(ws["te"], segs, cate, ws["base_prob"])
    st.dataframe(
        pd.DataFrame([
            {
                "Quadrant": r.segment,
                "Customers": r.n,
                "Share %": f"{r.share_pct:.1f}%",
                "Pred CATE": f"{r.mean_pred_cate:+.4f}",
                "Holdout Emp ATE": f"{r.empirical_ate:+.4f}" if r.empirical_ate is not None else "n/a",
                "Baseline P0": f"{r.mean_baseline:.3f}",
                "Avg History ($)": f"${r.mean_history:.0f}",
                "Action": r.action,
            }
            for r in seg_rows
        ]),
        hide_index=True,
    )

    with st.expander("Persisted Outcome-Density Benchmark (`evals/results/uplift_v1/`)"):
        if uplift_json.get("outcome_density_audit"):
            st.dataframe(pd.DataFrame(uplift_json["outcome_density_audit"]), hide_index=True)
        else:
            st.dataframe(ws["metrics_df"], hide_index=True)

# ==================== TAB 2: MULTIMODAL CREATIVES ====================
with tab_creative:
    st.subheader("Upload & Audit a New Ad Creative Live")
    up_col1, up_col2 = st.columns([3, 1])
    uploaded = up_col1.file_uploader("Upload PNG / JPG / WEBP creative", type=["png", "jpg", "jpeg", "webp"])
    run_live = up_col2.button("Run Live Vision Audit", type="primary", disabled=uploaded is None)

    if run_live and uploaded is not None:
        with st.spinner(f"Running Pillow telemetry + {VISION_MODEL_ID} audit + guardrails..."):
            suffix = Path(uploaded.name).suffix or ".png"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = Path(tmp.name)
            try:
                analysis = analyze_creative(tmp_path)
                analysis.telemetry.filename = uploaded.name
                verdict = evaluate_creative_guardrails(analysis)
                st.session_state["creative_records"].insert(0, {
                    "image_bytes": uploaded.getvalue(),
                    "telemetry": analysis.telemetry.model_dump(mode="json"),
                    "vision_audit": analysis.vision_audit.model_dump(mode="json"),
                    "call_meta": analysis.call_meta.model_dump(mode="json"),
                    "verdict": verdict.model_dump(mode="json"),
                })
                st.success(f"Audited `{uploaded.name}` → **{verdict.decision}** ({verdict.readiness_score:.1f}/100)")
            except Exception as exc:
                st.error(f"Live Vision audit failed: {exc}")
            finally:
                tmp_path.unlink(missing_ok=True)

    st.divider()
    st.subheader(f"Audited Creative Pool ({len(st.session_state['creative_records'])} assets)")
    for rec in st.session_state["creative_records"]:
        tel, aud, meta, ver = rec["telemetry"], rec["vision_audit"], rec["call_meta"], rec["verdict"]
        color = _badge_color(ver["decision"])
        with st.container(border=True):
            col_img, col_info, col_guard = st.columns([1.2, 2.0, 2.0])
            with col_img:
                if rec.get("image_bytes"):
                    st.image(rec["image_bytes"], caption=f"{tel['width']}x{tel['height']} ({tel['aspect_ratio']})")
            with col_info:
                st.markdown(f"### `{tel['filename']}`  :{color}[**{ver['decision']}**]")
                st.markdown(
                    f"**Headline:** {aud['headline_text']}  \n"
                    f"**CTA:** `{aud['cta_text']}` (`{aud['cta_clarity_score']}/5`) | "
                    f"**Offer:** `{aud['offer_visibility_score']}/5` | "
                    f"**Clutter:** `{aud['visual_clutter_score']}/5` | "
                    f"**Text:** `{aud['estimated_text_coverage_pct']:.0f}%`"
                )
                st.caption(
                    f"Pixels → Placements: `{', '.join(tel['matched_placements']) or 'NONE'}` | "
                    f"RMS Contrast: `{tel['rms_contrast']:.1f}` | Sharpness: `{tel['sharpness_laplacian']:.1f}` | "
                    f"API: `{meta['latency_ms']:.0f} ms` (`${meta['estimated_cost_usd']:.5f}`)"
                )
                st.write(aud["rationale"])
            with col_guard:
                m1, m2 = st.columns(2)
                m1.metric("Raw Quality", f"{ver['raw_quality_score']:.1f}/100")
                m2.metric("Readiness / Mult", f"{ver['readiness_score']:.1f}", f"{ver['quality_multiplier']:.3f}x")
                if ver["hard_blocks"]:
                    st.error("Hard Blocks: " + ", ".join(b["code"] for b in ver["hard_blocks"]))
                if ver["soft_warnings"]:
                    st.warning("Soft Warnings: " + ", ".join(w["code"] for w in ver["soft_warnings"]))
                if not ver["hard_blocks"] and not ver["soft_warnings"]:
                    st.success("All pixel & policy guardrails passed.")

# ==================== TAB 3: UNIFIED ALLOCATOR ====================
with tab_alloc:
    st.subheader("End-to-End Uplift × Creative Budget Allocator")
    all_verdicts = [
        CreativeGuardrailVerdict.model_validate(r["verdict"])
        for r in st.session_state["creative_records"]
    ]
    active_names = st.multiselect(
        "Active Creatives in Campaign Pool (uncheck approved assets to test fail-closed kill-switch)",
        options=[v.filename for v in all_verdicts],
        default=[v.filename for v in all_verdicts],
    )
    selected_verdicts = [v for v in all_verdicts if v.filename in active_names]

    plan = allocate_campaign_budget(
        model_name=selected_model,
        cate=cate,
        verdicts=selected_verdicts,
        outcome="visit",
        econ=econ,
        budget_cap_usd=budget_cap,
        y_eval=y_te,
        t_eval=t_te,
    )

    if plan.launch_status == "READY_TO_LAUNCH":
        st.success(f"Launch Status: **{plan.launch_status}**")
    else:
        st.error(f"Launch Status: **{plan.launch_status}** — Budget hard-locked at `$0.00`.")

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Targeted Customers", f"{plan.total_targeted:,}", f"{plan.target_rate_pct:.1f}% of holdout")
    a2.metric("Allocated Spend", f"${plan.total_spend_usd:,.2f}", f"Cap: ${budget_cap:,.0f}")
    a3.metric("Expected Net Profit", f"${plan.expected_incremental_profit_usd:+,.2f}", f"ROI: {plan.expected_roi_pct:+.1f}%")
    realized = plan.holdout_realized_profit_usd or 0.0
    a4.metric(
        "Realized Holdout RCT Profit",
        f"${realized:+,.2f}",
        f"Emp ATE: {(plan.holdout_empirical_ate or 0.0):+.2%}",
    )

    st.dataframe(
        pd.DataFrame([
            {
                "Creative": r.filename,
                "Decision": r.decision,
                "Multiplier": f"{r.quality_multiplier:.3f}x",
                "Placements": ", ".join(r.matched_placements) or "NONE",
                "Assigned Customers": r.assigned_customers,
                "Allocated Spend ($)": f"${r.allocated_budget_usd:,.2f}",
                "Expected Profit ($)": f"${r.expected_net_profit_usd:+,.2f}",
                "Block Reason": r.block_reason or "-",
            }
            for r in plan.creative_allocations
        ]),
        hide_index=True,
    )
