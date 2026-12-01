from __future__ import annotations
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from sklearn.model_selection import train_test_split
from causal_uplift.config import CampaignEconomics, EVAL_RESULTS_DIR
from causal_uplift.data import FEATURE_COLS, load_hillstrom, prepare_binary_rct
from causal_uplift.learners import DRLearner, SLearner, TLearner, XLearner
from causal_uplift.metrics import evaluate_uplift
from causal_uplift.policy import evaluate_profit_policy


def run_benchmark(out_dir: Path, seed: int = 42) -> dict:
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
    t_tr, t_te = tr["treatment"].to_numpy(), te["treatment"].to_numpy()

    density_rows: list[dict] = []
    visit_cates: dict[str, list[float]] = {}
    for outcome, otype in (("visit", "binary"), ("conversion", "binary"), ("spend", "continuous")):
        y_tr, y_te = tr[outcome].to_numpy(), te[outcome].to_numpy()
        density = round(float((rct[outcome] > 0).mean()), 4)
        for cls in (SLearner, TLearner, XLearner, DRLearner):
            model = cls(outcome_type=otype, random_state=seed).fit(X_tr, t_tr, y_tr)
            cate = model.predict_cate(X_te)
            if outcome == "visit":
                visit_cates[model.name] = cate
            m = evaluate_uplift(model.name, y_te, t_te, cate, seed=seed)
            density_rows.append({"outcome": outcome, "density": density, **asdict(m)})

    profit_rows: list[dict] = []
    y_visit_te = te["visit"].to_numpy()
    for channel, cost in (("Email ($0.10)", 0.10), ("Paid Ad / SMS ($0.20)", 0.20)):
        econ = CampaignEconomics(contact_cost_usd=cost)
        for name, cate in visit_cates.items():
            summary = evaluate_profit_policy(
                name, y_visit_te, t_te, cate, outcome="visit", econ=econ, seed=seed
            )
            profit_rows.append({"channel": channel, **asdict(summary)})

    payload = {
        "treatment_arm": "Any E-Mail",
        "n_train": len(tr),
        "n_test": len(te),
        "seed": seed,
        "outcome_density_audit": density_rows,
        "profit_policies": profit_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "uplift_benchmark_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# Causal Uplift Benchmark Report (`uplift_v1`)",
        "",
        f"- **Dataset:** Hillstrom RCT (`Any E-Mail` vs. `No E-Mail`, 67/33 split)",
        f"- **Split:** `{len(tr):,}` train / `{len(te):,}` holdout (jointly stratified on treatment, visit, conversion; `seed={seed}`)",
        "",
        "## 1. Outcome-Density Audit",
        "",
        "| Outcome | Density | Model | ATE | Qini Gain | Qini Coef | Uplift@20% | Decile Rho |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in density_rows:
        qc = f"{r['qini_coef']:+.4f}" if r["qini_coef"] is not None else "n/a"
        lines.append(
            f"| {r['outcome']} | {r['density']:.2%} | {r['model_name']} | {r['ate']:+.4f} | "
            f"{r['qini_gain']:+.2f} | {qc} | {r['uplift_at_20']:+.4f} | {r['decile_spearman']:+.3f} |"
        )
    lines.extend([
        "",
        "## 2. Ex-Ante Profit Policy (`visit` holdout)",
        "",
        "| Channel | Model | Break-Even | Treat-All $ | Targeted % | Ex-Ante $ | Gain vs All $ | Best Grid $ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for p in profit_rows:
        lines.append(
            f"| {p['channel']} | {p['model_name']} | {p['breakeven_cate']:+.4f} | "
            f"${p['treat_all_profit_usd']:+,.2f} | {p['threshold_target_frac']:.1%} | "
            f"${p['threshold_profit_usd']:+,.2f} | ${p['profit_gain_vs_all_usd']:+,.2f} | "
            f"${p['best_grid_profit_usd']:+,.2f} (@{int(p['best_grid_frac'] * 100)}%) |"
        )
    (out_dir / "uplift_benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal uplift benchmark and save artifacts.")
    parser.add_argument("--out-dir", type=Path, default=EVAL_RESULTS_DIR / "uplift_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(args.out_dir, seed=args.seed)
    print(f"Saved uplift benchmark artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()
