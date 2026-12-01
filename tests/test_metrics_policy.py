import numpy as np
import pytest
from causal_uplift.config import CampaignEconomics
from causal_uplift.metrics import compute_qini_curve, decile_calibration, evaluate_uplift
from causal_uplift.policy import breakeven_cate, evaluate_profit_policy, value_per_outcome


def _synthetic_ranked_outcomes(n: int = 4000, treated_share: float = 0.65, seed: int = 42):
    rng = np.random.default_rng(seed)
    true_tau = rng.uniform(-0.15, 0.35, n)
    p0 = 0.20
    t = rng.binomial(1, treated_share, n)
    prob = np.clip(np.where(t == 1, p0 + true_tau, p0), 0.01, 0.99)
    y = rng.binomial(1, prob)
    return y, t, true_tau


def test_qini_ranks_oracle_above_random_and_inverted_below_zero() -> None:
    y, t, true_tau = _synthetic_ranked_outcomes(n=4000, treated_share=0.67, seed=7)
    oracle = evaluate_uplift("Oracle", y, t, true_tau)
    inverted = evaluate_uplift("Inverted", y, t, -true_tau)
    noisy = evaluate_uplift("Random", y, t, np.random.default_rng(1).normal(size=len(y)))

    assert oracle.qini_gain > 50.0
    assert oracle.qini_coef is not None and oracle.qini_coef > 0.10
    assert oracle.uplift_at_20 > oracle.ate + 0.10
    assert oracle.decile_spearman > 0.85
    assert inverted.qini_gain < -50.0
    assert abs(noisy.qini_gain) < oracle.qini_gain * 0.25


def test_qini_curve_starts_at_zero_and_matches_random_at_end() -> None:
    y, t, true_tau = _synthetic_ranked_outcomes(n=500, treated_share=0.5)
    curve = compute_qini_curve(y, t, true_tau)
    assert curve.population_frac[0] == 0.0 and curve.population_frac[-1] == 1.0
    assert curve.qini[0] == 0.0 and curve.random[0] == 0.0
    assert curve.qini[-1] == pytest.approx(curve.random[-1])
    assert len(decile_calibration(y, t, true_tau, n_bins=10)) == 10


def test_economics_breakeven_formulas() -> None:
    econ = CampaignEconomics(
        contact_cost_usd=0.20,
        gross_margin_rate=0.40,
        avg_order_value_usd=100.0,
        visit_to_conversion_rate=0.05,
    )
    assert value_per_outcome("spend", econ) == pytest.approx(0.40)
    assert value_per_outcome("conversion", econ) == pytest.approx(40.0)
    assert value_per_outcome("visit", econ) == pytest.approx(2.0)
    assert breakeven_cate("visit", econ) == pytest.approx(0.10)


def test_ex_ante_profit_policy_turns_losing_campaign_profitable() -> None:
    y, t, true_tau = _synthetic_ranked_outcomes(n=5000, treated_share=0.5, seed=99)
    # Global ATE ~ +0.10; at $0.30 cost & $2.00/visit value, breakeven = +0.15 -> Treat-All loses money
    econ = CampaignEconomics(
        contact_cost_usd=0.30,
        gross_margin_rate=0.40,
        avg_order_value_usd=100.0,
        visit_to_conversion_rate=0.05,
    )
    res = evaluate_profit_policy("Oracle", y, t, true_tau, outcome="visit", econ=econ)
    assert res.breakeven_cate == pytest.approx(0.15)
    assert res.treat_all_profit_usd < 0.0
    assert res.threshold_profit_usd > 0.0
    assert res.profit_gain_vs_all_usd > 200.0
    assert 0.25 < res.threshold_target_frac < 0.55
    assert len(res.curve) == 21
