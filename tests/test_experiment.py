import numpy as np
import pandas as pd
import pytest
from causal_uplift.data import prepare_binary_rct, validate_hillstrom
from causal_uplift.experiment import check_covariate_balance, check_srm, estimate_ate


def _make_synthetic_hillstrom(n_per_arm: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    arms = ["Mens E-Mail", "Womens E-Mail", "No E-Mail"]
    n = n_per_arm * len(arms)
    segment = np.repeat(arms, n_per_arm)
    visit = np.concatenate([
        rng.binomial(1, 0.30, n_per_arm),
        rng.binomial(1, 0.20, n_per_arm),
        rng.binomial(1, 0.10, n_per_arm),
    ])
    return pd.DataFrame({
        "recency": rng.integers(1, 13, n),
        "history_segment": "2) $100 - $200",
        "history": rng.normal(240.0, 50.0, n).clip(20.0),
        "mens": rng.binomial(1, 0.5, n),
        "womens": rng.binomial(1, 0.5, n),
        "zip_code": rng.choice(["Urban", "Suburban", "Rural"], n),
        "newbie": rng.binomial(1, 0.5, n),
        "channel": rng.choice(["Phone", "Web", "Multichannel"], n),
        "segment": segment,
        "visit": visit,
        "conversion": (visit & rng.binomial(1, 0.2, n)).astype(int),
        "spend": np.where(visit == 1, rng.uniform(50.0, 150.0, n), 0.0),
    })


def test_validate_hillstrom_rejects_bad_data() -> None:
    df = _make_synthetic_hillstrom(10)
    with pytest.raises(ValueError, match="Missing required"):
        validate_hillstrom(df.drop(columns=["spend"]))
    bad_nan = df.copy()
    bad_nan.loc[0, "history"] = np.nan
    with pytest.raises(ValueError, match="Unexpected NaN"):
        validate_hillstrom(bad_nan)
    bad_seg = df.copy()
    bad_seg.loc[0, "segment"] = "VIP E-Mail"
    with pytest.raises(ValueError, match="Unknown treatment"):
        validate_hillstrom(bad_seg)


def test_prepare_binary_rct_slices_arms_cleanly() -> None:
    df = _make_synthetic_hillstrom(50)
    mens = prepare_binary_rct(df, treatment_arm="Mens E-Mail")
    assert len(mens) == 100
    assert set(mens["segment"].unique()) == {"Mens E-Mail", "No E-Mail"}
    assert mens["treatment"].mean() == pytest.approx(0.5)

    pooled = prepare_binary_rct(df, treatment_arm="Any E-Mail")
    assert len(pooled) == 150
    assert pooled["treatment"].mean() == pytest.approx(2 / 3)


def test_check_srm_passes_clean_and_flags_skewed() -> None:
    clean = _make_synthetic_hillstrom(300)
    assert check_srm(clean).passed is True

    skewed = pd.DataFrame({"segment": ["A"] * 600 + ["B"] * 400})
    res = check_srm(skewed, expected_ratios={"A": 0.5, "B": 0.5})
    assert res.passed is False
    assert res.p_value < 0.001


def test_covariate_balance_catches_confounded_assignment() -> None:
    clean_rct = prepare_binary_rct(_make_synthetic_hillstrom(400), "Mens E-Mail")
    bal_clean = check_covariate_balance(clean_rct, smd_threshold=0.15)
    assert all(r.balanced for r in bal_clean)

    confounded = clean_rct.copy()
    confounded.loc[confounded["treatment"] == 1, "history"] += 100.0
    bal_bad = check_covariate_balance(confounded, smd_threshold=0.10)
    hist_row = next(r for r in bal_bad if r.feature == "history")
    assert hist_row.balanced is False
    assert abs(hist_row.smd) > 1.0


def test_estimate_ate_recovers_known_synthetic_lift() -> None:
    rct = prepare_binary_rct(_make_synthetic_hillstrom(2000, seed=7), "Mens E-Mail")
    res = estimate_ate(rct, outcome="visit", treatment_arm="Mens E-Mail")
    assert res.ci_low < 0.20 < res.ci_high
    assert res.p_value < 1e-10
