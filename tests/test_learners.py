import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from causal_uplift.data import FEATURE_COLS
from causal_uplift.learners import DRLearner, SLearner, TLearner, XLearner
from causal_uplift.segmentation import ControlBaselineModel, assign_quadrants, summarize_segments


def _make_synthetic_hte_df(
    n: int = 2400, treated_share: float = 0.5, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    mens = rng.binomial(1, 0.5, n)
    womens = rng.binomial(1, 0.5, n)
    history = rng.normal(250.0, 70.0, n).clip(30.0)
    recency = rng.integers(1, 13, n)
    p0 = np.clip(0.18 + 0.14 * (history > 260.0) + 0.06 * (recency <= 3), 0.12, 0.50)
    true_tau = np.where(mens == 1, 0.25, -0.10)

    t = rng.binomial(1, treated_share, n)
    prob = np.clip(np.where(t == 1, p0 + true_tau, p0), 0.01, 0.99)
    visit = rng.binomial(1, prob)
    spend = np.where(t == 1, 20.0 + 30.0 * mens, 20.0) + rng.normal(0.0, 4.0, n)

    df = pd.DataFrame({
        "recency": recency,
        "history": history,
        "mens": mens,
        "womens": womens,
        "newbie": rng.binomial(1, 0.5, n),
        "zip_code": rng.choice(["Urban", "Suburban", "Rural"], n),
        "channel": rng.choice(["Phone", "Web", "Multichannel"], n),
        "treatment": t,
        "visit": visit,
        "spend": spend,
    })
    return df, true_tau


@pytest.mark.parametrize("learner_cls", [SLearner, TLearner, XLearner, DRLearner])
def test_all_four_learners_recover_true_hte_signal(learner_cls) -> None:
    df, true_tau = _make_synthetic_hte_df(n=2400, treated_share=0.5, seed=42)
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx, test_size=0.30, random_state=42, stratify=df["treatment"])
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]

    learner = learner_cls(random_state=42)
    learner.fit(tr[list(FEATURE_COLS)], tr["treatment"].to_numpy(), tr["visit"].to_numpy())
    cate = learner.predict_cate(te[list(FEATURE_COLS)])

    assert cate.shape == (len(te),)
    assert np.isfinite(cate).all()
    assert abs(cate.mean() - true_tau[te_idx].mean()) < 0.08
    mens_mask = te["mens"].to_numpy() == 1
    assert cate[mens_mask].mean() > cate[~mens_mask].mean() + 0.15
    assert np.corrcoef(cate, true_tau[te_idx])[0, 1] > 0.70


@pytest.mark.parametrize("learner_cls", [XLearner, DRLearner])
def test_x_and_dr_learners_handle_imbalanced_arms(learner_cls) -> None:
    df, _ = _make_synthetic_hte_df(n=2400, treated_share=0.80, seed=7)
    tr, te = train_test_split(df, test_size=0.30, random_state=7, stratify=df["treatment"])

    kwargs = {"n_splits": 3, "random_state": 7} if learner_cls is DRLearner else {"random_state": 7}
    learner = learner_cls(**kwargs).fit(
        tr[list(FEATURE_COLS)], tr["treatment"].to_numpy(), tr["visit"].to_numpy()
    )
    cate = learner.predict_cate(te[list(FEATURE_COLS)])
    mens_mask = te["mens"].to_numpy() == 1
    assert np.isfinite(cate).all()
    assert cate[mens_mask].mean() > cate[~mens_mask].mean() + 0.15


def test_continuous_spend_outcome_mode() -> None:
    df, _ = _make_synthetic_hte_df(n=2000, treated_share=0.5, seed=11)
    tr, te = train_test_split(df, test_size=0.30, random_state=11, stratify=df["treatment"])

    for learner in (TLearner(outcome_type="continuous"), DRLearner(outcome_type="continuous", n_splits=3)):
        learner.fit(tr[list(FEATURE_COLS)], tr["treatment"].to_numpy(), tr["spend"].to_numpy())
        cate = learner.predict_cate(te[list(FEATURE_COLS)])
        mens_mask = te["mens"].to_numpy() == 1
        assert cate[mens_mask].mean() > cate[~mens_mask].mean() + 15.0


def test_unfitted_models_raise_runtime_error() -> None:
    df, _ = _make_synthetic_hte_df(n=50)
    with pytest.raises(RuntimeError, match="must be fitted"):
        SLearner().predict_cate(df[list(FEATURE_COLS)])
    with pytest.raises(RuntimeError, match="must be fitted"):
        ControlBaselineModel().predict(df[list(FEATURE_COLS)])


def test_quadrant_segmentation_identifies_persuadables_and_sleeping_dogs() -> None:
    df, _ = _make_synthetic_hte_df(n=2400, treated_share=0.5, seed=42)
    tr, te = train_test_split(df, test_size=0.30, random_state=42, stratify=df["treatment"])

    base = ControlBaselineModel().fit(tr[list(FEATURE_COLS)], tr["treatment"].to_numpy(), tr["visit"].to_numpy())
    learner = XLearner().fit(tr[list(FEATURE_COLS)], tr["treatment"].to_numpy(), tr["visit"].to_numpy())
    cate = learner.predict_cate(te[list(FEATURE_COLS)])
    p0 = base.predict(te[list(FEATURE_COLS)])

    segs, _ = assign_quadrants(cate, p0)
    by_name = {r.segment: r for r in summarize_segments(te, segs, cate, p0)}
    assert "Persuadables" in by_name and "Sleeping Dogs" in by_name
    assert by_name["Persuadables"].empirical_ate > 0.15
    assert by_name["Sleeping Dogs"].empirical_ate < 0.0
