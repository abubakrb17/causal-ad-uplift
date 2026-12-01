from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats
from causal_uplift.data import CAT_FEATURES, NUM_FEATURES, OUTCOME_COLS, TreatmentArm


@dataclass(frozen=True)
class SRMResult:
    observed_counts: dict[str, int]
    expected_counts: dict[str, float]
    chi2_stat: float
    p_value: float
    alpha: float
    passed: bool


@dataclass(frozen=True)
class CovariateBalanceRow:
    feature: str
    treated_mean: float
    control_mean: float
    smd: float
    balanced: bool


@dataclass(frozen=True)
class ATEResult:
    treatment_arm: str
    outcome: str
    n_treated: int
    n_control: int
    treated_mean: float
    control_mean: float
    ate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    relative_lift_pct: float


def check_srm(
    df: pd.DataFrame,
    group_col: str = "segment",
    expected_ratios: dict[str, float] | None = None,
    alpha: float = 0.001,
) -> SRMResult:
    """Chi-square goodness-of-fit test for Sample Ratio Mismatch (default alpha=0.001)."""
    counts = df[group_col].value_counts().to_dict()
    groups = sorted(counts.keys())
    if expected_ratios is None:
        expected_ratios = {g: 1.0 / len(groups) for g in groups}

    total = len(df)
    obs = np.array([counts.get(g, 0) for g in groups], dtype=float)
    exp = np.array([expected_ratios[g] * total for g in groups], dtype=float)
    chi2, p_val = stats.chisquare(f_obs=obs, f_exp=exp)
    return SRMResult(
        observed_counts={g: int(counts.get(g, 0)) for g in groups},
        expected_counts={g: round(float(expected_ratios[g] * total), 2) for g in groups},
        chi2_stat=round(float(chi2), 4),
        p_value=round(float(p_val), 6),
        alpha=alpha,
        passed=bool(p_val >= alpha),
    )


def check_covariate_balance(
    rct_df: pd.DataFrame, smd_threshold: float = 0.1
) -> list[CovariateBalanceRow]:
    """Compute Standardized Mean Difference (SMD) for all numeric & one-hot features."""
    t_mask = rct_df["treatment"].to_numpy(dtype=bool)
    num_df = rct_df[list(NUM_FEATURES)].astype(float)
    cat_df = pd.get_dummies(rct_df[list(CAT_FEATURES)], dtype=float)
    feat_df = pd.concat([num_df, cat_df], axis=1)

    rows: list[CovariateBalanceRow] = []
    for col in feat_df.columns:
        x_t = feat_df.loc[t_mask, col].to_numpy(dtype=float)
        x_c = feat_df.loc[~t_mask, col].to_numpy(dtype=float)
        m_t, m_c = float(x_t.mean()), float(x_c.mean())
        pooled_sd = float(np.sqrt(0.5 * (x_t.var(ddof=1) + x_c.var(ddof=1))))
        smd = 0.0 if pooled_sd == 0.0 else (m_t - m_c) / pooled_sd
        rows.append(
            CovariateBalanceRow(
                feature=col,
                treated_mean=round(m_t, 4),
                control_mean=round(m_c, 4),
                smd=round(smd, 4),
                balanced=abs(smd) < smd_threshold,
            )
        )
    return sorted(rows, key=lambda r: abs(r.smd), reverse=True)


def estimate_ate(
    rct_df: pd.DataFrame,
    outcome: str = "visit",
    treatment_arm: TreatmentArm = "Any E-Mail",
    alpha: float = 0.05,
) -> ATEResult:
    """Welch two-sample difference-in-means ATE with exact Welch-Satterthwaite CI."""
    t_mask = rct_df["treatment"].to_numpy(dtype=bool)
    y_t = rct_df.loc[t_mask, outcome].to_numpy(dtype=float)
    y_c = rct_df.loc[~t_mask, outcome].to_numpy(dtype=float)
    m_t, m_c = float(y_t.mean()), float(y_c.mean())
    ate = m_t - m_c
    se = float(np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c)))

    res = stats.ttest_ind(y_t, y_c, equal_var=False)
    ci = res.confidence_interval(confidence_level=1.0 - alpha)
    rel_lift = (ate / m_c * 100.0) if m_c != 0.0 else 0.0
    return ATEResult(
        treatment_arm=treatment_arm,
        outcome=outcome,
        n_treated=len(y_t),
        n_control=len(y_c),
        treated_mean=round(m_t, 5),
        control_mean=round(m_c, 5),
        ate=round(ate, 5),
        se=round(se, 5),
        ci_low=round(float(ci.low), 5),
        ci_high=round(float(ci.high), 5),
        p_value=float(res.pvalue),
        relative_lift_pct=round(rel_lift, 2),
    )


def summarize_all_arms(df: pd.DataFrame) -> list[ATEResult]:
    from causal_uplift.data import prepare_binary_rct

    results: list[ATEResult] = []
    for arm in ("Mens E-Mail", "Womens E-Mail", "Any E-Mail"):
        rct = prepare_binary_rct(df, treatment_arm=arm)
        for outcome in OUTCOME_COLS:
            results.append(estimate_ate(rct, outcome=outcome, treatment_arm=arm))
    return results
