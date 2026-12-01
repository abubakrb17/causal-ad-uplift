from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from causal_uplift.data import FEATURE_COLS
from causal_uplift.learners import (
    OutcomeType,
    _predict_expected,
    build_preprocessor,
    default_outcome_model,
)

QUADRANT_ORDER = ("Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs")
QUADRANT_ACTIONS = {
    "Persuadables": "Target (high ROI)",
    "Sure Things": "Holdout (organic)",
    "Lost Causes": "Suppress (low ROI)",
    "Sleeping Dogs": "Hard Suppress (neg lift)",
}


@dataclass(frozen=True)
class SegmentSummary:
    segment: str
    n: int
    share_pct: float
    mean_pred_cate: float
    mean_baseline: float
    empirical_ate: float | None
    mens_share: float
    womens_share: float
    mean_history: float
    action: str


class ControlBaselineModel:
    """Predicts baseline outcome mu_0(X) = E[Y | T=0, X] cleanly for any meta-learner."""

    def __init__(self, outcome_type: OutcomeType = "binary", random_state: int = 42) -> None:
        self.outcome_type = outcome_type
        self.random_state = random_state
        self.preprocessor = build_preprocessor()
        self.model_: BaseEstimator | None = None

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> ControlBaselineModel:
        X_mat = np.asarray(self.preprocessor.fit_transform(X[list(FEATURE_COLS)]), dtype=float)
        t_arr = np.asarray(t, dtype=int)
        y_arr = np.asarray(y, dtype=int if self.outcome_type == "binary" else float)
        self.model_ = default_outcome_model(self.outcome_type, self.random_state)
        self.model_.fit(X_mat[t_arr == 0], y_arr[t_arr == 0])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("ControlBaselineModel must be fitted before predict.")
        X_mat = np.asarray(self.preprocessor.transform(X[list(FEATURE_COLS)]), dtype=float)
        return _predict_expected(self.model_, X_mat)


def assign_quadrants(
    cate: np.ndarray,
    baseline_prob: np.ndarray,
    sleeping_dog_threshold: float = 0.0,
    persuadable_threshold: float | None = None,
    baseline_threshold: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    cate_arr = np.asarray(cate, dtype=float)
    base_arr = np.asarray(baseline_prob, dtype=float)

    non_neg = cate_arr[cate_arr >= sleeping_dog_threshold]
    pers_thr = (
        float(np.median(non_neg))
        if persuadable_threshold is None and len(non_neg) > 0
        else float(persuadable_threshold if persuadable_threshold is not None else sleeping_dog_threshold)
    )
    base_thr = float(np.median(base_arr)) if baseline_threshold is None else float(baseline_threshold)

    labels = np.select(
        [
            cate_arr < sleeping_dog_threshold,
            cate_arr >= pers_thr,
            base_arr >= base_thr,
        ],
        ["Sleeping Dogs", "Persuadables", "Sure Things"],
        default="Lost Causes",
    )
    return labels, {
        "sleeping_dog_threshold": round(sleeping_dog_threshold, 5),
        "persuadable_threshold": round(pers_thr, 5),
        "baseline_threshold": round(base_thr, 5),
    }


def summarize_segments(
    df_eval: pd.DataFrame,
    segments: np.ndarray,
    cate: np.ndarray,
    baseline_prob: np.ndarray,
    treatment_col: str = "treatment",
    outcome_col: str = "visit",
) -> list[SegmentSummary]:
    total = len(df_eval)
    seg_arr = np.asarray(segments)
    cate_arr = np.asarray(cate, dtype=float)
    base_arr = np.asarray(baseline_prob, dtype=float)
    rows: list[SegmentSummary] = []

    for seg in QUADRANT_ORDER:
        mask = seg_arr == seg
        n = int(mask.sum())
        if n == 0:
            continue
        sub = df_eval.loc[mask]
        t_mask = sub[treatment_col].to_numpy(dtype=bool)
        if t_mask.any() and (~t_mask).any():
            emp_ate = round(
                float(sub.loc[t_mask, outcome_col].mean() - sub.loc[~t_mask, outcome_col].mean()), 4
            )
        else:
            emp_ate = None
        rows.append(
            SegmentSummary(
                segment=seg,
                n=n,
                share_pct=round(n / total * 100.0, 1),
                mean_pred_cate=round(float(cate_arr[mask].mean()), 4),
                mean_baseline=round(float(base_arr[mask].mean()), 4),
                empirical_ate=emp_ate,
                mens_share=round(float(sub["mens"].mean()), 2) if "mens" in sub.columns else 0.0,
                womens_share=round(float(sub["womens"].mean()), 2) if "womens" in sub.columns else 0.0,
                mean_history=round(float(sub["history"].mean()), 1) if "history" in sub.columns else 0.0,
                action=QUADRANT_ACTIONS[seg],
            )
        )
    return rows
