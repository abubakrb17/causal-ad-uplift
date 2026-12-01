from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Literal
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from causal_uplift.data import CAT_FEATURES, FEATURE_COLS, NUM_FEATURES

OutcomeType = Literal["binary", "continuous"]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(NUM_FEATURES)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CAT_FEATURES)),
        ],
        remainder="drop",
    )


def default_outcome_model(outcome_type: OutcomeType = "binary", random_state: int = 42) -> BaseEstimator:
    params = dict(
        max_depth=4,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=50,
        l2_regularization=1.0,
        random_state=random_state,
    )
    if outcome_type == "binary":
        return HistGradientBoostingClassifier(**params)
    return HistGradientBoostingRegressor(**params)


def _predict_expected(model: BaseEstimator, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(model.predict(X), dtype=float)


class BaseUpliftLearner(ABC):
    name: str = "base"

    def __init__(self, outcome_type: OutcomeType = "binary", random_state: int = 42) -> None:
        self.outcome_type = outcome_type
        self.random_state = random_state
        self.preprocessor: ColumnTransformer | None = None

    def _fit_transform_X(self, X: pd.DataFrame) -> np.ndarray:
        self.preprocessor = build_preprocessor()
        return np.asarray(self.preprocessor.fit_transform(X[list(FEATURE_COLS)]), dtype=float)

    def _transform_X(self, X: pd.DataFrame) -> np.ndarray:
        if self.preprocessor is None:
            raise RuntimeError(f"{self.name} must be fitted before calling predict.")
        return np.asarray(self.preprocessor.transform(X[list(FEATURE_COLS)]), dtype=float)

    def _cast_y(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=int if self.outcome_type == "binary" else float)

    @abstractmethod
    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> BaseUpliftLearner: ...

    @abstractmethod
    def predict_cate(self, X: pd.DataFrame) -> np.ndarray: ...


class SLearner(BaseUpliftLearner):
    """Single-model meta-learner: fits mu(X, T) and predicts mu(X, 1) - mu(X, 0)."""

    name = "S-Learner"

    def __init__(
        self,
        base_model: BaseEstimator | None = None,
        outcome_type: OutcomeType = "binary",
        random_state: int = 42,
    ) -> None:
        super().__init__(outcome_type=outcome_type, random_state=random_state)
        self.base_model = base_model
        self.model_: BaseEstimator | None = None

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> SLearner:
        X_mat = self._fit_transform_X(X)
        t_col = np.asarray(t, dtype=float).reshape(-1, 1)
        proto = self.base_model or default_outcome_model(self.outcome_type, self.random_state)
        self.model_ = clone(proto).fit(np.hstack([X_mat, t_col]), self._cast_y(y))
        return self

    def predict_potential_outcomes(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X_mat = self._transform_X(X)
        zeros = np.zeros((len(X_mat), 1), dtype=float)
        ones = np.ones((len(X_mat), 1), dtype=float)
        mu0 = _predict_expected(self.model_, np.hstack([X_mat, zeros]))
        mu1 = _predict_expected(self.model_, np.hstack([X_mat, ones]))
        return mu0, mu1

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        mu0, mu1 = self.predict_potential_outcomes(X)
        return mu1 - mu0


class TLearner(BaseUpliftLearner):
    """Two-model meta-learner: fits separate mu_0(X) and mu_1(X) response models."""

    name = "T-Learner"

    def __init__(
        self,
        base_model: BaseEstimator | None = None,
        outcome_type: OutcomeType = "binary",
        random_state: int = 42,
    ) -> None:
        super().__init__(outcome_type=outcome_type, random_state=random_state)
        self.base_model = base_model
        self.model_0_: BaseEstimator | None = None
        self.model_1_: BaseEstimator | None = None

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> TLearner:
        X_mat = self._fit_transform_X(X)
        t_arr = np.asarray(t, dtype=int)
        y_arr = self._cast_y(y)
        proto = self.base_model or default_outcome_model(self.outcome_type, self.random_state)
        self.model_0_ = clone(proto).fit(X_mat[t_arr == 0], y_arr[t_arr == 0])
        self.model_1_ = clone(proto).fit(X_mat[t_arr == 1], y_arr[t_arr == 1])
        return self

    def predict_potential_outcomes(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X_mat = self._transform_X(X)
        return _predict_expected(self.model_0_, X_mat), _predict_expected(self.model_1_, X_mat)

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        mu0, mu1 = self.predict_potential_outcomes(X)
        return mu1 - mu0

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def default_cate_model(random_state: int = 42) -> BaseEstimator:
    """Strongly regularized Stage-2 regressor to resist noisy pseudo-outcomes."""
    return HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        max_iter=120,
        min_samples_leaf=80,
        l2_regularization=2.0,
        random_state=random_state,
    )


def default_propensity_model(random_state: int = 42) -> BaseEstimator:
    return LogisticRegression(max_iter=500, C=1.0, random_state=random_state)


class XLearner(BaseUpliftLearner):
    """Kunzel et al. (2019) X-Learner with propensity-weighted Stage-2 CATE models."""

    name = "X-Learner"

    def __init__(
        self,
        outcome_model: BaseEstimator | None = None,
        cate_model: BaseEstimator | None = None,
        propensity_model: BaseEstimator | None = None,
        outcome_type: OutcomeType = "binary",
        random_state: int = 42,
    ) -> None:
        super().__init__(outcome_type=outcome_type, random_state=random_state)
        self.outcome_model = outcome_model
        self.cate_model = cate_model
        self.propensity_model = propensity_model
        self.tau_0_: BaseEstimator | None = None
        self.tau_1_: BaseEstimator | None = None
        self.propensity_: BaseEstimator | None = None

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> XLearner:
        X_mat = self._fit_transform_X(X)
        t_arr = np.asarray(t, dtype=int)
        y_arr = self._cast_y(y)

        out_proto = self.outcome_model or default_outcome_model(self.outcome_type, self.random_state)
        mu0 = clone(out_proto).fit(X_mat[t_arr == 0], y_arr[t_arr == 0])
        mu1 = clone(out_proto).fit(X_mat[t_arr == 1], y_arr[t_arr == 1])

        # Stage 2: Impute individual treatment effects on opposite arms
        d1 = y_arr[t_arr == 1].astype(float) - _predict_expected(mu0, X_mat[t_arr == 1])
        d0 = _predict_expected(mu1, X_mat[t_arr == 0]) - y_arr[t_arr == 0].astype(float)

        cate_proto = self.cate_model or default_cate_model(self.random_state)
        self.tau_1_ = clone(cate_proto).fit(X_mat[t_arr == 1], d1)
        self.tau_0_ = clone(cate_proto).fit(X_mat[t_arr == 0], d0)

        prop_proto = self.propensity_model or default_propensity_model(self.random_state)
        self.propensity_ = clone(prop_proto).fit(X_mat, t_arr)
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        X_mat = self._transform_X(X)
        g = np.clip(_predict_expected(self.propensity_, X_mat), 0.05, 0.95)
        tau0 = np.asarray(self.tau_0_.predict(X_mat), dtype=float)
        tau1 = np.asarray(self.tau_1_.predict(X_mat), dtype=float)
        return g * tau0 + (1.0 - g) * tau1


class DRLearner(BaseUpliftLearner):
    """Cross-fitted Doubly Robust (AIPW) meta-learner (Kennedy, 2020)."""

    name = "DR-Learner"

    def __init__(
        self,
        outcome_model: BaseEstimator | None = None,
        cate_model: BaseEstimator | None = None,
        propensity_model: BaseEstimator | None = None,
        n_splits: int = 5,
        outcome_type: OutcomeType = "binary",
        random_state: int = 42,
    ) -> None:
        super().__init__(outcome_type=outcome_type, random_state=random_state)
        self.outcome_model = outcome_model
        self.cate_model = cate_model
        self.propensity_model = propensity_model
        self.n_splits = n_splits
        self.final_model_: BaseEstimator | None = None

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> DRLearner:
        X_mat = self._fit_transform_X(X)
        t_arr = np.asarray(t, dtype=int)
        y_arr = self._cast_y(y)
        y_flt = y_arr.astype(float)

        n = len(X_mat)
        mu0_oof = np.zeros(n, dtype=float)
        mu1_oof = np.zeros(n, dtype=float)
        e_oof = np.zeros(n, dtype=float)

        out_proto = self.outcome_model or default_outcome_model(self.outcome_type, self.random_state)
        prop_proto = self.propensity_model or default_propensity_model(self.random_state)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        for tr_idx, va_idx in skf.split(X_mat, t_arr):
            X_tr, t_tr, y_tr = X_mat[tr_idx], t_arr[tr_idx], y_arr[tr_idx]
            X_va = X_mat[va_idx]
            m0 = clone(out_proto).fit(X_tr[t_tr == 0], y_tr[t_tr == 0])
            m1 = clone(out_proto).fit(X_tr[t_tr == 1], y_tr[t_tr == 1])
            ep = clone(prop_proto).fit(X_tr, t_tr)
            mu0_oof[va_idx] = _predict_expected(m0, X_va)
            mu1_oof[va_idx] = _predict_expected(m1, X_va)
            e_oof[va_idx] = np.clip(_predict_expected(ep, X_va), 0.05, 0.95)

        # AIPW doubly robust pseudo-outcome
        psi = (
            (mu1_oof - mu0_oof)
            + t_arr * (y_flt - mu1_oof) / e_oof
            - (1 - t_arr) * (y_flt - mu0_oof) / (1.0 - e_oof)
        )
        cate_proto = self.cate_model or default_cate_model(self.random_state)
        self.final_model_ = clone(cate_proto).fit(X_mat, psi)
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        X_mat = self._transform_X(X)
        return np.asarray(self.final_model_.predict(X_mat), dtype=float)
