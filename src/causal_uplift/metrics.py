from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.stats import spearmanr


@dataclass(frozen=True)
class QiniCurveData:
    population_frac: np.ndarray
    qini: np.ndarray
    random: np.ndarray


@dataclass(frozen=True)
class UpliftMetrics:
    model_name: str
    ate: float
    qini_gain: float
    qini_coef: float | None
    uplift_at_20: float
    uplift_at_30: float
    uplift_at_50: float
    decile_spearman: float


@dataclass(frozen=True)
class DecileRow:
    decile: int
    n: int
    mean_pred_cate: float
    empirical_ate: float


def _rank_indices(cate: np.ndarray, seed: int = 42) -> np.ndarray:
    """Sort descending by predicted CATE with deterministic tie-breaking."""
    rng = np.random.default_rng(seed)
    tie_breaker = rng.random(len(cate))
    return np.lexsort((tie_breaker, -np.asarray(cate, dtype=float)))


def compute_qini_curve(
    y: np.ndarray, t: np.ndarray, cate: np.ndarray, seed: int = 42
) -> QiniCurveData:
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=int)
    order = _rank_indices(cate, seed=seed)
    y_s, t_s = y_arr[order], t_arr[order]

    n = len(y_s)
    frac = np.arange(0, n + 1, dtype=float) / n
    cum_t = np.concatenate([[0.0], np.cumsum(t_s)])
    cum_c = np.concatenate([[0.0], np.cumsum(1 - t_s)])
    cum_yt = np.concatenate([[0.0], np.cumsum(y_s * t_s)])
    cum_yc = np.concatenate([[0.0], np.cumsum(y_s * (1 - t_s))])

    with np.errstate(divide="ignore", invalid="ignore"):
        qini = np.where(cum_c > 0.0, cum_yt - cum_yc * (cum_t / cum_c), 0.0)
    random = frac * qini[-1]
    return QiniCurveData(population_frac=frac, qini=qini, random=random)


def uplift_at_k(
    y: np.ndarray, t: np.ndarray, cate: np.ndarray, k_frac: float, seed: int = 42
) -> float:
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=int)
    k = max(2, int(round(len(y_arr) * k_frac)))
    top = _rank_indices(cate, seed=seed)[:k]
    t_top, y_top = t_arr[top], y_arr[top]
    if (t_top == 1).sum() == 0 or (t_top == 0).sum() == 0:
        return 0.0
    return float(y_top[t_top == 1].mean() - y_top[t_top == 0].mean())


def decile_calibration(
    y: np.ndarray, t: np.ndarray, cate: np.ndarray, n_bins: int = 10, seed: int = 42
) -> list[DecileRow]:
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=int)
    c_arr = np.asarray(cate, dtype=float)
    order = _rank_indices(c_arr, seed=seed)
    chunks = np.array_split(order, n_bins)

    rows: list[DecileRow] = []
    for idx, ch in enumerate(chunks, start=1):
        t_ch, y_ch = t_arr[ch], y_arr[ch]
        emp = (
            float(y_ch[t_ch == 1].mean() - y_ch[t_ch == 0].mean())
            if (t_ch == 1).any() and (t_ch == 0).any()
            else 0.0
        )
        rows.append(
            DecileRow(
                decile=idx,
                n=len(ch),
                mean_pred_cate=round(float(c_arr[ch].mean()), 5),
                empirical_ate=round(emp, 5),
            )
        )
    return rows


def evaluate_uplift(
    model_name: str, y: np.ndarray, t: np.ndarray, cate: np.ndarray, seed: int = 42
) -> UpliftMetrics:
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=int)
    curve = compute_qini_curve(y_arr, t_arr, cate, seed=seed)
    qini_gain = float(np.trapezoid(curve.qini - curve.random, curve.population_frac))

    # Radcliffe exact optimal binary Qini denominator
    is_binary = set(np.unique(y_arr)).issubset({0.0, 1.0})
    qini_coef: float | None = None
    if is_binary:
        n = float(len(y_arr))
        yt = float(y_arr[t_arr == 1].sum())
        yc = float(y_arr[t_arr == 0].sum())
        opt_x = np.array([0.0, yt / n, 1.0 - yc / n, 1.0])
        opt_y = np.array([0.0, yt, yt, curve.qini[-1]])
        opt_gain = float(np.trapezoid(opt_y, opt_x) - 0.5 * curve.qini[-1])
        qini_coef = round(qini_gain / opt_gain, 4) if opt_gain > 0 else 0.0

    ate = float(y_arr[t_arr == 1].mean() - y_arr[t_arr == 0].mean())
    deciles = decile_calibration(y_arr, t_arr, cate, n_bins=10, seed=seed)
    rho = spearmanr([d.mean_pred_cate for d in deciles], [d.empirical_ate for d in deciles]).statistic
    rho_val = 0.0 if np.isnan(rho) else float(rho)

    return UpliftMetrics(
        model_name=model_name,
        ate=round(ate, 5),
        qini_gain=round(qini_gain, 2),
        qini_coef=qini_coef,
        uplift_at_20=round(uplift_at_k(y_arr, t_arr, cate, 0.20, seed=seed), 5),
        uplift_at_30=round(uplift_at_k(y_arr, t_arr, cate, 0.30, seed=seed), 5),
        uplift_at_50=round(uplift_at_k(y_arr, t_arr, cate, 0.50, seed=seed), 5),
        decile_spearman=round(rho_val, 3),
    )
