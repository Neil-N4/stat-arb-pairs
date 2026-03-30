from __future__ import annotations

import math

import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import adfuller, coint


def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float, np.ndarray]:
    x_design = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(x_design, y, rcond=None)[0]
    fitted = x_design @ beta
    return float(beta[0]), float(beta[1]), y - fitted


def adf_test(series: np.ndarray, max_lag: int | None = None) -> tuple[float, float]:
    values = np.asarray(series, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 25:
        raise ValueError("ADF requires at least 25 observations.")
    used_lag = max_lag if max_lag is not None else min(10, max(1, len(values) // 20))
    stat, pvalue, *_ = adfuller(values, maxlag=used_lag, regression="c", autolag="AIC")
    return float(stat), float(pvalue)


def engle_granger_test(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    stat, pvalue, _ = coint(y_arr, x_arr, trend="c", autolag="aic")
    return float(stat), float(pvalue)


def estimate_ou_half_life(spread: np.ndarray) -> float:
    x = np.asarray(spread, dtype=float)
    if len(x) < 10:
        return float("inf")
    dx = np.diff(x)
    lagged = x[:-1]
    design = np.column_stack([np.ones(len(dx)), lagged])
    coefs = np.linalg.lstsq(design, dx, rcond=None)[0]
    kappa = -float(coefs[1])
    if kappa <= 0:
        return float("inf")
    return math.log(2.0) / kappa


def rolling_zscore(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    for idx in range(window - 1, len(arr)):
        sample = arr[idx - window + 1 : idx + 1]
        mean = float(sample.mean())
        std = float(sample.std(ddof=1))
        out[idx] = 0.0 if std <= 1e-12 else (arr[idx] - mean) / std
    return out


def realized_volatility(returns: np.ndarray, window: int = 20) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    for idx in range(window - 1, len(arr)):
        sample = arr[idx - window + 1 : idx + 1]
        out[idx] = float(sample.std(ddof=1) * math.sqrt(252.0))
    return out


def zero_crossings(values: np.ndarray) -> int:
    arr = np.asarray(values, dtype=float)
    signs = np.sign(arr)
    signs = signs[signs != 0]
    if len(signs) < 2:
        return 0
    return int(np.sum(signs[1:] != signs[:-1]))
