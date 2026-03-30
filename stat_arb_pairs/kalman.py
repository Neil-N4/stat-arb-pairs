from __future__ import annotations

import numpy as np

from .types import KalmanResult


def kalman_hedge_ratio(
    y: np.ndarray,
    x: np.ndarray,
    q: float,
    r: float,
    beta0: float = 1.0,
    p0: float = 1.0,
) -> KalmanResult:
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    beta = float(beta0)
    covariance = float(p0)

    beta_path: list[float] = []
    covariance_path: list[float] = []
    spread: list[float] = []

    for x_t, y_t in zip(x_arr, y_arr, strict=True):
        beta_pred = beta
        covariance_pred = covariance + q

        innovation = y_t - x_t * beta_pred
        innovation_var = (x_t * x_t * covariance_pred) + r
        gain = 0.0 if innovation_var <= 1e-12 else covariance_pred * x_t / innovation_var

        beta = beta_pred + gain * innovation
        covariance = (1.0 - gain * x_t) * covariance_pred

        beta_path.append(float(beta))
        covariance_path.append(float(covariance))
        spread.append(float(y_t - beta * x_t))

    return KalmanResult(
        beta_path=beta_path,
        covariance_path=covariance_path,
        spread=spread,
    )


def rolling_beta(y: np.ndarray, x: np.ndarray, window: int = 20) -> np.ndarray:
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    result = np.full(len(y_arr), np.nan, dtype=float)
    for idx in range(window - 1, len(y_arr)):
        y_slice = y_arr[idx - window + 1 : idx + 1]
        x_slice = x_arr[idx - window + 1 : idx + 1]
        design = np.column_stack([np.ones(len(x_slice)), x_slice])
        beta = np.linalg.lstsq(design, y_slice, rcond=None)[0][1]
        result[idx] = float(beta)
    return result


def beta_drift_variance(estimated: np.ndarray, realized: np.ndarray) -> float:
    mask = np.isfinite(estimated) & np.isfinite(realized)
    if not mask.any():
        return float("nan")
    error = estimated[mask] - realized[mask]
    return float(np.var(error))
