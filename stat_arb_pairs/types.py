from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PairCandidate:
    left: str
    right: str
    sector: str
    alpha: float
    beta: float
    adf_stat: float
    adf_pvalue: float
    half_life_days: float
    residual_std: float
    correlation: float
    zero_crossings: int
    score: float


@dataclass(frozen=True)
class Trade:
    pair: str
    entry_date: str
    exit_date: str
    direction: int
    pnl: float
    gross_return: float
    net_return: float
    holding_days: int


@dataclass(frozen=True)
class KalmanResult:
    beta_path: list[float]
    covariance_path: list[float]
    spread: list[float]
