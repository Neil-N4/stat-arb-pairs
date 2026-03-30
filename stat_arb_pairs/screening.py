from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from .stats import adf_test, engle_granger_test, estimate_ou_half_life, ols, zero_crossings
from .types import PairCandidate


def screen_pairs(
    prices: pd.DataFrame,
    sector_map: dict[str, str],
    lookback_days: int,
    adf_significance: float,
    min_half_life_days: float,
    max_half_life_days: float,
    max_pairs_per_sector: int,
    min_correlation: float = 0.5,
    min_zero_crossings: int = 5,
    require_positive_beta: bool = True,
    allowed_sectors: set[str] | None = None,
) -> list[PairCandidate]:
    sample = prices.tail(lookback_days).dropna(axis=1)
    by_sector: dict[str, list[str]] = defaultdict(list)
    for ticker in sample.columns:
        sector = sector_map.get(ticker)
        if sector and sector != "Unknown":
            if allowed_sectors is not None and sector not in allowed_sectors:
                continue
            by_sector[sector].append(ticker)

    winners: list[PairCandidate] = []
    for sector, tickers in by_sector.items():
        candidates = []
        for left, right in list(combinations(sorted(tickers), 2))[:max_pairs_per_sector]:
            left_series = np.log(sample[left].to_numpy(dtype=float))
            right_series = np.log(sample[right].to_numpy(dtype=float))
            left_returns = np.diff(left_series)
            right_returns = np.diff(right_series)
            correlation = float(np.corrcoef(left_returns, right_returns)[0, 1])
            if not np.isfinite(correlation) or correlation < min_correlation:
                continue
            left_adf_stat, left_adf_p = adf_test(left_series)
            right_adf_stat, right_adf_p = adf_test(right_series)
            if left_adf_p < 0.10 or right_adf_p < 0.10:
                continue

            alpha, beta, residuals = ols(left_series, right_series)
            if require_positive_beta and beta <= 0.0:
                continue
            spread_stat, spread_p = engle_granger_test(left_series, right_series)
            if spread_p >= adf_significance:
                continue

            half_life = estimate_ou_half_life(residuals)
            if not (min_half_life_days <= half_life <= max_half_life_days):
                continue
            crossings = zero_crossings(residuals)
            if crossings < min_zero_crossings:
                continue
            half_life_penalty = abs(half_life - 10.0) / 10.0
            score = (
                (1.0 - min(spread_p, 1.0))
                + 0.75 * correlation
                + 0.05 * crossings
                - 0.35 * half_life_penalty
                - 0.10 * float(np.std(residuals, ddof=1))
            )

            candidates.append(
                PairCandidate(
                    left=left,
                    right=right,
                    sector=sector,
                    alpha=alpha,
                    beta=beta,
                    adf_stat=spread_stat,
                    adf_pvalue=spread_p,
                    half_life_days=half_life,
                    residual_std=float(np.std(residuals, ddof=1)),
                    correlation=correlation,
                    zero_crossings=crossings,
                    score=float(score),
                )
            )
        candidates.sort(key=lambda item: (-item.score, item.adf_pvalue, -item.correlation, item.half_life_days))
        winners.extend(candidates)
    return winners
