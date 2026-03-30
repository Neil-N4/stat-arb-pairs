from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


SECTORS = [
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
]


@dataclass(frozen=True)
class DemoDataset:
    prices: pd.DataFrame
    constituents: pd.DataFrame
    meta: pd.DataFrame
    spy: pd.Series
    vix: pd.Series


def generate_demo_dataset(
    tickers_per_sector: int,
    num_days: int,
    start_date: str,
    seed: int = 7,
) -> DemoDataset:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=num_days)

    sector_returns: dict[str, np.ndarray] = {}
    for sector in SECTORS:
        base_vol = rng.uniform(0.007, 0.015)
        sector_returns[sector] = rng.normal(0.00025, base_vol, size=num_days)

    stress = np.zeros(num_days, dtype=int)
    stress_start = int(num_days * 0.72)
    stress_end = int(num_days * 0.80)
    stress[stress_start:stress_end] = 1

    prices: dict[str, pd.Series] = {}
    constituents_rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, str]] = []
    ticker_index = 0

    for sector in SECTORS:
        for pair_id in range(tickers_per_sector // 2):
            x_returns = sector_returns[sector] + rng.normal(0.0, 0.004, size=num_days)
            x_price = 60.0 * np.exp(np.cumsum(x_returns))

            beta_path = np.zeros(num_days, dtype=float)
            beta_path[0] = 1.0 + rng.normal(0.0, 0.05)
            spread = np.zeros(num_days, dtype=float)
            reversion_speed = rng.uniform(0.12, 0.24)
            for t in range(1, num_days):
                regime_scale = 1.8 if stress[t] else 1.0
                beta_path[t] = beta_path[t - 1] + rng.normal(0.0, 0.003 * regime_scale)
                spread[t] = (
                    spread[t - 1]
                    - reversion_speed * spread[t - 1]
                    + rng.normal(0.0, 0.55 * regime_scale)
                )
            for leg in range(2):
                ticker = f"{sector.split()[0][:3].upper()}{ticker_index:02d}"
                ticker_index += 1
                if leg == 0:
                    idio_level = np.cumsum(rng.normal(0.0, 0.15, size=num_days))
                    price_path = x_price + idio_level
                else:
                    idio_level = np.cumsum(rng.normal(0.0, 0.12, size=num_days))
                    price_path = beta_path * x_price + spread + idio_level
                price_path = np.maximum(price_path, 8.0)
                prices[ticker] = pd.Series(price_path, index=dates)
                meta_rows.append({"ticker": ticker, "sector": sector})

                for dt in dates:
                    active = True
                    if ticker_index % 9 == 0 and dt.year >= 2021:
                        active = dt < dates[int(num_days * 0.85)]
                    constituents_rows.append(
                        {
                            "date": dt.strftime("%Y-%m-%d"),
                            "ticker": ticker,
                            "sector": sector,
                            "is_member": active,
                        }
                    )

    prices_df = pd.DataFrame(prices).sort_index()
    market_ret = np.mean(np.column_stack(list(sector_returns.values())), axis=1)
    spy = pd.Series(400.0 * np.exp(np.cumsum(market_ret)), index=dates, name="SPY")
    vix = pd.Series(18.0 + stress * 12.0 + rng.normal(0.0, 1.5, size=num_days), index=dates, name="VIX")
    return DemoDataset(
        prices=prices_df,
        constituents=pd.DataFrame(constituents_rows),
        meta=pd.DataFrame(meta_rows),
        spy=spy,
        vix=vix,
    )
