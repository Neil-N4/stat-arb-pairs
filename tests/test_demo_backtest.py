from __future__ import annotations

from stat_arb_pairs.backtest import run_walk_forward_backtest
from stat_arb_pairs.synthetic import generate_demo_dataset


def test_demo_backtest_runs_end_to_end() -> None:
    dataset = generate_demo_dataset(
        tickers_per_sector=4,
        num_days=1260,
        start_date="2018-01-02",
        seed=5,
    )
    artifacts = run_walk_forward_backtest(
        prices=dataset.prices,
        sector_map=dict(zip(dataset.meta["ticker"], dataset.meta["sector"], strict=False)),
        benchmark_prices=dataset.spy,
        vix=dataset.vix,
        screening_cfg={
            "lookback_days": 252,
            "adf_significance": 0.10,
            "min_half_life_days": 2.0,
            "max_half_life_days": 60.0,
            "max_pairs_per_sector": 50,
        },
        backtest_cfg={
            "formation_months": 12,
            "trading_months": 3,
            "z_entry": 1.5,
            "z_exit": 0.5,
            "z_stop": 3.5,
            "cost_bps_per_side": 5.0,
            "rolling_z_window": 30,
            "kalman_q": 1e-4,
            "kalman_r": 1e-2,
            "max_active_pairs": 6,
            "regime_filter_enabled": True,
        },
    )
    assert len(artifacts.daily_returns) == len(dataset.prices)
    assert "sharpe" in artifacts.summary
    assert "window_return" in artifacts.window_summaries.columns
