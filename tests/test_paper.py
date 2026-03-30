from __future__ import annotations

from stat_arb_pairs.paper import generate_paper_signals
from stat_arb_pairs.synthetic import generate_demo_dataset


def test_paper_signal_generation_runs() -> None:
    dataset = generate_demo_dataset(
        tickers_per_sector=4,
        num_days=756,
        start_date="2019-01-02",
        seed=9,
    )
    signals = generate_paper_signals(
        prices=dataset.prices,
        sector_map=dict(zip(dataset.meta["ticker"], dataset.meta["sector"], strict=False)),
        screening_cfg={
            "lookback_days": 252,
            "adf_significance": 0.10,
            "min_half_life_days": 2.0,
            "max_half_life_days": 60.0,
            "max_pairs_per_sector": 50,
            "min_correlation": 0.3,
            "min_zero_crossings": 3,
            "require_positive_beta": True,
        },
        backtest_cfg={
            "formation_months": 12,
            "z_entry": 1.5,
            "z_stop": 4.0,
            "rolling_z_window": 30,
            "kalman_q": 1e-4,
            "kalman_r": 1e-2,
            "max_active_pairs": 4,
            "max_active_sectors": 0,
            "pair_weighting": "quality",
            "max_sector_exposure": 0.6,
        },
    )
    assert set(["pair", "target_weight", "zscore"]).issubset(signals.columns) or signals.empty
