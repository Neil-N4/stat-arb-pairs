from __future__ import annotations

from stat_arb_pairs.screening import screen_pairs
from stat_arb_pairs.synthetic import generate_demo_dataset


def test_screening_finds_tradeable_pairs() -> None:
    dataset = generate_demo_dataset(
        tickers_per_sector=4,
        num_days=756,
        start_date="2018-01-02",
        seed=3,
    )
    winners = screen_pairs(
        prices=dataset.prices,
        sector_map=dict(zip(dataset.meta["ticker"], dataset.meta["sector"], strict=False)),
        lookback_days=252,
        adf_significance=0.10,
        min_half_life_days=2.0,
        max_half_life_days=60.0,
        max_pairs_per_sector=50,
    )
    assert winners
