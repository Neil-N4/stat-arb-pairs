from __future__ import annotations

import numpy as np

from stat_arb_pairs.kalman import beta_drift_variance, kalman_hedge_ratio, rolling_beta


def test_kalman_tracks_drifting_beta_better_than_static() -> None:
    rng = np.random.default_rng(11)
    n = 180
    x = rng.normal(0.0, 1.0, size=n).cumsum() + 50.0
    true_beta = np.linspace(0.8, 1.2, n)
    y = true_beta * x + rng.normal(0.0, 0.4, size=n)

    kalman = kalman_hedge_ratio(y, x, q=1e-3, r=0.2, beta0=1.0, p0=1.0)
    realized = rolling_beta(y, x, window=20)
    static = np.full(n, 1.0)

    kalman_var = beta_drift_variance(np.asarray(kalman.beta_path), realized)
    static_var = beta_drift_variance(static, realized)
    assert kalman_var < static_var
