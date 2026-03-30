from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import _pair_weights, _select_non_overlapping_pairs, _select_top_sectors
from .config import load_config
from .kalman import kalman_hedge_ratio
from .screening import screen_pairs


def generate_paper_signals(
    prices: pd.DataFrame,
    sector_map: dict[str, str],
    screening_cfg: dict[str, float | int | bool],
    backtest_cfg: dict[str, float | int | bool],
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if prices.empty:
        return pd.DataFrame()
    as_of = pd.Timestamp(as_of or prices.index.max())
    available = prices.loc[:as_of]
    if available.empty:
        return pd.DataFrame()

    formation_months = int(backtest_cfg["formation_months"])
    formation_start = as_of - pd.DateOffset(months=formation_months)
    formation_prices = available.loc[formation_start:as_of]
    if formation_prices.empty:
        return pd.DataFrame()

    winners = screen_pairs(
        prices=formation_prices,
        sector_map=sector_map,
        lookback_days=int(screening_cfg["lookback_days"]),
        adf_significance=float(screening_cfg["adf_significance"]),
        min_half_life_days=float(screening_cfg["min_half_life_days"]),
        max_half_life_days=float(screening_cfg["max_half_life_days"]),
        max_pairs_per_sector=int(screening_cfg["max_pairs_per_sector"]),
        min_correlation=float(screening_cfg.get("min_correlation", 0.5)),
        min_zero_crossings=int(screening_cfg.get("min_zero_crossings", 5)),
        require_positive_beta=bool(screening_cfg.get("require_positive_beta", True)),
        allowed_sectors=set(screening_cfg.get("allowed_sectors", [])) or None,
    )
    winners = _select_top_sectors(winners, int(backtest_cfg.get("max_active_sectors", 0)))
    winners = _select_non_overlapping_pairs(winners, int(backtest_cfg["max_active_pairs"]))
    weight_map = _pair_weights(winners, str(backtest_cfg.get("pair_weighting", "equal")))
    max_sector_exposure = float(backtest_cfg.get("max_sector_exposure", 0.5))

    rows: list[dict[str, object]] = []
    sector_used: dict[str, float] = {}
    for pair in winners:
        y = np.log(formation_prices[pair.left].to_numpy(dtype=float))
        x = np.log(formation_prices[pair.right].to_numpy(dtype=float))
        kalman = kalman_hedge_ratio(
            y,
            x,
            q=float(backtest_cfg["kalman_q"]),
            r=float(backtest_cfg["kalman_r"]),
            beta0=pair.beta,
            p0=1.0,
        )
        spread = pd.Series(kalman.spread, index=formation_prices.index)
        beta_series = pd.Series(kalman.beta_path, index=formation_prices.index)
        lookback = max(int(backtest_cfg["rolling_z_window"]), 10)
        spread_mean = float(spread.tail(lookback).mean())
        spread_std = float(spread.tail(lookback).std(ddof=1))
        if spread_std <= 1e-12 or not np.isfinite(spread_std):
            continue
        latest_z = float((spread.iloc[-1] - spread_mean) / spread_std)
        if abs(latest_z) < float(backtest_cfg["z_entry"]) or abs(latest_z) >= float(backtest_cfg["z_stop"]):
            continue

        direction = "long_spread" if latest_z <= -float(backtest_cfg["z_entry"]) else "short_spread"
        raw_weight = float(weight_map.get(f"{pair.left}/{pair.right}", 0.0))
        used = sector_used.get(pair.sector, 0.0)
        capped_weight = min(raw_weight, max(0.0, max_sector_exposure - used))
        if capped_weight <= 1e-9:
            continue
        sector_used[pair.sector] = used + capped_weight

        rows.append(
            {
                "as_of": as_of.strftime("%Y-%m-%d"),
                "pair": f"{pair.left}/{pair.right}",
                "sector": pair.sector,
                "direction": direction,
                "zscore": latest_z,
                "beta": float(beta_series.iloc[-1]),
                "target_weight": capped_weight,
                "left_price": float(formation_prices[pair.left].iloc[-1]),
                "right_price": float(formation_prices[pair.right].iloc[-1]),
                "half_life_days": pair.half_life_days,
                "score": pair.score,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["target_weight", "score"], ascending=False)


def write_paper_artifacts(
    config_path: str,
    output_dir: str | Path,
    as_of: str | None = None,
) -> dict[str, object]:
    from .cli import _load_inputs

    config = load_config(config_path)
    prices, sector_map, _, _ = _load_inputs(config_path)
    signal_frame = generate_paper_signals(
        prices=prices,
        sector_map=sector_map,
        screening_cfg=dict(config["screening"]),
        backtest_cfg=dict(config["backtest"]),
        as_of=pd.Timestamp(as_of) if as_of else None,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    signal_frame.to_csv(out_dir / "signals.csv", index=False)

    payload = {
        "config_path": config_path,
        "as_of": str(signal_frame["as_of"].iloc[0]) if not signal_frame.empty else str(as_of or prices.index.max().date()),
        "signals": int(len(signal_frame)),
        "gross_target": float(signal_frame["target_weight"].sum()) if not signal_frame.empty else 0.0,
        "pairs": signal_frame["pair"].tolist() if not signal_frame.empty else [],
    }
    (out_dir / "paper_state.json").write_text(json.dumps(payload, indent=2))
    return payload
