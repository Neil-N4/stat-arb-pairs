from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .hmm import GaussianHMM
from .kalman import beta_drift_variance, kalman_hedge_ratio, rolling_beta
from .metrics import annualized_sharpe, summarize_results, trade_statistics
from .screening import screen_pairs
from .stats import ols, realized_volatility
from .types import PairCandidate


@dataclass(frozen=True)
class BacktestArtifacts:
    daily_returns: pd.Series
    benchmark_returns: pd.Series
    trades: pd.DataFrame
    summary: dict[str, float]
    screening_table: pd.DataFrame
    window_summaries: pd.DataFrame
    drift_summary: dict[str, float]
    diagnostics: dict[str, float]


@dataclass(frozen=True)
class WindowPlan:
    formation_start: pd.Timestamp
    formation_end: pd.Timestamp
    trading_start: pd.Timestamp
    trading_end: pd.Timestamp
    winners: tuple


def split_window_plans(
    plans: list[WindowPlan],
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> dict[str, list[WindowPlan]]:
    total = len(plans)
    train_end = max(1, int(total * train_fraction))
    validation_end = max(train_end + 1, int(total * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, total)
    return {
        "train": plans[:train_end],
        "validation": plans[train_end:validation_end],
        "holdout": plans[validation_end:],
    }


def _month_starts(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    months = pd.Series(index=index, data=index).groupby(index.to_period("M")).first()
    return list(months)


def _build_regime_features(vix: pd.Series, benchmark_returns: pd.Series) -> pd.DataFrame:
    features = pd.concat(
        [
            vix.rename("vix"),
            pd.Series(
                realized_volatility(benchmark_returns.to_numpy(dtype=float), window=20),
                index=benchmark_returns.index,
                name="realized_vol",
            ),
        ],
        axis=1,
    ).dropna()
    return features


def _rank_low_vol_state(model: GaussianHMM) -> int:
    assert model.means is not None
    score = model.means.sum(axis=1)
    return int(np.argmin(score))


def _select_non_overlapping_pairs(candidates, max_active_pairs: int):
    selected = []
    used_tickers: set[str] = set()
    for item in candidates:
        if item.left in used_tickers or item.right in used_tickers:
            continue
        selected.append(item)
        used_tickers.add(item.left)
        used_tickers.add(item.right)
        if len(selected) >= max_active_pairs:
            break
    return selected


def _select_top_sectors(candidates: list[PairCandidate], max_active_sectors: int | None) -> list[PairCandidate]:
    if not max_active_sectors or max_active_sectors <= 0:
        return candidates
    sector_scores: dict[str, list[float]] = {}
    for item in candidates:
        sector_scores.setdefault(item.sector, []).append(float(item.score))
    ranked_sectors = sorted(
        sector_scores.items(),
        key=lambda kv: (
            np.mean(sorted(kv[1], reverse=True)[: min(3, len(kv[1]))]),
            max(kv[1]),
            len(kv[1]),
        ),
        reverse=True,
    )
    keep = {sector for sector, _ in ranked_sectors[:max_active_sectors]}
    return [item for item in candidates if item.sector in keep]


def _pair_weights(
    pairs: list[PairCandidate],
    weighting: str,
) -> dict[str, float]:
    if not pairs:
        return {}
    keys = [f"{item.left}/{item.right}" for item in pairs]
    if weighting == "equal":
        weight = 1.0 / len(pairs)
        return {key: weight for key in keys}

    raw = []
    for item in pairs:
        quality = max(float(item.score), 0.0)
        stability = 1.0 / max(float(item.residual_std), 1e-6)
        raw.append(max(quality * stability, 1e-6))
    total = float(np.sum(raw))
    if total <= 1e-12:
        weight = 1.0 / len(pairs)
        return {key: weight for key in keys}
    return {key: value / total for key, value in zip(keys, raw, strict=False)}


def _formation_pair_score(
    pair: PairCandidate,
    formation_prices: pd.DataFrame,
    backtest_cfg: dict[str, float | int | bool],
) -> tuple[float, float, float, int]:
    if len(formation_prices) < 80:
        return float("-inf"), float("-inf"), float("-inf"), 0

    split_idx = max(40, int(len(formation_prices) * 0.67))
    if split_idx >= len(formation_prices) - 5:
        return float("-inf"), float("-inf"), float("-inf"), 0

    calibrate_prices = formation_prices.iloc[:split_idx]
    eval_prices = formation_prices.iloc[split_idx:]

    calibrate_y = np.log(calibrate_prices[pair.left].to_numpy(dtype=float))
    calibrate_x = np.log(calibrate_prices[pair.right].to_numpy(dtype=float))
    _, beta0, _ = ols(calibrate_y, calibrate_x)
    if not np.isfinite(beta0) or beta0 <= 0.0:
        return float("-inf"), float("-inf"), float("-inf"), 0

    eval_y = np.log(eval_prices[pair.left].to_numpy(dtype=float))
    eval_x = np.log(eval_prices[pair.right].to_numpy(dtype=float))
    history_y = np.concatenate([calibrate_y, eval_y])
    history_x = np.concatenate([calibrate_x, eval_x])
    kalman = kalman_hedge_ratio(
        history_y,
        history_x,
        q=float(backtest_cfg["kalman_q"]),
        r=float(backtest_cfg["kalman_r"]),
        beta0=float(beta0),
        p0=1.0,
    )
    combined_index = calibrate_prices.index.append(eval_prices.index)
    spread_series = pd.Series(kalman.spread, index=combined_index)
    beta_series = pd.Series(kalman.beta_path, index=combined_index)

    calibrate_spread = spread_series.loc[calibrate_prices.index]
    spread_mean = float(calibrate_spread.tail(max(int(backtest_cfg["rolling_z_window"]), 10)).mean())
    spread_std = float(calibrate_spread.tail(max(int(backtest_cfg["rolling_z_window"]), 10)).std(ddof=1))
    if spread_std <= 1e-12 or not np.isfinite(spread_std):
        return float("-inf"), float("-inf"), float("-inf"), 0

    zscores = ((spread_series.loc[eval_prices.index] - spread_mean) / spread_std).astype(float)
    left_returns = eval_prices[pair.left].pct_change().fillna(0.0)
    right_returns = eval_prices[pair.right].pct_change().fillna(0.0)
    beta_trade = beta_series.loc[eval_prices.index]
    formation_pair_returns = (
        calibrate_prices[pair.left].pct_change().fillna(0.0)
        - beta0 * calibrate_prices[pair.right].pct_change().fillna(0.0)
    )
    formation_pair_vol = float(formation_pair_returns.std(ddof=1))
    target_daily_vol = float(backtest_cfg.get("target_annual_vol", 0.12)) / np.sqrt(252.0)
    max_leverage = float(backtest_cfg.get("max_leverage", 2.0))
    if not np.isfinite(formation_pair_vol) or formation_pair_vol <= 1e-12:
        leverage = 1.0
    else:
        leverage = min(max_leverage, max(0.25, target_daily_vol / formation_pair_vol))

    cost_per_side = float(backtest_cfg["cost_bps_per_side"]) / 10000.0
    z_entry = float(backtest_cfg["z_entry"])
    z_exit = float(backtest_cfg["z_exit"])
    z_stop = float(backtest_cfg["z_stop"])

    pair_returns = pd.Series(0.0, index=eval_prices.index)
    trade_rows: list[dict[str, object]] = []
    position = 0
    entry_date: pd.Timestamp | None = None
    running_trade_pnl = 0.0

    for idx, date in enumerate(eval_prices.index):
        z = float(zscores.loc[date])
        if not np.isfinite(z):
            continue
        if position == 0:
            if z >= z_entry:
                position = -1
                entry_date = date
                pair_returns.loc[date] -= 2.0 * cost_per_side
                running_trade_pnl = -2.0 * cost_per_side
            elif z <= -z_entry:
                position = 1
                entry_date = date
                pair_returns.loc[date] -= 2.0 * cost_per_side
                running_trade_pnl = -2.0 * cost_per_side
        else:
            leg_return = leverage * position * (
                left_returns.loc[date] - beta_trade.loc[date] * right_returns.loc[date]
            )
            pair_returns.loc[date] += leg_return
            running_trade_pnl += leg_return
            should_exit = abs(z) <= z_exit or abs(z) >= z_stop or idx == len(eval_prices.index) - 1
            if should_exit and entry_date is not None:
                pnl = running_trade_pnl - 2.0 * cost_per_side
                pair_returns.loc[date] -= 2.0 * cost_per_side
                trade_rows.append(
                    {
                        "entry_date": entry_date.strftime("%Y-%m-%d"),
                        "exit_date": date.strftime("%Y-%m-%d"),
                        "net_return": pnl,
                        "holding_days": int((date - entry_date).days),
                    }
                )
                position = 0
                entry_date = None
                running_trade_pnl = 0.0

    trade_df = pd.DataFrame(trade_rows)
    stats = trade_statistics(trade_df)
    sharpe = annualized_sharpe(pair_returns)
    total_return = float((1.0 + pair_returns).prod() - 1.0)
    profit_factor = float(stats["profit_factor"]) if np.isfinite(stats["profit_factor"]) else 10.0
    trades = int(len(trade_df))
    score = sharpe + 0.5 * total_return + 0.15 * min(profit_factor, 5.0) + 0.05 * trades
    return float(score), float(sharpe), float(total_return), trades


def precompute_walk_forward_windows(
    prices: pd.DataFrame,
    sector_map: dict[str, str],
    screening_cfg: dict[str, float | int | bool],
    backtest_cfg: dict[str, float | int | bool],
) -> tuple[list[WindowPlan], dict[str, float]]:
    formation_months = int(backtest_cfg["formation_months"])
    trading_months = int(backtest_cfg["trading_months"])
    step_months = int(backtest_cfg.get("step_months", trading_months))
    z_window = int(backtest_cfg["rolling_z_window"])
    max_active_pairs = int(backtest_cfg["max_active_pairs"])
    max_active_sectors = int(backtest_cfg.get("max_active_sectors", 0))
    months = _month_starts(prices.index)
    min_formation_days = max(int(screening_cfg["lookback_days"]), z_window + 10)
    min_trading_days = max(5, z_window // 2)

    diagnostics = {
        "windows_considered": 0.0,
        "windows_executed": 0.0,
        "windows_skipped_short": 0.0,
        "pairs_screened_total": 0.0,
        "pairs_selected_total": 0.0,
        "pairs_filtered_training_total": 0.0,
    }

    plans: list[WindowPlan] = []
    start = 0
    while start + formation_months + trading_months <= len(months):
        diagnostics["windows_considered"] += 1.0
        formation_start = months[start]
        formation_end = months[start + formation_months] - pd.Timedelta(days=1)
        trading_start = months[start + formation_months]
        trading_end_idx = start + formation_months + trading_months
        trading_end = months[trading_end_idx] - pd.Timedelta(days=1) if trading_end_idx < len(months) else prices.index.max()

        formation_prices = prices.loc[formation_start:formation_end]
        trading_prices = prices.loc[trading_start:trading_end]
        if len(formation_prices) < min_formation_days or len(trading_prices) < min_trading_days:
            diagnostics["windows_skipped_short"] += 1.0
            start += step_months
            continue
        diagnostics["windows_executed"] += 1.0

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
        diagnostics["pairs_screened_total"] += float(len(winners))
        winners = _select_top_sectors(winners, max_active_sectors)
        rank_pairs = bool(backtest_cfg.get("rank_pairs_by_training_performance", True))
        min_training_trades = int(backtest_cfg.get("min_training_trades", 1))
        min_training_sharpe = float(backtest_cfg.get("min_training_sharpe", -10.0))
        if rank_pairs and winners:
            ranked_candidates: list[PairCandidate] = []
            for candidate in winners:
                training_score, training_sharpe, _, training_trades = _formation_pair_score(
                    candidate,
                    formation_prices,
                    backtest_cfg,
                )
                if training_trades < min_training_trades or training_sharpe < min_training_sharpe:
                    diagnostics["pairs_filtered_training_total"] += 1.0
                    continue
                ranked_candidates.append(
                    PairCandidate(
                        left=candidate.left,
                        right=candidate.right,
                        sector=candidate.sector,
                        alpha=candidate.alpha,
                        beta=candidate.beta,
                        adf_stat=candidate.adf_stat,
                        adf_pvalue=candidate.adf_pvalue,
                        half_life_days=candidate.half_life_days,
                        residual_std=candidate.residual_std,
                        correlation=candidate.correlation,
                        zero_crossings=candidate.zero_crossings,
                        score=training_score,
                    )
                )
            winners = sorted(ranked_candidates, key=lambda item: item.score, reverse=True)

        selected = _select_non_overlapping_pairs(winners, max_active_pairs)
        diagnostics["pairs_selected_total"] += float(len(selected))
        plans.append(
            WindowPlan(
                formation_start=formation_start,
                formation_end=formation_end,
                trading_start=trading_start,
                trading_end=trading_end,
                winners=tuple(selected),
            )
        )
        start += step_months
    return plans, diagnostics


def run_walk_forward_backtest(
    prices: pd.DataFrame,
    sector_map: dict[str, str],
    benchmark_prices: pd.Series,
    vix: pd.Series,
    screening_cfg: dict[str, float | int],
    backtest_cfg: dict[str, float | int | bool],
    precomputed_plans: list[WindowPlan] | None = None,
    precomputed_diagnostics: dict[str, float] | None = None,
) -> BacktestArtifacts:
    formation_months = int(backtest_cfg["formation_months"])
    trading_months = int(backtest_cfg["trading_months"])
    q = float(backtest_cfg["kalman_q"])
    r = float(backtest_cfg["kalman_r"])
    z_entry = float(backtest_cfg["z_entry"])
    z_exit = float(backtest_cfg["z_exit"])
    z_stop = float(backtest_cfg["z_stop"])
    z_window = int(backtest_cfg["rolling_z_window"])
    cost_per_side = float(backtest_cfg["cost_bps_per_side"]) / 10000.0
    max_active_pairs = int(backtest_cfg["max_active_pairs"])
    regime_enabled = bool(backtest_cfg["regime_filter_enabled"])

    benchmark_returns = benchmark_prices.pct_change().fillna(0.0)

    daily_returns = pd.Series(0.0, index=prices.index, name="strategy_returns")
    trades: list[dict[str, object]] = []
    screened_rows: list[dict[str, object]] = []
    kalman_errors: list[float] = []
    ols_errors: list[float] = []
    if precomputed_plans is None or precomputed_diagnostics is None:
        plans, diagnostics = precompute_walk_forward_windows(prices, sector_map, screening_cfg, backtest_cfg)
    else:
        plans = precomputed_plans
        diagnostics = dict(precomputed_diagnostics)
    diagnostics["entry_signals"] = 0.0

    return evaluate_window_plans(
        prices=prices,
        benchmark_prices=benchmark_prices,
        vix=vix,
        backtest_cfg=backtest_cfg,
        plans=plans,
        diagnostics=diagnostics,
    )


def evaluate_window_plans(
    prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    vix: pd.Series,
    backtest_cfg: dict[str, float | int | bool],
    plans: list[WindowPlan],
    diagnostics: dict[str, float] | None = None,
) -> BacktestArtifacts:
    q = float(backtest_cfg["kalman_q"])
    r = float(backtest_cfg["kalman_r"])
    z_entry = float(backtest_cfg["z_entry"])
    z_exit = float(backtest_cfg["z_exit"])
    z_stop = float(backtest_cfg["z_stop"])
    z_window = int(backtest_cfg["rolling_z_window"])
    cost_per_side = float(backtest_cfg["cost_bps_per_side"]) / 10000.0
    regime_enabled = bool(backtest_cfg["regime_filter_enabled"])
    max_holding_days = int(backtest_cfg.get("max_holding_days", 0))

    benchmark_returns = benchmark_prices.pct_change().fillna(0.0)
    daily_returns = pd.Series(0.0, index=prices.index, name="strategy_returns")
    trades: list[dict[str, object]] = []
    screened_rows: list[dict[str, object]] = []
    window_rows: list[dict[str, object]] = []
    kalman_errors: list[float] = []
    ols_errors: list[float] = []
    diagnostics = dict(diagnostics or {})
    diagnostics["entry_signals"] = 0.0
    pair_weighting = str(backtest_cfg.get("pair_weighting", "equal"))

    for plan in plans:
        formation_start = plan.formation_start
        formation_end = plan.formation_end
        trading_start = plan.trading_start
        trading_end = plan.trading_end
        winners = list(plan.winners)
        formation_prices = prices.loc[formation_start:formation_end]
        trading_prices = prices.loc[trading_start:trading_end]
        for item in winners:
            screened_rows.append(
                {
                    "window_start": trading_start.strftime("%Y-%m-%d"),
                    "pair": f"{item.left}/{item.right}",
                    "sector": item.sector,
                    "adf_pvalue": item.adf_pvalue,
                    "half_life_days": item.half_life_days,
                    "correlation": item.correlation,
                    "zero_crossings": item.zero_crossings,
                    "score": item.score,
                }
            )

        regime_ok = pd.Series(True, index=trading_prices.index)
        if regime_enabled:
            regime_features = _build_regime_features(
                vix.loc[formation_prices.index.union(trading_prices.index)],
                benchmark_returns.loc[formation_prices.index.union(trading_prices.index)],
            )
            fit_features = regime_features.loc[formation_prices.index.intersection(regime_features.index)]
            pred_features = regime_features.loc[trading_prices.index.intersection(regime_features.index)]
            if len(fit_features) > 30 and len(pred_features) > 0:
                hmm = GaussianHMM(n_states=2, n_iter=20, seed=7).fit(fit_features.to_numpy(dtype=float))
                low_vol_state = _rank_low_vol_state(hmm)
                states = hmm.predict(pred_features.to_numpy(dtype=float))
                regime_ok = pd.Series(states == low_vol_state, index=pred_features.index).reindex(
                    trading_prices.index, fill_value=False
                )

        weight_map = _pair_weights(winners, pair_weighting)
        window_pair_returns = pd.Series(0.0, index=trading_prices.index)
        window_trade_count_before = len(trades)
        for pair in winners:
            train_y = np.log(formation_prices[pair.left].to_numpy(dtype=float))
            train_x = np.log(formation_prices[pair.right].to_numpy(dtype=float))
            test_y = np.log(trading_prices[pair.left].to_numpy(dtype=float))
            test_x = np.log(trading_prices[pair.right].to_numpy(dtype=float))

            history_y = np.concatenate([train_y, test_y])
            history_x = np.concatenate([train_x, test_x])
            kalman = kalman_hedge_ratio(history_y, history_x, q=q, r=r, beta0=pair.beta, p0=1.0)
            beta_series = pd.Series(kalman.beta_path, index=formation_prices.index.append(trading_prices.index))
            spread_series = pd.Series(kalman.spread, index=formation_prices.index.append(trading_prices.index))

            realized = rolling_beta(history_y, history_x, window=20)
            static_beta = np.full_like(realized, pair.beta, dtype=float)
            kalman_errors.append(
                beta_drift_variance(
                    beta_series.loc[trading_prices.index].to_numpy(dtype=float),
                    realized[-len(trading_prices) :],
                )
            )
            ols_errors.append(beta_drift_variance(static_beta[-len(trading_prices) :], realized[-len(trading_prices) :]))

            formation_spread = spread_series.loc[formation_prices.index]
            spread_mean = float(formation_spread.tail(max(z_window, 5)).mean())
            spread_std = float(formation_spread.tail(max(z_window, 5)).std(ddof=1))
            if spread_std <= 1e-12 or not np.isfinite(spread_std):
                continue
            zscores = ((spread_series.loc[trading_prices.index] - spread_mean) / spread_std).astype(float)
            left_returns = trading_prices[pair.left].pct_change().fillna(0.0)
            right_returns = trading_prices[pair.right].pct_change().fillna(0.0)
            beta_trade = beta_series.loc[trading_prices.index]
            formation_left_returns = formation_prices[pair.left].pct_change().fillna(0.0)
            formation_right_returns = formation_prices[pair.right].pct_change().fillna(0.0)
            formation_pair_returns = formation_left_returns - pair.beta * formation_right_returns
            formation_pair_vol = float(formation_pair_returns.std(ddof=1))
            target_daily_vol = float(backtest_cfg.get("target_annual_vol", 0.12)) / np.sqrt(252.0)
            max_leverage = float(backtest_cfg.get("max_leverage", 2.0))
            if not np.isfinite(formation_pair_vol) or formation_pair_vol <= 1e-12:
                leverage = 1.0
            else:
                leverage = min(max_leverage, max(0.25, target_daily_vol / formation_pair_vol))

            pair_returns = pd.Series(0.0, index=trading_prices.index)
            position = 0
            entry_spread = 0.0
            entry_date: pd.Timestamp | None = None
            running_trade_pnl = 0.0

            for idx, date in enumerate(trading_prices.index):
                if not regime_ok.get(date, False):
                    if position != 0 and entry_date is not None:
                        pnl = running_trade_pnl - 2.0 * cost_per_side
                        trades.append(
                            {
                                "pair": f"{pair.left}/{pair.right}",
                                "entry_date": entry_date.strftime("%Y-%m-%d"),
                                "exit_date": date.strftime("%Y-%m-%d"),
                                "direction": position,
                                "pnl": pnl,
                                "gross_return": running_trade_pnl,
                                "net_return": pnl,
                                "holding_days": int((date - entry_date).days),
                            }
                        )
                    position = 0
                    entry_spread = 0.0
                    entry_date = None
                    running_trade_pnl = 0.0
                    continue

                z = zscores.loc[date]
                spread = spread_series.loc[date]
                if np.isnan(z):
                    continue

                if position == 0:
                    if z >= z_entry:
                        position = -1
                        entry_spread = spread
                        entry_date = date
                        pair_returns.loc[date] -= 2.0 * cost_per_side
                        running_trade_pnl = -2.0 * cost_per_side
                        diagnostics["entry_signals"] += 1.0
                    elif z <= -z_entry:
                        position = 1
                        entry_spread = spread
                        entry_date = date
                        pair_returns.loc[date] -= 2.0 * cost_per_side
                        running_trade_pnl = -2.0 * cost_per_side
                        diagnostics["entry_signals"] += 1.0
                else:
                    leg_return = leverage * position * (
                        left_returns.loc[date] - beta_trade.loc[date] * right_returns.loc[date]
                    )
                    pair_returns.loc[date] += leg_return
                    running_trade_pnl += leg_return

                    holding_days = int((date - entry_date).days) if entry_date is not None else 0
                    should_exit = (
                        abs(z) <= z_exit
                        or abs(z) >= z_stop
                        or idx == len(trading_prices.index) - 1
                        or (max_holding_days > 0 and holding_days >= max_holding_days)
                    )
                    if should_exit and entry_date is not None:
                        pnl = running_trade_pnl - 2.0 * cost_per_side
                        pair_returns.loc[date] -= 2.0 * cost_per_side
                        trades.append(
                            {
                                "pair": f"{pair.left}/{pair.right}",
                                "entry_date": entry_date.strftime("%Y-%m-%d"),
                                "exit_date": date.strftime("%Y-%m-%d"),
                                "direction": position,
                                "pnl": pnl,
                                "gross_return": running_trade_pnl,
                                "net_return": pnl,
                                "holding_days": holding_days,
                            }
                        )
                        position = 0
                        entry_spread = 0.0
                        entry_date = None
                        running_trade_pnl = 0.0
            pair_key = f"{pair.left}/{pair.right}"
            weight = float(weight_map.get(pair_key, 0.0))
            window_pair_returns.loc[pair_returns.index] += pair_returns * weight

        daily_returns.loc[window_pair_returns.index] += window_pair_returns
        window_summary = {
            "window_start": trading_start.strftime("%Y-%m-%d"),
            "window_end": trading_end.strftime("%Y-%m-%d"),
            "pairs_selected": float(len(winners)),
            "pair_weighting": pair_weighting,
            "window_return": float((1.0 + window_pair_returns).prod() - 1.0),
            "window_sharpe": annualized_sharpe(window_pair_returns),
            "window_max_drawdown": summarize_results(
                window_pair_returns,
                benchmark_returns.loc[window_pair_returns.index],
                pd.DataFrame(trades[window_trade_count_before:]),
            )["max_drawdown"],
            "window_trades": float(len(trades) - window_trade_count_before),
        }
        window_rows.append(window_summary)

    trades_df = pd.DataFrame(trades)
    screening_table = pd.DataFrame(screened_rows)
    window_summaries = pd.DataFrame(window_rows)
    summary = summarize_results(daily_returns, benchmark_returns, trades_df)
    drift_summary = {
        "kalman_beta_error_variance": float(np.nanmean(kalman_errors)) if kalman_errors else float("nan"),
        "static_beta_error_variance": float(np.nanmean(ols_errors)) if ols_errors else float("nan"),
    }
    if np.isfinite(drift_summary["kalman_beta_error_variance"]) and np.isfinite(
        drift_summary["static_beta_error_variance"]
    ):
        static_var = drift_summary["static_beta_error_variance"]
        if static_var > 1e-12:
            drift_summary["drift_reduction_pct"] = 100.0 * (
                1.0 - drift_summary["kalman_beta_error_variance"] / static_var
            )
        else:
            drift_summary["drift_reduction_pct"] = 0.0
    else:
        drift_summary["drift_reduction_pct"] = float("nan")

    return BacktestArtifacts(
        daily_returns=daily_returns,
        benchmark_returns=benchmark_returns,
        trades=trades_df,
        summary=summary,
        screening_table=screening_table,
        window_summaries=window_summaries,
        drift_summary=drift_summary,
        diagnostics=diagnostics,
    )
