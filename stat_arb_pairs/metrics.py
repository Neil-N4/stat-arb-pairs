from __future__ import annotations

import math

import numpy as np
import pandas as pd


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1.0 + returns.fillna(0.0)).cumprod()


def annualized_sharpe(returns: pd.Series, risk_free: float = 0.0) -> float:
    excess = returns - (risk_free / 252.0)
    vol = float(excess.std(ddof=1))
    if vol <= 1e-12:
        return 0.0
    return float(excess.mean() / vol * math.sqrt(252.0))


def annualized_sortino(returns: pd.Series, risk_free: float = 0.0) -> float:
    excess = returns - (risk_free / 252.0)
    downside = excess[excess < 0.0]
    downside_vol = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    if downside_vol <= 1e-12:
        return 0.0
    return float(excess.mean() / downside_vol * math.sqrt(252.0))


def max_drawdown(returns: pd.Series) -> float:
    eq = equity_curve(returns)
    running_max = eq.cummax()
    drawdown = eq / running_max - 1.0
    return float(abs(drawdown.min()))


def beta_to_benchmark(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    aligned = pd.concat([returns, benchmark_returns], axis=1).dropna()
    aligned.columns = ["strategy", "benchmark"]
    if len(aligned) < 3:
        return float("nan")
    variance = float(aligned["benchmark"].var(ddof=1))
    if variance <= 1e-12:
        return float("nan")
    covariance = float(aligned["strategy"].cov(aligned["benchmark"]))
    return covariance / variance


def trade_statistics(trades: pd.DataFrame) -> dict[str, float]:
    if trades.empty:
        return {
            "win_rate": float("nan"),
            "avg_net_return": float("nan"),
            "median_net_return": float("nan"),
            "avg_holding_days": float("nan"),
            "profit_factor": float("nan"),
        }
    net = trades["net_return"].astype(float)
    wins = net[net > 0.0]
    losses = net[net < 0.0]
    gross_profit = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    return {
        "win_rate": float((net > 0.0).mean()),
        "avg_net_return": float(net.mean()),
        "median_net_return": float(net.median()),
        "avg_holding_days": float(trades["holding_days"].astype(float).mean()),
        "profit_factor": gross_profit / gross_loss if gross_loss > 1e-12 else float("inf"),
    }


def summarize_results(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    trades: pd.DataFrame,
    risk_free: float = 0.0,
) -> dict[str, float]:
    summary = {
        "sharpe": annualized_sharpe(returns, risk_free=risk_free),
        "sortino": annualized_sortino(returns, risk_free=risk_free),
        "max_drawdown": max_drawdown(returns),
        "beta_to_benchmark": beta_to_benchmark(returns, benchmark_returns),
        "round_trip_trades": float(len(trades)),
        "total_return": float(equity_curve(returns).iloc[-1] - 1.0),
    }
    summary.update(trade_statistics(trades))
    return summary
