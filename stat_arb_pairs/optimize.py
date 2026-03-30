from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .backtest import precompute_walk_forward_windows, run_walk_forward_backtest, split_window_plans
from .config import load_config


@dataclass(frozen=True)
class CandidateResult:
    z_entry: float
    z_exit: float
    z_stop: float
    max_active_pairs: int
    step_months: int
    max_holding_days: int
    pair_weighting: str
    regime_filter_enabled: bool
    train_sharpe: float
    validation_sharpe: float
    holdout_sharpe: float
    train_return: float
    validation_return: float
    holdout_return: float
    train_trades: int
    validation_trades: int
    holdout_trades: int


def default_candidate_grid() -> list[dict[str, float | int | bool]]:
    return [
        {
            "z_entry": 2.0,
            "z_exit": 0.5,
            "z_stop": 3.0,
            "max_active_pairs": 8,
            "step_months": 1,
            "max_holding_days": 0,
            "pair_weighting": "equal",
            "regime_filter_enabled": False,
        },
        {
            "z_entry": 2.25,
            "z_exit": 0.5,
            "z_stop": 3.5,
            "max_active_pairs": 6,
            "step_months": 1,
            "max_holding_days": 7,
            "pair_weighting": "quality",
            "regime_filter_enabled": False,
        },
        {
            "z_entry": 2.5,
            "z_exit": 0.5,
            "z_stop": 4.0,
            "max_active_pairs": 4,
            "step_months": 1,
            "max_holding_days": 7,
            "pair_weighting": "quality",
            "regime_filter_enabled": False,
        },
        {
            "z_entry": 2.75,
            "z_exit": 0.5,
            "z_stop": 4.0,
            "max_active_pairs": 4,
            "step_months": 1,
            "max_holding_days": 7,
            "pair_weighting": "quality",
            "regime_filter_enabled": False,
        },
        {
            "z_entry": 2.5,
            "z_exit": 0.5,
            "z_stop": 4.0,
            "max_active_pairs": 4,
            "step_months": 1,
            "max_holding_days": 7,
            "pair_weighting": "quality",
            "regime_filter_enabled": True,
        },
    ]


def optimize_config(config_path: str) -> tuple[dict[str, object], pd.DataFrame]:
    from .cli import _load_inputs

    config = load_config(config_path)
    prices, sector_map, spy, vix = _load_inputs(config_path)
    base_screen = dict(config["screening"])
    base_back = dict(config["backtest"])
    plans, diagnostics = precompute_walk_forward_windows(prices, sector_map, base_screen, base_back)
    splits = split_window_plans(plans, train_fraction=0.6, validation_fraction=0.2)

    rows: list[CandidateResult] = []
    for candidate in default_candidate_grid():
        candidate_back = dict(base_back)
        candidate_back.update(candidate)
        metrics: dict[str, float | int] = {}
        for split_name in ("train", "validation", "holdout"):
            art = run_walk_forward_backtest(
                prices,
                sector_map,
                spy,
                vix,
                base_screen,
                candidate_back,
                precomputed_plans=splits[split_name],
                precomputed_diagnostics=diagnostics,
            )
            metrics[f"{split_name}_sharpe"] = art.summary["sharpe"]
            metrics[f"{split_name}_return"] = art.summary["total_return"]
            metrics[f"{split_name}_trades"] = int(art.summary["round_trip_trades"])
        rows.append(
            CandidateResult(
                z_entry=float(candidate["z_entry"]),
                z_exit=float(candidate["z_exit"]),
                z_stop=float(candidate["z_stop"]),
                max_active_pairs=int(candidate["max_active_pairs"]),
                step_months=int(candidate["step_months"]),
                max_holding_days=int(candidate["max_holding_days"]),
                pair_weighting=str(candidate["pair_weighting"]),
                regime_filter_enabled=bool(candidate["regime_filter_enabled"]),
                train_sharpe=float(metrics["train_sharpe"]),
                validation_sharpe=float(metrics["validation_sharpe"]),
                holdout_sharpe=float(metrics["holdout_sharpe"]),
                train_return=float(metrics["train_return"]),
                validation_return=float(metrics["validation_return"]),
                holdout_return=float(metrics["holdout_return"]),
                train_trades=int(metrics["train_trades"]),
                validation_trades=int(metrics["validation_trades"]),
                holdout_trades=int(metrics["holdout_trades"]),
            )
        )

    frame = pd.DataFrame(asdict(row) for row in rows)
    frame = frame.sort_values(["validation_sharpe", "train_sharpe", "validation_return"], ascending=False)
    best = frame.iloc[0].to_dict()
    locked_backtest = dict(base_back)
    locked_backtest.update(
        {
            "z_entry": float(best["z_entry"]),
            "z_exit": float(best["z_exit"]),
                "z_stop": float(best["z_stop"]),
                "max_active_pairs": int(best["max_active_pairs"]),
                "step_months": int(best["step_months"]),
                "max_holding_days": int(best["max_holding_days"]),
                "pair_weighting": str(best["pair_weighting"]),
                "regime_filter_enabled": bool(best["regime_filter_enabled"]),
            }
        )
    return {
        "config_path": config_path,
        "locked_backtest": locked_backtest,
        "split_counts": {key: len(value) for key, value in splits.items()},
        "best_candidate": best,
    }, frame


def write_optimization_outputs(config_path: str, output_dir: str | Path) -> dict[str, object]:
    summary, frame = optimize_config(config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "candidate_results.csv", index=False)
    (out_dir / "optimization_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
