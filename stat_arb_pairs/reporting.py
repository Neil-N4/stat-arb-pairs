from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .backtest import precompute_walk_forward_windows, run_walk_forward_backtest, split_window_plans
from .config import load_config


def generate_robustness_report(config_path: str, output_dir: str | Path) -> dict[str, object]:
    from .cli import _load_inputs

    config = load_config(config_path)
    prices, sector_map, spy, vix = _load_inputs(config_path)
    screening_cfg = dict(config["screening"])
    backtest_cfg = dict(config["backtest"])

    plans, diagnostics = precompute_walk_forward_windows(prices, sector_map, screening_cfg, backtest_cfg)
    splits = split_window_plans(plans, train_fraction=0.6, validation_fraction=0.2)

    base = run_walk_forward_backtest(
        prices,
        sector_map,
        spy,
        vix,
        screening_cfg,
        backtest_cfg,
        precomputed_plans=plans,
        precomputed_diagnostics=diagnostics,
    )

    split_rows = []
    for split_name, split_plans in splits.items():
        art = run_walk_forward_backtest(
            prices,
            sector_map,
            spy,
            vix,
            screening_cfg,
            backtest_cfg,
            precomputed_plans=split_plans,
            precomputed_diagnostics=diagnostics,
        )
        split_rows.append(
            {
                "split": split_name,
                "windows": float(len(split_plans)),
                **art.summary,
            }
        )

    cost_rows = []
    for bps in (0.0, 5.0, 10.0):
        cost_cfg = dict(backtest_cfg)
        cost_cfg["cost_bps_per_side"] = bps
        art = run_walk_forward_backtest(
            prices,
            sector_map,
            spy,
            vix,
            screening_cfg,
            cost_cfg,
            precomputed_plans=plans,
            precomputed_diagnostics=diagnostics,
        )
        cost_rows.append({"cost_bps_per_side": bps, **art.summary})

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base.window_summaries.to_csv(out_dir / "window_summaries.csv", index=False)
    pd.DataFrame(split_rows).to_csv(out_dir / "split_summary.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(out_dir / "cost_sensitivity.csv", index=False)

    payload = {
        "config_path": config_path,
        "dataset_mode": config["mode"],
        "base_summary": base.summary,
        "diagnostics": base.diagnostics,
        "split_counts": {key: len(value) for key, value in splits.items()},
        "limitations": _limitations(config),
    }
    (out_dir / "robustness_report.json").write_text(json.dumps(payload, indent=2))
    return payload


def _limitations(config: dict[str, object]) -> list[str]:
    mode = str(config.get("mode", ""))
    if mode == "public":
        return [
            "Uses current S&P 500 constituents for long-history public mode rather than full point-in-time membership.",
            "Headline recent-regime results may rely on a small number of walk-forward windows.",
        ]
    if mode == "polygon":
        return [
            "Historical coverage depends on Polygon plan entitlements and user-supplied constituent history quality.",
        ]
    return [
        "Demo mode is synthetic and should not be treated as evidence of live tradability.",
    ]
