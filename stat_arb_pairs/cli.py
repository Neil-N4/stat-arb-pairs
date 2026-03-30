from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .backtest import run_walk_forward_backtest
from .config import load_config, resolve_cli_output_path, resolve_path
from .data import (
    PolygonClient,
    fetch_polygon_price_history,
    fetch_current_sp500_constituents,
    fetch_yahoo_price_history,
    load_constituent_history,
    load_prices_from_csv,
    save_demo_dataset,
    validate_polygon_inputs,
)
from .screening import screen_pairs
from .synthetic import generate_demo_dataset
from .optimize import write_optimization_outputs
from .paper import write_paper_artifacts
from .reporting import generate_robustness_report


def _load_inputs(config_path: str) -> tuple[pd.DataFrame, dict[str, str], pd.Series, pd.Series]:
    config = load_config(config_path)
    if config["mode"] == "demo":
        demo_cfg = config["demo"]
        dataset = generate_demo_dataset(
            tickers_per_sector=int(demo_cfg["tickers_per_sector"]),
            num_days=int(demo_cfg["num_days"]),
            start_date=str(demo_cfg["start_date"]),
            seed=int(config.get("seed", 7)),
        )
        return dataset.prices, dict(zip(dataset.meta["ticker"], dataset.meta["sector"], strict=False)), dataset.spy, dataset.vix
    if config["mode"] == "public":
        public_cfg = config["public"]
        prices = load_prices_from_csv(resolve_path(config_path, public_cfg["price_cache_csv"]))
        start_date = pd.Timestamp(public_cfg["start_date"])
        end_date = pd.Timestamp(public_cfg["end_date"])
        prices = prices.loc[start_date:end_date]
        constituents = pd.read_csv(resolve_path(config_path, public_cfg["constituents_csv"]))
        sector_map = constituents.set_index("ticker")["sector"].to_dict()
        benchmark_path = public_cfg.get("benchmark_csv")
        vix_path = public_cfg.get("vix_csv")
        if benchmark_path and resolve_path(config_path, benchmark_path).exists():
            spy = pd.read_csv(resolve_path(config_path, benchmark_path), index_col=0, parse_dates=True).iloc[:, 0]
        else:
            spy = prices.mean(axis=1).rename("benchmark")
        if vix_path and resolve_path(config_path, vix_path).exists():
            vix = pd.read_csv(resolve_path(config_path, vix_path), index_col=0, parse_dates=True).iloc[:, 0]
        else:
            vix = pd.Series(20.0, index=prices.index, name="VIX")
        spy = spy.loc[start_date:end_date]
        vix = vix.loc[start_date:end_date]
        return prices, sector_map, spy, vix

    polygon_cfg = config["polygon"]
    prices = load_prices_from_csv(resolve_path(config_path, polygon_cfg["price_cache_csv"]))
    constituents = load_constituent_history(resolve_path(config_path, polygon_cfg["constituents_csv"]))
    sector_map = (
        constituents[constituents["is_member"].astype(bool)]
        .sort_values("date")
        .drop_duplicates("ticker", keep="last")
        .set_index("ticker")["sector"]
        .to_dict()
    )
    benchmark_path = polygon_cfg.get("benchmark_csv")
    vix_path = polygon_cfg.get("vix_csv")
    if benchmark_path:
        spy = pd.read_csv(resolve_path(config_path, benchmark_path), index_col=0, parse_dates=True).iloc[:, 0]
    else:
        spy = prices.mean(axis=1).rename("benchmark")
    if vix_path and resolve_path(config_path, vix_path).exists():
        vix = pd.read_csv(resolve_path(config_path, vix_path), index_col=0, parse_dates=True).iloc[:, 0]
    else:
        vix = pd.Series(20.0, index=prices.index, name="VIX")
    return prices, sector_map, spy, vix


def cmd_generate_demo(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    demo_cfg = config["demo"]
    dataset = generate_demo_dataset(
        tickers_per_sector=int(demo_cfg["tickers_per_sector"]),
        num_days=int(demo_cfg["num_days"]),
        start_date=str(demo_cfg["start_date"]),
        seed=int(config.get("seed", 7)),
    )
    out_dir = resolve_path(args.config, args.output_dir)
    save_demo_dataset(dataset, out_dir)
    print(f"saved demo dataset to {out_dir}")


def cmd_screen(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    prices, sector_map, _, _ = _load_inputs(args.config)
    winners = screen_pairs(
        prices=prices,
        sector_map=sector_map,
        lookback_days=int(config["screening"]["lookback_days"]),
        adf_significance=float(config["screening"]["adf_significance"]),
        min_half_life_days=float(config["screening"]["min_half_life_days"]),
        max_half_life_days=float(config["screening"]["max_half_life_days"]),
        max_pairs_per_sector=int(config["screening"]["max_pairs_per_sector"]),
    )
    rows = [
        {
            "pair": f"{item.left}/{item.right}",
            "sector": item.sector,
            "adf_pvalue": item.adf_pvalue,
            "half_life_days": item.half_life_days,
            "beta": item.beta,
            "correlation": item.correlation,
            "zero_crossings": item.zero_crossings,
            "score": item.score,
        }
        for item in winners
    ]
    out_path = resolve_cli_output_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"screened {len(rows)} pairs -> {out_path}")


def cmd_backtest(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    prices, sector_map, spy, vix = _load_inputs(args.config)
    artifacts = run_walk_forward_backtest(
        prices=prices,
        sector_map=sector_map,
        benchmark_prices=spy,
        vix=vix,
        screening_cfg=config["screening"],
        backtest_cfg=config["backtest"],
    )
    out_dir = resolve_cli_output_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts.daily_returns.to_csv(out_dir / "daily_returns.csv", header=True)
    artifacts.trades.to_csv(out_dir / "trades.csv", index=False)
    artifacts.screening_table.to_csv(out_dir / "screening_windows.csv", index=False)
    artifacts.window_summaries.to_csv(out_dir / "window_summaries.csv", index=False)
    summary = {**artifacts.summary, **artifacts.drift_summary, **artifacts.diagnostics}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def cmd_fetch_polygon(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if config["mode"] != "polygon":
        raise ValueError("fetch-polygon expects a polygon config.")
    polygon_cfg = config["polygon"]
    client = PolygonClient()
    constituents = load_constituent_history(resolve_path(args.config, polygon_cfg["constituents_csv"]))
    out_path = resolve_path(args.config, polygon_cfg["price_cache_csv"])
    existing_prices = None
    if out_path.exists() and out_path.stat().st_size > 8:
        existing_prices = load_prices_from_csv(out_path)
    prices = fetch_polygon_price_history(
        client=client,
        constituents=constituents,
        start_date=str(polygon_cfg["start_date"]),
        end_date=str(polygon_cfg["end_date"]),
        request_spacing_seconds=float(polygon_cfg.get("request_spacing_seconds", 0.0)),
        existing_prices=existing_prices,
        checkpoint_path=out_path,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out_path)
    benchmark_path = polygon_cfg.get("benchmark_csv")
    if benchmark_path:
        try:
            spy = client.fetch_ticker_daily_range("SPY", str(polygon_cfg["start_date"]), str(polygon_cfg["end_date"]))
            spy.to_frame().to_csv(resolve_path(args.config, benchmark_path))
        except Exception as exc:  # pragma: no cover - network/entitlement path
            print(f"warning: unable to fetch SPY benchmark: {exc}", file=sys.stderr)
    vix_path = polygon_cfg.get("vix_csv")
    if vix_path:
        try:
            vix = client.fetch_ticker_daily_range("I:VIX", str(polygon_cfg["start_date"]), str(polygon_cfg["end_date"]))
            if not vix.empty:
                vix.to_frame().to_csv(resolve_path(args.config, vix_path))
        except Exception as exc:  # pragma: no cover - network/entitlement path
            print(f"warning: unable to fetch VIX series: {exc}", file=sys.stderr)
    print(f"saved polygon prices to {out_path}")


def cmd_fetch_public(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if config["mode"] != "public":
        raise ValueError("fetch-public expects a public config.")
    public_cfg = config["public"]
    constituents = fetch_current_sp500_constituents()
    tickers = constituents["ticker"].tolist()
    prices = fetch_yahoo_price_history(tickers, str(public_cfg["start_date"]), str(public_cfg["end_date"]))
    out_path = resolve_path(args.config, public_cfg["price_cache_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out_path)
    constituents.to_csv(resolve_path(args.config, public_cfg["constituents_csv"]), index=False)

    benchmark_path = public_cfg.get("benchmark_csv")
    if benchmark_path:
        spy = fetch_yahoo_price_history(["SPY"], str(public_cfg["start_date"]), str(public_cfg["end_date"]))
        if not spy.empty:
            spy.iloc[:, 0].rename("SPY").to_frame().to_csv(resolve_path(args.config, benchmark_path))
    vix_path = public_cfg.get("vix_csv")
    if vix_path:
        vix = fetch_yahoo_price_history(["^VIX"], str(public_cfg["start_date"]), str(public_cfg["end_date"]))
        if not vix.empty:
            vix.iloc[:, 0].rename("VIX").to_frame().to_csv(resolve_path(args.config, vix_path))
    print(f"saved public prices to {out_path}")


def cmd_validate_data(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if config["mode"] == "demo":
        prices, sector_map, spy, vix = _load_inputs(args.config)
        payload = {
            "mode": "demo",
            "price_rows": float(len(prices)),
            "price_tickers": float(len(prices.columns)),
            "benchmark_rows": float(len(spy)),
            "vix_rows": float(len(vix)),
        }
        print(json.dumps(payload, indent=2))
        return
    if config["mode"] == "public":
        public_cfg = config["public"]
        constituents_path = resolve_path(args.config, public_cfg["constituents_csv"])
        prices_path = resolve_path(args.config, public_cfg["price_cache_csv"])
        payload: dict[str, object] = {
            "mode": "public",
            "constituents_exists": constituents_path.exists(),
            "prices_exists": prices_path.exists(),
        }
        if constituents_path.exists():
            constituents = pd.read_csv(constituents_path)
            sector_map = constituents.set_index("ticker")["sector"].to_dict()
            if prices_path.exists():
                prices = load_prices_from_csv(prices_path)
                payload.update(
                    {
                        "price_rows": float(len(prices)),
                        "price_tickers": float(len(prices.columns)),
                        "constituent_tickers": float(len(constituents)),
                        "sector_map_tickers": float(len(sector_map)),
                    }
                )
        print(json.dumps(payload, indent=2))
        return

    polygon_cfg = config["polygon"]
    constituents_path = resolve_path(args.config, polygon_cfg["constituents_csv"])
    prices_path = resolve_path(args.config, polygon_cfg["price_cache_csv"])
    payload: dict[str, object] = {
        "mode": "polygon",
        "constituents_exists": constituents_path.exists(),
        "prices_exists": prices_path.exists(),
    }
    if constituents_path.exists():
        constituents = load_constituent_history(constituents_path)
        sector_map = (
            constituents[constituents["is_member"].astype(bool)]
            .sort_values("date")
            .drop_duplicates("ticker", keep="last")
            .set_index("ticker")["sector"]
            .to_dict()
        )
        if prices_path.exists():
            prices = load_prices_from_csv(prices_path)
            payload.update(validate_polygon_inputs(prices, constituents, sector_map))
        else:
            payload.update(
                {
                    "constituent_rows": float(len(constituents)),
                    "constituent_tickers": float(constituents["ticker"].nunique()),
                    "unknown_sector_tickers": float(
                        constituents.loc[constituents["sector"] == "Unknown", "ticker"].nunique()
                    ),
                }
            )
    print(json.dumps(payload, indent=2))


def cmd_run_demo(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if config["mode"] != "demo":
        raise ValueError("run-demo expects a demo config.")
    prices, sector_map, spy, vix = _load_inputs(args.config)
    artifacts = run_walk_forward_backtest(
        prices=prices,
        sector_map=sector_map,
        benchmark_prices=spy,
        vix=vix,
        screening_cfg=config["screening"],
        backtest_cfg=config["backtest"],
    )
    print("Summary")
    for key, value in {**artifacts.summary, **artifacts.drift_summary}.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    print(f"selected windows: {len(artifacts.screening_table)}")
    print(f"trades: {len(artifacts.trades)}")


def cmd_optimize(args: argparse.Namespace) -> None:
    out_dir = resolve_cli_output_path(args.output_dir)
    summary = write_optimization_outputs(args.config, out_dir)
    print(json.dumps(summary, indent=2))


def cmd_robustness_report(args: argparse.Namespace) -> None:
    out_dir = resolve_cli_output_path(args.output_dir)
    summary = generate_robustness_report(args.config, out_dir)
    print(json.dumps(summary, indent=2))


def cmd_paper_signals(args: argparse.Namespace) -> None:
    out_dir = resolve_cli_output_path(args.output_dir)
    payload = write_paper_artifacts(args.config, out_dir, as_of=args.as_of)
    print(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Statistical arbitrage pairs trading engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate_demo = subparsers.add_parser("generate-demo-data")
    generate_demo.add_argument("--config", default="configs/demo.json")
    generate_demo.add_argument("--output-dir", default="data/demo")
    generate_demo.set_defaults(func=cmd_generate_demo)

    fetch_polygon = subparsers.add_parser("fetch-polygon")
    fetch_polygon.add_argument("--config", default="configs/polygon.json")
    fetch_polygon.set_defaults(func=cmd_fetch_polygon)

    fetch_public = subparsers.add_parser("fetch-public")
    fetch_public.add_argument("--config", default="configs/public_long.json")
    fetch_public.set_defaults(func=cmd_fetch_public)

    validate = subparsers.add_parser("validate-data")
    validate.add_argument("--config", default="configs/polygon.json")
    validate.set_defaults(func=cmd_validate_data)

    screen = subparsers.add_parser("screen")
    screen.add_argument("--config", default="configs/demo.json")
    screen.add_argument("--output", default="outputs/screened_pairs.csv")
    screen.set_defaults(func=cmd_screen)

    backtest = subparsers.add_parser("backtest")
    backtest.add_argument("--config", default="configs/demo.json")
    backtest.add_argument("--output-dir", default="outputs/backtest")
    backtest.set_defaults(func=cmd_backtest)

    run_demo = subparsers.add_parser("run-demo")
    run_demo.add_argument("--config", default="configs/demo.json")
    run_demo.set_defaults(func=cmd_run_demo)

    optimize = subparsers.add_parser("optimize")
    optimize.add_argument("--config", default="configs/public_long.json")
    optimize.add_argument("--output-dir", default="outputs/optimization")
    optimize.set_defaults(func=cmd_optimize)

    robustness = subparsers.add_parser("robustness-report")
    robustness.add_argument("--config", default="configs/public_long.json")
    robustness.add_argument("--output-dir", default="outputs/robustness")
    robustness.set_defaults(func=cmd_robustness_report)

    paper = subparsers.add_parser("paper-signals")
    paper.add_argument("--config", default="configs/public_recent_high_sharpe.json")
    paper.add_argument("--output-dir", default="outputs/paper")
    paper.add_argument("--as-of", default=None)
    paper.set_defaults(func=cmd_paper_signals)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
