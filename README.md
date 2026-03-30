# Statistical Arbitrage Pairs Trading Engine

This project implements a statistical arbitrage research and paper-trading pipeline:

- point-in-time universe construction
- sector-constrained pair screening with Engle-Granger and ADF tests
- Ornstein-Uhlenbeck half-life filtering
- dynamic hedge ratios with a NumPy Kalman filter
- walk-forward backtests with transaction costs, window-level diagnostics, and robustness reporting
- a 2-state Gaussian HMM regime filter
- a paper-trading signal path with portfolio and sector exposure controls

The repo is designed to run in two modes:

1. `demo` mode using synthetic data generated locally, so the full pipeline is reproducible without external services.
2. `polygon` mode using Polygon.io daily bars plus user-supplied constituent history files.

## Layout

- `stat_arb_pairs/data.py`: Polygon client and point-in-time universe loader
- `stat_arb_pairs/synthetic.py`: synthetic market generator for a reproducible demo
- `stat_arb_pairs/screening.py`: sector pair generation, ADF/Engle-Granger screening, OU half-life
- `stat_arb_pairs/kalman.py`: dynamic hedge ratio estimation
- `stat_arb_pairs/hmm.py`: 2-state Gaussian HMM implemented from scratch
- `stat_arb_pairs/backtest.py`: walk-forward research engine and execution model
- `stat_arb_pairs/metrics.py`: performance metrics
- `stat_arb_pairs/cli.py`: command line entrypoint

## Quickstart

```bash
cd /Users/neilnair/Documents/Playground/stat-arb-pairs
python -m venv .venv
source .venv/bin/activate
pip install -e .
stat-arb run-demo --config configs/demo.json
```

## Research Workflow

For a reproducible public-data research run:

```bash
stat-arb fetch-public --config configs/public_long.json
stat-arb validate-data --config configs/public_long.json
stat-arb backtest --config configs/public_long.json --output-dir outputs/public_long_backtest
stat-arb robustness-report --config configs/public_long.json --output-dir outputs/public_long_robustness
stat-arb optimize --config configs/public_long.json --output-dir outputs/optimization
```

The backtest command writes:

- `daily_returns.csv`
- `trades.csv`
- `screening_windows.csv`
- `window_summaries.csv`
- `summary.json`

The robustness report writes:

- `window_summaries.csv`
- `split_summary.csv`
- `cost_sensitivity.csv`
- `robustness_report.json`

## Polygon Workflow

Set `POLYGON_API_KEY`, then provide:

- a constituent history CSV with columns `date,ticker,sector,is_member`
- optionally a ticker metadata CSV with columns `ticker,sector`

Then run:

```bash
stat-arb validate-data --config configs/polygon.json
stat-arb fetch-polygon --config configs/polygon.json
stat-arb validate-data --config configs/polygon.json
stat-arb screen --config configs/polygon.json
stat-arb backtest --config configs/polygon.json
```

You can generate the constituent history file from public sources with:

```bash
.venv/bin/python scripts/build_sp500_constituents.py --output data/polygon/constituents_history.csv
```

## Recent-Access Polygon Workflow

If your Polygon plan only includes roughly the most recent year of stock history, use:

```bash
stat-arb fetch-polygon --config configs/polygon_recent.json
stat-arb validate-data --config configs/polygon_recent.json
stat-arb screen --config configs/polygon_recent.json
stat-arb backtest --config configs/polygon_recent.json
```

This version is appropriate for a shorter-horizon research project. It should not be described as a 2014-2023 study.

## Public Long-History Workflow

If you want a deeper sample without depending on Polygon entitlements, use the public long-history mode:

```bash
stat-arb fetch-public --config configs/public_long.json
stat-arb validate-data --config configs/public_long.json
stat-arb screen --config configs/public_long.json
stat-arb backtest --config configs/public_long.json
```

This mode uses the current S&P 500 universe and public Yahoo Finance history. It is useful for building a stronger working research project, but it is not point-in-time constituent clean.

## Recent High-Sharpe Workflow

The recent-regime configuration is intentionally separated so it is not confused with the broader research mode:

```bash
stat-arb backtest --config configs/public_recent_high_sharpe.json --output-dir outputs/public_recent_high_sharpe_backtest
stat-arb robustness-report --config configs/public_recent_high_sharpe.json --output-dir outputs/public_recent_high_sharpe_robustness
stat-arb paper-signals --config configs/public_recent_high_sharpe.json --output-dir outputs/public_recent_high_sharpe_paper
```

This mode can produce stronger recent results, but the sample can be much thinner. Treat it as a recent-regime study, not a broad-cycle claim.

## Paper Trading

Generate current paper-trading candidates from the latest available date:

```bash
stat-arb paper-signals --config configs/public_recent_high_sharpe.json --output-dir outputs/paper
```

This writes:

- `signals.csv`
- `paper_state.json`

The paper signal path applies:

- non-overlapping pair selection
- quality or equal weighting
- max active pairs
- max sector exposure
- current z-score / stop filters

## Methodology Notes

- Point-in-time membership is handled by filtering the universe by date before pair generation.
- ADF and Engle-Granger tests use `statsmodels`.
- The Kalman filter uses a random-walk state model for the hedge ratio.
- The HMM uses diagonal Gaussian emissions and EM training on formation-window volatility features.
- Walk-forward plans can rebalance more frequently than the trading window via `step_months`.
- The execution model supports time-based exits through `max_holding_days`.

## Limitations

- `public_long` uses current S&P 500 membership, not full point-in-time constituent history.
- The strongest recent-regime results can still rest on a small number of windows and trades.
- The regime filter is implemented and testable, but may not add value on every dataset.
- The paper-trading layer is a research harness, not a broker-integrated live system.

The synthetic demo is not meant to claim live performance. It exists to verify the full research workflow end-to-end and provide a clean starting point for real Polygon data.
