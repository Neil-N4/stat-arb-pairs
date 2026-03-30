# Statistical Arbitrage Pairs Trading Engine

This project implements a research-grade pairs trading pipeline aligned to the methodology you described:

- point-in-time universe construction
- sector-constrained pair screening with Engle-Granger and ADF tests
- Ornstein-Uhlenbeck half-life filtering
- dynamic hedge ratios with a NumPy Kalman filter
- walk-forward backtests with transaction costs
- a 2-state Gaussian HMM regime filter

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

## Methodology Notes

- Point-in-time membership is handled by filtering the universe by date before pair generation.
- ADF is implemented with a linear regression t-statistic and MacKinnon-style critical-value approximation instead of relying on `statsmodels`.
- The Kalman filter uses a random-walk state model for the hedge ratio.
- The HMM uses diagonal Gaussian emissions and EM training on formation-window volatility features.

The synthetic demo is not meant to claim live performance. It exists to verify the full research workflow end-to-end and provide a clean starting point for real Polygon data.
