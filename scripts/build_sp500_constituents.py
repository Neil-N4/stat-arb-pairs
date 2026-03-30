from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import pandas as pd
import requests


HISTORICAL_URL = "https://raw.githubusercontent.com/hanshof/sp500_constituents/main/sp_500_historical_components.csv"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def normalize_ticker(raw: str) -> str:
    ticker = raw.strip().upper()
    if re.fullmatch(r"[A-Z]{1,5}-[A-Z]", ticker):
        return ticker.replace("-", ".")
    return ticker


def build_constituents(start_date: str, end_date: str) -> pd.DataFrame:
    historical = pd.read_csv(HISTORICAL_URL, parse_dates=["date"])
    historical = historical[(historical["date"] >= start_date) & (historical["date"] <= end_date)].copy()
    historical["ticker"] = historical["tickers"].str.split(",")
    historical = historical.explode("ticker")
    historical["ticker"] = historical["ticker"].map(normalize_ticker)

    response = requests.get(
        WIKI_URL,
        headers={"User-Agent": "Mozilla/5.0 (stat-arb-pairs builder)"},
        timeout=30,
    )
    response.raise_for_status()
    current = pd.read_html(io.StringIO(response.text))[0]
    current["ticker"] = current["Symbol"].map(normalize_ticker)
    current = current.rename(columns={"GICS Sector": "sector"})
    sector_map = current[["ticker", "sector"]].drop_duplicates()

    merged = historical.merge(sector_map, on="ticker", how="left")
    merged["sector"] = merged["sector"].fillna("Unknown")
    merged["is_member"] = True
    return merged[["date", "ticker", "sector", "is_member"]].sort_values(["date", "ticker"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build point-in-time S&P 500 constituent history CSV")
    parser.add_argument("--start-date", default="2014-01-02")
    parser.add_argument("--end-date", default="2023-12-29")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = build_constituents(args.start_date, args.end_date)
    frame.to_csv(output, index=False)

    excluded_unknown = int((frame["sector"] == "Unknown").sum())
    unique_tickers = frame["ticker"].nunique()
    print(f"wrote {len(frame)} daily membership rows for {unique_tickers} tickers -> {output}")
    print(f"rows with unknown sector: {excluded_unknown}")


if __name__ == "__main__":
    main()
