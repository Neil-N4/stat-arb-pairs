from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from .config import resolve_path


class PolygonClient:
    BASE_URL = "https://api.polygon.io"

    def __init__(self, api_key: str | None = None, session: requests.Session | None = None) -> None:
        self.api_key = api_key or os.getenv("POLYGON_API_KEY")
        if not self.api_key:
            raise ValueError("POLYGON_API_KEY is required for Polygon mode.")
        self.session = session or requests.Session()

    def _get(self, url: str, params: dict[str, object]) -> requests.Response:
        last_response: requests.Response | None = None
        last_error: Exception | None = None
        for attempt in range(6):
            try:
                response = self.session.get(url, params=params, timeout=30)
                last_response = response
                if response.status_code != 429:
                    return response
                wait_seconds = min(60, 2 ** attempt)
                time.sleep(wait_seconds)
            except requests.RequestException as exc:
                last_error = exc
                wait_seconds = min(60, 2 ** attempt)
                time.sleep(wait_seconds)
        if last_response is not None:
            return last_response
        assert last_error is not None
        raise last_error

    def fetch_grouped_daily(self, date: str) -> pd.DataFrame:
        url = f"{self.BASE_URL}/v2/aggs/grouped/locale/us/market/stocks/{date}"
        response = self._get(url, {"adjusted": "true", "apiKey": self.api_key})
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("results", [])
        frame = pd.DataFrame(rows)
        if frame.empty:
            return pd.DataFrame(columns=["date", "ticker", "close"])
        frame["date"] = date
        return frame.rename(columns={"T": "ticker", "c": "close"})[["date", "ticker", "close"]]

    def fetch_ticker_daily_range(self, ticker: str, start_date: str, end_date: str) -> pd.Series:
        url = f"{self.BASE_URL}/v2/aggs/ticker/{ticker}/range/1/day/{start_date}/{end_date}"
        response = self._get(
            url,
            {"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": self.api_key},
        )
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("results", [])
        if not rows:
            return pd.Series(dtype=float, name=ticker)
        frame = pd.DataFrame(rows)
        index = pd.to_datetime(frame["t"], unit="ms")
        series = pd.Series(frame["c"].to_numpy(dtype=float), index=index, name=ticker)
        series.index.name = "date"
        return series


def load_prices_from_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    frame.index.name = "date"
    return frame


def fetch_current_sp500_constituents() -> pd.DataFrame:
    response = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers={"User-Agent": "Mozilla/5.0 (stat-arb-pairs)"},
        timeout=30,
    )
    response.raise_for_status()
    tables = pd.read_html(io.StringIO(response.text))
    current = tables[0].copy()
    current["ticker"] = current["Symbol"].astype(str).str.upper().str.replace("-", ".", regex=False)
    current = current.rename(columns={"GICS Sector": "sector"})
    return current[["ticker", "sector"]].drop_duplicates().sort_values("ticker")


def fetch_yahoo_price_history(tickers: list[str], start_date: str, end_date: str) -> pd.DataFrame:
    yahoo_map = {ticker: ticker.replace(".", "-") for ticker in tickers}
    data = yf.download(
        tickers=list(yahoo_map.values()),
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=False,
    )
    if data.empty:
        return pd.DataFrame()
    closes = data["Close"] if "Close" in data else data
    reverse_map = {value: key for key, value in yahoo_map.items()}
    closes = closes.rename(columns=reverse_map)
    closes.index = pd.to_datetime(closes.index)
    closes.index.name = "date"
    return closes.sort_index().dropna(axis=1, how="all")


def load_constituent_history(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values(["date", "ticker"])


def point_in_time_members(
    date: pd.Timestamp,
    constituents: pd.DataFrame,
) -> pd.DataFrame:
    same_day = constituents[constituents["date"] == pd.Timestamp(date)]
    active = same_day[same_day["is_member"].astype(bool)]
    return active[["ticker", "sector"]].drop_duplicates()


def save_demo_dataset(dataset, base_dir: str | Path) -> None:
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    dataset.prices.to_csv(base / "demo_prices.csv")
    dataset.constituents.to_csv(base / "constituents_history.csv", index=False)
    dataset.meta.to_csv(base / "ticker_meta.csv", index=False)
    dataset.spy.to_frame().to_csv(base / "spy.csv")
    dataset.vix.to_frame().to_csv(base / "vix.csv")


def validate_polygon_inputs(
    prices: pd.DataFrame,
    constituents: pd.DataFrame,
    sector_map: dict[str, str],
) -> dict[str, float]:
    active = constituents[constituents["is_member"].astype(bool)].copy()
    active["sector_known"] = active["sector"].ne("Unknown")
    active_tickers = set(active["ticker"])
    price_tickers = set(prices.columns)
    covered = active["ticker"].isin(price_tickers)
    return {
        "price_rows": float(len(prices)),
        "price_tickers": float(len(price_tickers)),
        "constituent_rows": float(len(constituents)),
        "constituent_tickers": float(len(active_tickers)),
        "sector_map_tickers": float(len(sector_map)),
        "unknown_sector_rows": float((active["sector"] == "Unknown").sum()),
        "unknown_sector_tickers": float(active.loc[active["sector"] == "Unknown", "ticker"].nunique()),
        "price_coverage_pct": 100.0 * float(covered.mean()) if len(active) else 0.0,
    }


def load_reference_series(config_path: str | Path, relative_path: str) -> pd.Series:
    path = resolve_path(config_path, relative_path)
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    return frame.iloc[:, 0]


def fetch_polygon_price_history(
    client: PolygonClient,
    constituents: pd.DataFrame,
    start_date: str,
    end_date: str,
    request_spacing_seconds: float = 0.0,
    existing_prices: pd.DataFrame | None = None,
    checkpoint_path: str | Path | None = None,
) -> pd.DataFrame:
    dates = pd.bdate_range(start=start_date, end=end_date)
    active_constituents = constituents.copy()
    active_constituents["date"] = pd.to_datetime(active_constituents["date"])

    if existing_prices is None:
        price_frame = pd.DataFrame()
    else:
        price_frame = existing_prices.copy()
        price_frame.index = pd.to_datetime(price_frame.index)

    for date in dates:
        if date in price_frame.index:
            continue
        daily_members = point_in_time_members(date, active_constituents)
        if daily_members.empty:
            continue
        grouped = client.fetch_grouped_daily(date.strftime("%Y-%m-%d"))
        if grouped.empty:
            continue
        filtered = grouped[grouped["ticker"].isin(daily_members["ticker"])].copy()
        if filtered.empty:
            continue
        series = filtered.set_index("ticker")["close"]
        series.name = date
        price_frame = pd.concat([price_frame, series.to_frame().T], axis=0)
        price_frame = price_frame[~price_frame.index.duplicated(keep="last")].sort_index()
        if checkpoint_path is not None:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            price_frame.to_csv(checkpoint_path)
        if request_spacing_seconds > 0:
            time.sleep(request_spacing_seconds)
    price_frame.index.name = "date"
    return price_frame.sort_index()
