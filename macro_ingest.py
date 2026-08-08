"""Ingesta macro diaria (yfinance) con tiempo de disponibilidad por exchange."""
from __future__ import annotations

import datetime as dt
from typing import Optional

import polars as pl
import yfinance as yf

from config import Config
from timezone_utils import availability_utc

SYM_ALIAS: dict[str, str] = {
    "^VIX": "VIX",
    "DX-Y.NYB": "DXY",
    "JPY=X": "USDJPY",
    "^GSPC": "SPX",
    "^N225": "N225",
    "^KS11": "KS11",
    "^STOXX50E": "STOXX50E",
}

CLOSE_TIMES: dict[str, tuple[int, int, str]] = {
    "^N225": (15, 0, "Asia/Tokyo"),
    "^KS11": (15, 30, "Asia/Seoul"),
    "^STOXX50E": (17, 30, "Europe/Berlin"),
    "^VIX": (16, 0, "US/Eastern"),
    "DX-Y.NYB": (16, 0, "US/Eastern"),
    "JPY=X": (16, 0, "US/Eastern"),
    "^GSPC": (16, 0, "US/Eastern"),
}

_DEFAULT_CLOSE = (16, 0, "US/Eastern")


def _series_frame(ticker: str, close_series: "pl.Series | object") -> Optional[pl.DataFrame]:
    """Construye el frame asof del símbolo con cierre y retorno diario previo."""
    if close_series.empty:
        return None
    index = close_series.index
    ret = close_series.pct_change().fillna(0.0)
    hh, mm, tz_name = CLOSE_TIMES.get(ticker, _DEFAULT_CLOSE)
    asof = [availability_utc(day, dt.time(hh, mm), tz_name) for day in index]
    name = SYM_ALIAS.get(ticker, ticker.lstrip("^"))
    return pl.DataFrame(
        {
            "time_utc": asof,
            f"{name}_close": close_series.to_numpy(),
            f"{name}_ret": ret.to_numpy(),
        }
    )


def download_macro(cfg: Config) -> list[pl.DataFrame]:
    """Descarga cierres diarios de los últimos 2 años y devuelve frames asof."""
    end = dt.date.today() + dt.timedelta(days=1)
    start = end - dt.timedelta(days=365 * cfg.years + cfg.macro_buffer_days)
    tickers = cfg.macro_symbols + cfg.eu_indexes

    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )

    frames: list[pl.DataFrame] = []
    available = set(raw.columns.get_level_values(0))
    for ticker in tickers:
        if ticker not in available:
            continue
        frame = _series_frame(ticker, raw[ticker]["Close"].dropna())
        if frame is not None:
            frames.append(frame)
    if not frames:
        raise RuntimeError("No se obtuvieron datos macro de yfinance.")
    return frames


def macro_wide(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """Combina los frames por símbolo en un único dataset ancho ordenado por time_utc."""
    wide = frames[0].sort("time_utc")
    for frame in frames[1:]:
        wide = wide.join_asof(
            frame.sort("time_utc"),
            left_on="time_utc",
            right_on="time_utc",
            strategy="backward",
        )
    return wide.sort("time_utc")
