"""Ingesta de velas de 1 minuto desde la terminal local de MetaTrader 5 en Windows."""
from __future__ import annotations

import datetime as dt
from typing import Optional

import MetaTrader5 as mt5
import polars as pl

from config import Config
from timezone_utils import add_tz_columns

_RATE_COLS = [
    "time",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
    "real_volume",
]


def detect_symbol(candidates: list[str]) -> Optional[str]:
    """Devuelve el primer símbolo Nasdaq-100 disponible en la terminal."""
    for symbol in candidates:
        if mt5.symbol_info(symbol) is not None:
            return symbol
    return None


def _frame_from_rates(rec: object) -> pl.DataFrame:
    df = pl.DataFrame({col: rec[col] for col in _RATE_COLS})
    return df.select(
        pl.from_epoch(pl.col("time").cast(pl.Int64), time_unit="s")
        .cast(pl.Datetime("ns"))
        .alias("time_utc"),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("tick_volume").cast(pl.Int64),
        pl.col("spread").cast(pl.Int64),
        pl.col("real_volume").cast(pl.Int64),
    )


def download_minutes(cfg: Config, symbol: str) -> pl.DataFrame:
    """Descarga 2 años de M1 en tramos mensuales para forzar carga progresiva."""
    end = dt.datetime.now(dt.UTC)
    start = end - dt.timedelta(days=365 * cfg.years)
    step = dt.timedelta(days=cfg.mt5_chunk_days)

    chunks: list[pl.DataFrame] = []
    cursor = start
    while cursor < end:
        nxt = min(cursor + step, end)
        rec = mt5.copy_rates_range(
            symbol,
            mt5.TIMEFRAME_M1,
            cursor.replace(tzinfo=None),
            nxt.replace(tzinfo=None),
        )
        if rec is not None and len(rec) > 0:
            chunks.append(_frame_from_rates(rec))
        cursor = nxt

    if not chunks:
        raise RuntimeError(
            f"Sin datos M1 históricos para '{symbol}'. Verificá la profundidad de "
            "historia disponible en la terminal MT5."
        )

    df = (
        pl.concat(chunks)
        .unique(subset=["time_utc"])
        .sort("time_utc")
        .drop_nulls(subset=["open", "high", "low", "close"])
    )
    return add_tz_columns(df)
