"""Extracción de historia profunda M5 desde la terminal local de MetaTrader 5.

Objetivo: forzar la descarga de ~17+ meses de velas M5 reales del Nasdaq
(US100/USTEC), normalizar al esquema canónico de 6 columnas y persistir en
'data/raw/nasdaq_real.parquet' con compresión zstd para la Fase 1 del pipeline.

Cierre limpio garantizado con mt5.shutdown() en el bloque 'finally'.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path
from typing import Optional

import MetaTrader5 as mt5
import polars as pl

log = logging.getLogger("extract_deep_history")

BASE_DIR = Path(__file__).resolve().parent
DEST = BASE_DIR / "data" / "raw" / "nasdaq_real.parquet"
DEFAULT_START = dt.datetime(2025, 2, 1)  # 1-feb-2025: cobertura holgada de 17+ meses
CHUNK_DAYS = 30
MIN_RECORDS = 15_000

CANONICAL_SCHEMA = ("time", "open", "high", "low", "close", "volume")


class MT5DeepExtractor:
    """Handshake + extracción M5 en tramos + esquema canónico + persistencia."""

    def __init__(self, symbol: str) -> None:
        if not mt5.initialize():
            raise RuntimeError("mt5.initialize() devolvió False. ¿La terminal MT5 está abierta?")
        info = mt5.terminal_info()
        if info is None or not getattr(info, "connected", True):
            raise RuntimeError("Terminal MT5 sin estado de conexión válido.")
        self.symbol = symbol
        if mt5.symbol_info(symbol) is None:
            raise RuntimeError(f"Símbolo '{symbol}' inexistente en las tablas del broker.")
        mt5.symbol_select(symbol, True)
        log.info("Handshake MT5 OK: %s | terminal=%s", symbol, getattr(info, "name", "n/d"))

    def _fetch_range(self, start: dt.datetime, end: dt.datetime) -> Optional[pl.DataFrame]:
        rec = mt5.copy_rates_range(
            self.symbol, mt5.TIMEFRAME_M5,
            start.replace(tzinfo=None), end.replace(tzinfo=None),
        )
        if rec is None or len(rec) == 0:
            return None
        cols = ["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
        df = pl.DataFrame({c: rec[c] for c in cols})
        return df.select(
            pl.from_epoch(pl.col("time").cast(pl.Int64), time_unit="s")
            .cast(pl.Datetime("ns")).alias("time_utc"),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("tick_volume").cast(pl.Float64).alias("volume"),
        )

    def extract(self, start: dt.datetime, end: dt.datetime) -> pl.DataFrame:
        chunks: list[pl.DataFrame] = []
        cursor = start
        while cursor < end:
            nxt = min(cursor + dt.timedelta(days=CHUNK_DAYS), end)
            frame = self._fetch_range(cursor, nxt)
            if frame is not None:
                chunks.append(frame)
                log.info("Tramo %s → %s: %d velas M5.", cursor.date(), nxt.date(), frame.height)
            cursor = nxt
        if not chunks:
            raise RuntimeError("Sin historia M5 disponible para el símbolo indicado.")
        return (
            pl.concat(chunks)
            .unique(subset=["time_utc"])
            .sort("time_utc")
            .drop_nulls(subset=["open", "high", "low", "close"])
        )

    @staticmethod
    def to_canonical(df: pl.DataFrame) -> pl.DataFrame:
        """Epoch (UTC) -> datetime 'time' fijado en US/Eastern + 6 columnas exactas."""
        return df.select(
            pl.col("time_utc")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("US/Eastern")
            .alias("time"),
            "open", "high", "low", "close", "volume",
        )

    @staticmethod
    def validate_density(df: pl.DataFrame) -> None:
        if df.height < MIN_RECORDS:
            raise RuntimeError(
                f"ALERTA CRÍTICA DE DENSIDAD: {df.height} registros < {MIN_RECORDS}. "
                "Se aborta la escritura para no producir un set corrupto."
            )

    def save(self, df: pl.DataFrame, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(dest, compression="zstd", statistics=True)

    def close(self) -> None:
        mt5.shutdown()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Extracción de historia profunda M5 (MT5).")
    parser.add_argument("--symbol", default="USTEC", help="Símbolo Nasdaq (US100/USTEC).")
    parser.add_argument("--start", default=DEFAULT_START.isoformat(), help="Inicio YYYY-MM-DD.")
    parser.add_argument("--dest", default=str(DEST))
    args = parser.parse_args(argv)

    start = dt.datetime.fromisoformat(args.start).replace(tzinfo=dt.timezone.utc)
    end = dt.datetime.now(dt.UTC)

    extractor: Optional[MT5DeepExtractor] = None
    try:
        extractor = MT5DeepExtractor(args.symbol)
        raw = extractor.extract(start, end)
        canonical = extractor.to_canonical(raw)
        extractor.validate_density(canonical)
        extractor.save(canonical, Path(args.dest))
        print("=" * 62)
        print(f"  ESQUEMA CANÓNICO: {canonical.width} columnas: {list(canonical.columns)}")
        print(f"  Velas M5 extraídas: {canonical.height:,}")
        print(f"  Rango: {canonical['time'].min()} → {canonical['time'].max()}")
        print(f"  Cobertura: {(canonical['time'].max() - canonical['time'].min()).days} días")
        print(f"  Destino: {args.dest}")
        print("=" * 62)
        return 0
    except RuntimeError as exc:
        log.critical("%s", exc)
        return 1
    finally:
        if extractor is not None:
            extractor.close()
            log.info("Cierre limpio: mt5.shutdown() ejecutado.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    sys.exit(main())
