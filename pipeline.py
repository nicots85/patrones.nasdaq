"""Orquestador del pipeline de ingesta cuantitativa Nasdaq-100 (Windows / MT5)."""
from __future__ import annotations

import argparse
import datetime as dt
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import polars as pl

from config import Config
from macro_ingest import download_macro, macro_wide
from merge import fuse
from mt5_ingest import detect_symbol, download_minutes
from timezone_utils import add_tz_columns

log = logging.getLogger("pipeline")


def _write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd", statistics=True)
    log.info("Parquet escrito: %s (%.2f MB)", path, path.stat().st_size / 1e6)


def synthetic_minutes(cfg: Config, days: int = 5) -> pl.DataFrame:
    """Genera minutos M1 sintéticos de jornadas hábiles para validar el fusión sin MT5."""
    import numpy as np

    rng = np.random.default_rng(42)
    et = ZoneInfo("US/Eastern")
    rows: list[tuple] = []
    day = dt.datetime.now(et).date()
    produced = 0
    while produced < days:
        if day.weekday() >= 5:
            day -= dt.timedelta(days=1)
            continue
        for offset in range(390):
            minute = dt.datetime.combine(day, dt.time(9, 30), tzinfo=et) + dt.timedelta(minutes=offset)
            utc = minute.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
            rows.append((utc, 100.0, 100.5, 99.5, 100.2, offset % 9, 1, 0))
        produced += 1
        day -= dt.timedelta(days=1)

    df = pl.DataFrame(
        rows,
        schema=["time_utc", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"],
        orient="row",
    ).sort("time_utc")
    df = df.with_columns(
        (100 + pl.col("close").cum_sum() * 0.01 + rng.normal(0, 0.05, len(df))).round(2).alias("close")
    )
    return add_tz_columns(df)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingesta cuantitativa Nasdaq-100 (MT5 + macro).")
    parser.add_argument("--demo", action="store_true", help="Minutos sintéticos (sin MT5).")
    parser.add_argument("--years", type=int, default=2, help="Años de historia.")
    parser.add_argument("--symbol", default=None, help="Símbolo MT5 (auto si se omite).")
    parser.add_argument("--outdir", default=None, help="Directorio de salida.")
    parser.add_argument("--institutional", action="store_true",
                        help="Ingesta institucional 100% real (NQ=F / volcado).")
    parser.add_argument("--dump", default=None,
                        help="Volcado real CSV/Parquet (HistData/Kaggle/Databento).")
    parser.add_argument("--dump-tz", default="US/Eastern",
                        help="Huso del timestamp del volcado: US/Eastern, UTC, epoch-*.")
    args = parser.parse_args(argv)

    cfg = Config(years=args.years)
    if args.outdir:
        cfg.data_dir = Path(args.outdir)
        cfg.macro_parquet = cfg.data_dir / "macro" / "macro_daily.parquet"
        cfg.fused_parquet = cfg.data_dir / "fused" / "nasdaq_m1_macro_fused.parquet"
        cfg.raw_parquet = cfg.data_dir / "raw" / "nasdaq_real.parquet"

    symbol = args.symbol or "DEMO"
    if args.institutional:
        from data_ingest_institucional import ingest_real

        try:
            minutes = ingest_real(cfg, dump_path=args.dump, dump_tz=args.dump_tz)
        except ValueError as exc:
            log.critical("INGESTA ABORTADA: %s", exc)
            return 1
        symbol = "NQ"
        minutes_path = cfg.raw_parquet
    elif args.demo:
        minutes = synthetic_minutes(cfg)
        log.info("Modo demo: %d velas M1 sintéticas generadas.", minutes.height)
    else:
        if not mt5.initialize():
            log.error("No se pudo inicializar la terminal MT5. ¿Está abierta y con sesión?")
            return 1
        symbol = args.symbol or detect_symbol(cfg.symbol_candidates)
        if symbol is None:
            mt5.shutdown()
            log.error("Ningún símbolo Nasdaq-100 (%s) disponible en la terminal.", cfg.symbol_candidates)
            return 1
        log.info("Terminal MT5 iniciada. Símbolo detectado: %s", symbol)
        minutes = download_minutes(cfg, symbol)
        mt5.shutdown()
        log.info("Velas M1 descargadas: %d", minutes.height)

        span_days = (minutes["time_utc"].max() - minutes["time_utc"].min()).total_seconds() / 86400
        expected_days = 365 * cfg.years
        if span_days < expected_days * 0.9:
            log.warning(
                "Cobertura insuficiente: %.0f días de M1 disponibles (objetivo: %d). "
                "El broker limita la profundidad de historia M1 (~%.0f días).",
                span_days, expected_days, span_days,
            )
        minutes_path = cfg.data_dir / "mt5" / f"{symbol}_M1_{cfg.years}y.parquet"
        _write_parquet(minutes, minutes_path)

    log.info("Descargando cierres macro diarios (yfinance)…")
    macro_frames = download_macro(cfg)
    _write_parquet(macro_wide(macro_frames), cfg.macro_parquet)

    log.info("Fusionando macro + order flow M5 + GEX/DIX + L2 OBI sobre cada minuto (join_asof backward)…")
    orderflow = None
    gex_df = None
    l2_df = None
    if cfg.orderflow_parquet.exists():
        orderflow = pl.read_parquet(cfg.orderflow_parquet)
        log.info("Order Flow M5 cargado: %d barras.", orderflow.height)
    if cfg.gex_parquet.exists():
        gex_df = pl.read_parquet(cfg.gex_parquet)
        log.info("GEX/DIX diario cargado: %d filas.", gex_df.height)
    l2_path = cfg.data_dir / "raw" / "nasdaq_l2_imbalance_m5.parquet"
    if l2_path.exists():
        l2_df = pl.read_parquet(l2_path)
        log.info("L2 OBI M5 cargado: %d barras.", l2_df.height)
    fused = fuse(minutes, macro_frames, orderflow=orderflow, gex_daily=gex_df, l2_m5=l2_df)
    _write_parquet(fused, cfg.fused_parquet)

    art_min = fused["time_art"].min()
    art_max = fused["time_art"].max()
    log.info("=" * 60)
    log.info("RESUMEN FINAL")
    log.info("  Filas consolidadas : %s", f"{fused.height:,}")
    log.info("  Columnas           : %d", fused.width)
    log.info("  Rango (ART)        : %s → %s", art_min, art_max)
    log.info("  Nulos en macro     : %d", fused.select(pl.any_horizontal(pl.all().is_null()).cast(pl.Int8)).sum().item())
    log.info("  Archivo fusionado  : %s", cfg.fused_parquet)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    raise SystemExit(main())
