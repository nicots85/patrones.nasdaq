"""Ingesta institucional 100% real de Nasdaq-100 (NQ=F / volcado externo).

Cero datos sintéticos: todo pasa por validación de cobertura mínima real
(17 meses) y por verificación de integridad OHLC. Si ninguna fuente real
alcanza el mínimo, se lanza ValueError y el pipeline se detiene.
"""
from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path
from typing import Optional

import polars as pl
import yfinance as yf

from config import Config
from timezone_utils import add_tz_columns

RAW_COLS = ["time", "open", "high", "low", "close", "tick_volume"]
MIN_MONTHS = 17
MIN_DAYS = MIN_MONTHS * 30.4

_TZ_SOURCES = ("US/Eastern", "America/New_York", "UTC", "epoch-s", "epoch-ms", "epoch-ns")

_COL_ALIASES = {
    "open": ("open", "o", "open_price"),
    "high": ("high", "h", "high_price"),
    "low": ("low", "l", "low_price"),
    "close": ("close", "c", "close_price", "adj close", "adj_close"),
    "tick_volume": ("volume", "vol", "tv", "tick_volume", "real_volume", "v"),
}
_TS_ALIASES = ("time", "timestamp", "datetime", "date", "ts", "utc_timestamp", "t")


def _log_scope():
    import logging

    return logging.getLogger("institucional")


def _coverage_days(time_utc: pl.Series) -> float:
    if time_utc.is_empty():
        return 0.0
    return (time_utc.max() - time_utc.min()).total_seconds() / 86400


def _canonicalize(time_utc: pl.Series, bars: dict[str, pl.Series]) -> pl.DataFrame:
    df = pl.DataFrame({"time_utc": time_utc.cast(pl.Datetime("ns"))} | bars)
    df = df.drop_nulls(subset=["open", "high", "low", "close"])
    df = df.filter(
        (pl.col("high") >= pl.col("open"))
        & (pl.col("high") >= pl.col("close"))
        & (pl.col("low") <= pl.col("open"))
        & (pl.col("low") <= pl.col("close"))
    )
    df = df.unique(subset=["time_utc"]).sort("time_utc")
    return add_tz_columns(df)


def _to_time_utc(ser: pl.Series, tz_source: str) -> pl.Series:
    """Normaliza cualquier timestamp (aware/naive/epoch) a UTC naive (ns)."""
    log = _log_scope()
    if ser.dtype in (pl.Int64, pl.Float64):
        mx = float(ser.max())
        if mx < 1e12:
            unit, factor = "s", 1_000_000_000
        elif mx < 1e15:
            unit, factor = "ms", 1_000_000
        else:
            unit, factor = "ns", 1
        return (ser.cast(pl.Int64) * factor).cast(pl.Datetime("ns"))

    if not isinstance(ser.dtype, pl.Datetime):
        parsed = ser.cast(pl.String).str.to_datetime("%Y.%m.%d %H:%M")
        if parsed.is_null().all():
            parsed = ser.cast(pl.String).str.to_datetime()
        ser = parsed

    if ser.dtype.time_zone is not None:
        return ser.dt.convert_time_zone("UTC").dt.replace_time_zone(None)

    if tz_source == "UTC":
        return ser
    if tz_source in ("US/Eastern", "America/New_York"):
        return ser.dt.replace_time_zone("US/Eastern").dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    if tz_source in ("epoch-s", "epoch-ms", "epoch-ns"):
        return _to_time_utc(ser.dt.epoch(unit="s"), "epoch-s")
    log.warning("tz_source '%s' desconocido; asumiendo UTC naive.", tz_source)
    return ser


def _from_yfinance(cfg: Config) -> pl.DataFrame:
    """Descarga real de NQ=F en M5 mediante lotes mensuales segmentados."""
    log = _log_scope()
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    now = dt.datetime.now(dt.UTC)
    start = now - dt.timedelta(days=365 * cfg.years)
    step = dt.timedelta(days=30)

    frames: list[pl.DataFrame] = []
    cursor = start
    while cursor < now:
        nxt = min(cursor + step, now)
        try:
            raw = yf.download(
                "NQ=F", start=cursor, end=nxt, interval="5m",
                auto_adjust=True, progress=False, threads=False,
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("Lote %s → %s sin datos: %s", cursor.date(), nxt.date(), exc)
            raw = None
        if raw is not None and not raw.empty:
            if hasattr(raw.columns, "levels"):
                for level in range(raw.columns.nlevels):
                    if "NQ=F" in set(raw.columns.get_level_values(level)):
                        raw.columns = raw.columns.droplevel(level)
                        break
            close_col = "Close" if "Close" in raw.columns else "Adj Close"
            volume_col = "Volume" if "Volume" in raw.columns else None
            utc_naive = raw.index.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
            bars = {
                "open": pl.Series(raw["Open"].to_numpy(dtype=float)),
                "high": pl.Series(raw["High"].to_numpy(dtype=float)),
                "low": pl.Series(raw["Low"].to_numpy(dtype=float)),
                "close": pl.Series(raw[close_col].to_numpy(dtype=float)),
                "tick_volume": (
                    pl.Series(raw[volume_col].to_numpy(dtype=float)).cast(pl.Int64)
                    if volume_col else pl.repeat(0, raw.shape[0], dtype=pl.Int64)
                ),
            }
            frames.append(_canonicalize(pl.Series(utc_naive), bars))
        cursor = nxt

    if not frames:
        raise ValueError(
            "yfinance no devolvió ningún dato real de 'NQ=F'. Probá con un volcado "
            "institucional (--dump PATH)."
        )
    df = pl.concat(frames).unique(subset=["time_utc"]).sort("time_utc")
    log.info("NQ=F real vía yfinance: %d velas M5, %.1f días.",
             df.height, _coverage_days(df["time_utc"]))
    return df


def _find_columns(df: pl.DataFrame) -> dict[str, str]:
    lower = {c: str(c).lower() for c in df.columns}
    mapping: dict[str, str] = {}
    for canonical, aliases in _COL_ALIASES.items():
        for alias in aliases:
            if alias in lower.values():
                mapping[canonical] = [c for c in df.columns if lower[c] == alias][0]
                break
    ts_col = None
    for alias in _TS_ALIASES:
        if alias in lower.values():
            ts_col = [c for c in df.columns if lower[c] == alias][0]
            break
    if ts_col is None:
        numeric = [c for c in df.columns if df[c].dtype in (pl.Int64, pl.Float64)]
        ts_col = numeric[0] if numeric else None
    return mapping, ts_col


def load_external_dump(path: Path, tz_source: str = "US/Eastern") -> pl.DataFrame:
    """Carga un volcado real (CSV/Parquet) y lo normaliza al esquema canónico."""
    log = _log_scope()
    if not path.exists():
        raise ValueError(f"Volcado real inexistente: {path}")
    df = pl.read_parquet(path) if path.suffix.lower() == ".parquet" else pl.read_csv(path)
    log.info("Volcado real cargado: %s (%d filas).", path.name, df.height)

    mapping, ts_col = _find_columns(df)
    missing = {"open", "high", "low", "close"} - set(mapping)
    if missing:
        raise ValueError(f"El volcado no contiene OHLC completo; faltan: {sorted(missing)}")
    if ts_col is None:
        raise ValueError("No se encontró columna de timestamp en el volcado.")

    volume = df[mapping.get("tick_volume", df.columns[0])] if "tick_volume" in mapping else None
    if volume is None:
        log.warning("El volcado no trae volumen; tick_volume se fija en 0 (no afecta precios).")
        volume = pl.repeat(0, df.height, dtype=pl.Int64)

    return _canonicalize(
        _to_time_utc(df[ts_col], tz_source),
        {
            "open": df[mapping["open"]].cast(pl.Float64),
            "high": df[mapping["high"]].cast(pl.Float64),
            "low": df[mapping["low"]].cast(pl.Float64),
            "close": df[mapping["close"]].cast(pl.Float64),
            "tick_volume": volume.cast(pl.Int64),
        },
    )


def ingest_real(
    cfg: Config,
    dump_path: Optional[Path] = None,
    dump_tz: str = "US/Eastern",
) -> pl.DataFrame:
    """Orquesta la ingesta institucional y valida la cobertura mínima real."""
    log = _log_scope()
    if dump_tz not in _TZ_SOURCES:
        raise ValueError(f"--dump-tz inválido: {dump_tz}. Válidos: {_TZ_SOURCES}")

    canonical: Optional[pl.DataFrame] = None
    try:
        canonical = _from_yfinance(cfg)
    except Exception as exc:  # noqa: BLE001
        log.warning("yfinance no proveyó datos suficientes: %s", exc)

    if canonical is None or _coverage_days(canonical["time_utc"]) < MIN_DAYS:
        if dump_path is not None:
            log.info("yfinance insuficiente; usando volcado institucional: %s", dump_path)
            canonical = load_external_dump(Path(dump_path), dump_tz)

    if canonical is None:
        raise ValueError(
            "No hay fuente real de datos intradía Nasdaq-100. Descargá un volcado "
            "institucional (HistData / Kaggle / Databento) y pasalo con --dump PATH."
        )

    span = _coverage_days(canonical["time_utc"])
    if span < MIN_DAYS:
        raise ValueError(
            f"Cobertura real insuficiente: {span:.0f} días < mínimo de {MIN_DAYS:.0f} "
            f"días ({MIN_MONTHS} meses). No se permite continuar con datos parciales. "
            "Usá un volcado institucional de mayor profundidad (--dump PATH)."
        )

    cfg.raw_parquet.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical.select(
        pl.col("time_et").alias("time"), *RAW_COLS[1:]
    ).sort("time")
    raw.write_parquet(cfg.raw_parquet, compression="zstd", statistics=True)
    log.info("Parquet real escrito: %s (%.2f MB)", cfg.raw_parquet, cfg.raw_parquet.stat().st_size / 1e6)
    log.info("Cobertura real OK: %.0f días (mínimo %.0f). %d velas M5.",
             span, MIN_DAYS, canonical.height)
    return canonical
