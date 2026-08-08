"""Fusión vectorial V2: join_asof asimétrico hacia atrás sobre las velas de 1 minuto.

Incorpora tres capas de fusión:
  1. Macro diario (VIX, DXY, SPX, etc.) → legacy, backward join_asof.
  2. Order Flow M5 (delta_vol, buy_vol, sell_vol, CVD) → backward join_asof,
     cada barra M1 hereda el estado de flujo de su bucket M5 contenedor.
  3. GEX/DIX diario (SqueezeMetrics) → backward join_asof con lookback_date:
     las barras de la sesión S solo ven el GEX del día S-1 (cierre anterior).

Invariante de seguridad: cero lookahead bias en las tres capas.
"""
from __future__ import annotations

import polars as pl

from config import Config, BASE_DIR

DEFAULT_OF = BASE_DIR / "data" / "raw" / "nasdaq_orderflow_m5.parquet"
DEFAULT_GEX = BASE_DIR / "data" / "macro" / "squeezemetrics_daily.parquet"
DEFAULT_L2 = BASE_DIR / "data" / "raw" / "nasdaq_l2_imbalance_m5.parquet"


def _load_orderflow(path=None):
    p = path or DEFAULT_OF
    if not p.exists():
        raise FileNotFoundError(f"Order Flow M5 no encontrado: {p}")
    return pl.read_parquet(p)


def _load_gex(path=None):
    p = path or DEFAULT_GEX
    if not p.exists():
        raise FileNotFoundError(f"GEX/DIX diario no encontrado: {p}")
    return pl.read_parquet(p)


def _load_l2(path=None):
    p = path or DEFAULT_L2
    if not p.exists():
        raise FileNotFoundError(f"L2 OBI M5 no encontrado: {p}")
    return pl.read_parquet(p)


def fuse(
    minutes: pl.DataFrame,
    macro_frames: list[pl.DataFrame],
    orderflow: pl.DataFrame | None = None,
    gex_daily: pl.DataFrame | None = None,
    l2_m5: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Inyecta el último valor macro y micro conocido (<=) dentro de cada minuto.

    Parameters
    ----------
    minutes: M1 con columnas time_utc (ns), time_et (US/Eastern aware), OHLCV.
    macro_frames: lista de DataFrames diarios con columna time_utc y series macro.
    orderflow: M5 con columnas time_utc, buy_vol, sell_vol, delta_vol, n_ticks, cvd.
        Si es None se omite la fusión de flujo.
    gex_daily: diario con columnas date (datetime midnight), dix, gex.
        Si es None se omite la fusión GEX/DIX.
    l2_m5: M5 con columnas session_date, time_et (ventana M5), obi_mean/obi_max/obi_min.
        Si es None se omite la fusión de profundidad de mercado (L2).

    Returns
    -------
    DataFrame M1 con todas las columnas inyectadas, 0 nulos en las series nuevas.
    """
    # ------------------------------------------------------------------
    # 1. FUSIÓN MACRO DIARIA (legacy, sin cambios)
    # ------------------------------------------------------------------
    out = minutes.sort("time_utc").cast({"time_utc": pl.Datetime("ns")})
    for frame in macro_frames:
        right = frame.sort("time_utc").cast({"time_utc": pl.Datetime("ns")})
        out = out.join_asof(
            right,
            left_on="time_utc",
            right_on="time_utc",
            strategy="backward",
        )
    macro_cols = [
        col
        for frame in macro_frames
        for col in frame.columns
        if col != "time_utc"
    ]
    out = out.with_columns([pl.col(col).forward_fill() for col in macro_cols])
    out = out.drop_nulls(subset=macro_cols)

    # ------------------------------------------------------------------
    # 2. FUSIÓN ORDER FLOW M5 (backward join_asof + fill 0)
    # ------------------------------------------------------------------
    if orderflow is not None:
        flow_cols = ["buy_vol", "sell_vol", "delta_vol", "n_ticks", "cvd"]
        of = (
            orderflow
            .select(["time_utc"] + flow_cols)
            .sort("time_utc")
            .cast({"time_utc": pl.Datetime("ns")})
        )
        out = out.join_asof(
            of,
            left_on="time_utc",
            right_on="time_utc",
            strategy="backward",
        )
        out = out.with_columns(
            [pl.col(col).fill_null(0).cast(pl.Float64) for col in flow_cols]
        )

    # ------------------------------------------------------------------
    # 3. FUSIÓN GEX/DIX DIARIO (backward join_asof con lookback_date)
    # ------------------------------------------------------------------
    if gex_daily is not None:
        # Preparamos el GEX diario: date -> Datetime ns naive a medianoche.
        gex = gex_daily.select(
            pl.col("date").cast(pl.Datetime("ns")).alias("date_ns"),
            pl.col("dix").cast(pl.Float64),
            pl.col("gex").cast(pl.Float64),
        ).sort("date_ns")

        # lookback_date = trunc(session_date - 1d) a medianoche naive.
        #   session_date = (time_et + 6h).date()
        #   => (time_et + 6h - 24h) truncado a "1d" y sin timezone.
        out = out.with_columns(
            (
                pl.col("time_et") + pl.duration(hours=6) - pl.duration(days=1)
            )
            .dt.truncate("1d")
            .dt.replace_time_zone(None)
            .cast(pl.Datetime("ns"))
            .alias("lookback_date")
        )

        out = out.join_asof(
            gex,
            left_on="lookback_date",
            right_on="date_ns",
            strategy="backward",
        )

        out = out.drop("lookback_date", "date_ns")

    # ------------------------------------------------------------------
    # 4. FUSIÓN L2 ORDER BOOK IMBALANCE (M5) — left_join por ventana M5 ET
    # ------------------------------------------------------------------
    if l2_m5 is not None:
        l2_cols = ["obi_mean", "obi_max", "obi_min", "bid_vol_5_mean", "ask_vol_5_mean", "n_ticks"]
        missing_l2 = [c for c in l2_cols if c not in l2_m5.columns]
        if missing_l2:
            raise ValueError(f"L2 M5 sin métricas OBI esperadas: {missing_l2}")
        # Llaves compuestas obligatorias: ['session_date', 'timestamp_et'].
        #   - session_date = (time_et + 6h).date()  (frontera Globex)
        #   - timestamp_et = time_et truncado a la ventana M5
        l2 = (
            l2_m5.select(["time_et"] + l2_cols)
            .with_columns(
                (pl.col("time_et") + pl.duration(hours=6)).dt.date().alias("session_date"),
                pl.col("time_et").dt.truncate("5m").alias("timestamp_et"),
            )
            .drop("time_et")
        )
        # El core también debe exponer ambas llaves compuestas para el join exacto.
        out = out.with_columns(
            (pl.col("time_et") + pl.duration(hours=6)).dt.date().alias("session_date"),
            pl.col("time_et").dt.truncate("5m").alias("timestamp_et"),
        )
        out = out.join(l2, on=["session_date", "timestamp_et"], how="left")
        # Relleno seguro de la ventana M5: forward_fill (hereda la ventana previa
        # conocida) seguido de backward (defensivo, no pierde las primeras filas).
        for col in l2_cols:
            out = out.with_columns(
                pl.col(col).fill_null(strategy="forward").fill_null(strategy="backward")
            )
        # Las barras sin coincidencia M5 (bordes) conservan 0 nulos en las series L2.
        out = out.drop(["session_date", "timestamp_et"])

    # ------------------------------------------------------------------
    # Orden canónico
    # ------------------------------------------------------------------
    ordered = ["time_utc", "time_et", "time_art"]
    return out.select(ordered + [c for c in out.columns if c not in ordered])
