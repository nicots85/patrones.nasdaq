"""Utilidades de husos horarios: anclaje nativo US/Eastern (DST dinámico) y salida en ART.

Toda la partición de sesión depende exclusivamente de 'America/New_York': los
límites horarios de bloque y la frontera de sesión Globex se definen aquí como
fuente única de verdad, evitando etiquetado por horas fijas de Argentina (ART).
"""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import polars as pl

TZ_UTC = ZoneInfo("UTC")
TZ_ET = ZoneInfo("US/Eastern")
TZ_ART = ZoneInfo("America/Argentina/Buenos_Aires")

# --- Frontera de sesión (invariante matemática Globex) -----------------------
# La sesión bursátil abre a las 18:00 ET del día calendario anterior; por eso:
#     session_date = (time_et + 6h).date()
# Ej.: una vela a las 18:00 ET del lunes + 6 h = 00:00 del martes -> pertenece a
# la sesión del martes (bloque Asia del martes).
SESSION_OFFSET_HOURS = 6

# --- Bloques horarios en US/Eastern ------------------------------------------
ET_BLOCK_ASIA = "asia"   # 18:00 - 02:00 ET (incluye el hueco de liquidez Globex)
ET_BLOCK_EUR = "eur"     # 02:00 - 08:00 ET
ET_BLOCK_PRE = "pre"     # 08:00 - 09:30 ET
ET_BLOCK_RTH = "rth"     # 09:30 - 16:00 ET
# Hueco de cierre 16:00 - 18:00 ET: se descarta (mantenimiento CME) -> block None.

ASIA_START_ET = 18.0
EUR_START_ET = 2.0
PRE_START_ET = 8.0
RTH_START_ET = 9.5
RTH_END_ET = 16.0


def as_utc_naive(value: dt.datetime) -> dt.datetime:
    """Normaliza un datetime (aware o naive) a UTC naive, lista para Polars."""
    if value.tzinfo is None:
        return value
    return value.astimezone(TZ_UTC).replace(tzinfo=None)


def availability_utc(trading_day, close_time: dt.time, tz_name: str) -> dt.datetime:
    """Timestamp UTC naive en que el cierre del día es públicamente conocido.

    Se construye el cierre en el huso local del exchange (ej. Asia/Tokyo) y se
    convierte a UTC de forma dinámica, por lo que el DST de EE. UU. se refleja
    automáticamente sin desplazar aperturas/cierres a lo largo del año.
    """
    aware = dt.datetime.combine(trading_day.date(), close_time, tzinfo=ZoneInfo(tz_name))
    return as_utc_naive(aware)


def add_tz_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Añade columnas time_et (US/Eastern) y time_art (Buenos Aires) desde time_utc."""
    return df.with_columns(
        pl.col("time_utc")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(TZ_ET.key)
        .alias("time_et"),
        pl.col("time_utc")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(TZ_ART.key)
        .alias("time_art"),
    )


def ensure_time_et(df: pl.DataFrame) -> pl.DataFrame:
    """Estandariza la serie a 'America/New_York' antes de cualquier operación.

    Resolución de la columna de origen:
      1. 'time_et' ya presente -> se usa tal cual (sin re-conversión).
      2. 'time' (UTC naive, esquema canónico de la extracción) -> se convierte.
      3. 'time_utc' -> se convierte.
    Devuelve el DataFrame con la columna 'time_et' garantizada.
    """
    if "time_et" in df.columns:
        return df
    src = "time" if "time" in df.columns else "time_utc"
    if src not in df.columns:
        raise ValueError("La serie debe contener 'time_et', 'time' (UTC naive) o 'time_utc'.")
    return df.with_columns(
        pl.col(src)
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(TZ_ET.key)
        .alias("time_et"),
    )


def et_hour(time_et: pl.Expr) -> pl.Expr:
    """Hora del día en US/Eastern como fracción de hora (ej. 09:30 -> 9.5)."""
    return time_et.dt.hour() + time_et.dt.minute() / 60.0


def assign_block_et(hour_et: pl.Expr) -> pl.Expr:
    """Asigna el bloque según la hora US/Eastern; None en el hueco 16:00-18:00 ET.

    Estructura circular del día Globex:
        ASIA   [18:00, 02:00)  |  EUR [02:00, 08:00)  |  PRE [08:00, 09:30)
        RTH    [09:30, 16:00)  |  CIERRE [16:00, 18:00) -> None (descartado).
    """
    return (
        pl.when((hour_et >= ASIA_START_ET) | (hour_et < EUR_START_ET))
        .then(pl.lit(ET_BLOCK_ASIA))
        .when(hour_et < PRE_START_ET)
        .then(pl.lit(ET_BLOCK_EUR))
        .when(hour_et < RTH_START_ET)
        .then(pl.lit(ET_BLOCK_PRE))
        .when(hour_et < RTH_END_ET)
        .then(pl.lit(ET_BLOCK_RTH))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias("block")
    )


def session_date_et(time_et: pl.Expr) -> pl.Expr:
    """Invariante matemática: session_date = (time_et + 6h).date()."""
    return (time_et + pl.duration(hours=SESSION_OFFSET_HOURS)).dt.date().alias("session_date")


def fragment_et(df: pl.DataFrame) -> pl.DataFrame:
    """Fragmentación nativa US/Eastern: estandariza la serie, ancla la sesión y
    asigna el bloque a cada vela (None en el hueco de cierre 16:00-18:00 ET)."""
    df = ensure_time_et(df)
    return df.with_columns(
        session_date_et(pl.col("time_et")),
        assign_block_et(et_hour(pl.col("time_et"))),
    )
