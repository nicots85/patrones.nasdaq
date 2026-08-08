"""Motor de microestructura: Order Flow / CVD desde ticks MT5 agregados a M5.

Extrae el historial masivo de ticks (Nivel 1/Order Flow) de MetaTrader 5 por
lotes mensuales y lo agrega en velas M5 alineadas a 'America/New_York' con
métricas de agresividad y CVD de sesión (frontera Globex 18:00 ET).

CLASIFICACIÓN DEL AGRESOR (doble vía, con autodetección):
    1. Modo 'volume' (spec): si el tick trae volumen y/o flags, se clasifica por
       'flags':
         - flag TICK_FLAG_BUY  -> orden de mercado golpeando el Ask (+V).
         - flag TICK_FLAG_SELL -> orden de mercado golpeando el Bid (-V).
    2. Modo 'tick_rule' (fallback quote-only, requerido): cuando el feed no
       entrega volumen ni flags (ej. USTEC de este broker: bid/ask únicamente,
       incluso en vivo), se aplica la Tick Rule institucional sobre el Mid:
         - Mid_t = (Ask_t + Bid_t) / 2
         - dMid_t = Mid_t - Mid_{t-1}
         - dMid_t > 0  -> Proxy de compra (+1 unidad)
         - dMid_t < 0  -> Proxy de venta (-1 unidad)
         - dMid_t = 0  -> arrastra el signo de la operación inmediatamente
           anterior (Tick Rule estricta), con reset por sesión (18:00 ET).

AGREGACIÓN M5 (Polars): 'delta_vol' (suma algebraica), 'buy_vol' y 'sell_vol'
(sumas absolutas) por ventana de 5 minutos en US/Eastern.

CVD DE SESIÓN: cumsum del 'delta_vol' reiniciado a 0 al inicio de cada sesión
Globex, respetando la invariante del sistema: session_date = (time_et + 6h).date().

PERSISTENCIA: solo el M5 agregado -> 'data/raw/nasdaq_orderflow_m5.parquet'
(zstd). Nunca se guardan ticks crudos (OOM prevention).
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

from config import Config
from timezone_utils import ensure_time_et, session_date_et

log = logging.getLogger("tick_flow_ingest")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "data" / "raw" / "nasdaq_orderflow_m5.parquet"

DEFAULT_START = dt.date(2025, 2, 1)  # 17 meses hacia atrás desde hoy (2026-08)
M5 = "5m"

_TICK_FIELDS = ["time_msc", "bid", "ask", "last", "volume", "flags", "volume_real"]


# --------------------------------------------------------------------------
# Conversión y clasificación de ticks
# --------------------------------------------------------------------------
def _frame_from_tick_rec(rec: object) -> pl.DataFrame:
    """Convierte el array estructurado de MT5 a Polars con anclaje ET y sesión."""
    df = pl.DataFrame({name: rec[name] for name in _TICK_FIELDS})
    df = df.with_columns(
        pl.from_epoch(pl.col("time_msc").cast(pl.Int64), time_unit="ms")
        .cast(pl.Datetime("ns"))
        .alias("time_utc"),
    )
    df = ensure_time_et(df)
    df = df.with_columns(session_date_et(pl.col("time_et")))
    return df.sort("time_utc")


def _has_flow_signal(df: pl.DataFrame) -> bool:
    """Detecta si el feed trae volumen o flags de agresor (decisión de modo)."""
    vol = int(df.select(pl.col("volume").abs().sum()).item())
    if vol > 0:
        return True
    fb, fs = mt5.TICK_FLAG_BUY, mt5.TICK_FLAG_SELL
    n_flags = int(df.select(((pl.col("flags") & (fb | fs)) != 0).sum()).item())
    return n_flags > 0


def _classify_volume(df: pl.DataFrame) -> pl.DataFrame:
    """Clasificación por flags (spec): BUY -> +V, SELL -> -V."""
    fb, fs = mt5.TICK_FLAG_BUY, mt5.TICK_FLAG_SELL
    is_buy = (pl.col("flags").cast(pl.Int64) & fb) != 0
    is_sell = (pl.col("flags").cast(pl.Int64) & fs) != 0
    return df.with_columns(
        pl.when(is_buy).then(pl.col("volume").cast(pl.Float64)).otherwise(0.0).alias("buy_v"),
        pl.when(is_sell).then(pl.col("volume").cast(pl.Float64)).otherwise(0.0).alias("sell_v"),
        pl.when(is_buy).then(pl.col("volume").cast(pl.Float64))
        .when(is_sell).then(-pl.col("volume").cast(pl.Float64))
        .otherwise(0.0)
        .alias("delta"),
    )


def _classify_tick_rule(df: pl.DataFrame) -> pl.DataFrame:
    """Tick Rule sobre el Mid (fallback quote-only), con signo arrastrado por sesión.

    dMid = 0 arrastra el signo inmediatamente anterior dentro de la misma
    sesión Globex; el arrastre se resetea al cruzar la frontera 18:00 ET.
    """
    df = df.filter(pl.col("bid") > 0, pl.col("ask") > 0)
    df = df.with_columns(((pl.col("bid") + pl.col("ask")) / 2.0).alias("mid"))
    df = df.with_columns(
        (pl.col("mid") - pl.col("mid").shift(1)).over("session_date").alias("dmid")
    )
    df = df.with_columns(
        pl.when(pl.col("dmid") > 0).then(1.0)
        .when(pl.col("dmid") < 0).then(-1.0)
        .otherwise(pl.lit(None, pl.Float64))
        .alias("sign_nz"),
    )
    df = df.with_columns(
        pl.col("sign_nz").forward_fill().over("session_date").fill_null(0.0).alias("delta")
    )
    return df.with_columns(
        pl.when(pl.col("delta") > 0).then(1.0).otherwise(0.0).alias("buy_v"),
        pl.when(pl.col("delta") < 0).then(1.0).otherwise(0.0).alias("sell_v"),
    )


def _classify(df: pl.DataFrame, mode: str) -> pl.DataFrame:
    return _classify_volume(df) if mode == "volume" else _classify_tick_rule(df)


# --------------------------------------------------------------------------
# Agregación M5 y CVD de sesión
# --------------------------------------------------------------------------
def _aggregate_m5(df: pl.DataFrame, mode: str) -> pl.DataFrame:
    """Agrega los ticks clasificados en M5 ET y calcula el CVD de sesión."""
    df = _classify(df, mode)
    df = df.with_columns(
        pl.col("time_et").dt.truncate(M5).alias("m5_et"),
    )
    df = df.with_columns(
        pl.col("m5_et").dt.convert_time_zone("UTC").dt.replace_time_zone(None).alias("time_utc"),
        pl.col("m5_et").alias("time_et"),
    )
    bars = (
        df.group_by(["time_utc", "time_et", "session_date"])
        .agg(
            pl.col("buy_v").sum().alias("buy_vol"),
            pl.col("sell_v").sum().alias("sell_vol"),
            pl.col("delta").sum().alias("delta_vol"),
            pl.len().alias("n_ticks"),
        )
        .sort("time_utc")
    )
    # CVD intradiario: cumsum de delta_vol reiniciado a 0 por sesión Globex.
    return bars.with_columns(
        pl.col("delta_vol").cum_sum().over("session_date").alias("cvd")
    )


# --------------------------------------------------------------------------
# Descarga con lotes y sub-lotes (IPC-OOM prevention)
# --------------------------------------------------------------------------
def _call(symbol: str, a: dt.datetime, b: dt.datetime):
    try:
        return mt5.copy_ticks_range(symbol, a, b, mt5.COPY_TICKS_ALL)
    except Exception as exc:  # noqa: BLE001
        log.warning("Excepción en copia de ticks %s→%s: %s", a, b, exc)
        return None


def _fetch_days(symbol: str, a: dt.datetime, b: dt.datetime,
                days_per_call: int = 1) -> list:
    """Descarga el rango por sub-lotes de pocos días (IPC-OOM prevention).

    Un único 'copy_ticks_range' sobre un mes denso (ej. >~10M ticks) hace que
    el terminal devuelva 'IPC recv failed' y envenene la conexión para las
    llamadas siguientes (y 'mt5.shutdown/initialize' para recuperarse provoca
    cierres abruptos del proceso). Por eso aquí el lote máximo es de pocos
    días: llamadas pequeñas, confiables y sin recuperación riesgosa.
    """
    recs: list = []
    start_d, end_d = a.date(), b.date()
    cursor = start_d
    while cursor < end_d:
        chunk_start = cursor
        chunk_end = min(cursor + dt.timedelta(days=days_per_call), end_d)
        lo = dt.datetime.combine(chunk_start, dt.time())
        hi = dt.datetime.combine(chunk_end, dt.time())
        rec = _call(symbol, lo, hi)
        if rec is None or len(rec) == 0:
            # Reintento único (ventana sin mercado o fallo transitorio).
            rec = _call(symbol, lo, hi)
        if rec is not None and len(rec) > 0:
            recs.append(rec)
        else:
            log.warning("Sin ticks en %s→%s; se omite el sub-lote.", chunk_start, chunk_end)
        cursor = chunk_end
    return recs


def _months(start: dt.date, end: dt.date):
    cursor = dt.date(start.year, start.month, 1)
    while cursor <= end:
        nxt = dt.date(cursor.year + 1, 1, 1) if cursor.month == 12 else dt.date(cursor.year, cursor.month + 1, 1)
        yield cursor, nxt
        cursor = nxt


def _last_stored_utc(out: Path) -> Optional[dt.datetime]:
    if not out.exists():
        return None
    return pl.read_parquet(out).get_column("time_utc").max()


def _live_patch(symbol: str, out: Path, last_stored: dt.datetime,
                mode: str, days: int = 2) -> Optional[pl.DataFrame]:
    """Cubre el hueco del día en curso (copy_ticks_range no vierte ticks recientes).

    'copy_ticks_from' (con datetime, no int) trae los ticks en vivo que aún no
    están en el historial de la terminal; se agregan a M5 y se filtran a los
    posteriores a la última barra persistida.
    """
    now = dt.datetime.now(dt.UTC)
    frm = (now - dt.timedelta(days=days)).replace(tzinfo=None)
    try:
        rec = mt5.copy_ticks_from(symbol, frm, 20_000_000, mt5.COPY_TICKS_ALL)
    except Exception as exc:  # noqa: BLE001
        log.warning("Live patch falló: %s", exc)
        return None
    if rec is None or len(rec) == 0:
        log.info("Live patch: sin ticks nuevos en vivo.")
        return None
    df = _frame_from_tick_rec(rec)
    df = df.filter(pl.col("time_utc") > last_stored)
    if df.height == 0:
        log.info("Live patch: sin barras nuevas respecto de lo persistido.")
        return None
    if mode is None:
        mode = "volume" if _has_flow_signal(df) else "tick_rule"
        log.warning("MODO DETECTADO (live patch): %s.", mode)
    bars = _aggregate_m5(df, mode)
    log.info("Live patch: %d ticks en vivo -> %d barras M5 nuevas.",
             df.height, bars.height)
    return bars, mode


# --------------------------------------------------------------------------
# Pipeline de ingesta
# --------------------------------------------------------------------------
def _persist(parts: list[pl.DataFrame], out: Path) -> pl.DataFrame:
    """Concatena, deduplica y persiste (zstd). Persistencia incremental y crash-safe."""
    final = pl.concat(parts).unique(subset=["time_utc"]).sort("time_utc")
    out.parent.mkdir(parents=True, exist_ok=True)
    final.write_parquet(out, compression="zstd", statistics=True)
    return final


def ingest(
    symbol: str,
    start: dt.date,
    end: dt.date,
    out: Path,
    force_mode: Optional[str] = None,
    resume: bool = True,
    days_per_call: int = 1,
) -> pl.DataFrame:
    last_stored = _last_stored_utc(out) if resume else None
    if last_stored is not None:
        log.info("Resumen: se saltan meses completos antes de %s.", last_stored.date())
    acc: list[pl.DataFrame] = []
    if last_stored is not None:
        acc.append(pl.read_parquet(out))
        log.info("Se conservan %d barras M5 ya persistidas.", acc[0].height)

    mode: Optional[str] = force_mode
    total_ticks = 0
    months_done = 0
    final: Optional[pl.DataFrame] = None

    for m_start, m_end in _months(start, end):
        a = dt.datetime.combine(m_start, dt.time(), tzinfo=dt.UTC).replace(tzinfo=None)
        b = dt.datetime.combine(m_end, dt.time(), tzinfo=dt.UTC).replace(tzinfo=None)
        b = min(b, dt.datetime.now(dt.UTC).replace(tzinfo=None))
        if b <= a:
            continue
        if last_stored is not None and b <= last_stored + dt.timedelta(days=2):
            log.info("Mes %s ya cubierto; salto.", m_start.strftime("%Y-%m"))
            continue

        recs = _fetch_days(symbol, a, b, days_per_call)
        if not recs:
            log.warning("Mes %s: sin datos de ticks disponibles.", m_start.strftime("%Y-%m"))
            continue

        frames = [_frame_from_tick_rec(r) for r in recs if r is not None and len(r) > 0]
        if not frames:
            continue
        month_df = pl.concat(frames).unique(subset=["time_utc"]).sort("time_utc")
        month_df = month_df.filter(pl.col("bid") > 0, pl.col("ask") > 0)
        n_ticks = month_df.height
        total_ticks += n_ticks

        if mode is None:
            mode = "volume" if _has_flow_signal(month_df) else "tick_rule"
            log.warning("MODO DETECTADO: %s (feed %s).",
                        mode,
                        "con volumen/flags" if mode == "volume" else "quote-only, Tick Rule sobre Mid")

        bars = _aggregate_m5(month_df, mode)
        acc.append(bars)
        final = _persist(acc, out)
        log.info("Mes %s: %d ticks -> %d barras M5 | delta_vol sum %+.0f | total persistido %d",
                 m_start.strftime("%Y-%m"), n_ticks, bars.height,
                 bars["delta_vol"].sum(), final.height)
        months_done += 1

        # Libera memoria del lote mensual antes del siguiente mes.
        del month_df
        del frames

    # Live patch: cubre el hueco del día en curso (vuelve la sesión completa).
    if last_stored is not None:
        patched = _live_patch(symbol, out, last_stored, mode)
        if patched is not None:
            live_bars, mode = patched
            acc.append(live_bars)
            final = _persist(acc, out)
            log.info("Total tras live patch: %d barras M5.", final.height)

    if final is None:
        if acc:
            log.info("Nada nuevo que procesar; se mantiene el parquet existente.")
            return acc[0]
        raise RuntimeError("Sin lotes procesados. Verificá la profundidad de historia de ticks en MT5.")

    _certify(final, mode, total_ticks, months_done, out)
    return final


def _certify(df: pl.DataFrame, mode: str, total_ticks: int, months: int, out: Path) -> None:
    first, last = df["time_utc"].min(), df["time_utc"].max()
    sessions = df["session_date"].n_unique()
    log.info("=" * 64)
    log.info("CERTIFICACIÓN DE INTEGRIDAD — Order Flow M5 (%s)", mode)
    log.info("  Meses        : %d | ticks crudos %d (no persistidos)", months, total_ticks)
    log.info("  Rango M5     : %s → %s (%d barras)", first, last, df.height)
    log.info("  Sesiones     : %d | Delta total %+.0f (esperado ~0)",
             sessions, df["delta_vol"].sum())
    log.info("  buy_vol total: %.0f | sell_vol total: %.0f",
             df["buy_vol"].sum(), df["sell_vol"].sum())
    log.info("  CVD min/max  : %+.0f → %+.0f",
             df["cvd"].min(), df["cvd"].max())
    log.info("  Parquet      : %s (%.1f MB, zstd)", out, out.stat().st_size / 1e6)
    log.info("=" * 64)


# --------------------------------------------------------------------------
# Selftest offline (sin MT5) del clasificador y CVD
# --------------------------------------------------------------------------
def _selftest() -> int:
    """Valida la Tick Rule y el reset de CVD con datos sintéticos."""
    def ticks(mids, base):
        rows = []
        for i, m in enumerate(mids):
            t = base + dt.timedelta(minutes=i)
            rows.append({"time_utc": t, "bid": m - 0.5, "ask": m + 0.5, "volume": 0,
                         "flags": 0, "session_date": (t + dt.timedelta(hours=6)).date()})
        return pl.DataFrame(rows)

    # Sesión A: 18:00 ET del domingo -> comienza 2025-02-02 23:00 UTC.
    s_a = dt.datetime(2025, 2, 2, 23, 0)
    a = ticks([100, 101, 101, 100, 100, 99, 101], s_a)
    # Sesión B: 2025-02-03 23:00 UTC.
    s_b = dt.datetime(2025, 2, 3, 23, 0)
    b = ticks([200, 200, 199, 201, 201], s_b)

    df = pl.concat([a, b]).with_columns(
        pl.col("time_utc").dt.replace_time_zone("UTC").dt.convert_time_zone("US/Eastern").alias("time_et")
    )
    classified = _classify_tick_rule(df)
    deltas = classified.sort("time_utc")["delta"].to_list()

    # Sesión A (mids 100,101,101,100,100,99,101): primer tick sin previo -> 0,
    # 100->101 +1, 101->101 arrastre +1, 101->100 -1, 100->100 arrastre -1,
    # 100->99 -1, 99->101 +1.
    assert deltas[0:7] == [0.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0], \
        f"Sesión A delta erróneo: {deltas[0:7]}"
    # Sesión B (mids 200,200,199,201,201): 0 (flat inicial), 0 (arrastre en 0),
    # 200->199 -1, 199->201 +1, 201->201 arrastre +1.
    assert deltas[7:12] == [0.0, 0.0, -1.0, 1.0, 1.0], \
        f"Sesión B delta erróneo: {deltas[7:12]}"

    bars = _aggregate_m5(df, "tick_rule")
    # CVD debe reiniciarse entre sesiones y reflejar el cumsum por sesión.
    grp_a = bars.filter(pl.col("session_date") == pl.col("session_date").min())
    grp_b = bars.filter(pl.col("session_date") == pl.col("session_date").max())
    assert grp_a["cvd"].to_list()[-1] == 0, "CVD sesión A no cierra en 0"
    assert grp_b["cvd"].to_list()[-1] == 1, \
        f"CVD sesión B esperado 1, got {grp_b['cvd'].to_list()[-1]}"
    assert "cvd" in bars.columns and "delta_vol" in bars.columns
    print("[selftest] OK — Tick Rule y reset CVD por sesión verificados.")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingesta de Order Flow M5 desde MT5.")
    p.add_argument("--symbol", default=None, help="Símbolo (default: detección automática).")
    p.add_argument("--start", type=lambda s: dt.date.fromisoformat(s), default=DEFAULT_START,
                   help="Mes inicial (YYYY-MM-DD, default 2025-02-01).")
    p.add_argument("--end", type=lambda s: dt.date.fromisoformat(s), default=None,
                   help="Mes final (YYYY-MM-DD, default hoy).")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Parquet de salida.")
    p.add_argument("--force-mode", choices=["volume", "tick_rule"], default=None,
                   help="Forzar modo de clasificación.")
    p.add_argument("--no-resume", action="store_true", help="Re-ingestar todo, sin resumen.")
    p.add_argument("--days-per-call", type=int, default=1,
                   help="Días por llamada a copy_ticks_range (default 1; subir solo si el "
                        "terminal maneja rangos mayores sin 'IPC recv failed').")
    p.add_argument("--selftest", action="store_true", help="Valida la lógica offline y sale.")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")

    if args.selftest:
        return _selftest()

    if not mt5.initialize():
        log.error("No se pudo inicializar MT5: %s", mt5.last_error())
        return 1

    cfg = Config()
    symbol = args.symbol
    if symbol is None:
        symbol = next((s for s in cfg.symbol_candidates if mt5.symbol_info(s) is not None), None)
        if symbol is None:
            log.error("Sin símbolo Nasdaq disponible en la terminal (candidatos %s).",
                      cfg.symbol_candidates)
            mt5.shutdown()
            return 1
    log.info("Símbolo: %s", symbol)

    end = args.end or dt.date.today()
    try:
        ingest(symbol, args.start, end, Path(args.out),
               force_mode=args.force_mode, resume=not args.no_resume,
               days_per_call=args.days_per_call)
    except Exception as exc:  # noqa: BLE001
        log.exception("Error en la ingesta: %s", exc)
        return 1
    finally:
        mt5.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
