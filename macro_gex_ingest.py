"""Ingesta macro de Gamma Exposure / Dark Index (SqueezeMetrics, costo cero).

Descarga el CSV diario oficial de SqueezeMetrics (DIX + GEX), lo limpia y lo
almacena en formato vectorizado Polars (zstd) para su futuro 'join_asof' con
las sesiones del Nasdaq-100 ancladas en US/Eastern.

Nota institucional: la serie pública GEX/DIX de SqueezeMetrics se construye
sobre el S&P 500 (SPX). Se trata de un proxy macro de exposición gamma de
creadores de mercado de índices, no de la exposición directa del Nasdaq-100.

Flujo:
    1. Descarga el CSV diario (requests) desde el endpoint oficial.
    2. Limpieza: 'date' -> datetime puro a medianoche (00:00:00), conservando
       estrictamente 'dix' (float) y 'gex' (float); se descarta 'price'.
    3. Almacenamiento: 'data/macro/squeezemetrics_daily.parquet' (zstd).
    4. Log de integridad: rango de fechas y min/max de GEX.

URLs candidatas (en orden): primero el endpoint real descubierto en el sitio;
luego la ruta original '.../static/data/Dix.csv' (devuelve 404 hoy) como
fallback por compatibilidad.
"""
from __future__ import annotations

import argparse
import io
import logging
from pathlib import Path
from typing import Optional

import polars as pl
import requests

log = logging.getLogger("macro_gex_ingest")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "data" / "macro" / "squeezemetrics_daily.parquet"

# URL real (descubierta en /monitor/static/js/dix.js -> d3.csv('/monitor/static/DIX.csv'))
DEFAULT_URL = "https://squeezemetrics.com/monitor/static/DIX.csv"
# URL especificada en el requerimiento original (hoy 404, se conserva como fallback)
FALLBACK_URL = "https://squeezemetrics.com/monitor/static/data/Dix.csv"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def _candidate_urls(explicit: Optional[str]) -> list[str]:
    if explicit:
        return [explicit]
    return [DEFAULT_URL, FALLBACK_URL]


def download_csv(urls: list[str], timeout: int = 120) -> tuple[str, bytes]:
    """Descarga el CSV con reintentos por URL candidata. Devuelve (url_ok, bytes)."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            log.info("CSV descargado desde %s (%d bytes).", url, len(resp.content))
            return url, resp.content
        except requests.RequestException as exc:  # noqa: BLE001
            last_err = exc
            log.warning("Fallo %s (%s): %s", url, getattr(resp, "status_code", "?"), exc)
    raise RuntimeError(f"No se pudo descargar el CSV de SqueezeMetrics. Último error: {last_err}")


def clean(raw_bytes: bytes) -> pl.DataFrame:
    """Limpia y normaliza el CSV: date a medianoche, solo 'dix' y 'gex'."""
    df = pl.read_csv(io.BytesIO(raw_bytes), infer_schema_length=10_000)
    required = {"date", "dix", "gex"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"El CSV no contiene las columnas esperadas; faltan: {sorted(missing)}")

    df = df.select("date", "dix", "gex")
    df = df.with_columns(
        pl.col("date").str.to_datetime("%Y-%m-%d", time_zone=None).alias("date"),
        pl.col("dix").cast(pl.Float64),
        pl.col("gex").cast(pl.Float64),
    )
    df = df.drop_nulls(subset=["date", "dix", "gex"])
    df = df.filter(pl.col("dix").is_finite() & pl.col("gex").is_finite())
    df = df.unique(subset=["date"]).sort("date")
    if df.height == 0:
        raise ValueError("CSV vacío tras la limpieza; datos no utilizables.")
    return df


def certify(df: pl.DataFrame) -> None:
    """Log de integridad: rango de fechas y estadística básica de GEX/DIX."""
    first, last = df["date"].min(), df["date"].max()
    days = (last.date() - first.date()).days + 1
    gex_min, gex_max = float(df["gex"].min()), float(df["gex"].max())
    gex_avg = float(df["gex"].mean())
    dix_min, dix_max = float(df["dix"].min()), float(df["dix"].max())
    log.info("=" * 60)
    log.info("CERTIFICACIÓN DE INTEGRIDAD — SqueezeMetrics DIX/GEX")
    log.info("  Rango        : %s → %s (%d días calendario, %d filas)",
             first, last, days, df.height)
    log.info("  GEX  min/max : %+.3e → %+.3e | media %+.3e",
             gex_min, gex_max, gex_avg)
    log.info("  DIX  min/max : %.4f → %.4f", dix_min, dix_max)
    log.info("  Nulos        : %d", int(df.null_count().sum_horizontal().sum()))
    log.info("=" * 60)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingesta macro GEX/DIX de SqueezeMetrics (costo cero)."
    )
    parser.add_argument("--url", default=None, help="URL del CSV (default: endpoint real).")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Parquet de salida.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Conservar solo las N últimas filas (pruebas).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")

    _, raw = download_csv(_candidate_urls(args.url))
    df = clean(raw)
    if args.limit is not None:
        df = df.tail(args.limit).sort("date")
        log.info("Modo prueba: limitado a las %d últimas filas.", df.height)

    certify(df)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out, compression="zstd", statistics=True)
    log.info("Parquet guardado: %s (%.2f MB, %d filas).",
             out, out.stat().st_size / 1e6, df.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
