"""Ingesta de profundidad de mercado Level 2 (MBP-10) → Order Book Imbalance M5.

Procesa archivos MBP-10 pesados (Databento) con evaluación perezosa de Polars
('pl.scan_parquet' / 'pl.scan_csv') para no cargar el archivo completo en RAM.
A partir del estado del libro de 10 niveles calcula el OBI sobre los primeros
5 niveles y lo agrega en ventanas M5 ancladas a 'America/New_York'.

ESQUEMA DE ENTRADA (MBP-10, formato Databento):
    ts_recv         : timestamp (datetime, o epoch en s/ms/us/ns).
    action          : 'Add' | 'Cancel' | 'Trade'.
    bid_px_00..09   : precios del lado comprador (10 niveles).
    bid_sz_00..09   : tamaños del lado comprador (10 niveles).
    ask_px_00..09   : precios del lado vendedor (10 niveles).
    ask_sz_00..09   : tamaños del lado vendedor (10 niveles).

CÁLCULO:
    bid_vol = Σ bid_sz_00..04      (primeros 5 niveles de compra)
    ask_vol = Σ ask_sz_00..04      (primeros 5 niveles de venta)
    OBI     = (bid_vol - ask_vol) / (bid_vol + ask_vol)   ∈ [-1, +1]
              +1 presión total de compra, -1 presión total de venta.
    Si bid_vol + ask_vol = 0 -> OBI nulo (sin book en ese tick).

AGREGACIÓN M5 (US/Eastern): media / máximo / mínimo del OBI por ventana de
5 minutos (frontera de sesión Globex: session_date = (time_et + 6h).date()).

PERSISTENCIA: 'data/raw/nasdaq_l2_imbalance_m5.parquet' (zstd).

SELFTEST OFFLINE: '--selftest' valida la fórmula de OBI y la agregación sin
depender de un archivo de entrada.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path
from typing import Optional

import polars as pl

from timezone_utils import session_date_et

log = logging.getLogger("l2_book_ingest")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "data" / "raw" / "nasdaq_l2_imbalance_m5.parquet"
DEFAULT_PERIOD = "5m"
DEFAULT_LEVELS = 5
TZ_ET = "US/Eastern"

BID_PX = [f"bid_px_{i:02d}" for i in range(10)]
BID_SZ = [f"bid_sz_{i:02d}" for i in range(10)]
ASK_PX = [f"ask_px_{i:02d}" for i in range(10)]
ASK_SZ = [f"ask_sz_{i:02d}" for i in range(10)]

REQUIRED = {"ts_recv", "action"} | set(BID_PX) | set(BID_SZ) | set(ASK_PX) | set(ASK_SZ)


class L2BookIngestor:
    """Carga perezosa MBP-10 → normalización de tiempos → OBI M5 → persistencia."""

    def __init__(
        self,
        levels: int = DEFAULT_LEVELS,
        period: str = DEFAULT_PERIOD,
        tz_et: str = TZ_ET,
    ) -> None:
        if not (1 <= levels <= 10):
            raise ValueError("levels debe estar entre 1 y 10.")
        self.levels = levels
        self.period = period
        self.tz_et = tz_et

    # ------------------------------------------------------------------ Lazy
    def _scan(self, path: Path) -> pl.LazyFrame:
        if not path.exists():
            raise FileNotFoundError(f"Archivo L2 inexistente: {path}")
        if path.suffix.lower() == ".parquet":
            return pl.scan_parquet(path)
        if path.suffix.lower() == ".csv":
            return pl.scan_csv(path, try_parse_dates=True)
        raise ValueError(f"Formato no soportado: {path.suffix}. Usá .parquet o .csv.")

    @staticmethod
    def _validate_schema(ldf: pl.LazyFrame, path: Path) -> None:
        missing = REQUIRED - set(ldf.collect_schema().names())
        if missing:
            raise ValueError(
                f"{path.name}: faltan columnas MBP-10 obligatorias: {sorted(missing)[:12]}..."
            )

    @staticmethod
    def _ts_to_utc_naive(ldf: pl.LazyFrame) -> pl.LazyFrame:
        """Normaliza 'ts_recv' (datetime aware/naive o epoch s/ms/us/ns) a UTC naive."""
        schema = ldf.collect_schema()
        dtype = schema["ts_recv"]
        if isinstance(dtype, pl.Datetime):
            tz = dtype.time_zone
            if tz is not None:
                return ldf.with_columns(
                    pl.col("ts_recv").dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(pl.Datetime("ns")).alias("ts_recv")
                )
            return ldf.with_columns(pl.col("ts_recv").cast(pl.Datetime("ns")).alias("ts_recv"))
        # Epoch numérico: detectar unidad por magnitud.
        return ldf.with_columns(
            pl.when((pl.col("ts_recv").cast(pl.Float64).abs() < 1e12)).then(pl.col("ts_recv").cast(pl.Int64) * 1_000_000_000)
            .when((pl.col("ts_recv").cast(pl.Float64).abs() < 1e15)).then(pl.col("ts_recv").cast(pl.Int64) * 1_000_000)
            .when((pl.col("ts_recv").cast(pl.Float64).abs() < 1e18)).then(pl.col("ts_recv").cast(pl.Int64) * 1_000)
            .otherwise(pl.col("ts_recv").cast(pl.Int64))
            .cast(pl.Datetime("ns"))
            .alias("ts_recv")
        )

    # ------------------------------------------------------------------ OBI
    def _obi_exprs(self) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
        bid_vol = pl.sum_horizontal([pl.col(c) for c in BID_SZ[: self.levels]])
        ask_vol = pl.sum_horizontal([pl.col(c) for c in ASK_SZ[: self.levels]])
        total = bid_vol + ask_vol
        obi = (bid_vol - ask_vol) / pl.when(total != 0).then(total).otherwise(None)
        return bid_vol.alias("bid_vol_5"), ask_vol.alias("ask_vol_5"), obi.alias("obi")

    # ------------------------------------------------------------------ Main
    def process(self, path: Path, out: Path) -> pl.DataFrame:
        ldf = self._scan(path)
        self._validate_schema(ldf, path)
        ldf = self._ts_to_utc_naive(ldf)
        ldf = ldf.with_columns(
            pl.col("ts_recv").dt.replace_time_zone("UTC").dt.convert_time_zone(self.tz_et).alias("time_et")
        )
        ldf = ldf.with_columns(session_date_et(pl.col("time_et")))
        bid_vol, ask_vol, obi = self._obi_exprs()
        ldf = ldf.select(
            "ts_recv", "time_et", "session_date", "action", bid_vol, ask_vol, obi
        )
        # Ventana M5 anclada a ET (Polars trunca en el huso de la columna aware).
        ldf = ldf.with_columns(pl.col("time_et").dt.truncate(self.period).alias("m5_et"))
        ldf = ldf.with_columns(
            pl.col("m5_et").dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(pl.Datetime("ns")).alias("time_utc"),
            pl.col("m5_et").alias("time_et"),
        )
        agg = (
            ldf.group_by(["time_utc", "time_et", "session_date"])
            .agg(
                pl.col("obi").mean().alias("obi_mean"),
                pl.col("obi").max().alias("obi_max"),
                pl.col("obi").min().alias("obi_min"),
                pl.col("bid_vol_5").mean().alias("bid_vol_5_mean"),
                pl.col("ask_vol_5").mean().alias("ask_vol_5_mean"),
                pl.len().alias("n_ticks"),
            )
            .sort("time_utc")
            .collect(engine="streaming")
        )
        agg = agg.filter(pl.col("n_ticks") > 0)
        out.parent.mkdir(parents=True, exist_ok=True)
        agg.write_parquet(out, compression="zstd", statistics=True)
        return agg

    # ------------------------------------------------------------------ CLI
    @staticmethod
    def _certify(df: pl.DataFrame, out: Path) -> None:
        log.info("=" * 64)
        log.info("CERTIFICACIÓN DE INTEGRIDAD — L2 OBI M5")
        log.info("  Ventanas M5 : %d | Rango %s → %s",
                 df.height, df["time_utc"].min(), df["time_utc"].max())
        log.info("  Sesiones    : %d", df["session_date"].n_unique())
        log.info("  OBI mean    : %+.4f | min %+.4f | max %+.4f",
                 df["obi_mean"].mean(), df["obi_min"].min(), df["obi_max"].max())
        log.info("  OBI en [-1,1]: %d/%.0f (%.1f%%)",
                 df.filter(pl.col("obi_mean").is_between(-1.0, 1.0)).height,
                 df.height, 100 * df.filter(pl.col("obi_mean").is_between(-1.0, 1.0)).height / df.height)
        log.info("  Parquet     : %s (%.1f MB, zstd)", out, out.stat().st_size / 1e6)
        log.info("=" * 64)


def _selftest() -> int:
    """Valida la fórmula de OBI y la agregación M5 sin archivo externo."""
    import datetime as dtz

    def row(ts, bid_px, bid_sz, ask_px, ask_sz, action="Add"):
        base = {"ts_recv": ts, "action": action}
        bid_px = bid_px or []
        bid_sz = bid_sz or []
        ask_px = ask_px or []
        ask_sz = ask_sz or []
        for i in range(10):
            base[f"bid_px_{i:02d}"] = bid_px[i] if i < len(bid_px) else None
            base[f"bid_sz_{i:02d}"] = bid_sz[i] if i < len(bid_sz) else None
            base[f"ask_px_{i:02d}"] = ask_px[i] if i < len(ask_px) else None
            base[f"ask_sz_{i:02d}"] = ask_sz[i] if i < len(ask_sz) else None
        return base

    t0 = dtz.datetime(2024, 6, 18, 13, 30, 0, tzinfo=dt.timezone.utc)
    # Tick 1: bids 100@5x, asks 101@5x -> OBI = (25-25)/(25+25) = 0.0
    # Tick 2: bids 100@8x, asks 101@2x -> OBI = (40-10)/(40+10) = +0.6
    # Tick 3: sin book (todo None) -> OBI nulo (se descarta del promedio)
    df = pl.DataFrame(
        [
            row(t0, [100.0] * 5, [5] * 5, [101.0] * 5, [5] * 5),
            row(t0 + dtz.timedelta(minutes=2), [100.0] * 5, [8] * 5, [101.0] * 5, [2] * 5),
            row(t0 + dtz.timedelta(minutes=2, seconds=30), None, None, None, None),
        ]
    )
    ing = L2BookIngestor(levels=5, period="5m")
    bid_vol, ask_vol, obi = ing._obi_exprs()
    out = df.with_columns(bid_vol, ask_vol, obi)
    obis = out["obi"].to_list()
    # OBI esperado por tick: 0.0, +0.6, None.
    assert abs(obis[0] - 0.0) < 1e-9, f"OBI tick1 esperado 0.0, got {obis[0]}"
    assert abs(obis[1] - 0.6) < 1e-9, f"OBI tick2 esperado 0.6, got {obis[1]}"
    assert obis[2] is None, f"OBI tick3 (book vacío) esperado None, got {obis[2]}"
    # Probar la ruta completa de agregación con un parquet temporal.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "l2_sample.parquet"
        df.write_parquet(src, compression="zstd")
        res = ing.process(src, Path(tmp) / "out.parquet")
        assert res.height == 1, f"Esperada 1 ventana M5, got {res.height}"
        row_r = res.row(0)
        assert abs(row_r[3] - 0.3) < 1e-9, f"obi_mean esperado 0.3, got {row_r[3]}"
        assert abs(row_r[4] - 0.6) < 1e-9, f"obi_max esperado 0.6, got {row_r[4]}"
        assert abs(row_r[5] - 0.0) < 1e-9, f"obi_min esperado 0.0, got {row_r[5]}"
    print("[selftest] OK — OBI 5 niveles y agregación M5 ET verificados.")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Ingesta L2 MBP-10 → OBI M5 (Polars lazy).")
    p.add_argument("--input", default=None, help="Parquet o CSV MBP-10 (Databento).")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Parquet de salida OBI M5.")
    p.add_argument("--levels", type=int, default=DEFAULT_LEVELS, help="Niveles de book (1-10).")
    p.add_argument("--period", default=DEFAULT_PERIOD, help="Ventana de agregación (default '5m').")
    p.add_argument("--selftest", action="store_true", help="Valida la lógica offline y sale.")
    args = p.parse_args(argv)

    if args.selftest:
        return _selftest()

    if not args.input:
        log.error("Se requiere --input (Parquet/CSV MBP-10) o --selftest.")
        return 1

    ing = L2BookIngestor(levels=args.levels, period=args.period)
    try:
        df = ing.process(Path(args.input), Path(args.out))
        ing._certify(df, Path(args.out))
        return 0
    except Exception as exc:  # noqa: BLE001
        log.exception("Error en la ingesta L2: %s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    raise SystemExit(main())
