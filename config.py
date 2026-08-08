"""Configuración central del pipeline de ingesta cuantitativa."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


@dataclass
class Config:
    symbol_candidates: list[str] = field(
        default_factory=lambda: ["US100", "USTEC", "US100.cash"]
    )
    timeframe: str = "M1"
    years: int = 2
    mt5_chunk_days: int = 30

    macro_symbols: list[str] = field(
        default_factory=lambda: [
            "^VIX",
            "DX-Y.NYB",
            "JPY=X",
            "^GSPC",
            "^N225",
            "^KS11",
        ]
    )
    eu_indexes: list[str] = field(default_factory=lambda: ["^STOXX50E"])
    macro_buffer_days: int = 15

    tz_et: str = "US/Eastern"
    tz_art: str = "America/Argentina/Buenos_Aires"
    tz_utc: str = "UTC"

    data_dir: Path = DATA_DIR
    macro_parquet: Path = DATA_DIR / "macro" / "macro_daily.parquet"
    fused_parquet: Path = DATA_DIR / "fused" / "nasdaq_m1_macro_fused.parquet"
    raw_parquet: Path = DATA_DIR / "raw" / "nasdaq_real.parquet"
    orderflow_parquet: Path = DATA_DIR / "raw" / "nasdaq_orderflow_m5.parquet"
    gex_parquet: Path = DATA_DIR / "macro" / "squeezemetrics_daily.parquet"
    min_months: int = 17
