"""Extracción de historia profunda M5 de USTEC vía servidor MCP de MetaTrader 5.

Reemplaza la dependencia del paquete 'MetaTrader5' por llamadas HTTP al MCP
(JSON-RPC sobre streamable HTTP) expuesto por la terminal MT5. Produce el
mismo esquema canónico que extract_deep_history.py:

    time (US/Eastern) | open | high | low | close | tick_volume

Los timestamps que devuelve el MCP están en UTC; se convierten a US/Eastern
con la misma semántica que el extractor original (sin cambiar offsets DST).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import urllib.request
from pathlib import Path
from typing import Optional

import polars as pl

BASE_DIR = Path(__file__).resolve().parent
DEST = BASE_DIR / "data" / "raw" / "nasdaq_real.parquet"
BACKUP = BASE_DIR / "data" / "raw" / "nasdaq_real_pre_mcp.parquet"
DEFAULT_START = dt.date(2023, 1, 1)
CHUNK_DAYS = 30
MIN_RECORDS = 15_000

MCP_URL = "http://127.0.0.1:22346/mcp"
MCP_TOKEN = os.environ.get("MCP_TOKEN", "Q8i3Ps1EmYciDG5I5geOaqiLMZYonLbnxG7dDkqgaJ")
MCP_PERIOD = "M5"

CANONICAL = ("time", "open", "high", "low", "close", "tick_volume")


class MT5MCPExtractor:
    """Cliente JSON-RPC del MCP MT5 + extracción M5 en tramos + esquema canónico."""

    def __init__(self, symbol: str, base_url: str = MCP_URL, token: str = MCP_TOKEN) -> None:
        self.symbol = symbol
        self.base_url = base_url
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        self._session_id: Optional[str] = None

    # ------------------------------------------------------------------ JSON-RPC
    def _post(self, payload: dict) -> Optional[dict]:
        last_err: Optional[Exception] = None
        for attempt in range(6):
            try:
                data = json.dumps(payload).encode()
                req = urllib.request.Request(
                    self.base_url, data=data, headers=self.headers, method="POST"
                )
                with urllib.request.urlopen(req, timeout=900) as resp:
                    sid = resp.headers.get("Mcp-Session-Id")
                    if sid:
                        self._session_id = sid
                        self.headers["Mcp-Session-Id"] = sid
                    raw = resp.read().decode().strip()
                    return json.loads(raw) if raw else None
            except Exception as exc:  # noqa: BLE001 - red resiliente al terminal ocupado
                last_err = exc
                import time

                print(f"    (reintento {attempt + 1}/6 tras {exc.__class__.__name__})", flush=True)
                time.sleep(8)
        raise RuntimeError(f"MCP sin respuesta tras reintentos: {last_err}")

    def _initialize(self) -> None:
        self._post(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "opencode", "version": "1.0"},
                },
            }
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def invoke(self, name: str, arguments: dict) -> dict:
        self._initialize()
        resp = self._post(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        if resp is None:
            raise RuntimeError(f"MCP sin respuesta para {name}.")
        if "error" in resp:
            raise RuntimeError(f"MCP error en {name}: {resp['error']}")
        res = resp["result"]
        sc = res.get("structuredContent")
        if sc is not None:
            return sc
        text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        try:
            return json.loads(text)
        except Exception:
            raise RuntimeError(f"MCP {name}: contenido no JSON.\n{text[:500]}")

    # ------------------------------------------------------------------ Datos
    @staticmethod
    def _parse_mcp_time(s: str) -> dt.datetime:
        return dt.datetime.strptime(s, "%Y.%m.%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)

    def fetch_range(self, start: dt.datetime, end: dt.datetime) -> Optional[pl.DataFrame]:
        """Un tramo M5 [start, end) en UTC desde el MCP."""
        start_s = start.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_s = end.strftime("%Y-%m-%dT%H:%M:%SZ")
        res = self.invoke(
            "get_chart_history",
            {
                "symbol": self.symbol,
                "period": MCP_PERIOD,
                "datetime_from": start_s,
                "datetime_to": end_s,
                "limit": 200_000,
            },
        )
        hist = res.get("history", [])
        if not hist:
            return None
        rows = []
        for h in hist:
            rows.append(
                {
                    "time_utc": self._parse_mcp_time(h["time"]),
                    "open": float(h["open"]),
                    "high": float(h["high"]),
                    "low": float(h["low"]),
                    "close": float(h["close"]),
                    "tick_volume": int(h.get("tick_volume", 0)),
                }
            )
        df = pl.DataFrame(rows).sort("time_utc")
        # Conservar únicamente velas dentro del tramo pedido (el MCP puede devolver límites).
        df = df.filter(pl.col("time_utc") >= start, pl.col("time_utc") < end)
        return df

    def extract(self, start: dt.date, end: dt.date) -> pl.DataFrame:
        chunks: list[pl.DataFrame] = []
        cursor = dt.datetime.combine(start, dt.time.min, tzinfo=dt.timezone.utc)
        end_dt = dt.datetime.combine(end, dt.time.min, tzinfo=dt.timezone.utc)
        while cursor < end_dt:
            nxt = min(cursor + dt.timedelta(days=CHUNK_DAYS), end_dt)
            frame = self.fetch_range(cursor, nxt)
            if frame is not None:
                chunks.append(frame)
                print(f"  Tramo {cursor.date()} → {nxt.date()}: {frame.height} velas M5", flush=True)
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
        return df.select(
            pl.col("time_utc")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("US/Eastern")
            .dt.cast_time_unit("ns")
            .alias("time"),
            "open", "high", "low", "close", "tick_volume",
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


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Extracción de historia profunda M5 vía MCP MT5.")
    parser.add_argument("--symbol", default="USTEC")
    parser.add_argument("--start", default=DEFAULT_START.isoformat(), help="Inicio YYYY-MM-DD.")
    parser.add_argument("--dest", default=str(DEST))
    parser.add_argument("--backup", default=str(BACKUP), help="Ruta de respaldo del raw previo.")
    parser.add_argument("--no-backup", action="store_true", help="No crear respaldo previo.")
    args = parser.parse_args(argv)

    start = dt.date.fromisoformat(args.start)
    end = dt.datetime.now(dt.UTC).date()

    dest = Path(args.dest)
    if dest.exists() and not args.no_backup:
        backup = Path(args.backup)
        backup.parent.mkdir(parents=True, exist_ok=True)
        dest.replace(backup)
        print(f"Respaldo del raw previo → {backup}")

    extractor = MT5MCPExtractor(args.symbol)
    try:
        raw = extractor.extract(start, end)
        canonical = extractor.to_canonical(raw)
        extractor.validate_density(canonical)
        extractor.save(canonical, dest)
        print("=" * 62)
        print(f"  ESQUEMA CANÓNICO: {canonical.width} columnas: {list(canonical.columns)}")
        print(f"  Velas M5 extraídas: {canonical.height:,}")
        print(f"  Rango: {canonical['time'].min()} → {canonical['time'].max()}")
        print(f"  Cobertura: {(canonical['time'].max() - canonical['time'].min()).days} días")
        print(f"  Destino: {dest}")
        print("=" * 62)
        return 0
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
