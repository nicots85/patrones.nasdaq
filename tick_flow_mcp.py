"""Extensión del Order Flow M5 de USTEC vía MCP de MetaTrader 5.

Replica la lógica de tick_flow_ingest.py (Tick Rule sobre Mid, agregación M5 en
US/Eastern, CVD por sesión Globex) pero leyendo los ticks del servidor MCP en
lugar del paquete 'MetaTrader5'. El objetivo es cubrir el tramo histórico que el
paquete MT5 no pudo (broker limita copy_ticks_range a ~17 meses) usando el
historial profundo que el MCP sí sirve desde 2011.

La capa MCP entrega SOLO bid/ask (sin volumen ni flags), así que la
clasificación es siempre Tick Rule (modo 'tick_rule'), idéntica a la del
orderflow existente. Al final se concatena con el parquet previo y se
deduplica por time_utc (ns) para conservar la continuidad.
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

from timezone_utils import ensure_time_et, session_date_et

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "data" / "raw" / "nasdaq_orderflow_m5.parquet"
DEFAULT_START = dt.date(2024, 6, 18)  # inicio real del M5 del raw extendido

MCP_URL = "http://127.0.0.1:22346/mcp"
MCP_TOKEN = os.environ.get("MCP_TOKEN", "Q8i3Ps1EmYciDG5I5geOaqiLMZYonLbnxG7dDkqgaJ")
MCP_PERIOD = "M5"
TICKS_LIMIT = 100_000
TICKS_HARD_CAP = 100_000  # el servidor MCP trunca a 100k por llamada
PAGE_HOURS = 2            # ~20k ticks/hora -> 2h < 100k límite duro en horas pico
OVERLAP = dt.timedelta(minutes=5)


class MT5TicksMCP:
    """Cliente JSON-RPC del MCP MT5 para ticks bid/ask históricos."""

    def __init__(self, symbol: str, base_url: str = MCP_URL, token: str = MCP_TOKEN) -> None:
        self.symbol = symbol
        self.base_url = base_url
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        self._session_id: Optional[str] = None

    def _post(self, payload: dict) -> Optional[dict]:
        last_err: Optional[Exception] = None
        for attempt in range(8):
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
            except Exception as exc:  # noqa: BLE001 - el terminal resetea conexiones
                last_err = exc
                import time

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

    @staticmethod
    def _parse_ms(s: str) -> dt.datetime:
        return dt.datetime.strptime(s, "%Y.%m.%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc)

    def fetch_ticks(self, start: dt.datetime, end: dt.datetime) -> list[dict]:
        """Página el rango [start, end) avanzando por ventanas fijas.

        El servidor MCP devuelve los ticks dentro de [datetime_from, datetime_to]
        (con un pequeño exceso de ticks que caen justo antes de datetime_from en
        el límite). Por eso aquí NO se avanza con el último tick (que podía
        quedar por detrás de datetime_from y provocar un bucle infinito): se
        avanza con el FIN de la ventana (datetime_to), con 1s de solape hacia
        atrás y dedup por (ts, bid, ask) para no perder ni duplicar nada.
        """
        acc: dict[tuple, dict] = {}
        step = dt.timedelta(hours=PAGE_HOURS)
        overlap = dt.timedelta(seconds=1)
        win_start = start
        guard = 0
        max_calls = 5000
        while win_start < end and guard < max_calls:
            guard += 1
            win_end = min(win_start + step, end)
            lo = max(start, win_start - overlap)
            s = lo.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            e = win_end.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            res = self.invoke(
                "get_chart_ticks_history",
                {
                    "symbol": self.symbol,
                    "datetime_from": s,
                    "datetime_to": e,
                    "limit": TICKS_LIMIT,
                },
            )
            hist = res.get("history", []) if isinstance(res, dict) else []
            n = len(hist)
            if n >= TICKS_HARD_CAP:
                # La ventana excede 100k ticks: reducir a la mitad para no
                # perder tramos (raro con ventanas de 2h; solo en horas pico).
                step = dt.timedelta(minutes=30)
                win_end = min(win_start + step, end)
                continue
            if n:
                for t in hist:
                    ts = self._parse_ms(t["time_ms"])
                    acc[(ts, float(t["bid"]), float(t["ask"]))] = {"time_ms": ts, "bid": float(t["bid"]), "ask": float(t["ask"])}
            if n == 0:
                # Sin ticks en la ventana: seguir avanzando.
                pass
            win_start = win_end
        if guard >= max_calls:
            raise RuntimeError(
                f"fetch_ticks excedió {max_calls} llamadas para {start} → {end}. "
                "Posible bucle de paginación; abortando."
            )
        return list(acc.values())


# --------------------------------------------------------------------------
# Replica exacta del clasificador Tick Rule de tick_flow_ingest.py
# --------------------------------------------------------------------------
def _classify_tick_rule(df: pl.DataFrame) -> pl.DataFrame:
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


def _aggregate_m5(df: pl.DataFrame) -> pl.DataFrame:
    df = _classify_tick_rule(df)
    df = df.with_columns(pl.col("time_et").dt.truncate("5m").alias("m5_et"))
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
    return bars.with_columns(
        pl.col("delta_vol").cum_sum().over("session_date").alias("cvd")
    )


def ingest_mcp(symbol: str, start: dt.date, end: dt.date) -> pl.DataFrame:
    """Descarga ticks MCP en sub-tramos diarios y agrega a M5 con CVD de sesión."""
    client = MT5TicksMCP(symbol)
    all_frames: list[pl.DataFrame] = []
    cursor = start
    while cursor < end:
        nxt = min(cursor + dt.timedelta(days=7), end)
        a = dt.datetime.combine(cursor, dt.time(), tzinfo=dt.timezone.utc)
        b = dt.datetime.combine(nxt, dt.time(), tzinfo=dt.timezone.utc)
        ticks = client.fetch_ticks(a, b)
        if ticks:
            df = pl.DataFrame(ticks).rename({"time_ms": "time_utc"})
            df = df.with_columns(
                pl.col("time_utc").dt.cast_time_unit("ns").dt.replace_time_zone("UTC").dt.convert_time_zone("US/Eastern").alias("time_et")
            )
            df = df.with_columns(session_date_et(pl.col("time_et")))
            df = df.sort("time_utc")
            bars = _aggregate_m5(df)
            all_frames.append(bars)
            print(f"  {cursor} → {nxt}: {len(ticks):,} ticks -> {bars.height} barras M5", flush=True)
        cursor = nxt
    if not all_frames:
        raise RuntimeError("Sin ticks MCP para el rango indicado.")
    return (
        pl.concat(all_frames)
        .unique(subset=["time_utc"])
        .sort("time_utc")
    )


def ingest_mcp_resumable(symbol: str, start: dt.date, end: dt.date, out: Path,
                         days_per_call: int = 7) -> pl.DataFrame:
    """Versión resumible: persiste por sub-tramo y solo re-descarga lo que falta.

    Si 'out' existe, se salta todo lo ya cubierto (time_utc <= último persistido
    + margen) y se concatena el tramo nuevo al final. Crash-safe: cada sub-tramo
    se persiste de inmediato, así un corte de red no pierde trabajo.
    """
    client = MT5TicksMCP(symbol)
    acc: list[pl.DataFrame] = []
    prev = None
    if out.exists():
        prev = pl.read_parquet(out)
        acc.append(prev)
        print(f"  Resumen: {prev.height:,} barras M5 ya persistidas "
              f"({prev['time_utc'].min()} → {prev['time_utc'].max()})", flush=True)

    cursor = start
    while cursor < end:
        nxt = min(cursor + dt.timedelta(days=days_per_call), end)
        a = dt.datetime.combine(cursor, dt.time(), tzinfo=dt.timezone.utc)
        b = dt.datetime.combine(nxt, dt.time(), tzinfo=dt.timezone.utc)
        # Saltar solo si el tramo entero ya está cubierto por datos previos:
        #   a >= pmax => el tramo arranca después del último dato persistido.
        # (El caso "antes de pmin" SIEMPRE se descarga: es un prepend histórico.)
        if prev is not None:
            pmax = prev["time_utc"].max()
            if a.replace(tzinfo=None) >= pmax:
                print(f"  {cursor} → {nxt}: ya cubierto, salto.", flush=True)
                cursor = nxt
                continue
        ticks = client.fetch_ticks(a, b)
        if ticks:
            df = pl.DataFrame(ticks).rename({"time_ms": "time_utc"})
            df = df.with_columns(
                pl.col("time_utc").dt.cast_time_unit("ns").dt.replace_time_zone("UTC").dt.convert_time_zone("US/Eastern").alias("time_et")
            )
            df = df.with_columns(session_date_et(pl.col("time_et")))
            df = df.sort("time_utc")
            bars = _aggregate_m5(df)
            acc.append(bars)
            combined = pl.concat(acc).unique(subset=["time_utc"]).sort("time_utc")
            out.parent.mkdir(parents=True, exist_ok=True)
            combined.write_parquet(out, compression="zstd", statistics=True)
            print(f"  {cursor} → {nxt}: {len(ticks):,} ticks -> {bars.height} barras M5 | total {combined.height:,}", flush=True)
        else:
            print(f"  {cursor} → {nxt}: sin ticks.", flush=True)
        cursor = nxt
    return pl.concat(acc).unique(subset=["time_utc"]).sort("time_utc")


def merge_with_existing(new: pl.DataFrame, out: Path, backup: Path) -> pl.DataFrame:
    """Concatena el nuevo tramo con el orderflow previo, deduplica y persiste."""
    if out.exists():
        if not backup.exists():
            out.replace(backup)
            print(f"Respaldo orderflow previo → {backup}")
        existing = pl.read_parquet(out)
        combined = pl.concat([existing, new]).unique(subset=["time_utc"]).sort("time_utc")
    else:
        combined = new
    combined.write_parquet(out, compression="zstd", statistics=True)
    return combined


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Order Flow M5 histórico vía MCP (Tick Rule).")
    p.add_argument("--symbol", default="USTEC")
    p.add_argument("--start", type=lambda s: dt.date.fromisoformat(s), default=DEFAULT_START)
    p.add_argument("--end", type=lambda s: dt.date.fromisoformat(s), default=None)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--no-backup", action="store_true")
    args = p.parse_args(argv)

    end = args.end or dt.date.today()
    out = Path(args.out)
    backup = out.with_name(out.stem + "_pre_mcp.parquet")

    combined = ingest_mcp_resumable(args.symbol, args.start, end, out)
    print("=" * 62)
    print(f"  Order Flow M5 final: {combined.height:,} barras")
    print(f"  Rango: {combined['time_utc'].min()} → {combined['time_utc'].max()}")
    print(f"  Sesiones: {combined['session_date'].n_unique()} | Delta total {combined['delta_vol'].sum():+.0f}")
    print("=" * 62)
    return 0


def _persist(df: pl.DataFrame, out: Path) -> pl.DataFrame:
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out, compression="zstd", statistics=True)
    return df


if __name__ == "__main__":
    raise SystemExit(main())
