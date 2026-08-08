"""Ingesta institucional de microestructura de opciones Nasdaq-100 (Polygon.io).

Extrae la cadena de opciones de QQQ/NDX por día de negociación y calcula dos
vectores de microestructura de creadores de mercado (MM), alineados en
US/Eastern y con la misma fecha de sesión Globex del resto del pipeline:

  - net_gex (float): Gamma Exposure neta de los MM. Convención estándar:
    los MM son cortos de opciones; la contribución es negativa para calls
    (venden gamma en subidas) y positiva para puts (compran gamma en caídas).
    Se agrega sobre los strikes cercanos al spot (banda configurable) y sobre
    los vencimientos disponibles (horizonte opcional max_dte).

  - put_call_ratio_0dte (float): ratio Put/Call del volumen operado
    exclusivamente en contratos que vencen el mismo día (Zero Days to Expiry).

Autenticación: variable de entorno POLYGON_API_KEY cargada vía python-dotenv.
Rate limiting: pausas dinámicas entre requests (rpm), respeto de headers
X-RateLimit-* y retroceso exponencial ante HTTP 429/5xx.

Almacenamiento vectorizado: 'data/macro/options_daily.parquet' (Polars, zstd).
Incremental: las fechas ya presentes en el parquet no se vuelven a descargar.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import time
from pathlib import Path
from typing import Optional

import polars as pl
import requests

try:  # python-dotenv opcional pero recomendado
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from timezone_utils import SESSION_OFFSET_HOURS

log = logging.getLogger("options_ingest")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ENV = BASE_DIR / ".env"
DEFAULT_OUT = BASE_DIR / "data" / "macro" / "options_daily.parquet"
DEFAULT_RAW = BASE_DIR / "data" / "raw" / "nasdaq_real.parquet"

DEFAULT_UNDERLYING = "QQQ"     # ETF líquido del Nasdaq-100 (NDX también válido)
DEFAULT_RPM = 5.0              # requests/minuto (free tier Polygon = 5; ajustar con --rpm)
DEFAULT_BAND = 0.15            # ±15% alrededor del spot para GEX
DEFAULT_MAX_DTE: Optional[int] = None  # None = todos los vencimientos listados

SCHEMA = {
    "date": pl.Date,
    "net_gex": pl.Float64,
    "put_call_ratio_0dte": pl.Float64,
}


def _load_api_key() -> str:
    if load_dotenv is not None:
        load_dotenv(DEFAULT_ENV, override=False)
    key = os.environ.get("POLYGON_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "POLYGON_API_KEY no configurada. Agregala al archivo .env "
            "(POLYGON_API_KEY=... ) o al entorno del proceso."
        )
    return key


class PolygonClient:
    """Cliente HTTP con autenticación, pausas dinámicas y reintentos 429/5xx."""

    BASE_URL = "https://api.polygon.io"

    def __init__(self, api_key: str, rpm: float = DEFAULT_RPM, max_retries: int = 5) -> None:
        self.api_key = api_key
        self.min_interval = 60.0 / max(rpm, 0.1)
        self.max_retries = max(0, max_retries)
        self._last_request: float = 0.0

    def _pace(self) -> None:
        """Pausa mínima entre requests según rpm configurado."""
        now = time.monotonic()
        wait = self.min_interval - (now - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _refill_wait(self, resp: requests.Response) -> None:
        """Duerme el resto de la ventana si quedan pocas requests (X-RateLimit-*)."""
        remaining = resp.headers.get("X-RateLimit-Remaining")
        limit = resp.headers.get("X-RateLimit-Limit")
        if not remaining or not limit:
            return
        try:
            remaining, limit = int(remaining), int(limit)
        except (TypeError, ValueError):
            return
        if limit > 0 and remaining <= 1:
            sleep = max(0.0, 60.0 * (1.0 - remaining / limit))
            if sleep > 0:
                log.info("Ventana de rate limit casi agotada; pausa de %.0fs.", sleep)
                time.sleep(sleep)

    def get(self, url: str, params: Optional[dict] = None, retries: int = 0) -> dict:
        self._pace()
        resp = requests.get(
            url, params=params, headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=60,
        )
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After") or 0)
            backoff = retry_after or min(2 ** retries, 60)
            log.warning("HTTP 429 (rate limit); reintento en %.0fs...", backoff)
            time.sleep(backoff)
            return self._retry(url, params, retries)
        if resp.status_code in (500, 502, 503, 504):
            backoff = min(2 ** retries, 60)
            log.warning("HTTP %d; reintento en %.0fs...", resp.status_code, backoff)
            time.sleep(backoff)
            return self._retry(url, params, retries)
        if resp.status_code == 401:
            raise PermissionError("Clave POLYGON_API_KEY rechazada (HTTP 401).")
        if resp.status_code == 403:
            server = resp.json().get("message", "") if resp.headers.get("content-type", "").startswith("application/json") else ""
            raise PermissionError(
                f"Acceso denegado (HTTP 403). {server} ".strip() +
                "El plan actual no incluye datos de opciones; los snapshots de "
                "cadena (greeks/OI/volumen) exigen un plan de pago de Polygon. "
                "Revisá la suscripción o la clave configurada."
            )
        if resp.status_code != 200:
            resp.raise_for_status()
        self._refill_wait(resp)
        return resp.json()

    def _retry(self, url: str, params: Optional[dict], retries: int) -> dict:
        if retries >= self.max_retries:
            raise RuntimeError(
                f"Límite de reintentos ({self.max_retries}) agotado para {url}."
            )
        return self.get(url, params=params, retries=retries + 1)

    def chain(self, underlying: str, as_of: dt.date) -> tuple[Optional[float], list[dict]]:
        """Cadena completa de opciones para la fecha 'as_of' (ET) con paginación.

        Devuelve (spot, items) donde 'spot' es el precio del subyacente al cierre
        y 'items' son los contratos crudos devueltos por Polygon.
        """
        spot: Optional[float] = None
        items: list[dict] = []
        url = f"{self.BASE_URL}/v3/snapshot/options/{underlying}"
        params: Optional[dict] = {"as_of": as_of.isoformat(), "limit": 250}
        first = True
        while True:
            data = self.get(url, params=params)
            if first:
                underlying_asset = data.get("underlying_asset") or {}
                if underlying_asset.get("price"):
                    spot = float(underlying_asset["price"])
                first = False
            items.extend(data.get("results") or [])
            next_url = data.get("next_url")
            if not next_url:
                break
            url = next_url
            params = None
        return spot, items


class OptionsGexEngine:
    """Calcula net_gex y put_call_ratio_0dte desde una cadena de contratos."""

    @staticmethod
    def _parse_contract(item: dict) -> Optional[dict]:
        if not item.get("contract_type"):
            return None
        try:
            strike = float(item.get("strike_price") or 0.0)
        except (TypeError, ValueError):
            return None
        try:
            expiry = dt.date.fromisoformat(item.get("expiration_date"))
        except (TypeError, ValueError):
            return None
        greeks = item.get("greeks") or {}
        day = item.get("day") or {}
        return {
            "type": item.get("contract_type"),
            "strike": strike,
            "expiry": expiry,
            "oi": item.get("open_interest"),
            "gamma": greeks.get("gamma"),
            "volume": (day or {}).get("volume"),
        }

    @staticmethod
    def _contracts(items: list[dict]) -> list[dict]:
        return [c for c in (OptionsGexEngine._parse_contract(i) for i in items) if c]

    @staticmethod
    def net_gex(
        contracts: list[dict],
        spot: float,
        date: dt.date,
        strike_band: float = DEFAULT_BAND,
        max_dte: Optional[int] = DEFAULT_MAX_DTE,
    ) -> float:
        """Gamma Exposure neta de los MM (convención corta-de-opciones)."""
        gex = 0.0
        for c in contracts:
            gamma = c["gamma"]
            oi = c["oi"]
            if gamma is None or oi is None or oi <= 0 or gamma == 0:
                continue
            strike = c["strike"]
            if strike <= 0 or spot <= 0:
                continue
            if abs(strike - spot) / spot > strike_band:
                continue
            dte = (c["expiry"] - date).days
            if dte < 0:
                continue
            if max_dte is not None and dte > max_dte:
                continue
            notional = gamma * oi * 100.0 * spot
            gex += -notional if c["type"] == "call" else notional
        return gex

    @staticmethod
    def put_call_ratio_0dte(contracts: list[dict], date: dt.date) -> Optional[float]:
        """Ratio Put/Call del volumen exclusivo de contratos que vencen hoy (0DTE)."""
        v_call = v_put = 0.0
        for c in contracts:
            if c["expiry"] != date:
                continue
            volume = float(c["volume"] or 0)
            if c["type"] == "call":
                v_call += volume
            else:
                v_put += volume
        if v_call <= 0:
            return None
        return v_put / v_call


class OptionsIngest:
    """Orquestador: ventana alineada a 'nasdaq_real.parquet', descarga incremental."""

    def __init__(
        self,
        underlying: str = DEFAULT_UNDERLYING,
        out_path: Path = DEFAULT_OUT,
        raw_path: Path = DEFAULT_RAW,
        rpm: float = DEFAULT_RPM,
        strike_band: float = DEFAULT_BAND,
        max_dte: Optional[int] = DEFAULT_MAX_DTE,
        start: Optional[dt.date] = None,
        end: Optional[dt.date] = None,
    ) -> None:
        self.underlying = underlying
        self.out_path = Path(out_path)
        self.raw_path = Path(raw_path)
        self.strike_band = strike_band
        self.max_dte = max_dte
        self.start = start
        self.end = end
        self.client = PolygonClient(_load_api_key(), rpm=rpm)
        self.engine = OptionsGexEngine()

    def _window(self) -> tuple[dt.date, dt.date]:
        """Ventana derivada del rango real de 'nasdaq_real.parquet' (US/Eastern)."""
        if self.start is not None and self.end is not None:
            return self.start, self.end
        try:
            raw = pl.read_parquet(self.raw_path)
            et = raw["time"].dt.convert_time_zone("US/Eastern").dt.date()
            start, end = et.min(), et.max()
            log.info("Ventana alineada a nasdaq_real.parquet: %s → %s.", start, end)
            return start, end
        except Exception as exc:  # noqa: BLE001
            end = dt.date.today()
            start = end - dt.timedelta(days=517)
            log.warning("Sin raw disponible (%s); ventana por defecto %s → %s.", exc, start, end)
            return start, end

    def _trading_dates(self) -> list[dt.date]:
        """Días de negociación reales = fechas de sesión Globex del raw.

        Se aplica la invariante del pipeline: session_date = (time_et + 6h).date().
        Así las velas Globex del domingo (que pertenecen a la sesión del lunes)
        no generan consultas a Polygon en días no hábiles.
        """
        start, end = self._window()
        try:
            raw = pl.read_parquet(self.raw_path)
            et = raw["time"].dt.convert_time_zone("US/Eastern")
            dates = (
                (et + pl.duration(hours=SESSION_OFFSET_HOURS)).dt.date()
                .unique().sort().to_list()
            )
        except Exception:  # noqa: BLE001
            dates = []
            d = start
            while d <= end:
                if d.weekday() < 5:
                    dates.append(d)
                d += dt.timedelta(days=1)
        return [d for d in dates if start <= d <= end]

    def _load_existing(self) -> tuple[Optional[pl.DataFrame], set[dt.date]]:
        if not self.out_path.exists():
            return None, set()
        df = pl.read_parquet(self.out_path)
        return df, set(df["date"].to_list())

    def _fetch_day(self, date: dt.date) -> Optional[dict]:
        spot, items = self.client.chain(self.underlying, date)
        contracts = self.engine._contracts(items)
        if not contracts or spot is None or spot <= 0:
            return None
        net_gex = self.engine.net_gex(contracts, spot, date, self.strike_band, self.max_dte)
        pcr = self.engine.put_call_ratio_0dte(contracts, date)
        return {"date": date, "net_gex": net_gex, "put_call_ratio_0dte": pcr}

    def run(self, limit_days: Optional[int] = None) -> pl.DataFrame:
        existing_df, existing = self._load_existing()
        dates = self._trading_dates()
        pending = [d for d in dates if d not in existing]
        if limit_days is not None:
            pending = pending[:limit_days]

        log.info(
            "Subyacente=%s | ventana %s→%s | %d días | pendientes=%d | caché=%d.",
            self.underlying, self.start or dates[0], self.end or dates[-1],
            len(dates), len(pending), len(dates) - len(pending),
        )
        if not pending:
            log.info("Sin fechas pendientes; parquet al día.")
            return existing_df if existing_df is not None else pl.DataFrame(schema=SCHEMA)

        rows: list[dict] = []
        for date in pending:
            row = self._fetch_day(date)
            if row is None:
                log.info("Sin cadena de opciones para %s (feriado/hueco); se omite.", date)
                continue
            rows.append(row)
            log.info(
                "%s | net_gex=%+.3e | pcr_0dte=%s | %s",
                date, row["net_gex"],
                "None" if row["put_call_ratio_0dte"] is None else f"{row['put_call_ratio_0dte']:.3f}",
                self.underlying,
            )

        if not rows and existing_df is None:
            raise RuntimeError(
                "No se obtuvo ninguna fecha válida. Revisá clave, plan y rango."
            )

        new_df = pl.DataFrame(rows, schema=SCHEMA)
        df = pl.concat([existing_df, new_df], how="vertical") if existing_df is not None else new_df
        df = df.unique(subset=["date"]).sort("date")
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(self.out_path, compression="zstd", statistics=True)
        log.info(
            "Parquet guardado: %s (%.2f MB, %d filas).",
            self.out_path, self.out_path.stat().st_size / 1e6, df.height,
        )
        return df


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Ingesta de microestructura de opciones (Polygon).")
    parser.add_argument("--underlying", default=DEFAULT_UNDERLYING,
                        help="Subyacente del Nasdaq-100: QQQ (default) o NDX.")
    parser.add_argument("--start", default=None, help="Fecha inicial YYYY-MM-DD (default: raw).")
    parser.add_argument("--end", default=None, help="Fecha final YYYY-MM-DD (default: raw).")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Ruta del parquet de salida.")
    parser.add_argument("--raw", default=str(DEFAULT_RAW), help="Ruta del raw para la ventana.")
    parser.add_argument("--rpm", type=float, default=DEFAULT_RPM,
                        help="Requests por minuto (free tier Polygon = 5).")
    parser.add_argument("--band", type=float, default=DEFAULT_BAND,
                        help="Banda de strikes alrededor del spot para GEX (fracción).")
    parser.add_argument("--max-dte", type=int, default=None,
                        help="Horizonte máximo de vencimiento para GEX (días).")
    parser.add_argument("--limit-days", type=int, default=None,
                        help="Probar solo las N primeras fechas pendientes.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo listar fechas pendientes y estimar requests.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    )

    start = dt.date.fromisoformat(args.start) if args.start else None
    end = dt.date.fromisoformat(args.end) if args.end else None
    ingest = OptionsIngest(
        underlying=args.underlying,
        out_path=Path(args.out),
        raw_path=Path(args.raw),
        rpm=args.rpm,
        strike_band=args.band,
        max_dte=args.max_dte,
        start=start,
        end=end,
    )

    if args.dry_run:
        dates = ingest._trading_dates()
        _, existing = ingest._load_existing()
        pending = [d for d in dates if d not in existing]
        log.info("DRY-RUN: %d fechas en ventana, %d pendientes (est. ~3 páginas/request por día).",
                 len(dates), len(pending))
        log.info("Requests estimados: ~%d (sin contar reintentos 429/5xx).", len(pending) * 3)
        for d in pending[:20]:
            log.info("  pendiente: %s", d)
        return 0

    ingest.run(limit_days=args.limit_days)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
