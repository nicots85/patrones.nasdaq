"""Sentinel en vivo 24/5: monitoreo de sesión y generación de señales intra-día.

Al abrir el RTH de NY (09:30 US/Eastern, convertido dinámicamente a ART según
DST) de cada sesión:
    1. Descarga de la terminal local de MetaTrader 5 las velas de Asia, Europa
       y Pre-Market de la sesión en curso.
    2. Recalcula los tokens del día (Z-Score de retorno, Z-Score de amplitud y
       KER) con la MISMA lógica de 'regime_encoder.py' (baseline 60 sesiones).
    3. Busca confluencia 100% contra las certezas validadas por el OOS.
    4. Ante match: genera la TRIPLE BARRERA (entrada = Open de la vela RTH,
       stop estructural por Z/ATR — sin breakeven ni trailing —, take profit
       asimétrico y expiración vertical en minutos).
    5. File-drop seguro en 'MQL5/Files/orden_ejecucion.json' de la terminal.
    6. Log de cada evento y suspensión hasta la siguiente sesión.
"""

# ===============================================================================
# INVARIANTES CRÍTICAS DE COHERENCIA ESTADÍSTICA Y AMBIGÜEDAD HORARIA (PRODUCCIÓN)
# ===============================================================================
#
# 1. COHERENCIA DEL BASELINE DE SESIONES COMPLETAS:
#    - El cálculo del Z-Score en vivo HOY debe ser semánticamente idéntico al In-Sample.
#    - REGLA DE ORO: Se prohíbe calcular ventanas móviles ('rolling') sobre filas
#      crudas de la serie temporal. El baseline de 60 días debe construirse EXCLUSIVAMENTE
#      filtrando y haciendo 'drop' de sesiones parciales o incompletas (ej. días donde
#      solo abrió Asia pero falló Europa/Pre por desconexión o feriados).
#    - El Z-Score entrante se contrasta contra una distribución limpia de N=60 bloques
#      previos cerrados y completos.
#
# 2. ANCLAJE Y FRONTERA DE SESIÓN BURSÁTIL (US/EASTERN):
#    - La frontera diaria no responde al día calendario, sino al ciclo CME Globex.
#    - Fórmula de Anclaje Obligatoria: session = (time_et + 6h).date()
#    - Consecuencia: Una vela registrada a las 18:00 ET del lunes pertenece
#      matemáticamente a la sesión del martes (bloque Asia). Todo vector generado
#      en 'build_tokens' debe inyectar la fecha de sesión calculada bajo esta
#      métrica para evitar la contaminación cruzada de métricas entre días
#      operativos. Los bloques se fragmentan por hora ET: ASIA 18:00-02:00,
#      EUR 02:00-08:00, PRE 08:00-09:30, RTH 09:30-16:00, CIERRE 16:00-18:00
#      (descartado, mantenimiento CME).
#
# 3. REUTILIZACIÓN ESTRICTA DE ENGINES (CERO RE-IMPLEMENTACIÓN):
#    - Queda terminantemente prohibido duplicar o re-escribir las funciones de
#      discretización de tokens (pl.cut, límites de bins, ddof del rolling) en este módulo.
#    - 'live_sentinel.py' DEBE importar y ejecutar las clases nativas 'ModelA', 'ModelB'
#      y 'ModelC' directamente desde 'regime_encoder.py'. Esto garantiza consistencia
#      absoluta en las convenciones de intervalos (derecha-cerrada) y previene la
#      divergencia por actualizaciones de la API de Polars.
#
# 4. PROTOCOLO DE TRANSMISIÓN ATÓMICA DE RIESGO (FILE-DROP):
#    - La comunicación con la terminal MetaTrader 5 se realiza mediante File-Drop.
#    - Ruta Dinámica Obligatoria: mt5.terminal_info().data_path + '/MQL5/Files/'
#    - Escritura Atómica: Para evitar que el Expert Advisor en MQL5 lea un JSON incompleto
#      durante el proceso de I/O de Windows, la señal se escribe primero como
#      'orden_ejecucion.json.tmp' y se renombra instantáneamente usando 'os.replace()'.
#
# 5. MANEJO DE LA API NATIVA EN ENTORNO RESIDENTE (WINDOWS):
#    - Todo llamado a 'symbol_info()' o extracción de ticks exige la inicialización activa
#      previa mediante 'mt5.initialize()'.
#    - El scheduler resident 24/5 debe calcular el próximo RTH basándose de forma dinámica
#      en la zona 'US/Eastern' para absorber los cambios de DST de EE. UU. y aplicar un
#      bloqueo de ejecución (sleep fragmentado) no bloqueante para interrupciones del sistema.
# ===============================================================================

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import logging
import re
import time
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

log = logging.getLogger("live_sentinel")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CATALOG = BASE_DIR / "data" / "reports" / "final_edge_catalog.json"
DEFAULT_FUSED = BASE_DIR / "data" / "fused" / "nasdaq_m1_macro_fused.parquet"
DEFAULT_LOGS = BASE_DIR / "data" / "logs" / "sentinel.log"
SIGNAL_FILENAME = "orden_ejecucion.json"

TZ_ET = ZoneInfo("US/Eastern")
TZ_ART = ZoneInfo("America/Argentina/Buenos_Aires")
TZ_UTC = ZoneInfo("UTC")
BLOCKS = ("asia", "eur", "pre")
BASELINE_WINDOW = 60
SYMBOL_CANDIDATES = ("US100", "USTEC", "US100.cash")

import MetaTrader5 as mt5
from regime_encoder import ModelA, ModelB, ModelC, SessionFragmenter
from timezone_utils import add_tz_columns, fragment_et

# V7.1: expiración vertical en SESSION_END = cierre del RTH (16:00 ET).
RTH_OPEN_MINUTES = 9 * 60 + 30   # 09:30 ET
RTH_CLOSE_MINUTES = 16 * 60      # 16:00 ET


class RuleCatalog:
    """Carga las certezas OOS desde JSON o desde el reporte Markdown."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.rules: list[dict] = self._load()

    def _load(self) -> list[dict]:
        if self.path.suffix.lower() == ".json":
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return payload.get("reglas_certezas", [])
        if self.path.suffix.lower() in (".md", ".markdown"):
            return self._parse_markdown(self.path.read_text(encoding="utf-8"))
        raise ValueError(f"Formato de catálogo no soportado: {self.path}")

    @staticmethod
    def _parse_markdown(text: str) -> list[dict]:
        rules: list[dict] = []
        for block in re.split(r"\n### ", text)[1:]:
            header, _, body = block.partition("\n")
            m = re.match(r"\d+\.\s+(\S+)\s+—\s+Modelo\s+(\S+)", header.strip())
            if not m:
                continue
            ant = re.search(r"Antecedente:\*\*\s*(\[.*?\])", body)
            cons = re.search(r"Consecuente:\*\*\s*(\[.*?\])", body)
            tb = re.search(
                r"Triple barrera:\*\*\s*Stop\s+([+-]?[\d.]+)%\s*\|\s*TP\s+([+-]?[\d.]+)%\s*\|\s*Vertical\s+([\d.]+)\s*min",
                body,
            )
            if not (ant and cons and tb):
                continue
            try:
                antecedentes = ast.literal_eval(ant.group(1))
                consecuente = ast.literal_eval(cons.group(1))
            except (ValueError, SyntaxError):
                continue
            rules.append({
                "rule_id": m.group(1),
                "modelo": m.group(2).lower(),
                "antecedente_secuencia": antecedentes,
                "consecuente": consecuente,
                "triple_barrera": {
                    "stop_loss_ret": float(tb.group(1)) / 100.0,
                    "take_profit_ret": float(tb.group(2)) / 100.0,
                    "barrera_vertical_min": float(tb.group(3)),
                },
            })
        return rules


def _mt5_frame(rec) -> pl.DataFrame:
    cols = ["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
    df = pl.DataFrame({c: rec[c] for c in cols})
    df = df.with_columns(
        pl.from_epoch(pl.col("time").cast(pl.Int64), time_unit="s").cast(pl.Datetime("ns")).alias("time_utc")
    )
    return add_tz_columns(
        df.select("time_utc", "open", "high", "low", "close", "tick_volume", "spread", "real_volume")
    )


class MT5MarketData:
    """Conexión a la terminal local y descarga de la sesión en curso."""

    def __init__(self, symbol: Optional[str] = None) -> None:
        if not mt5.initialize():
            raise RuntimeError("No se pudo inicializar la terminal MT5. ¿Está abierta?")
        self.symbol = symbol or self._detect_symbol()
        if self.symbol is None:
            raise RuntimeError(f"Ningún símbolo Nasdaq-100 ({SYMBOL_CANDIDATES}) en la terminal.")
        mt5.symbol_select(self.symbol, True)

    def _detect_symbol(self) -> Optional[str]:
        for sym in SYMBOL_CANDIDATES:
            if mt5.symbol_info(sym) is not None:
                return sym
        return None

    @property
    def data_path(self) -> Path:
        info = mt5.terminal_info()
        return Path(info.data_path) if info is not None else BASE_DIR / "data"

    def session_bars(self, session_date: dt.date) -> pl.DataFrame:
        """Velas de la sesión completa (Asia->RTH) con bloque y session_date."""
        start_et = dt.datetime.combine(
            session_date - dt.timedelta(days=1), dt.time(18, 0), tzinfo=TZ_ET
        )
        end_et = dt.datetime.combine(
            session_date, dt.time(18, 0), tzinfo=TZ_ET
        )
        start_utc = start_et.astimezone(TZ_UTC).replace(tzinfo=None)
        end_utc = end_et.astimezone(TZ_UTC).replace(tzinfo=None)
        rec = mt5.copy_rates_range(self.symbol, mt5.TIMEFRAME_M1, start_utc, end_utc)
        if rec is None or len(rec) == 0:
            return pl.DataFrame()
        frag = SessionFragmenter().fragment(_mt5_frame(rec))
        return frag.filter(pl.col("session_date") == session_date).sort("time_utc")

    def rth_open(self, session_date: dt.date) -> tuple[Optional[float], Optional[dt.datetime]]:
        bars = self.session_bars(session_date)
        rth = bars.filter(pl.col("block") == "rth")
        if rth.is_empty():
            return None, None
        row = rth.head(1)
        return float(row["open"].item()), row["time_art"].item()


class LiveTokenEngine:
    """Recalcula los tokens del día con la lógica de regime_encoder."""

    def __init__(self, fused_path: Path = DEFAULT_FUSED, window: int = BASELINE_WINDOW) -> None:
        self.fused_path = Path(fused_path)
        self.window = window
        self.models = [ModelA(), ModelB(), ModelC()]
        self._baseline: Optional[dict[str, tuple[Optional[float], Optional[float]]]] = None

    def _historical_wide(self) -> pl.DataFrame:
        fused = pl.read_parquet(self.fused_path)
        frag = SessionFragmenter().fragment(fused).filter(pl.col("block").is_not_null())
        frag = frag.sort("session_date", "block", "time_utc")
        agg = frag.group_by("session_date", "block").agg(
            first_close=pl.col("close").first(),
            last_close=pl.col("close").last(),
            path=pl.col("close").diff().abs().sum(),
            tr=(pl.col("high") - pl.col("low")).mean(),
        )
        agg = agg.with_columns(
            ret_log=(pl.col("last_close") / pl.col("first_close")).log(),
            ker=((pl.col("last_close") - pl.col("first_close")).abs() / pl.col("path")),
        ).with_columns(
            pl.when(pl.col("ret_log").is_finite()).then(pl.col("ret_log")).otherwise(None).alias("ret_log"),
            pl.when(pl.col("ker").is_finite()).then(pl.col("ker")).otherwise(None).alias("ker"),
        ).drop_nulls(subset=["ret_log", "ker", "tr"])
        return agg.pivot(
            index="session_date", on="block",
            values=["ret_log", "ker", "tr"], aggregate_function="first",
        ).sort("session_date").drop_nulls(subset=[
            f"{m}_{b}" for b in BLOCKS for m in ("ret_log", "ker", "tr")
        ])

    def _build_baseline(self) -> dict:
        wide = self._historical_wide()
        bl: dict[str, tuple[Optional[float], Optional[float]]] = {}
        for block in BLOCKS:
            for metric in ("ret_log", "tr"):
                col = f"{metric}_{block}"
                mu = wide[col].rolling_mean(window_size=self.window, min_samples=self.window)
                sd = wide[col].rolling_std(window_size=self.window, min_samples=self.window, ddof=1)
                bl[f"{metric}_{block}"] = (mu.last(), sd.last())
        return bl

    def baseline(self) -> dict:
        if self._baseline is None:
            self._baseline = self._build_baseline()
        return self._baseline

    def _today_metrics(self, bars: pl.DataFrame, session_date: dt.date) -> dict[str, float]:
        sub = (
            bars.filter(
                (pl.col("block").is_in(list(BLOCKS)))
                & (pl.col("session_date") == session_date)
            )
            .sort("session_date", "block", "time_utc")
        )
        agg = sub.group_by("block").agg(
            first_close=pl.col("close").first(),
            last_close=pl.col("close").last(),
            path=pl.col("close").diff().abs().sum(),
            tr=(pl.col("high") - pl.col("low")).mean(),
        ).with_columns(
            ret_log=(pl.col("last_close") / pl.col("first_close")).log(),
            ker=((pl.col("last_close") - pl.col("first_close")).abs() / pl.col("path")),
        )
        out: dict[str, float] = {}
        for row in agg.iter_rows(named=True):
            block = row["block"]
            out[f"ret_log_{block}"] = float(row["ret_log"]) if row["ret_log"] is not None and np.isfinite(row["ret_log"]) else float("nan")
            out[f"ker_{block}"] = float(row["ker"]) if row["ker"] is not None and np.isfinite(row["ker"]) else float("nan")
            out[f"tr_{block}"] = float(row["tr"]) if row["tr"] is not None and np.isfinite(row["tr"]) else float("nan")
        return out

    def build_tokens(self, bars: pl.DataFrame, session_date: Optional[dt.date] = None) -> dict[str, str]:
        base = self.baseline()
        today = self._today_metrics(bars, session_date)
        cols: dict[str, float] = {}
        for block in BLOCKS:
            for metric, zname in (("ret_log", "z_ret"), ("tr", "z_tr")):
                key = f"{metric}_{block}"
                mu, sd = base.get(key, (None, None))
                if mu is None or sd is None or sd == 0:
                    cols[f"{zname}_{block}"] = float("nan")
                else:
                    cols[f"{zname}_{block}"] = (today.get(key, float("nan")) - mu) / sd
            cols[f"ker_{block}"] = today.get(f"ker_{block}", float("nan"))

        row = pl.DataFrame({name: [v] for name, v in cols.items()})
        tokens: dict[str, str] = {}
        for model in self.models:
            encoded = model.encode(row)
            for col in encoded.columns:
                value = encoded[col].item()
                tokens[col] = value if value is not None else ""
        return tokens


class TripleBarrierBuilder:
    """Genera la señal de ejecución con la Triple Barrera (sin breakeven/trailing)."""

    @staticmethod
    def build(symbol: str, rule: dict, entry_price: float, entry_time: Optional[dt.datetime]) -> dict:
        tb = rule.get("triple_barrera", {})
        stop_ret = float(tb.get("stop_loss_ret", -0.01))
        tp_ret = float(tb.get("take_profit_ret", 0.01))
        vertical = tb.get("barrera_vertical_min", 84)
        # V7.1: vertical_mode SESSION_END -> expiración al cierre del RTH (16:00 ET).
        if tb.get("vertical_mode") == "SESSION_END":
            vertical = int(RTH_CLOSE_MINUTES - RTH_OPEN_MINUTES)
        else:
            vertical = int(float(vertical))
        consequents = " ".join(rule.get("consecuente", []))
        action = "BUY" if "ALCISTA" in consequents else "SELL"
        if action == "BUY":
            stop = entry_price * (1.0 + stop_ret)
            tp = entry_price * (1.0 + tp_ret)
        else:
            stop = entry_price * (1.0 - stop_ret)
            tp = entry_price * (1.0 - tp_ret)
        ts = entry_time.strftime("%Y-%m-%d %H:%M:%S") if entry_time else None
        return {
            "symbol": symbol,
            "action": action,
            "stop_loss": round(float(stop), 2),
            "take_profit": round(float(tp), 2),
            "expiration_minutes": int(vertical),
            "rule_id": rule.get("rule_id", "N/A"),
            "timestamp": ts,
        }


class SignalWriter:
    """File-drop seguro en MQL5/Files/ de la terminal MT5."""

    def __init__(self, terminal_data_path: Path, filename: str = SIGNAL_FILENAME) -> None:
        self.path = Path(terminal_data_path) / "MQL5" / "Files" / filename
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, signal: dict) -> Path:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(signal, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(self.path))
        log.info("Señal depositada: %s", self.path)
        return self.path


class Sentinel:
    """Orquestador 24/5: procesa la sesión al abrir el RTH y duerme."""

    def __init__(
        self,
        catalog_path: Path = DEFAULT_CATALOG,
        fused_path: Path = DEFAULT_FUSED,
        log_path: Path = DEFAULT_LOGS,
        symbol: Optional[str] = None,
        window: int = BASELINE_WINDOW,
        drop_dir: Optional[Path] = None,
    ) -> None:
        self.catalog = RuleCatalog(catalog_path)
        self.tokens = LiveTokenEngine(fused_path, window)
        self.market = MT5MarketData(symbol)
        self.symbol = self.market.symbol
        self.drop_dir = Path(drop_dir) if drop_dir else self.market.data_path
        self.writer = SignalWriter(self.drop_dir)
        self._last_signal_key: Optional[tuple] = None

    def _select_signal_rule(self, matches: list[dict]) -> dict:
        return max(matches, key=lambda r: float(r.get("win_rate_oos", 0.0)))

    def run_once(self, session_date: Optional[dt.date] = None) -> list[dict]:
        session = session_date or (dt.datetime.now(TZ_ET) + dt.timedelta(hours=6)).date()
        log.info("Procesando sesión %s (símbolo %s).", session, self.symbol)
        bars = self.market.session_bars(session)
        if bars.is_empty():
            log.warning("Sin velas M1 para la sesión %s; se omite.", session)
            return []

        tokens = self.tokens.build_tokens(bars, session)
        log.info("Tokens en vivo: %s", {k: v for k, v in tokens.items() if v})

        matches = []
        for rule in self.catalog.rules:
            ant = rule.get("antecedente_secuencia", [])
            if all(tokens.get(col) == value for col, _, value in (item.partition("=") for item in ant)):
                matches.append(rule)
        if not matches:
            log.info("Sin confluencia 100%% con las %d reglas del catálogo.", len(self.catalog.rules))
            return []

        entry_price, entry_time = self.market.rth_open(session)
        if entry_price is None:
            log.warning("RTH de %s aún sin velas; no se puede fijar entrada.", session)
            return []

        signals: list[dict] = []
        chosen = self._select_signal_rule(matches)
        for rule in matches:
            signal = TripleBarrierBuilder.build(self.symbol, rule, entry_price, entry_time)
            key = (session, signal["rule_id"], signal["action"])
            if key == self._last_signal_key:
                log.info("Señal %s ya emitida para esta sesión; se omite.", signal["rule_id"])
                continue
            if rule is chosen:
                self.writer.write(signal)
                self._last_signal_key = key
            signals.append(signal)
            log.info("MATCH 100%% → %s %s @ %.2f | SL %.2f | TP %.2f | exp %d min",
                     signal["action"], signal["rule_id"], entry_price,
                     signal["stop_loss"], signal["take_profit"], signal["expiration_minutes"])
        return signals

    @staticmethod
    def _rth_open_art(day: dt.date) -> dt.datetime:
        """Apertura RTH de NY en ART: 09:30 US/Eastern -> ART (absorbe DST)."""
        open_et = dt.datetime.combine(day, dt.time(9, 30), tzinfo=ZoneInfo("US/Eastern"))
        return open_et.astimezone(TZ_ART)

    @staticmethod
    def _next_rth_open(now: dt.datetime) -> dt.datetime:
        et = ZoneInfo("US/Eastern")
        now_et = now.astimezone(et)
        candidate = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
        if candidate <= now_et:
            candidate += dt.timedelta(days=1)
        while candidate.weekday() >= 5:
            candidate += dt.timedelta(days=1)
        return candidate.astimezone(TZ_ART)

    def loop(self) -> None:
        log.info("Sentinel 24/5 iniciado. Símbolo=%s. Esperando próxima apertura RTH (US/Eastern).", self.symbol)
        while True:
            now = dt.datetime.now(TZ_ART)
            now_et = now.astimezone(TZ_ET)
            session = (now_et + dt.timedelta(hours=6)).date()
            open_art = self._rth_open_art(session)
            close_art = open_art + dt.timedelta(hours=6, minutes=30)
            if now.weekday() < 5 and open_art <= now < close_art:
                try:
                    self.run_once(session)
                except Exception as exc:  # noqa: BLE001
                    log.exception("Error procesando la sesión: %s", exc)
                self._last_signal_key = None
            target = self._next_rth_open(now)
            wait = (target - now).total_seconds()
            log.info("Suspensión hasta %s (%d s).", target, int(wait))
            time.sleep(min(wait, 60))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sentinel de monitoreo en vivo 24/5.")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--fused", default=str(DEFAULT_FUSED))
    parser.add_argument("--log", default=str(DEFAULT_LOGS))
    parser.add_argument("--symbol", default=None)
    parser.add_argument("--window", type=int, default=BASELINE_WINDOW)
    parser.add_argument("--once", action="store_true", help="Procesar una sesión y salir.")
    parser.add_argument("--session", default=None, help="Fecha de sesión YYYY-MM-DD (con --once).")
    parser.add_argument("--drop-dir", default=None, help="Carpeta destino del file-drop.")
    args = parser.parse_args(argv)

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(args.log, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    sentinel = Sentinel(
        catalog_path=args.catalog,
        fused_path=args.fused,
        symbol=args.symbol,
        window=args.window,
        drop_dir=args.drop_dir,
    )
    if args.once:
        session = dt.date.fromisoformat(args.session) if args.session else None
        sentinel.run_once(session)
    else:
        sentinel.loop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
