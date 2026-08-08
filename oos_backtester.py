"""Backtesting OOS ciego con Triple Barrera (evaluación de ruta intradía).

Audita las hipótesis APPROVED sobre el bloque OOS jamás visto, simulando el
recorrido del precio dentro del RTH (09:30-16:00 US/Eastern) con la TRIPLE BARRERA:

    Prioridad estricta por vela (para evitar ambigüedad en velas violentas):
      1. Barrera vertical (tiempo o cierre de sesión): al superar el límite,
         cierre al Open de la vela; en modo SESSION_END, al cierre del RTH.
      2. Barrera inferior (stop estructural ATR): quiebre de Low/High.
      3. Barrera superior (take profit asimétrico 2×|stop|).
    Prohibido: trailing stops y breakeven por recorrido del precio.

V7.1 — Unificación de señales y barreras estructurales:
  * Las reglas sobrevivientes se agrupan por 'firma lógica' (antecedente +
    consecuente, normalizando el prefijo model_X_) en una única 'Señal
    Consolidada' que reporta qué modelos convergieron.
  * Barreras horizontales por ATR(14) M5 de las velas inmediatamente anteriores
    a la señal (PRE + overnight de la sesión), SL = atr_x × ATR, TP = 2×|SL|.
    Eliminada la lógica de std_IS (stops inalcanzables → falso WR 1.000).
  * Barrera vertical: si el consecuente es de sesión completa (RTH_*_FUERTE),
    la expiración es el cierre del RTH (16:00 ET, SESSION_END).

Criterio de muerte (sobreajuste):
    Delta Win Rate > 0.15  O  p-value OOS > 0.05  O  MaxDD OOS > 30% del retorno
    esperado  ->  "INVÁLIDA POR SOBREAJUSTE (FAILED_OOS)".

Causa real de cierre documentada por evento: STOP | TAKE_PROFIT | VERTICAL_CLOSE.

Salida: 'data/reports/final_edge_catalog.md' con las certezas definitivas.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
from scipy.stats import binomtest, ttest_1samp

from timezone_utils import ET_BLOCK_RTH, fragment_et

log = logging.getLogger("oos_backtester")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EXECUTION = BASE_DIR / "data" / "processed" / "execution_ready_hypotheses.json"
DEFAULT_OOS = BASE_DIR / "data" / "processed" / "oos_locked.parquet"
DEFAULT_FUSED = BASE_DIR / "data" / "fused" / "nasdaq_m1_macro_fused.parquet"
DEFAULT_REPORT = BASE_DIR / "data" / "reports" / "final_edge_catalog.md"

DELTA_WIN_RATE_LIMIT = 0.15
P_VALUE_LIMIT = 0.05
MDD_RATIO_LIMIT = 0.30
ANNUAL_TRADES = 252

# V7.1: barreras estructurales ATR (microestructura), sin std_IS.
ATR_PERIOD = 14
ATR_SL_X = 1.5                # SL = 1.5 × ATR(14) M5
TP_MULTIPLIER = 2.0           # TP = 2 × |SL|
EMPIRICAL_STOP_FRACTION = 0.0010
RTH_OPEN_MIN = 9 * 60 + 30    # 09:30 ET
RTH_CLOSE_MIN = 16 * 60       # 16:00 ET
MODEL_PREFIX_RE = re.compile(r"^model_[abc]_")

BARRIER_STOP = "STOP"
BARRIER_TP = "TAKE_PROFIT"
BARRIER_VERTICAL = "VERTICAL_CLOSE"


def _canonical_token(token: str) -> str:
    """Normaliza 'model_a_macro_gex' -> 'macro_gex' (firma lógica independiente del modelo)."""
    return MODEL_PREFIX_RE.sub("", token)


def _logical_signature(antecedents: list[str], consequents: list[str]) -> tuple:
    return (
        tuple(sorted(_canonical_token(a) for a in antecedents)),
        tuple(consequents),
    )


@dataclass
class EventResult:
    rule_id: str
    fecha: dt.date
    direction: str
    entry_price: float
    exit_price: float
    pnl: float
    barrier: str
    duration_min: float


class BlindEnvironment:
    """Entorno ciego: catálogo aprobado + días OOS + serie cruda RTH."""

    def __init__(
        self,
        execution_path: Path = DEFAULT_EXECUTION,
        oos_path: Path = DEFAULT_OOS,
        fused_path: Path = DEFAULT_FUSED,
    ) -> None:
        self.execution_path = Path(execution_path)
        self.oos_path = Path(oos_path)
        self.fused_path = Path(fused_path)

    def approved_rules(self) -> list[dict]:
        payload = json.loads(self.execution_path.read_text(encoding="utf-8"))
        return [h for h in payload.get("hipotesis_para_ejecucion", []) if h.get("status") == "APPROVED"]

    def oos_event_dates(self, antecedents: list[str]) -> list[dt.date]:
        oos = pl.read_parquet(self.oos_path)
        mask_expr: pl.Expr = pl.lit(True)
        for item in antecedents:
            col, _, value = item.partition("=")
            mask_expr = mask_expr & (pl.col(col) == value)
        return [d for d in oos.filter(mask_expr)["fecha"].to_list()]

    def rth_bars(self, fecha) -> pl.DataFrame:
        fused = pl.read_parquet(self.fused_path)
        frag = fragment_et(fused)
        return frag.filter(
            (pl.col("session_date") == fecha) & (pl.col("block") == ET_BLOCK_RTH)
        ).sort("time_utc")

    def pre_signal_bars(self, fecha) -> pl.DataFrame:
        """Velas M5 inmediatamente anteriores a la señal: bloques de la sesión
        previos al RTH (overnight ASIA + EUR + PRE, 18:00→09:30 ET)."""
        fused = pl.read_parquet(self.fused_path)
        frag = fragment_et(fused)
        return frag.filter(
            (pl.col("session_date") == fecha) & (pl.col("block") != ET_BLOCK_RTH)
        ).sort("time_utc")

    def pre_signal_atr(self, fecha, period: int = ATR_PERIOD) -> Optional[float]:
        """ATR(period) en puntos de precio sobre las velas M5 pre-RTH de la sesión.

        Si hay menos de `period` velas, usa las disponibles (mínimo 1); si no hay
        velas previas, devuelve None (el caller aplica la fracción empírica).
        """
        bars = self.pre_signal_bars(fecha)
        if bars.is_empty():
            return None
        tr = (bars["high"] - bars["low"]).cast(pl.Float64)
        window = min(period, tr.len())
        return float(tr.tail(window).mean())


class TripleBarrierPathEvaluator:
    """Simula la ruta del precio vela a vela con la Triple Barrera (Regla de Oro).

    V7.1: las barreras horizontales (stop/tp) se pasan en retorno y se derivan
    del ATR M5 pre-señal del evento (no de std_IS). La barrera vertical puede ser
    un número de minutos o la cadena 'SESSION_END' (expiración al cierre del RTH).
    """

    @staticmethod
    def _direction(consequents: list[str]) -> Optional[str]:
        text = " ".join(consequents)
        if "ALCISTA" in text:
            return "LONG"
        if "BAJISTA" in text:
            return "SHORT"
        return None

    @staticmethod
    def _is_full_session(consequents: list[str]) -> bool:
        text = " ".join(consequents)
        return bool(re.search(r"RTH_(ALCISTA|BAJISTA)_FUERTE", text))

    @staticmethod
    def _vertical_param(triple_barrera: dict, consequents: list[str]):
        """Resuelve la barrera vertical desde la triple barrera del comité.

        Si el consecuente es de sesión completa -> 'SESSION_END'. Si no, usa
        'barrera_vertical_min' (minutos) con fallback a 390 (sesión completa).
        """
        if TripleBarrierPathEvaluator._is_full_session(consequents):
            return "SESSION_END"
        vertical = triple_barrera.get("barrera_vertical_min")
        if triple_barrera.get("vertical_mode") == "SESSION_END":
            return "SESSION_END"
        try:
            return float(vertical)
        except (TypeError, ValueError):
            return float(RTH_CLOSE_MIN - RTH_OPEN_MIN)

    def evaluate(
        self,
        bars: pl.DataFrame,
        direction: str,
        stop_ret: float,
        tp_ret: float,
        vertical,
    ) -> Optional[EventResult]:
        if bars.is_empty():
            return None
        entry = float(bars["open"].first())
        entry_t = bars["time_art"].first()
        if direction == "LONG":
            stop_price = entry * (1.0 + stop_ret)
            tp_price = entry * (1.0 + tp_ret)
        else:
            stop_price = entry * (1.0 - stop_ret)
            tp_price = entry * (1.0 - tp_ret)

        exit_price: Optional[float] = None
        barrier = BARRIER_VERTICAL
        exit_t = bars["time_art"].last()
        session_end = vertical == "SESSION_END"

        times = bars["time_art"].to_list()
        lows = bars["low"].to_list()
        highs = bars["high"].to_list()
        opens = bars["open"].to_list()

        for i in range(1, len(bars)):
            if not session_end:
                elapsed = (times[i] - entry_t).total_seconds() / 60.0
                if elapsed > float(vertical):
                    exit_price = opens[i]
                    barrier = BARRIER_VERTICAL
                    exit_t = times[i]
                    break
            if direction == "LONG":
                if lows[i] <= stop_price:
                    exit_price = stop_price
                    barrier = BARRIER_STOP
                    exit_t = times[i]
                    break
                if highs[i] >= tp_price:
                    exit_price = tp_price
                    barrier = BARRIER_TP
                    exit_t = times[i]
                    break
            else:
                if highs[i] >= stop_price:
                    exit_price = stop_price
                    barrier = BARRIER_STOP
                    exit_t = times[i]
                    break
                if lows[i] <= tp_price:
                    exit_price = tp_price
                    barrier = BARRIER_TP
                    exit_t = times[i]
                    break

        if exit_price is None:
            exit_price = float(bars["close"].last())
            barrier = BARRIER_VERTICAL

        pnl = (exit_price - entry) / entry if direction == "LONG" else (entry - exit_price) / entry
        duration = (exit_t - entry_t).total_seconds() / 60.0
        return EventResult(
            rule_id="", fecha=bars["time_art"].first().date(),
            direction=direction, entry_price=entry, exit_price=float(exit_price),
            pnl=float(pnl), barrier=barrier, duration_min=float(duration),
        )


class PerformanceEngine:
    """Consolida trades OOS y aplica el criterio de muerte (sobreajuste)."""

    def __init__(
        self,
        delta_limit: float = DELTA_WIN_RATE_LIMIT,
        p_limit: float = P_VALUE_LIMIT,
        mdd_ratio_limit: float = MDD_RATIO_LIMIT,
    ) -> None:
        self.delta_limit = delta_limit
        self.p_limit = p_limit
        self.mdd_ratio_limit = mdd_ratio_limit

    @staticmethod
    def max_drawdown(pnls: np.ndarray) -> float:
        if pnls.size == 0:
            return 0.0
        eq = np.cumprod(1.0 + pnls)
        peak = np.maximum.accumulate(eq)
        return float(np.max((peak - eq) / peak))

    def evaluate(self, rule: dict, events: list[EventResult]) -> dict:
        pnls = np.asarray([e.pnl for e in events], dtype=float)
        n = pnls.size
        wins = float((pnls > 0).sum())
        win_rate_oos = wins / n if n else 0.0
        mean_oos = float(pnls.mean()) if n else 0.0
        std_oos = float(pnls.std(ddof=1)) if n > 1 else 0.0

        win_rate_is = float(rule.get("win_rate_esperado", 0.0))
        delta_wr = win_rate_is - win_rate_oos

        if n >= 2:
            p_value = float(ttest_1samp(pnls, 0.0, alternative="greater").pvalue)
        else:
            p_value = 1.0
        p_binom = float(binomtest(int(wins), n, p=0.5, alternative="greater").pvalue) if n else 1.0

        mdd = self.max_drawdown(pnls)
        expected_ret = float(rule.get("retorno_medio_trade", 0.0))
        expected_cum = abs(expected_ret) * max(n, 1)
        mdd_exceeds = mdd > self.mdd_ratio_limit * expected_cum

        failures: list[str] = []
        if delta_wr > self.delta_limit:
            failures.append(f"Delta WR {delta_wr:.3f} > {self.delta_limit}")
        if p_value > self.p_limit:
            failures.append(f"p-OOS {p_value:.4f} > {self.p_limit}")
        if mdd_exceeds:
            failures.append(f"MaxDD {mdd:.4f} > 30% del retorno esperado acumulado ({expected_cum:.4f})")
        if n == 0:
            failures.append("sin eventos OOS")

        status = "OOS_SURVIVED" if not failures else "INVÁLIDA POR SOBREAJUSTE (FAILED_OOS)"

        gains = pnls[pnls > 0]
        losses = pnls[pnls <= 0]
        payoff = float(gains.mean() / abs(losses.mean())) if losses.size and gains.size else float("nan")
        sharpe = (mean_oos / std_oos * np.sqrt(ANNUAL_TRADES)) if std_oos > 0 else float("nan")
        calmar = (mean_oos * ANNUAL_TRADES / mdd) if mdd > 0 else float("nan")

        return {
            "rule_id": rule.get("rule_id"),
            "modelo": rule.get("modelo"),
            "antecedentes": rule.get("antecedente_secuencia"),
            "consecuente": rule.get("consecuente"),
            "status": status,
            "razones_fallo": failures,
            "eventos": [self._event_dict(e) for e in events],
            "n_eventos": n,
            "win_rate_is": win_rate_is,
            "win_rate_oos": win_rate_oos,
            "delta_win_rate": delta_wr,
            "mean_ret_oos": mean_oos,
            "std_ret_oos": std_oos,
            "p_value_ttest_oos": p_value,
            "p_value_binomial_oos": p_binom,
            "max_drawdown_oos": mdd,
            "sharpe_empirico": sharpe,
            "calmar_ratio": calmar,
            "payoff_ratio": payoff,
            "dictamen_llm": rule.get("dictamen_comite", {}),
            "triple_barrera": rule.get("triple_barrera", {}),
        }

    @staticmethod
    def _event_dict(e: EventResult) -> dict:
        return {
            "fecha": e.fecha.isoformat(),
            "direccion": e.direction,
            "entry": round(e.entry_price, 2),
            "exit": round(e.exit_price, 2),
            "pnl": round(e.pnl, 6),
            "barrera": e.barrier,
            "duracion_min": round(e.duration_min, 1),
        }


class OOSBacktester:
    """Orquestador: entorno ciego -> simulación -> degradación -> reporte."""

    def __init__(
        self,
        execution_path: Path = DEFAULT_EXECUTION,
        oos_path: Path = DEFAULT_OOS,
        fused_path: Path = DEFAULT_FUSED,
        report_path: Path = DEFAULT_REPORT,
    ) -> None:
        self.env = BlindEnvironment(execution_path, oos_path, fused_path)
        self.path_evaluator = TripleBarrierPathEvaluator()
        self.performance = PerformanceEngine()
        self.report_path = Path(report_path)

    def run(self) -> list[dict]:
        rules = self.env.approved_rules()
        log.info("Hipótesis APPROVED para backtest ciego: %d", len(rules))

        # V7.1: agrupar por firma lógica (antecedente + consecuente, normalizando
        # el prefijo model_X_). Reglas idénticas de modelos distintos se consolidan
        # en una única señal que reporta qué modelos convergieron.
        grouped: dict[tuple, list[dict]] = defaultdict(list)
        for rule in rules:
            sig = _logical_signature(rule.get("antecedente_secuencia", []),
                                     rule.get("consecuente", []))
            grouped[sig].append(rule)
        log.info("Firmas lógicas únicas tras unificación: %d (de %d reglas)",
                 len(grouped), len(rules))

        results: list[dict] = []
        for sig, group in grouped.items():
            representative = group[0]
            models = sorted({r.get("modelo") for r in group if r.get("modelo")})
            rule_ids = [r.get("rule_id") for r in group]
            direction = self.path_evaluator._direction(representative.get("consecuente", []))
            tb = representative.get("triple_barrera", {})
            if direction is None:
                log.info("Señal %s sin dirección operativa (lateral); omitida.", rule_ids)
                continue
            events: list[EventResult] = []
            for fecha in self.env.oos_event_dates(representative.get("antecedente_secuencia", [])):
                bars = self.env.rth_bars(fecha)
                if bars.is_empty():
                    log.warning("Sin velas RTH en %s para %s", fecha, rule_ids)
                    continue
                # V7.1: barreras horizontales por ATR(14) M5 pre-señal del evento.
                stop_ret, tp_ret = self._event_horizontal_barriers(fecha, bars)
                vertical = self.path_evaluator._vertical_param(tb, representative.get("consecuente", []))
                ev = self.path_evaluator.evaluate(bars, direction, stop_ret, tp_ret, vertical)
                if ev is not None:
                    ev.rule_id = rule_ids[0]
                    ev.fecha = fecha
                    events.append(ev)
            summary = self.performance.evaluate(representative, events)
            # V7.1: señal consolidada (qué modelos convergieron).
            summary["firma_logica"] = [sig[0], sig[1]]
            summary["modelos_convergentes"] = models
            summary["rule_ids"] = rule_ids
            summary["n_modelos_convergentes"] = len(models)
            summary["triple_barrera"] = tb
            results.append(summary)
            log.info("Señal %s (modelos=%s): %d eventos OOS | WR %.3f vs IS %.3f | p=%.4f | %s",
                     rule_ids, models, len(events), summary["win_rate_oos"],
                     summary["win_rate_is"], summary["p_value_ttest_oos"], summary["status"])

        self._write_report(results)
        return results

    def _event_horizontal_barriers(self, fecha, bars: pl.DataFrame) -> tuple[float, float]:
        """Barreras horizontales estructurales del evento desde ATR M5 pre-señal.

        SL = atr_x × ATR(14) M5 pre-RTH (en retorno respecto a la apertura RTH).
        TP = 2 × |SL|. Si no hay velas previas o ATR nulo, cae a la fracción
        empírica (0.10%). Nunca usa std_IS ni el retorno del día.
        """
        entry = float(bars["open"].first()) if not bars.is_empty() else 0.0
        atr_points = self.env.pre_signal_atr(fecha)
        if atr_points is not None and atr_points > 0 and entry > 0:
            stop_ret = -(ATR_SL_X * atr_points / entry)
        else:
            stop_ret = -EMPIRICAL_STOP_FRACTION
        tp_ret = TP_MULTIPLIER * abs(stop_ret)
        return stop_ret, tp_ret

    def _write_report(self, results: list[dict]) -> None:
        def fmt(value, spec: str = ".2f") -> str:
            if value is None or not isinstance(value, (int, float)) or not np.isfinite(value):
                return "n/d"
            return format(value, spec)

        survivors = [r for r in results if r["status"] == "OOS_SURVIVED"]
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        lines.append("# Catálogo Final de Anomalías — Backtest OOS Ciego\n")
        lines.append(f"**Fecha de auditoría:** {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M UTC}\n")
        lines.append(f"**Fuente:** {self.env.execution_path}\n")
        lines.append(f"**OOS bloqueado:** {self.env.oos_path}\n")
        lines.append(f"**Serie cruda (RTH M5/M1):** {self.env.fused_path}\n")
        lines.append("")
        n_approved = len(results)
        n_failed = n_approved - len(survivors)
        lines.append("## Resumen\n")
        lines.append(f"- Señales consolidadas auditadas: **{n_approved}**")
        lines.append(f"- Sobrevivientes al OOS: **{len(survivors)}**")
        lines.append(f"- INVÁLIDAS POR SOBREAJUSTE: **{n_failed}**\n")
        lines.append("> V7.1: reglas idénticas de modelos distintos se colapsan en una "
                     "única señal consolidada (firma lógica antecedente + consecuente).\n")

        if not survivors:
            lines.append("> Ninguna anomalía sobrevivió al filtro OOS. El borde estadístico "
                         "in-sample no se confirmó en el conjunto ciego.\n")
        else:
            lines.append("## Certezas definitivas (sobrevivientes OOS)\n")
            for i, r in enumerate(survivors, 1):
                modelos = ", ".join(r.get("modelos_convergentes", [])) or r.get("modelo", "?")
                rule_ids = ", ".join(r.get("rule_ids", [])) or r.get("rule_id", "?")
                lines.append(f"### {i}. Señal Consolidada — modelos: [{modelos}]\n")
                lines.append(f"- **Reglas convergentes:** {rule_ids}")
                lines.append(f"- **Antecedente:** {r['antecedentes']}")
                lines.append(f"- **Consecuente:** {r['consecuente']}")
                lines.append(f"- **Eventos OOS:** {r['n_eventos']} | Win Rate OOS: "
                             f"{r['win_rate_oos']:.2%} (IS: {r['win_rate_is']:.2%})")
                lines.append(f"- **Delta Win Rate:** {r['delta_win_rate']:+.3f}")
                lines.append(f"- **Retorno medio OOS:** {r['mean_ret_oos']:+.4f} "
                             f"(σ={r['std_ret_oos']:.4f}) | p-OOS (t): {r['p_value_ttest_oos']:.4f}")
                lines.append(f"- **Sharpe empírico:** {fmt(r['sharpe_empirico'])} | "
                             f"**Calmar:** {fmt(r['calmar_ratio'])} | "
                             f"**Payoff ratio:** {fmt(r['payoff_ratio'])}")
                lines.append(f"- **Max Drawdown OOS:** {r['max_drawdown_oos']:.2%}")
                tb = r.get("triple_barrera", {}) or {}
                vertical = tb.get("barrera_vertical_min", r.get("n_eventos", 0))
                lines.append(f"- **Barreras (ATR M5 pre-señal por evento):** "
                             f"SL = 1.5×ATR(14) | TP = 2×|SL| | "
                             f"Vertical = {vertical if tb.get('vertical_mode') == 'SESSION_END' else str(vertical) + ' min'}")
                lines.append(f"- **Causas de cierre:** {self._barrier_distribution(r)}")
                llm = r["dictamen_llm"] or {}
                lines.append(f"- **Dictamen LLM:** {llm.get('justificacion', 'n/d')}")
                lines.append("")

        if n_failed:
            lines.append("## Descartadas por sobreajuste (FAILED_OOS)\n")
            for r in results:
                if r["status"] != "OOS_SURVIVED":
                    modelos = ", ".join(r.get("modelos_convergentes", [])) or r.get("modelo", "?")
                    lines.append(f"- **{r.get('rule_ids', [r.get('rule_id')])}** "
                                 f"(modelos [{modelos}]): "
                                 f"{r['n_eventos']} eventos OOS | "
                                 f"razones: {'; '.join(r['razones_fallo'])}")

        self.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._write_catalog_json(results)
        log.info("Reporte institucional: %s", self.report_path)

    @staticmethod
    def _barrier_distribution(r: dict) -> str:
        """Distribución de causas reales de cierre en los eventos OOS."""
        from collections import Counter

        counters: Counter = Counter()
        for e in r.get("eventos", []):
            counters[e.get("barrera", "?")] += 1
        if not counters:
            return "n/d"
        parts = ", ".join(f"{k}={v}" for k, v in sorted(counters.items()))
        return f"{parts} (n={r['n_eventos']})"

    def _write_catalog_json(self, results: list[dict]) -> None:
        """Certezas OOS en formato máquina para el sentinel en vivo (señales consolidadas)."""
        json_path = self.report_path.with_name("final_edge_catalog.json")
        survivors = [r for r in results if r["status"] == "OOS_SURVIVED"]
        catalog = {
            "metadatos": {
                "fuente": str(self.env.execution_path),
                "n_señales_consolidadas": len(survivors),
                "n_evaluadas": len(results),
                "metodo_barreras": "ATR(14) M5 pre-señal por evento; SL=1.5×ATR, TP=2×|SL|, sin std_IS",
            },
            "reglas_certezas": [
                {
                    "rule_id": r["rule_ids"][0] if r.get("rule_ids") else r.get("rule_id"),
                    "rule_ids_convergentes": r.get("rule_ids", []),
                    "modelos_convergentes": r.get("modelos_convergentes", []),
                    "firma_logica": r.get("firma_logica", []),
                    "antecedente_secuencia": r["antecedentes"],
                    "consecuente": r["consecuente"],
                    "triple_barrera": {
                        "metodo_stop": r["triple_barrera"].get("metodo_stop", {}),
                        "vertical_mode": r["triple_barrera"].get("vertical_mode"),
                        "barrera_vertical_min": r["triple_barrera"].get("barrera_vertical_min"),
                    },
                    "barreras_por_evento": {
                        "sl": "1.5 × ATR(14) M5 pre-señal",
                        "tp": "2 × |sl|",
                        "vertical": r["triple_barrera"].get("vertical_mode"),
                    },
                    "causas_cierre": self._barrier_distribution(r),
                    "win_rate_oos": r["win_rate_oos"],
                    "sharpe_empirico": None if not np.isfinite(r["sharpe_empirico"]) else r["sharpe_empirico"],
                    "dictamen_comite": r["dictamen_llm"],
                }
                for r in survivors
            ],
        }
        json_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info("Catálogo de certezas (JSON): %s (%d señales consolidadas)", json_path, len(survivors))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest OOS ciego de triple barrera.")
    parser.add_argument("--execution", default=str(DEFAULT_EXECUTION))
    parser.add_argument("--oos", default=str(DEFAULT_OOS))
    parser.add_argument("--fused", default=str(DEFAULT_FUSED))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    args = parser.parse_args(argv)

    backtester = OOSBacktester(
        execution_path=args.execution,
        oos_path=args.oos,
        fused_path=args.fused,
        report_path=args.report,
    )
    results = backtester.run()
    for r in results:
        log.info("== %s | %s | eventos=%d", r["rule_id"], r["status"], r["n_eventos"])
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    raise SystemExit(main())
