"""Comité de Riesgo LLM + Triple Barrera (López de Prado) para hipótesis validadas.

Lee 'data/processed/validated_hypotheses.json', audita cada hipótesis con un
modelo de lenguaje (API compatible con OpenAI / Ollama local / comité offline)
y estructura el riesgo con la TRIPLE BARRERA para las aprobadas:

    Barrera inferior  Stop estructural: X_atr × ATR_RTH_M5 (microestructura),
                      con fallback a una fracción empírica. Eliminada la lógica
                      de std_IS (desviación del retorno diario de la regla) que
                      producía stops inalcanzables (ej. -5.26%) y falsos WR 1.000
                      por cierre masivo por barrera vertical.
    Barrera superior  Take Profit asimétrico: 2 × |stop| (payoff estructural 1:2).
    Barrera vertical  Ligada al CONSECUENTE: si la regla predice la sesión
                      completa (RTH_ALCISTA_FUERTE / RTH_BAJISTA_FUERTE), la
                      expiración es el cierre del RTH (16:00 ET, SESSION_END);
                      en caso contrario, una ventana 45-120 min por calidad IS.

Salida: 'data/processed/execution_ready_hypotheses.json'.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
import requests

from timezone_utils import ET_BLOCK_RTH, fragment_et

log = logging.getLogger("llm_risk_committee")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "data" / "processed" / "validated_hypotheses.json"
DEFAULT_OUTPUT = BASE_DIR / "data" / "processed" / "execution_ready_hypotheses.json"
DEFAULT_SEQUENCES = BASE_DIR / "data" / "processed" / "nasdaq_multi_model_sequences.parquet"
DEFAULT_FUSED = BASE_DIR / "data" / "fused" / "nasdaq_m1_macro_fused.parquet"

IS_FRACTION = 0.70
RTH_OPEN = (9, 30)  # ET
RTH_CLOSE = (16, 0)  # ET

# V7.1: parámetros estructurales de barreras (sin std_IS).
EMPIRICAL_STOP_FRACTION = 0.0010   # 0.10% si no hay ATR disponible
TP_MULTIPLIER = 2.0                # TP = 2 × |stop|
RTH_SESSION_MINUTES = (RTH_CLOSE[0] * 60 + RTH_CLOSE[1]) - (RTH_OPEN[0] * 60 + RTH_OPEN[1])  # 390

BLOCK_LABELS = {"asia": "Asia", "eur": "Europa", "pre": "Pre-Market"}
METRIC_LABELS = {"dir": "Dirección", "vol": "Amplitud/Volumen", "eff": "Eficiencia de Rango"}
VALUE_LABELS = {
    "BAJISTA_FUERTE": "Impulso bajista fuerte",
    "BAJISTA_LEVE": "Presión bajista leve",
    "LATERAL": "Lateralidad",
    "ALCISTA_LEVE": "Presión alcista leve",
    "ALCISTA_FUERTE": "Impulso alcista fuerte",
    "COMPRESION": "Compresión de amplitud",
    "NORMAL": "Amplitud normal",
    "EXPANSION": "Expansión de amplitud",
    "RANGO": "Movimiento de rango (KER bajo)",
    "TENDENCIAL": "Movimiento tendencial (KER alto)",
}

SYSTEM_PROMPT = (
    "Sos el Comité de Riesgo Institucional de un fondo cuantitativo de futuros "
    "del Nasdaq-100. Tu tarea es auditar hipótesis de trading generadas por "
    "minería de asociación estadística. Evaluá si la confluencia de métricas "
    "de microestructura posee justificación institucional real (flujos de "
    "cobertura de volatilidad, barridos de liquidez, posicionamiento de "
    "opciones, carry de divisas, rebalanceo de índices) o si es una anomalía "
    "estadística sin sentido macroeconómico. Respondé EXCLUSIVAMENTE con un "
    "objeto JSON con el esquema exacto: "
    '{"verdict": "APPROVED" o "REJECTED_BY_COMMITTEE", "justificacion": "...", '
    '"mecanismo": "mecanismo de microestructura", "riesgos": "principales riesgos"}. '
    "Sin texto fuera del JSON."
)


class TokenTranslator:
    """Traduce tokens a lenguaje de microestructura legible para el LLM."""

    @staticmethod
    def describe(antecedents: list[str]) -> str:
        parts = []
        for item in sorted(antecedents):
            col, _, value = item.partition("=")
            bits = col.split("_")
            block, metric = bits[-2], bits[-1]
            label = (
                f"{BLOCK_LABELS.get(block, block)} - {METRIC_LABELS.get(metric, metric)}: "
                f"{VALUE_LABELS.get(value, value)}"
            )
            parts.append(label)
        return "; ".join(parts)


class HypothesisAuditor(ABC):
    """Clase base de los comités auditores (LLM o determinista)."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def audit(self, hypothesis: dict) -> dict:
        """Devuelve {"verdict": APPROVED|REJECTED_BY_COMMITTEE|AUDIT_FAILED, ...}."""

    def build_prompt(self, h: dict) -> str:
        confluence = TokenTranslator.describe(h.get("antecedente_secuencia", []))
        return (
            "HIPÓTESIS DE TRADING\n"
            f"- ID: {h.get('rule_id')} | Modelo: {h.get('modelo')}\n"
            f"- Confluencia antecedente: {confluence}\n"
            f"- Consecuente predicho: {h.get('consecuente')}\n"
            f"- Ocurrencias In-Sample: {h.get('ocurrencias')}\n"
            f"- Soporte: {h.get('soporte')} | Confianza: {h.get('confianza')}\n"
            f"- Win Rate: {h.get('win_rate_esperado')} | Retorno medio: {h.get('retorno_medio_trade')}\n"
            f"- p-value FDR (BH): {h.get('p_value_fdr_bh')}\n"
            "\n¿Esta confluencia tiene justificación de microestructura institucional "
            "o es una anomalía sin sentido macroeconómico?"
        )


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No se halló JSON en la respuesta LLM: {text[:200]!r}")
    return json.loads(match.group(0))


class OpenAICompatBackend(HypothesisAuditor):
    """Backend HTTP compatible con OpenAI (OpenAI, OpenRouter, Azure, Ollama /v1)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        timeout: int = 90,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.temperature = temperature
        self.timeout = timeout

    @property
    def name(self) -> str:
        return f"openai_compat:{self.model}"

    def audit(self, hypothesis: dict) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.build_prompt(hypothesis)},
            ],
            "temperature": self.temperature,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = _extract_json(content)
        return self._normalize(parsed, content)

    @staticmethod
    def _normalize(parsed: dict, raw: str) -> dict:
        verdict = str(parsed.get("verdict", "")).strip().upper()
        if "REJECT" in verdict:
            final = "REJECTED_BY_COMMITTEE"
        elif "APPROVE" in verdict:
            final = "APPROVED"
        else:
            final = "AUDIT_FAILED"
        return {
            "verdict": final,
            "justificacion": str(parsed.get("justificacion", "")),
            "mecanismo": str(parsed.get("mecanismo", "")),
            "riesgos": str(parsed.get("riesgos", "")),
            "respuesta_cruda": raw[:1000],
        }


class OllamaBackend(OpenAICompatBackend):
    """Modelo local vía Ollama (endpoint OpenAI-compatible)."""

    def __init__(self, model: Optional[str] = None) -> None:
        super().__init__(
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key=None,
            model=model or os.environ.get("LLM_MODEL", "llama3.1"),
            temperature=0.2,
        )

    @property
    def name(self) -> str:
        return f"ollama_local:{self.model}"

    @staticmethod
    def is_reachable() -> bool:
        try:
            urllib.request.urlopen(
                os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434") + "/api/tags",
                timeout=2,
            )
            return True
        except Exception:  # noqa: BLE001
            return False


class OfflineCommittee(HypothesisAuditor):
    """Comité determinista estructural para entornos sin LLM (explícito).

    Veto por inconsistencias de sentido: dirección contradictoria, muestra
    mínima insuficiente, señal inferior al ruido o p-Bonferroni frágil.
    NO es un LLM: se marca como 'offline_heuristic' en los dictámenes.
    """

    def __init__(self, min_occurrences: int = 15, min_snr: float = 0.25, max_p_fdr: float = 0.01) -> None:
        self.min_occurrences = min_occurrences
        self.min_snr = min_snr
        self.max_p_fdr = max_p_fdr

    @property
    def name(self) -> str:
        return "offline_heuristic"

    def audit(self, hypothesis: dict) -> dict:
        cons = hypothesis.get("consecuente", [])
        cons_str = " ".join(cons)
        mean_ret = float(hypothesis.get("retorno_medio_trade", 0.0))
        occurrences = int(hypothesis.get("ocurrencias", 0))
        p_fdr = float(hypothesis.get("p_value_fdr_bh", 1.0))
        win_rate = float(hypothesis.get("win_rate_esperado", 0.0))

        reasons: list[str] = []
        if "ALCISTA_FUERTE" in cons_str and mean_ret <= 0:
            reasons.append("retorno medio no consistente con dirección alcista")
        if "BAJISTA_FUERTE" in cons_str and mean_ret >= 0:
            reasons.append("retorno medio no consistente con dirección bajista")
        if occurrences < self.min_occurrences:
            reasons.append(f"muestra IS insuficiente ({occurrences} < {self.min_occurrences})")
        if p_fdr > self.max_p_fdr:
            reasons.append(f"p-FDR (BH) frágil ({p_fdr:.4f} > {self.max_p_fdr})")
        if abs(mean_ret) < 0.01:
            reasons.append("señal marginal (retorno medio ≈ 0)")

        if reasons:
            return {
                "verdict": "REJECTED_BY_COMMITTEE",
                "justificacion": "; ".join(reasons),
                "mecanismo": "inconsistencia estructural determinista",
                "riesgos": "no aplica",
                "respuesta_cruda": "",
            }
        return {
            "verdict": "APPROVED",
            "justificacion": f"consistencia direccional, muestra {occurrences}, q_fdr={p_fdr:.4f}",
            "mecanismo": "estructura estadística coherente (sin LLM)",
            "riesgos": "validar con OOS bloqueado",
            "respuesta_cruda": "",
        }


class TripleBarrierEngine:
    """Regla de Oro: parámetros dinámicos de salida desde datos reales IS."""

    def __init__(
        self,
        sequences_path: Path = DEFAULT_SEQUENCES,
        fused_path: Path = DEFAULT_FUSED,
        is_fraction: float = IS_FRACTION,
        stop_z_mult: float = 2.0,
        stop_atr_x: float = 1.5,
        tp_quantile: float = 0.70,
        min_payoff_ratio: float = 1.5,
        min_vertical: int = 45,
        max_vertical: int = 120,
    ) -> None:
        self.sequences_path = Path(sequences_path)
        self.fused_path = Path(fused_path)
        self.is_fraction = is_fraction
        self.stop_z_mult = stop_z_mult
        self.stop_atr_x = stop_atr_x
        self.tp_quantile = tp_quantile
        self.min_payoff_ratio = min_payoff_ratio
        self.min_vertical = min_vertical
        self.max_vertical = max_vertical
        self._is_frame: Optional[pl.DataFrame] = None
        self._atr_cache: Optional[tuple[float, float]] = None  # (atr_ret, precio_ref)

    def _load_is(self) -> pl.DataFrame:
        if self._is_frame is not None:
            return self._is_frame
        df = pl.read_parquet(self.sequences_path).sort("fecha")
        cut = int(np.floor(df.height * self.is_fraction))
        self._is_frame = df.head(cut)
        return self._is_frame

    def _rth_atr(self) -> tuple[float, float]:
        """ATR medio del bloque RTH y precio de referencia (última sesión IS)."""
        if self._atr_cache is not None:
            return self._atr_cache
        try:
            fused = pl.read_parquet(self.fused_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("Fused no disponible (%s); stop por std de la regla únicamente.", exc)
            self._atr_cache = (0.0, 0.0)
            return self._atr_cache
        frag = fragment_et(fused)
        bars = frag.filter(pl.col("block") == ET_BLOCK_RTH).sort("time_utc")
        if bars.is_empty():
            self._atr_cache = (0.0, 0.0)
            return self._atr_cache
        bars = bars.with_columns(
            pl.col("session_date").alias("session"),
            pl.col("high").sub(pl.col("low")).alias("tr"),
        )
        daily = bars.group_by("session").agg(
            tr_mean=pl.col("tr").mean(),
            close_last=pl.col("close").last(),
        ).sort("session")
        atr_points = float(daily["tr_mean"].tail(14).mean())
        price_ref = float(daily["close_last"].tail(1).item())
        self._atr_cache = (atr_points / price_ref if price_ref > 0 else 0.0, price_ref)
        return self._atr_cache

    def compute(self, hypothesis: dict) -> dict:
        is_df = self._load_is()
        ant = hypothesis.get("antecedente_secuencia", [])
        mask_expr: pl.Expr = pl.lit(True)
        for item in ant:
            col, _, value = item.partition("=")
            mask_expr = mask_expr & (pl.col(col) == value)
        matches = is_df.filter(mask_expr)
        returns = np.asarray(matches["target_rth_return"].to_list(), dtype=float)
        if returns.size < 2:
            raise ValueError(
                f"No se hallaron filas IS del antecedente {ant} para {hypothesis.get('rule_id')}."
            )

        rule_mean = float(returns.mean())
        rule_std = float(returns.std(ddof=1)) if returns.size > 1 else 0.0

        atr_ret, price_ref = self._rth_atr()
        # V7.1: barrera horizontal ESTRUCTURAL desde ATR RTH M5 únicamente.
        # Se elimina la lógica de std_IS: un stop derivado de la desviación
        # diaria del retorno de la regla (ej. -2*std ≈ -5.26%) es inalcanzable
        # intradía y forzaba el cierre por barrera vertical (falso WR 1.000).
        if atr_ret > 0:
            stop_return = -(self.stop_atr_x * atr_ret)
            stop_source = f"{self.stop_atr_x} × ATR_RTH_M5"
        else:
            stop_return = -EMPIRICAL_STOP_FRACTION
            stop_source = f"fracción empírica ({EMPIRICAL_STOP_FRACTION:.4f}) sin ATR"
        stop_points = stop_return * price_ref if price_ref > 0 else None

        # V7.1: TP asimétrico fijo = 2 × |stop| (payoff estructural 1:2),
        # en lugar de un cuantil del retorno IS de la regla.
        tp_return = float(TP_MULTIPLIER * abs(stop_return))
        tp_points = tp_return * price_ref if price_ref > 0 else None

        # V7.1: barrera vertical ligada al CONSECUENTE, no a la calidad in-sample.
        # Si la regla predice el retorno de la sesión completa (RTH_*_FUERTE),
        # la expiración vertical DEBE ser el cierre del RTH (16:00 ET).
        consec_text = " ".join(hypothesis.get("consecuente", []))
        is_full_session = bool(re.search(r"RTH_(ALCISTA|BAJISTA)_FUERTE", consec_text))
        if is_full_session:
            vertical_mode = "SESSION_END"
            vertical = int(RTH_SESSION_MINUTES)
            vertical_fundamento = (
                "consecuente de sesión completa (RTH_*_FUERTE) → expiración al "
                "cierre del RTH (16:00 US/Eastern)"
            )
        else:
            vertical_mode = "MINUTES"
            conf = float(hypothesis.get("confianza", 0.65))
            conf_norm = float(np.clip((conf - 0.65) / 0.35, 0.0, 1.0))
            edge_norm = float(np.clip(rule_mean / (2.0 * rule_std), 0.0, 1.0)) if rule_std > 0 else 0.0
            edge_quality = 0.5 * conf_norm + 0.5 * edge_norm
            vertical = int(round(self.min_vertical + (self.max_vertical - self.min_vertical) * edge_quality))
            vertical_fundamento = (
                f"ventana de erosión de la ventaja estadística ({self.min_vertical}-"
                f"{self.max_vertical} min dentro de RTH); edge_quality={round(edge_quality, 3)}"
            )

        return {
            "unidades": "retorno (fracción) y puntos del subyacente",
            "entry": "apertura del bloque RTH (09:30-16:00 US/Eastern)",
            "precio_referencia": round(price_ref, 2) if price_ref > 0 else None,
            "stop_loss_ret": round(stop_return, 6),
            "stop_loss_puntos": round(stop_points, 2) if stop_points is not None else None,
            "metodo_stop": {
                "fuente": stop_source,
                "atr_rth_x": self.stop_atr_x,
                "atr_rth_ret": round(atr_ret, 6),
                "std_ret_is": round(rule_std, 6),
                "stop_aplicado": "ATR RTH M5 estructural (sin std_IS)",
            },
            "take_profit_ret": round(tp_return, 6),
            "take_profit_puntos": round(tp_points, 2) if tp_points is not None else None,
            "metodo_tp": {
                "multiplicador_stop": TP_MULTIPLIER,
                "payoff_real": round(tp_return / abs(stop_return), 2) if stop_return != 0 else None,
            },
            "vertical_mode": vertical_mode,
            "barrera_vertical_min": vertical,
            "fundamento_barrera_vertical": vertical_fundamento,
            "estadisticas_is": {
                "ocurrencias": int(returns.size),
                "mean_ret": round(rule_mean, 6),
                "std_ret": round(rule_std, 6),
            },
        }


class RiskCommittee:
    """Orquestador: audita cada hipótesis y anexa la triple barrera."""

    def __init__(
        self,
        auditor: HypothesisAuditor,
        barriers: TripleBarrierEngine,
        input_path: Path = DEFAULT_INPUT,
        output_path: Path = DEFAULT_OUTPUT,
    ) -> None:
        self.auditor = auditor
        self.barriers = barriers
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)

    def run(self) -> dict:
        payload = json.loads(self.input_path.read_text(encoding="utf-8"))
        meta = payload.get("metadatos", {})
        hypotheses = payload.get("hipotesis_validadas", [])

        processed: list[dict] = []
        n_approved = n_rejected = n_failed = 0
        for h in hypotheses:
            dictamen = self.auditor.audit(h)
            h = dict(h)
            h["dictamen_comite"] = dictamen
            if dictamen["verdict"] == "APPROVED":
                try:
                    h["triple_barrera"] = self.barriers.compute(h)
                    h["status"] = "APPROVED"
                    n_approved += 1
                except Exception as exc:  # noqa: BLE001
                    log.warning("Hipótesis %s sin triple barrera: %s", h.get("rule_id"), exc)
                    h["status"] = "AUDIT_FAILED"
                    h["error"] = str(exc)
                    n_failed += 1
            elif dictamen["verdict"] == "REJECTED_BY_COMMITTEE":
                h["status"] = "REJECTED_BY_COMMITTEE"
                n_rejected += 1
            else:
                h["status"] = "AUDIT_FAILED"
                n_failed += 1
            processed.append(h)

        out = {
            "metadatos": {
                "fuente": str(self.input_path),
                "auditor": self.auditor.name,
                "parametros_triple_barrera": {
                    "is_fraction": self.barriers.is_fraction,
                    "stop_atr_x": self.barriers.stop_atr_x,
                    "empirical_stop_fraction": EMPIRICAL_STOP_FRACTION,
                    "tp_multiplier": TP_MULTIPLIER,
                    "barrera_vertical_min": [self.barriers.min_vertical, self.barriers.max_vertical],
                    "vertical_mode": "SESSION_END si consecuente RTH_*_FUERTE; si no, MINUTES",
                },
                "conteos": {
                    "total": len(hypotheses),
                    "approved": n_approved,
                    "rejected_by_committee": n_rejected,
                    "audit_failed": n_failed,
                },
                "regla_de_oro": (
                    "Sin stops en breakeven por recorrido del precio; stop = "
                    "X_atr × ATR_RTH_M5 (estructural, sin std_IS), TP = 2×|stop|, "
                    "y barrera vertical = cierre del RTH si el consecuente es de "
                    "sesión completa (SESSION_END), o ventana 45-120 min si no."
                ),
            },
            "hipotesis_para_ejecucion": processed,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        log.info("Comité finalizado: %d hipótesis (APROBADAS=%d, VETADAS=%d, FALLAS=%d).",
                 len(hypotheses), n_approved, n_rejected, n_failed)
        log.info("Salida de ejecución: %s", self.output_path)
        return out


def build_auditor(backend: str) -> HypothesisAuditor:
    if backend == "openai":
        return OpenAICompatBackend()
    if backend == "ollama":
        if not OllamaBackend.is_reachable():
            raise SystemExit("Ollama no responde en localhost:11434. Iniciá el servidor o usá --backend offline.")
        return OllamaBackend()
    if backend == "offline":
        return OfflineCommittee()
    if backend == "auto":
        if os.environ.get("OPENAI_API_KEY"):
            return OpenAICompatBackend()
        if OllamaBackend.is_reachable():
            return OllamaBackend()
        log.warning("Sin API key ni Ollama: se usa el comité determinista offline (NO es un LLM).")
        return OfflineCommittee()
    raise SystemExit(f"Backend inválido: {backend}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Comité de riesgo LLM + triple barrera.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--sequences", default=str(DEFAULT_SEQUENCES))
    parser.add_argument("--fused", default=str(DEFAULT_FUSED))
    parser.add_argument("--backend", default="auto",
                        choices=["auto", "openai", "ollama", "offline"])
    parser.add_argument("--model", default=None, help="Modelo LLM (base_url/model por env).")
    parser.add_argument("--stop-z", type=float, default=2.0)
    parser.add_argument("--stop-atr-x", type=float, default=1.5)
    parser.add_argument("--tp-quantile", type=float, default=0.70)
    parser.add_argument("--min-payoff", type=float, default=1.5)
    parser.add_argument("--min-vertical", type=int, default=45)
    parser.add_argument("--max-vertical", type=int, default=120)
    args = parser.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")

    if args.backend == "auto":
        auditor = build_auditor("auto")
    elif args.backend == "offline":
        auditor = build_auditor("offline")
    elif args.backend == "ollama":
        auditor = build_auditor("ollama")
    else:
        auditor = OpenAICompatBackend(model=args.model) if args.model else build_auditor("openai")

    barriers = TripleBarrierEngine(
        sequences_path=args.sequences,
        fused_path=args.fused,
        stop_z_mult=args.stop_z,
        stop_atr_x=args.stop_atr_x,
        tp_quantile=args.tp_quantile,
        min_payoff_ratio=args.min_payoff,
        min_vertical=args.min_vertical,
        max_vertical=args.max_vertical,
    )
    committee = RiskCommittee(auditor, barriers, input_path=args.input, output_path=args.output)
    committee.run()
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    raise SystemExit(main())
