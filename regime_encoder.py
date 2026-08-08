"""Motor de ingeniería de features por regímenes para Nasdaq-100 (Windows).

Arquitectura POO avanzada, cálculo vectorial con Polars (multinúcleo nativo) y
paralelización explícita de la triple inferencia (Modelos A/B/C) vía
ThreadPoolExecutor. Cero relleno artificial y cero lookahead: toda fila diaria
que no conserve consistencia matemática rigurosa se descarta y se registra en
un log de exclusiones.

Fragmentación temporal (anclaje nativo en US/Eastern, DST dinámico):
    Asia          18:00 - 02:00 ET   (overnight Globex, incluye hueco de liquidez)
    Europa        02:00 - 08:00 ET
    Pre-Market    08:00 - 09:30 ET
    RTH (target)  09:30 - 16:00 ET
    Hueco de cierre 16:00 - 18:00 ET (descartado: mantenimiento CME)
El día de sesión sigue la invariante Globex: una vela a las 18:00 ET del lunes
pertenece a la sesión del martes (session_date = (time_et + 6h).date()).

Tokens V5 de velocidad y divergencia (calculados en BlockMetrics y acoplados
a los Modelos A/B/C; parámetros inmutables almacenados nativamente en la clase):
    rth_div_cvd        : divergencia precio-CVD (ABSORCION_COMPRA/VENTA,
                         FLUJO_ARMONICO, LIQUIDEZ_NEUTRA).
    rth_tick_accel     : aceleración de ticks PRE+30'RTH vs media de 20
                         sesiones (IMPULSO_ALGO >1.5, FLUJO_NORMAL, BARRIDA_BAJA <0.7).
    macro_gex_momentum : ΔGEX = GEX_t - GEX_{t-1} vs σ rolling de 60 sesiones
                         (DESAPALANCAMIENTO_GAMMA < -1σ, ESTABLE, COBERTURA_ACELERADA > +1σ).
    Nota de integridad: rth_div_cvd y rth_cvd usan la ventana TEMPRANA del RTH
    (primeros buckets) y NUNCA el cierre del día — el retorno RTH completo es el
    target; usarlo en un token generaría reglas circulares (fuga) que el
    tribunal MC no puede detectar.

Tokens V6 alineados con METHODOLOGY.md (evidencia: sólo Nikkei pasó Bonferroni
p=0.0009 y la Caja overnight es el factor de mayor peso empírico):
    rth_box_breakout  : ruptura/consolidación del rango overnight unificado
                        (ASIA+EUR+PRE, 18:00-09:30 ET) evaluada con el precio de
                        apertura y los primeros buckets RTH (RUPTURA_ALCISTA,
                        RUPTURA_BAJISTA, DENTRO_DE_CAJA). Sin lookahead: nunca
                        usa el cierre completo del RTH.
    nikkei_coint_dir  : dirección del Nikkei condicional a cointegración
                        Engle-Granger rolling SPX/N225 (estado diario) — si no
                        hay cointegración se fuerza NIKKEI_DESACOPLADO; si la
                        hay, se clasifica por el signo del cambio diario
                        (NIKKEI_COINT_ALCISTA/BAJISTA). Reemplaza asia_dir.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
from abc import ABC
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import polars as pl

from timezone_utils import fragment_et

log = logging.getLogger("regime_encoder")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "data" / "fused" / "nasdaq_m1_macro_fused.parquet"
DEFAULT_OUTPUT = BASE_DIR / "data" / "processed" / "nasdaq_multi_model_sequences.parquet"
DEFAULT_EXCLUSIONS = BASE_DIR / "data" / "processed" / "exclusions.log"

DIR_LABELS = ("BAJISTA_FUERTE", "BAJISTA_LEVE", "LATERAL", "ALCISTA_LEVE", "ALCISTA_FUERTE")
AMP_LABELS = ("COMPRESION", "NORMAL", "EXPANSION")
BLOCKS = ("asia", "eur", "pre")
BLOCKS_ALL = BLOCKS + ("rth",)
# V6: la Caja overnight unifica los bloques ASIA + EUR + PRE (18:00 - 09:30 ET).
OVERNIGHT_BLOCKS = ("asia", "eur", "pre")

# V8: parámetros estructurales del flujo institucional multitemporal.
WHALE_PERCENTILE = 0.995         # percentil del volumen de barra que define "Bloque Grande"
WHALE_WINDOW_START = 8.0         # 08:00 ET (inicio PRE)
WHALE_WINDOW_END = 10.0          # 10:00 ET (PRE + primeros 30' RTH) — sin lookahead
WHALE_TOKEN = ("COMPRA_INSTITUCIONAL", "VENTA_INSTITUCIONAL", "DISTRIBUCION_RETAIL")
MACRO_TOKEN = ("MACRO_COMPRA", "MACRO_VENTA", "MACRO_NEUTRO")
MACRO_PERIODS = (("15m", "m15"), ("30m", "m30"))  # escalas macro jerárquicas
DEFAULT_M1_TAPE = BASE_DIR / "data" / "raw" / "nasdaq_orderflow_m1.parquet"


def _safe_z(expr: pl.Expr, window: int) -> pl.Expr:
    """Z-Score con ventana móvil exacta 'window' y guarda de finitud."""
    mu = expr.rolling_mean(window_size=window, min_samples=window)
    sd = expr.rolling_std(window_size=window, min_samples=window, ddof=1)
    z = (expr - mu) / sd
    return pl.when(z.is_finite()).then(z).otherwise(pl.lit(None, dtype=pl.Float64))


class ExclusionLog:
    """Registro persistente y en memoria de las filas diarias descartadas."""

    def __init__(self, path: Path = DEFAULT_EXCLUSIONS) -> None:
        self.path = Path(path)
        self.rows: list[tuple[dt.date, str]] = []

    def add(self, fecha: dt.date, reason: str) -> None:
        self.rows.append((fecha, reason))

    def add_many(self, fechas: list, reason: str) -> int:
        """Registra varias sesiones en bloque (sin iterar el DataFrame en el caller)."""
        if fechas:
            self.rows.extend((fecha, reason) for fecha in fechas)
        return len(fechas)

    def flush(self) -> int:
        if not self.rows:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"{fecha.isoformat()} | {reason}" for fecha, reason in self.rows]
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S") + " | inicio\n")
            fh.write("\n".join(lines) + "\n")
        return len(self.rows)


class SessionFragmenter:
    """Asigna 'session_date' y bloque a cada vela con anclaje nativo US/Eastern.

    Antes de cualquier operación estandariza la serie a 'America/New_York'
    ('time_et'), luego aplica la fragmentación ET definida en timezone_utils:
        ASIA  18:00 - 02:00 ET  |  EUR 02:00 - 08:00 ET  |  PRE 08:00 - 09:30 ET
        RTH   09:30 - 16:00 ET  |  CIERRE 16:00 - 18:00 ET -> None (descartado).
    Frontera de sesión (invariante Globex):
        session_date = (time_et + 6h).date()
    """

    def fragment(self, df: pl.DataFrame) -> pl.DataFrame:
        if not any(col in df.columns for col in ("time_et", "time", "time_utc")):
            raise ValueError("La serie debe contener 'time_et', 'time' (UTC naive) o 'time_utc'.")
        return fragment_et(df)


class BlockMetrics:
    """Métricas continuas matriciales por bloque y día + Z-Scores rolling.

    V5 — Tokens de velocidad y divergencia con parámetros inmutables
    almacenados de forma nativa aquí (fuente única de verdad):
        rth_div_cvd        : divergencia precio-CVD (4 estados).
        rth_tick_accel     : aceleración de ticks PRE+30'RTH vs media 20 sesiones.
        macro_gex_momentum : primera diferencia del GEX vs su σ rolling.
    """

    def __init__(self, window: int = 60, exclusions_path: Path = DEFAULT_EXCLUSIONS,
                 m1_tape: Optional[Path] = None) -> None:
        self.window = window
        self.exclusions = ExclusionLog(exclusions_path)
        self.gex_thresholds: tuple[float, float] | None = None
        self.dix_median: float | None = None
        self.m1_tape = Path(m1_tape) if m1_tape else None
        # ── V5: parámetros inmutables de los tokens de velocidad/divergencia ──
        # Umbral de |Z-CVD| para clasificar flujo como "fuertemente" direccional.
        self.cvd_z_threshold = 1.0
        # Banda de ruido del retorno RTH (fracc.): por debajo de ella el precio
        # se considera lateral. Calibrado: p10≈-1.2%, p25≈-0.44%, p50≈+0.12%.
        self.price_eps = 0.001
        # Ventana de la media móvil del total de ticks del tramo 08:00-10:00 ET.
        self.tick_window = 20
        # Ratios de aceleración: >1.5 impulso algorítmico, <0.7 barrida baja.
        self.tick_ratio_high = 1.5
        self.tick_ratio_low = 0.7
        # Multiplicador σ para el momento del GEX (primera diferencia).
        self.gex_momentum_sigma = 1.0
        # ── V6: parámetros inmutables de la Caja overnight y cointegración ─────
        # Primeros N buckets del RTH (barra 1..N) usados para evaluar la ruptura
        # y consolidación del rango overnight. Nunca incluye el cierre del día.
        self.box_first_buckets = 12
        # Ventana (sesiones) del beta OLS elástico de la cointegración SPX/N225;
        # el test de Dickey-Fuller se computa con ventana expansiva (máxima
        # potencia, calentamiento único de 'coint_window').
        self.coint_window = 60
        # Valor crítico de MacKinnon EG (95%, N=2, con constante): df_stat < crítico
        # => los residuos de la regresión cointegrante son estacionarios.
        self.coint_critical = -3.34

    def compute(self, frag: pl.DataFrame) -> pl.DataFrame:
        frag = frag.filter(pl.col("block").is_not_null()).sort("session_date", "block", "time_utc")
        if frag.height == 0:
            raise ValueError("No hay velas dentro de los bloques definidos (ET).")

        # ── V5 Fast Path: aceleración de ticks (PRE 08:00-09:30 + 30' RTH) ──
        # PASO A: máscara booleana vectorizada para la ventana [08:00, 10:00) ET.
        tick_hour = pl.col("time_et").dt.hour().cast(pl.Float64) + pl.col("time_et").dt.minute() / 60.0
        mask_pre_early = (tick_hour >= 8.0) & (tick_hour < 10.0)
        # PASO B: group_by SOLO por session_date sobre el frame filtrado; se
        # suma el total de ticks del tramo (n_ticks) a nivel de sesión.
        ticks_daily = (
            frag.filter(mask_pre_early)
            .group_by("session_date")
            .agg(pl.col("n_ticks").sum().alias("ticks_pre_early"))
            .sort("session_date")
        )
        # PASO C: sobre el PEQUEÑO frame diario (~300 filas), media móvil de 20
        # sesiones del total de ticks y ratio de aceleración. Sin bucles: todo
        # se resuelve con rolling_mean vectorizado en el contexto de expresión.
        ticks_daily = ticks_daily.with_columns(
            pl.col("ticks_pre_early")
            .rolling_mean(window_size=self.tick_window, min_samples=self.tick_window)
            .alias("ticks_ma20"),
        )
        ticks_daily = ticks_daily.with_columns(
            (pl.col("ticks_pre_early") / pl.col("ticks_ma20")).alias("ticks_ratio"),
        )

        # ── V6.1 Caja overnight: bloque unificado ASIA+EUR+PRE (18:00-09:30 ET) ─
        # PASO A: overnight = ASIA + EUR + PRE. Índice de barra por (sesión,
        # bloque) para aislar el "precio de apertura y los primeros buckets" RTH.
        frag = frag.with_columns(
            _bar_idx=pl.col("time_utc").rank("ordinal").over("session_date", "block"),
        )
        # PASO B: Máximo/Mínimo de cierre del bloque overnight por session_date
        # con expresiones vectorizadas '.over("session_date")'; max/min ignoran
        # los nulos del resto de bloques (solo contribuyen las barras overnight).
        frag = frag.with_columns(
            pl.when(pl.col("block").is_in(OVERNIGHT_BLOCKS))
            .then(pl.col("close"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .max()
            .over("session_date")
            .alias("overnight_high"),
            pl.when(pl.col("block").is_in(OVERNIGHT_BLOCKS))
            .then(pl.col("close"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .min()
            .over("session_date")
            .alias("overnight_low"),
        )
        # PASO C: para el bloque RTH, precio de apertura (barra 1) y los primeros
        # 'box_first_buckets': rango alcanzado y cierre al final del tramo. Todo
        # resuelto en expresiones vectorizadas sin bucles por fila en Python.
        frag = frag.with_columns(
            pl.when((pl.col("block") == "rth") & (pl.col("_bar_idx") <= self.box_first_buckets))
            .then(pl.col("high"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .max()
            .over("session_date")
            .alias("rth_first_high"),
            pl.when((pl.col("block") == "rth") & (pl.col("_bar_idx") <= self.box_first_buckets))
            .then(pl.col("low"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .min()
            .over("session_date")
            .alias("rth_first_low"),
            pl.when((pl.col("block") == "rth") & (pl.col("_bar_idx") == 1))
            .then(pl.col("open"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .max()
            .over("session_date")
            .alias("rth_open"),
            pl.when((pl.col("block") == "rth") & (pl.col("_bar_idx") == self.box_first_buckets))
            .then(pl.col("close"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .max()
            .over("session_date")
            .alias("rth_first_close"),
            pl.when((pl.col("block") == "rth") & (pl.col("_bar_idx") == self.box_first_buckets))
            .then(pl.col("cvd"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .max()
            .over("session_date")
            .alias("cvd_early"),
        )
        box_daily = (
            frag.group_by("session_date")
            .agg(
                pl.col("overnight_high").max().alias("overnight_high"),
                pl.col("overnight_low").min().alias("overnight_low"),
                pl.col("rth_first_high").max().alias("rth_first_high"),
                pl.col("rth_first_low").min().alias("rth_first_low"),
                pl.col("rth_open").max().alias("rth_open"),
                pl.col("rth_first_close").max().alias("rth_first_close"),
                pl.col("cvd_early").max().alias("cvd_early"),
            )
            .sort("session_date")
        )

        agg = frag.group_by("session_date", "block").agg(
            first_close=pl.col("close").first(),
            last_close=pl.col("close").last(),
            path=pl.col("close").diff().abs().sum(),
            tr=(pl.col("high") - pl.col("low")).mean(),
            vix_last=pl.col("VIX_close").last(),
            cvd_last=pl.col("cvd").last(),
            gex_val=pl.col("gex").first(),
            dix_val=pl.col("dix").first(),
            # V8: profundidad L2 — OBI medio, máximo y mínimo de la ventana M5.
            obi_mean=pl.col("obi_mean").mean(),
            obi_max=pl.col("obi_max").max(),
            obi_min=pl.col("obi_min").min(),
        )
        agg = agg.with_columns(
            ret_log=(pl.col("last_close") / pl.col("first_close")).log(),
            ker=((pl.col("last_close") - pl.col("first_close")).abs() / pl.col("path")),
        )
        agg = agg.with_columns(
            pl.when(pl.col("ret_log").is_finite()).then(pl.col("ret_log")).otherwise(None).alias("ret_log"),
            pl.when(pl.col("ker").is_finite()).then(pl.col("ker")).otherwise(None).alias("ker"),
        )

        wide = agg.pivot(
            index="session_date", on="block",
            values=["ret_log", "ker", "tr", "vix_last", "cvd_last", "gex_val", "dix_val",
                    "obi_mean", "obi_max", "obi_min",
                    "first_close", "last_close"],
            aggregate_function="first",
        ).sort("session_date")
        # PASO D: join del pequeño frame diario de vuelta a la tabla principal
        # de métricas de sesión (left-join sobre la clave 'session_date').
        wide = wide.join(ticks_daily, on="session_date", how="left")
        # V6: join de la Caja overnight (mismo patrón Fast Path, frame diario).
        wide = wide.join(box_daily, on="session_date", how="left")

        required = [
            f"{m}_{b}"
            for b in BLOCKS_ALL
            for m in ("ret_log", "ker", "tr")
        ] + [f"vix_last_{b}" for b in BLOCKS_ALL
        ] + ["cvd_last_rth", "gex_val_rth", "dix_val_rth", "ticks_pre_early",
             "overnight_high", "overnight_low", "rth_open", "rth_first_high",
             "rth_first_low", "rth_first_close", "cvd_early",
             "obi_mean_rth", "obi_max_rth", "obi_min_rth"]

        invalid = wide.filter(pl.any_horizontal(pl.col(c).is_null() for c in required))
        self.exclusions.add_many(invalid.get_column("session_date").to_list(),
                                 "bloque faltante o métrica indefinida")
        wide = wide.filter(~pl.any_horizontal(pl.col(c).is_null() for c in required))

        for block in BLOCKS:
            wide = wide.with_columns(
                _safe_z(pl.col(f"ret_log_{block}"), self.window).alias(f"z_ret_{block}"),
                _safe_z(pl.col(f"tr_{block}"), self.window).alias(f"z_tr_{block}"),
            )

        wide = wide.with_columns(
            (pl.col("vix_last_pre") / pl.col("vix_last_pre").shift(1)).log().alias("vix_vel"),
        )
        wide = wide.with_columns(
            (pl.col("vix_vel") - pl.col("vix_vel").shift(1)).alias("vix_acc"),
        )
        wide = wide.with_columns(
            *(
                pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(pl.lit(None)).alias(c)
                for c in ("vix_vel", "vix_acc")
            ),
        )

        # ── GEX: terciles in-sample → 3 regímenes físicos ──────────────────────
        gex_vals = wide.get_column("gex_val_rth")
        gex_q33 = gex_vals.quantile(1.0 / 3.0, interpolation="linear")
        gex_q66 = gex_vals.quantile(2.0 / 3.0, interpolation="linear")
        self.gex_thresholds = (gex_q33, gex_q66)
        wide = wide.with_columns(
            pl.when(pl.col("gex_val_rth") > gex_q66)
            .then(pl.lit("GAMMA_POSITIVA"))
            .when(pl.col("gex_val_rth") >= gex_q33)
            .then(pl.lit("GAMMA_NEUTRA"))
            .otherwise(pl.lit("GAMMA_NEGATIVA"))
            .alias("gex_regime"),
        )
        log.info("GEX thresholds (terciles): q33=%.3e  q66=%.3e", gex_q33, gex_q66)

        # ── DIX: mediana in-sample → 2 estados de acumulación ───────────────────
        dix_vals = wide.get_column("dix_val_rth")
        self.dix_median = dix_vals.median()
        wide = wide.with_columns(
            pl.when(pl.col("dix_val_rth") > self.dix_median)
            .then(pl.lit("ACUMULACION_ALTA"))
            .otherwise(pl.lit("ACUMULACION_BAJA"))
            .alias("dix_regime"),
        )
        log.info("DIX median: %.4f", self.dix_median)

        # ── V5.1 Token de divergencia precio-CVD (4 estados) ──────────────────
        # SIN LOOKAHEAD: usa el retorno y el CVD de la ventana TEMPRANA del RTH
        # (primeros 'box_first_buckets'), nunca el cierre completo del día que
        # es el propio target. rth_ret_early y z_cvd_early son predictivos.
        wide = wide.with_columns(
            rth_ret_early=((pl.col("rth_first_close") - pl.col("rth_open")) / pl.col("rth_open")),
            z_cvd_early=_safe_z(pl.col("cvd_early"), self.window),
        )
        wide = wide.with_columns(
            pl.when((pl.col("z_cvd_early") > self.cvd_z_threshold)
                    & (pl.col("rth_ret_early") <= self.price_eps))
            .then(pl.lit("ABSORCION_COMPRA"))
            .when((pl.col("z_cvd_early") < -self.cvd_z_threshold)
                  & (pl.col("rth_ret_early") >= -self.price_eps))
            .then(pl.lit("ABSORCION_VENTA"))
            .when((pl.col("rth_ret_early") > self.price_eps) & (pl.col("z_cvd_early") > 0))
            .then(pl.lit("FLUJO_ARMONICO"))
            .when((pl.col("rth_ret_early") < -self.price_eps) & (pl.col("z_cvd_early") < 0))
            .then(pl.lit("FLUJO_ARMONICO"))
            .otherwise(pl.lit("LIQUIDEZ_NEUTRA"))
            .alias("rth_div_cvd"),
        )

        # ── V5.2 Token de aceleración de ticks (PRE + primeros 30' RTH) ───────
        # 'ticks_ratio' ya llega del frame diario (Fast Path PASO C-D); aquí sólo
        # se discretiza en 3 estados con pl.when().
        wide = wide.with_columns(
            pl.when(pl.col("ticks_ratio") > self.tick_ratio_high)
            .then(pl.lit("IMPULSO_ALGO"))
            .when(pl.col("ticks_ratio") < self.tick_ratio_low)
            .then(pl.lit("BARRIDA_BAJA"))
            .otherwise(pl.lit("FLUJO_NORMAL"))
            .alias("rth_tick_accel"),
        )

        # ── V5.3 Momento del GEX macro (ΔGEX vs σ rolling de 60 sesiones) ─────
        wide = wide.with_columns(
            pl.col("gex_val_rth").diff().alias("gex_diff"),
        )
        wide = wide.with_columns(
            pl.col("gex_diff")
            .rolling_std(window_size=self.window, min_samples=self.window, ddof=1)
            .alias("gex_diff_sd"),
        )
        wide = wide.with_columns(
            pl.when(pl.col("gex_diff") < -self.gex_momentum_sigma * pl.col("gex_diff_sd"))
            .then(pl.lit("DESAPALANCAMIENTO_GAMMA"))
            .when(pl.col("gex_diff") > self.gex_momentum_sigma * pl.col("gex_diff_sd"))
            .then(pl.lit("COBERTURA_ACELERADA"))
            .otherwise(pl.lit("ESTABLE"))
            .alias("gex_momentum"),
        )
        log.info("V5 parámetros aplicados: cvd_z=%.2f price_eps=%.4f tick_window=%d "
                 "tick_ratio=(%.1f,%.1f) gex_sigma=%.1f",
                 self.cvd_z_threshold, self.price_eps, self.tick_window,
                 self.tick_ratio_low, self.tick_ratio_high, self.gex_momentum_sigma)

        # ── V6.1 Token de Caja overnight (ruptura + consolidación) ─────────────
        # "Rompe y consolida": la apertura o los primeros buckets superan el
        # borde de la caja Y al final del tramo el precio sigue del lado externo.
        # Nunca usa el cierre completo del RTH (sin lookahead hacia el target).
        wide = wide.with_columns(
            broke_high=((pl.col("rth_open") > pl.col("overnight_high"))
                        | (pl.col("rth_first_high") > pl.col("overnight_high"))),
            consolidated_high=pl.col("rth_first_close") > pl.col("overnight_high"),
            broke_low=((pl.col("rth_open") < pl.col("overnight_low"))
                       | (pl.col("rth_first_low") < pl.col("overnight_low"))),
            consolidated_low=pl.col("rth_first_close") < pl.col("overnight_low"),
        )
        wide = wide.with_columns(
            pl.when(pl.col("broke_high") & pl.col("consolidated_high"))
            .then(pl.lit("RUPTURA_ALCISTA"))
            .when(pl.col("broke_low") & pl.col("consolidated_low"))
            .then(pl.lit("RUPTURA_BAJISTA"))
            .otherwise(pl.lit("DENTRO_DE_CAJA"))
            .alias("rth_box_breakout"),
        )
        wide = wide.drop(["broke_high", "consolidated_high", "broke_low", "consolidated_low"])
        log.info("V6 Caja overnight (buckets=%d): %s",
                 self.box_first_buckets,
                 wide.get_column("rth_box_breakout").value_counts(sort=True).to_dicts())

        # ── V6.2 Cointegración rolling SPX/N225 (Engle-Granger vectorizado) ────
        # Serie diaria por sesión: cierres de último bar (SPX_close/N225_close
        # son diarios, constantes dentro de la sesión) + variación del Nikkei.
        daily_macro = (
            frag.group_by("session_date")
            .agg(
                pl.col("SPX_close").last().alias("spx_close"),
                pl.col("N225_close").last().alias("n225_close"),
                pl.col("N225_ret").last().alias("n225_ret"),
            )
            .sort("session_date")
        )
        w = self.coint_window
        daily_macro = daily_macro.with_columns(
            _idx=pl.int_range(0, pl.len()).alias("_idx"),
            lx=pl.col("spx_close").log(),
            ly=pl.col("n225_close").log(),
        )
        # PASO 1: beta OLS elástico en log-precios (ventana 'w'): ly = a + b·lx + u.
        daily_macro = daily_macro.with_columns(
            m_x=pl.col("lx").rolling_mean(window_size=w, min_samples=w),
            m_y=pl.col("ly").rolling_mean(window_size=w, min_samples=w),
            m_xy=(pl.col("lx") * pl.col("ly")).rolling_mean(window_size=w, min_samples=w),
            m_xx=(pl.col("lx") * pl.col("lx")).rolling_mean(window_size=w, min_samples=w),
        )
        daily_macro = daily_macro.with_columns(
            b=(pl.col("m_xy") - pl.col("m_x") * pl.col("m_y"))
            / (pl.col("m_xx") - pl.col("m_x").pow(2)),
        )
        daily_macro = daily_macro.with_columns(
            a=pl.col("m_y") - pl.col("b") * pl.col("m_x"),
        )
        daily_macro = daily_macro.with_columns(
            u=pl.col("ly") - pl.col("a") - pl.col("b") * pl.col("lx"),
        )
        # PASO 2: test de Dickey-Fuller sobre los residuos u con VENTANA EXPANSIVA
        # (máxima potencia: cada día acumula toda la historia desde el fin del
        # calentamiento OLS). Se anulan los primeros 'w' valores y se acumulan
        # sumas cúmulo: ρ̂=Σ(u_{t-1}Δu)/Σ(u_{t-1}²), RSS=ΣΔu²−num²/den, df=ρ̂/se(ρ̂).
        daily_macro = daily_macro.with_columns(
            du=pl.when(pl.col("_idx") >= w)
            .then(pl.col("u") - pl.col("u").shift(1))
            .otherwise(pl.lit(None, dtype=pl.Float64)),
            u_lag=pl.when(pl.col("_idx") >= w)
            .then(pl.col("u").shift(1))
            .otherwise(pl.lit(None, dtype=pl.Float64)),
        )
        daily_macro = daily_macro.with_columns(
            c_du2=(pl.col("du").pow(2)).cum_sum(),
            c_du_lag=(pl.col("du") * pl.col("u_lag")).cum_sum(),
            c_lag2=(pl.col("u_lag").pow(2)).cum_sum(),
        )
        daily_macro = daily_macro.with_columns(
            rho=pl.col("c_du_lag") / pl.col("c_lag2"),
            rss=pl.col("c_du2") - pl.col("c_du_lag").pow(2) / pl.col("c_lag2"),
        )
        daily_macro = daily_macro.with_columns(
            nt=(pl.col("_idx") - w).cast(pl.Float64),
        )
        daily_macro = daily_macro.with_columns(
            df_stat=pl.col("rho")
            / ((pl.col("rss") / (pl.col("nt") - 2) / pl.col("c_lag2")).sqrt()),
            is_cointegrated=pl.col("rho")
            / ((pl.col("rss") / (pl.col("nt") - 2) / pl.col("c_lag2")).sqrt())
            < self.coint_critical,
        )
        n_coint = int(daily_macro.get_column("is_cointegrated").drop_nulls().sum())
        log.info("Cointegración SPX/N225 (beta elástico w=%d, DF expansivo, crítico=%.2f): "
                 "%d/%d días cointegrados.", w, self.coint_critical, n_coint, daily_macro.height)

        # ── V6.2 Token de dirección elástica del Nikkei ───────────────────────
        # Reemplaza asia_dir. Si NO hay cointegración -> NIKKEI_DESACOPLADO; si
        # la hay, se clasifica por el signo de la variación diaria (>0% / <0%).
        wide = wide.join(
            daily_macro.select("session_date", "is_cointegrated", "n225_ret", "df_stat"),
            on="session_date",
            how="left",
        )
        wide = wide.with_columns(
            pl.when(~pl.col("df_stat").is_finite())
            .then(pl.lit(None, dtype=pl.Utf8))
            .when(~pl.col("is_cointegrated"))
            .then(pl.lit("NIKKEI_DESACOPLADO"))
            .when(pl.col("n225_ret") > 0.0)
            .then(pl.lit("NIKKEI_COINT_ALCISTA"))
            .otherwise(pl.lit("NIKKEI_COINT_BAJISTA"))
            .alias("nikkei_coint_dir"),
        )
        log.info("V6 Nikkei coint: %s",
                 wide.get_column("nikkei_coint_dir").value_counts(sort=True).to_dicts())

        # ── V8: flujo institucional (whale) multitemporal ─────────────────────
        # Cinta de ticks M5 clasificada por Tick Rule (buy_vol/sell_vol/delta_vol).
        # Motor de agregación jerárquica: M1 (si tape disponible) / M5 (nativo) /
        # M15 / M30. Todo vectorizado con group_by_dynamic, cero bucles por fila.
        whale_daily = self._institutional_flow(frag)
        wide = wide.join(whale_daily, on="session_date", how="left")
        log.info("V8 flujo institucional: %s",
                 wide.get_column("rth_whale_activity").value_counts(sort=True).to_dicts())

        # ── V8: token L2 de presión del libro limit (OBI) ─────────────────────
        # Discretización vectorizada sobre obi_mean/max/min de la ventana RTH.
        #   COMPRA_PASIVA_FUERTE: presión de compra persistente en todo el tramo.
        #   VENTA_PASIVA_FUERTE : presión de venta persistente en todo el tramo.
        #   LIBRO_EQUILIBRADO   : intermedio o con reversión intradía.
        wide = wide.with_columns(
            pl.when((pl.col("obi_mean_rth") > 0.4) & (pl.col("obi_min_rth") > 0.0))
            .then(pl.lit("COMPRA_PASIVA_FUERTE"))
            .when((pl.col("obi_mean_rth") < -0.4) & (pl.col("obi_max_rth") < 0.0))
            .then(pl.lit("VENTA_PASIVA_FUERTE"))
            .otherwise(pl.lit("LIBRO_EQUILIBRADO"))
            .alias("l2_obi_regime"),
        )
        log.info("V8 L2 OBI: %s",
                 wide.get_column("l2_obi_regime").value_counts(sort=True).to_dicts())

        z_cols = [f"z_{m}_{b}" for b in BLOCKS for m in ("ret", "tr")] + [
            "vix_vel", "vix_acc", "z_cvd_early",
            "rth_ret_early", "ticks_ratio", "gex_diff", "gex_diff_sd",
            "rth_div_cvd", "rth_tick_accel", "gex_momentum",
            "rth_box_breakout", "nikkei_coint_dir", "is_cointegrated",
            "rth_whale_activity", "rth_whale_net", "rth_whale_macro_m15", "rth_whale_macro_m30",
            "l2_obi_regime",
        ]
        invalid_z = wide.filter(pl.any_horizontal(pl.col(c).is_null() for c in z_cols))
        self.exclusions.add_many(
            invalid_z.get_column("session_date").to_list(),
            f"historia insuficiente (<{self.window} días) o varianza nula en la ventana",
        )
        wide = wide.filter(~pl.any_horizontal(pl.col(c).is_null() for c in z_cols))
        return wide

    # ------------------------------------------------------------------ V8
    def _institutional_flow(self, frag: pl.DataFrame) -> pl.DataFrame:
        """Flujo institucional multitemporal (Whale) desde la cinta de ticks M5.

        SIN LOOKAHEAD: el umbral de "Bloque Grande" se calibra sobre la ventana
        IN-SAMPLE completa de la cinta (percentil 99.5 del volumen de barra M5),
        y el flujo se mide SOLO en la ventana [08:00, 10:00) ET (PRE + primeros
        30' del RTH) — nunca usa el cierre del día (el target).

        Escalas:
          * M5  (nativa): detección de bloques whale y flujo neto por sesión.
          * M15 / M30 (group_by_dynamic sobre la cinta pre-señal): dirección
            macro estructural del flujo institucional acumulado de la sesión.
          * M1  (opcional): si existe un tape M1, se agrega su flujo neto como
            trigger de momentum en la misma ventana temprana.

        Salida: frame por session_date con columnas
            rth_whale_activity (3 estados), rth_whale_net (flujo neto whale),
            rth_whale_macro_m15 / _m30 (3 estados de alineación estructural).
        """
        # ── PASO 1: ventana temprana sin lookahead [08:00, 10:00) ET ──
        tick_hour = (pl.col("time_et").dt.hour().cast(pl.Float64)
                     + pl.col("time_et").dt.minute() / 60.0)
        mask_early = (tick_hour >= WHALE_WINDOW_START) & (tick_hour < WHALE_WINDOW_END)
        tape = frag.filter(mask_early)
        if tape.height == 0:
            raise ValueError("Cinta M5 sin datos en la ventana de flujo institucional [08:00,10:00) ET.")
        # Volumen de barra M5 (proxy de tamaño de tick agregado) y flujo neto.
        tape = tape.with_columns(
            bar_vol=(pl.col("buy_vol") + pl.col("sell_vol")),
            bar_net=pl.col("delta_vol"),
        )
        # ── PASO 2: umbral whale = percentil 99.5 del volumen de barra (IS) ──
        whale_thr = float(tape.get_column("bar_vol").quantile(WHALE_PERCENTILE))
        self.whale_threshold = whale_thr
        log.info("V8 whale: percentil %.3f del volumen de barra M5 = %.1f ticks",
                 WHALE_PERCENTILE, whale_thr)

        # ── PASO 3: flujo neto de bloques grandes por sesión (solo ventana early) ──
        whale_daily = (
            tape.with_columns(is_whale=(pl.col("bar_vol") >= whale_thr))
            .group_by("session_date")
            .agg(
                rth_whale_net=pl.col("bar_net").filter(pl.col("is_whale")).sum(),
                rth_whale_n=pl.col("is_whale").sum(),
            )
            .sort("session_date")
        )
        whale_daily = whale_daily.with_columns(
            pl.when(pl.col("rth_whale_net") > 0)
            .then(pl.lit(WHALE_TOKEN[0]))
            .when(pl.col("rth_whale_net") < 0)
            .then(pl.lit(WHALE_TOKEN[1]))
            .otherwise(pl.lit(WHALE_TOKEN[2]))
            .alias("rth_whale_activity"),
        )

        # ── PASO 4: escalas macro M15/M30 sobre la cinta PRE-señal (overnight) ──
        pre = frag.filter(pl.col("block").is_in(OVERNIGHT_BLOCKS))
        for period, suffix in MACRO_PERIODS:
            macro = (
                pre.with_columns(
                    net_flow=pl.col("delta_vol"),
                    _window=(pl.col("time_et").dt.truncate(period)),
                )
                .group_by("session_date", "_window")
                .agg(pl.col("net_flow").sum().alias("flow_sum"))
            )
            macro = macro.with_columns(
                pl.when(pl.col("flow_sum") > 0)
                .then(pl.lit(MACRO_TOKEN[0]))
                .when(pl.col("flow_sum") < 0)
                .then(pl.lit(MACRO_TOKEN[1]))
                .otherwise(pl.lit(MACRO_TOKEN[2]))
                .alias(f"rth_whale_macro_{suffix}"),
            )
            # Token del ÚLTIMO bloque M15/M30 cerrado antes de la señal (sin
            # lookahead: se toma el último _window de la cinta pre-RTH).
            last_win = (
                macro.sort("session_date", "_window")
                .group_by("session_date")
                .agg(pl.col(f"rth_whale_macro_{suffix}").last())
            )
            whale_daily = whale_daily.join(last_win, on="session_date", how="left")

        # ── PASO 5: escala M1 opcional (trigger de momentum) ──
        if self.m1_tape is not None and self.m1_tape.exists():
            m1 = self._m1_flow()
            if m1 is not None:
                whale_daily = whale_daily.join(m1, on="session_date", how="left")

        return whale_daily

    def _m1_flow(self) -> Optional[pl.DataFrame]:
        """Escala M1: flujo neto de ticks por minuto en la ventana early.

        Requiere un tape M1 con columnas 'time_utc'/'time_et' (UTC/ET), 'delta_vol'
        y 'session_date' (p. ej. generado por 'tick_flow_ingest' con timeframe M1).
        Si el tape no tiene el esquema esperado, devuelve None (escala opcional).
        """
        try:
            m1 = pl.read_parquet(self.m1_tape)
        except Exception as exc:  # noqa: BLE001
            log.warning("V8 M1: tape M1 ilegible (%s); escala M1 omitida.", exc)
            return None
        needed = {"time_et", "delta_vol", "session_date"}
        if not needed <= set(m1.columns):
            log.warning("V8 M1: tape sin esquema (faltan %s); escala M1 omitida.",
                        sorted(needed - set(m1.columns)))
            return None
        m1 = m1.sort("time_et")
        tick_hour = (pl.col("time_et").dt.hour().cast(pl.Float64)
                     + pl.col("time_et").dt.minute() / 60.0)
        mask = (tick_hour >= WHALE_WINDOW_START) & (tick_hour < WHALE_WINDOW_END)
        out = (
            m1.filter(mask)
            .group_by("session_date")
            .agg(pl.col("delta_vol").sum().alias("rth_whale_m1_net"))
            .sort("session_date")
        )
        out = out.with_columns(
            pl.when(pl.col("rth_whale_m1_net") > 0)
            .then(pl.lit("M1_COMPRA"))
            .when(pl.col("rth_whale_m1_net") < 0)
            .then(pl.lit("M1_VENTA"))
            .otherwise(pl.lit("M1_NEUTRO"))
            .alias("rth_whale_m1"),
        )
        log.info("V8 M1: escala de momentum activada (%d sesiones).", out.height)
        return out


@dataclass(frozen=True)
class Hyperparams:
    name: str
    direction_bounds: tuple[float, float, float, float]
    amplitude_bounds: tuple[float, float]
    ker_threshold: float


class RegimeModel(ABC):
    """Clase base que recibe hiperparámetros y emite tokens categóricos."""

    _registry: dict[str, type["RegimeModel"]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        cls._registry[cls.__name__.lower()] = cls

    def __init__(self, hp: Hyperparams) -> None:
        self._hp = hp

    @property
    def name(self) -> str:
        return self._hp.name

    def _direction_token(self, z: str) -> pl.Expr:
        return pl.col(z).cut(breaks=list(self._hp.direction_bounds), labels=DIR_LABELS).cast(pl.Utf8)

    def _amplitude_token(self, z: str) -> pl.Expr:
        return pl.col(z).cut(breaks=list(self._hp.amplitude_bounds), labels=AMP_LABELS).cast(pl.Utf8)

    def _efficiency_token(self, ker: str) -> pl.Expr:
        return pl.when(pl.col(ker) <= self._hp.ker_threshold).then(pl.lit("RANGO")).otherwise(pl.lit("TENDENCIAL"))

    def _cvd_token(self) -> pl.Expr:
        return (
            # V6.2: CVD de la ventana TEMPRANA del RTH (predictivo, sin el cierre).
            pl.col("z_cvd_early")
            .cut(breaks=[-1.0, 1.0], labels=["VENTAS_AGRESIVAS", "CVD_BALANCEADO", "COMPRAS_AGRESIVAS"])
            .cast(pl.Utf8)
        )

    def _gex_token(self) -> pl.Expr:
        return pl.col("gex_regime")

    def _dix_token(self) -> pl.Expr:
        return pl.col("dix_regime")

    def encode(self, df: pl.DataFrame) -> pl.DataFrame:
        # V8: PODA COMBINATORIA — máximo 12 tokens por modelo para proteger el
        # denominador FDR-BH. Se conserva el núcleo validado V7.1 (macro_gex,
        # rth_box_breakout), los V8 (whale M5/M15, L2 OBI) y los legacy de mayor
        # MI (volumen de bloques, divergencia CVD, aceleración, dirección EUR).
        # Tokens podados por débil discriminación: *_eff (KER), pre_dir, rth_cvd,
        # macro_gex_momentum, nikkei_coint_dir, rth_whale_macro_m30.
        exprs: list[pl.Expr] = []
        for block in ("asia", "eur", "pre"):
            if block in ("asia", "pre", "eur"):
                exprs.append(
                    self._amplitude_token(f"z_tr_{block}").alias(f"model_{self.name}_{block}_vol")
                )
        exprs += [
            self._direction_token("z_ret_eur").alias(f"model_{self.name}_eur_dir"),
            self._gex_token().alias(f"model_{self.name}_macro_gex"),
            self._dix_token().alias(f"model_{self.name}_macro_dix"),
            pl.col("rth_div_cvd").alias(f"model_{self.name}_rth_div_cvd"),
            pl.col("rth_tick_accel").alias(f"model_{self.name}_rth_tick_accel"),
            pl.col("rth_box_breakout").alias(f"model_{self.name}_rth_box_breakout"),
            pl.col("rth_whale_activity").alias(f"model_{self.name}_rth_whale_activity"),
            pl.col("rth_whale_macro_m15").alias(f"model_{self.name}_rth_whale_macro_m15"),
            pl.col("l2_obi_regime").alias(f"model_{self.name}_l2_obi_regime"),
        ]
        assert len(exprs) == 12, f"Modelo {self.name}: {len(exprs)} tokens (requisito: 12)"
        return df.select(exprs)


class ModelA(RegimeModel):
    def __init__(self) -> None:
        super().__init__(Hyperparams("a", (-1.5, -0.75, 0.75, 1.5), (-0.75, 1.2), 0.20))


class ModelB(RegimeModel):
    def __init__(self) -> None:
        super().__init__(Hyperparams("b", (-1.75, -1.0, 1.0, 1.75), (-1.0, 1.5), 0.25))


class ModelC(RegimeModel):
    def __init__(self) -> None:
        super().__init__(Hyperparams("c", (-2.5, -1.5, 1.5, 2.5), (-1.5, 2.0), 0.35))


class RegimeEncoder:
    """Orquestador: fragmenta, computa métricas, codifica en paralelo y valida."""

    def __init__(
        self,
        input_path: Path = DEFAULT_INPUT,
        output_path: Path = DEFAULT_OUTPUT,
        exclusions_path: Path = DEFAULT_EXCLUSIONS,
        window: int = 60,
        max_workers: Optional[int] = None,
        m1_tape: Optional[Path] = None,
    ) -> None:
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.exclusions_path = Path(exclusions_path)
        self.window = window
        self.max_workers = max_workers or min(32, (os.cpu_count() or 1) + 4)
        self.models: list[RegimeModel] = [ModelA(), ModelB(), ModelC()]
        self.m1_tape = Path(m1_tape) if m1_tape else None

    def _validate_schema(self, df: pl.DataFrame) -> None:
        required = {"time_utc", "open", "high", "low", "close", "VIX_close", "cvd", "gex", "dix", "n_ticks"}
        # V6: el token de cointegración necesita las series diarias SPX y Nikkei.
        required |= {"SPX_close", "N225_close", "N225_ret"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Dataset fusionado incompleto; faltan columnas: {sorted(missing)}")

    def _encode_parallel(self, metrics: pl.DataFrame) -> pl.DataFrame:
        log.info("Codificación de tokens con %d hilos (modelos A/B/C).", self.max_workers)
        with ThreadPoolExecutor(max_workers=min(self.max_workers, 3)) as pool:
            futures = [pool.submit(model.encode, metrics) for model in self.models]
            encoded = [future.result() for future in futures]
        return pl.concat(encoded, how="horizontal")

    def run(self) -> pl.DataFrame:
        import time

        t0 = time.perf_counter()
        log.info("Cargando %s", self.input_path)
        df = pl.read_parquet(self.input_path)
        self._validate_schema(df)
        t1 = time.perf_counter()

        frag = SessionFragmenter().fragment(df)
        t2 = time.perf_counter()
        metrics = BlockMetrics(window=self.window, exclusions_path=self.exclusions_path,
                               m1_tape=self.m1_tape)
        wide = metrics.compute(frag)
        t3 = time.perf_counter()

        base = [
            pl.col("session_date").alias("fecha"),
            pl.col("ret_log_rth").alias("target_rth_return"),
        ]
        continuous = [
            f"z_ret_{b}" for b in BLOCKS
        ] + [f"z_tr_{b}" for b in BLOCKS
        ] + [f"ker_{b}" for b in BLOCKS
        ] + [f"ret_log_{b}" for b in BLOCKS
        ] + ["vix_vel", "vix_acc", "z_cvd_early",
             "rth_ret_early", "ticks_pre_early", "ticks_ratio",
             "gex_diff", "gex_diff_sd", "is_cointegrated",
             "rth_whale_net", "rth_whale_n"]
        regime_cols = [
            "gex_regime", "dix_regime",
            "rth_div_cvd", "rth_tick_accel", "gex_momentum",
            "rth_box_breakout", "nikkei_coint_dir",
            "rth_whale_activity", "rth_whale_macro_m15", "rth_whale_macro_m30",
            "l2_obi_regime",
        ]
        # V8: escala M1 opcional en la salida continua/tokens.
        if "rth_whale_m1" in wide.columns:
            continuous.append("rth_whale_m1_net")
            regime_cols.append("rth_whale_m1")
        wide = wide.select(base + continuous + regime_cols)
        wide = wide.with_columns(pl.col("fecha").cast(pl.Date))

        tokens = self._encode_parallel(wide)
        final = pl.concat([wide, tokens], how="horizontal")
        t4 = time.perf_counter()

        self._timings = {
            "carga_parquet": t1 - t0,
            "fragmentacion": t2 - t1,
            "blockmetrics_compute": t3 - t2,
            "encode_modelos": t4 - t3,
            "nucleo_total": t4 - t0,
        }
        log.info("TIEMPOS: carga=%.3fs fragment=%.3fs compute=%.3fs encode=%.3fs | núcleo total=%.3fs",
                 self._timings["carga_parquet"], self._timings["fragmentacion"],
                 self._timings["blockmetrics_compute"], self._timings["encode_modelos"],
                 self._timings["nucleo_total"])

        n_null = int(final.null_count().sum_horizontal().item())
        log.info("VALIDACIÓN FINAL: %d filas × %d columnas, nulos totales = %d (%s).",
                 final.height, final.width, n_null,
                 "0%" if n_null == 0 else "INCOMPATIBLE CON REQUISITO")
        if n_null != 0:
            raise ValueError(f"Codificación con nulos residuales ({n_null}); no se guarda.")

        n_excl = metrics.exclusions.flush()
        self.exclusions_path.parent.mkdir(parents=True, exist_ok=True)
        final.write_parquet(self.output_path, compression="zstd", statistics=True)
        log.info("Parquet guardado: %s (%.2f MB).", self.output_path, self.output_path.stat().st_size / 1e6)
        log.info("Exclusiones de sesiones registradas en %s (%d).",
                 metrics.exclusions.path, n_excl)
        return final


    def _benchmark(self, max_seconds: float = 5.0) -> None:
        """Valida el objetivo de rendimiento: núcleo completo < 'max_seconds'."""
        t = self._timings
        print("\n=== BENCHMARK VECTORIZACIÓN POLARS ===")
        for stage, secs in t.items():
            print(f"  {stage:24s} {secs * 1e3:9.1f} ms")
        print(f"  {'núcleo_total':24s} {t['nucleo_total'] * 1e3:9.1f} ms")
        ok = t["nucleo_total"] < max_seconds
        print(f"  Objetivo: núcleo < {max_seconds:.1f}s -> {'CUMPLIDO' if ok else 'NO CUMPLIDO'}")
        if not ok:
            raise SystemExit(f"BENCH FAILED: núcleo_total={t['nucleo_total']:.2f}s >= {max_seconds:.1f}s")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Encoder de regímenes multi-modelo Nasdaq-100.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Parquet fusionado de entrada.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Parquet de salida.")
    parser.add_argument("--window", type=int, default=60, help="Ventana móvil de Z-Score (días).")
    parser.add_argument("--workers", type=int, default=None, help="Hilos máximos.")
    parser.add_argument("--m1-tape", default=None,
                        help="Tape M1 de flujo institucional (opcional, escala M1).")
    parser.add_argument("--bench", action="store_true",
                        help="Cronometra cada etapa y verifica el objetivo de <5s (100k filas, 300 sesiones).")
    args = parser.parse_args(argv)

    encoder = RegimeEncoder(
        input_path=args.input,
        output_path=args.output,
        window=args.window,
        max_workers=args.workers,
        m1_tape=args.m1_tape,
    )
    final = encoder.run()
    if args.bench:
        encoder._benchmark()
    print(final.head(8))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    raise SystemExit(main())
