"""Minería de reglas de asociación con tribunal estadístico (Windows).

Flujo:
    FASE 3  Split cronológico estricto 70/30. El bloque OOS se exporta a
            'oos_locked.parquet' y se elimina de RAM; la minería jamás lo toca.
    FASE 4  Por cada modelo (a/b/c): discretización temporal del target RTH,
            FP-Growth (mlxtend) con antecedentes = tokens Asia/Europa/Pre-Market
            y consecuente = clase RTH. Filtros base: soporte >= 5% y
            confianza > 65%.
    FASE 4.2 Deduplicación de señales anidadas (subset filtering): justo después
            de la extracción de FP-Growth se forman familias de reglas por clase
            de target que comparten antecedentes bajo subconjunto estricto; se
            conserva la raíz (antecedente más corto) salvo que un superconjunto
            demuestre un incremento de confianza > 10% respecto a la raíz.
            Esto reduce el denominador del ajuste de Bonferroni y elimina el
            doble conteo de un mismo evento macro.
    FASE 4.5 Tribunal estadístico vectorizado: UNA matriz global única de
            permutaciones del target (n_iter, n_sesiones) se genera una sola
            vez de forma nativa; la matriz de activaciones A (n_sesiones,
            n_candidatos) se multiplica contra ella en un único paso matricial.
            El p-value de todos los candidatos se estima en paralelo (segundos)
            y se corrige con control FDR Benjamini-Hochberg: se ordenan los
            p-values crudos, se asigna rango i=1..N, se computa el umbral
            crítico (i/N)*alpha y se declaran sobrevivientes las hipótesis con
            rango <= k_max (último p(i) <= (i/N)*alpha). Resolución mínima del
            tensor: p >= 1/n_iterations (p-value exacto del test permutacional).

    Poda V4 (contención del denominador Bonferroni):
            - MI >= 0.025 por token (los tokens estructurales siempre se protegen).
            - Filtro de frecuencia: ítems discretizados (col=valor) con soporte
              absoluto IS < 12% se eliminan antes de FP-Growth, salvo columnas
              estructurales core.

    V6 (alineado con METHODOLOGY.md):
            - 'nikkei_coint_dir' reemplaza al token estructural 'asia_dir'
              (dirección del Nikkei condicional a cointegración rolling SPX/N225).
            - 'rth_box_breakout' (Caja overnight) entra como token no estructural.

Salida: 'data/processed/validated_hypotheses.json' (Certezas In-Sample).
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
from scipy.stats import ttest_ind

from mlxtend.frequent_patterns import fpgrowth
from mlxtend.preprocessing import TransactionEncoder

log = logging.getLogger("rule_miner")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "data" / "processed" / "nasdaq_multi_model_sequences.parquet"
OOS_LOCKED = BASE_DIR / "data" / "processed" / "oos_locked.parquet"
OUTPUT_JSON = BASE_DIR / "data" / "processed" / "validated_hypotheses.json"

MODEL_PREFIXES = ("model_a_", "model_b_", "model_c_")
TARGET_COL = "target_rth_return"
TARGET_CLASS_COL = "target_rth_class"
TOKEN_BLOCKS = ("asia", "eur", "pre")
TOKEN_METRICS = ("dir", "vol", "eff")
# Tokens de microestructura (CVD, GEX, DIX) añadidos en V3.
MICRO_FEATURES = ("rth_cvd", "macro_gex", "macro_dix")
# V5: tokens de velocidad/divergencia (divergencia precio-CVD, aceleración de
# ticks, momento del GEX). No son estructurales: se someten al filtro MI y de
# frecuencia como el resto de features derivadas.
V5_FEATURES = ("rth_div_cvd", "rth_tick_accel", "macro_gex_momentum")
# V6: token de dirección del Nikkei condicional a cointegración Engle-Granger
# rolling SPX/N225 (reemplaza al token estructural de dirección de Asia).
NIKKEI_COINT_FEATURE = "nikkei_coint_dir"
# V6: Caja overnight — ruptura/consolidación del rango overnight (ASIA+EUR+PRE)
# en los primeros buckets RTH. No estructural: sometido al filtro MI/frecuencia.
V6_FEATURES = ("rth_box_breakout",)
# V8: PODA COMBINATORIA — cada modelo emite exactamente 12 tokens. Lista
# canónica en orden de emisión (debe coincidir con RegimeModel.encode):
#   [vol asia, vol eur, vol pre, eur_dir, macro_gex, macro_dix, rth_div_cvd,
#    rth_tick_accel, rth_box_breakout, rth_whale_activity, rth_whale_macro_m15,
#    l2_obi_regime]
# Se podan (débil discriminación): *_eff, pre_dir, rth_cvd, macro_gex_momentum,
# nikkei_coint_dir, rth_whale_macro_m30.
V8_MODEL_TOKENS = (
    "asia_vol", "eur_vol", "pre_vol", "eur_dir",
    "macro_gex", "macro_dix",
    "rth_div_cvd", "rth_tick_accel",
    "rth_box_breakout",
    "rth_whale_activity", "rth_whale_macro_m15",
    "l2_obi_regime",
)
V8_MODEL_TOKEN_COUNT = len(V8_MODEL_TOKENS)  # 12

MIN_SUPPORT = 0.05
MIN_CONFIDENCE = 0.65
# V4.5: resolución de 100k permutaciones. La asignación indexada de la matriz
# global 'perm_targets' (rng.permuted sobre broadcast) procesa esta expansión
# de forma nativa sin bucle por candidato; el p-value mínimo resoluble es
# estrictamente 1/100_000.
MC_ITERATIONS = 100_000
ALPHA = 0.05
IS_FRACTION = 0.70
# V4: umbral MI endurecido de forma mandatoria. Con él, sólo sobreviven
# tokens con capacidad real de discriminación; los tokens estructurales
# (bloque tiempo) se protegen SIEMPRE de forma independiente.
MIN_MI = 0.025
# V4: soporte mínimo absoluto (frac.) de un ítem discretizado (col=valor) en el
# set In-Sample. Los ítems hiper-específicos generan ruido combinatorio en
# FP-Growth e inflan el denominador de Bonferroni; se eliminan ANTES de la
# minería salvo que su columna sea estructural core.
MIN_ITEM_SUPPORT = 0.12

# Incremento mínimo de confianza para que un superconjunto anidado sobreviva
# a la poda de parsimonia frente a la raíz de su familia (subset filtering).
CONFIDENCE_IMPROVEMENT = 0.10

BULL_THRESHOLD = 0.005
BEAR_THRESHOLD = -0.005


def _token_columns(prefix: str, include_micro: bool = True) -> list[str]:
    """V8: lista canónica de 12 tokens por modelo (orden de emisión del encoder)."""
    return [f"{prefix}{token}" for token in V8_MODEL_TOKENS]


def _structural_columns(prefix: str) -> list[str]:
    """V8: tokens estructurales protegidos del filtro MI.

    En V8 se protege el núcleo validado V7.1 (macro_gex, rth_box_breakout) y la
    dirección EUR; el resto se somete al ranking de MI. Nota: nikkei_coint_dir
    ya no se emite por modelo en V8 (poda), aunque sigue como feature compartida.
    """
    protected = ("macro_gex", "rth_box_breakout", "eur_dir")
    return [f"{prefix}{t}" for t in V8_MODEL_TOKENS if t in protected]


def _discretize_target(returns: pl.Series) -> list[str]:
    return [
        "RTH_ALCISTA_FUERTE" if r > BULL_THRESHOLD
        else "RTH_BAJISTA_FUERTE" if r < BEAR_THRESHOLD
        else "RTH_LATERAL"
        for r in returns.to_list()
    ]


class MIFeatureSelector:
    """FASE 3.5: selección de features por Información Mutua (antes de FP-Growth).

    Calcula MI entre cada token categórico y la clase objetivo RTH. Elimina
    tokens cuyo score esté por debajo de '--min-mi', reduciendo el espacio de
    búsqueda y el denominador de Bonferroni. Los tokens estructurales (bloque
    tiempo) están protegidos y nunca se eliminan.
    """

    def __init__(self, min_mi: float = MIN_MI) -> None:
        self.min_mi = min_mi

    def rank(self, df: pl.DataFrame, token_cols: list[str]) -> list[tuple[str, float]]:
        from sklearn.feature_selection import mutual_info_classif
        from sklearn.preprocessing import OrdinalEncoder

        target = _discretize_target(df[TARGET_COL])
        label_map = {"RTH_ALCISTA_FUERTE": 0, "RTH_LATERAL": 1, "RTH_BAJISTA_FUERTE": 2}
        y = np.array([label_map[t] for t in target], dtype=np.int32)
        X_df = df.select(token_cols).to_pandas()
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_enc = enc.fit_transform(X_df)
        mi = mutual_info_classif(X_enc, y, discrete_features=True, random_state=42)
        return sorted(zip(token_cols, (float(v) for v in mi)), key=lambda x: x[1], reverse=True)

    def select(self, ranking: list[tuple[str, float]], structural_cols: list[str]) -> list[str]:
        structural = set(structural_cols)
        survive = {c for c, s in ranking if float(s) >= self.min_mi} | structural
        return [c for c, _ in ranking if c in survive]


@dataclass
class Rule:
    rule_id: str
    model: str
    antecedents: list[str] = field(default_factory=list)
    consequents: list[str] = field(default_factory=list)
    support: float = 0.0
    confidence: float = 0.0
    occurrences: int = 0
    win_rate: float = 0.0
    mean_return: float = 0.0
    p_raw: float = 1.0
    p_fdr: float = 1.0
    p_ttest: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "modelo": self.model,
            "antecedente_secuencia": self.antecedents,
            "consecuente": self.consequents,
            "ocurrencias": self.occurrences,
            "soporte": round(self.support, 4),
            "confianza": round(self.confidence, 4),
            "win_rate_esperado": round(self.win_rate, 4),
            "retorno_medio_trade": round(self.mean_return, 6),
            "p_value_bruto_mc": round(self.p_raw, 6),
            "p_value_fdr_bh": round(self.p_fdr, 6),
            "p_value_ttest_referencia": round(self.p_ttest, 6) if self.p_ttest is not None else None,
        }


class ChronoGuard:
    """FASE 3: velo de ignorancia. Bloquea el OOS y sólo devuelve In-Sample."""

    def __init__(self, oos_path: Path = OOS_LOCKED, is_fraction: float = IS_FRACTION) -> None:
        self.oos_path = Path(oos_path)
        self.is_fraction = is_fraction

    def split(self, df: pl.DataFrame) -> pl.DataFrame:
        ordered = df.sort("fecha")
        n = ordered.height
        split_at = int(np.floor(n * self.is_fraction))
        if split_at == 0 or split_at == n:
            raise ValueError(f"Split inviable con {n} filas (corte en {split_at}).")
        is_df = ordered.head(split_at)
        oos_df = ordered.tail(n - split_at)

        self.oos_path.parent.mkdir(parents=True, exist_ok=True)
        oos_df.write_parquet(self.oos_path, compression="zstd", statistics=True)
        log.info("OOS bloqueado en %s (%d filas, %.1f%%). Se elimina de RAM.",
                 self.oos_path, oos_df.height, 100.0 * (n - split_at) / n)
        log.info("Corte cronológico en %s (IS=%d, OOS=%d).",
                 oos_df["fecha"].min(), is_df.height, oos_df.height)
        del oos_df
        return is_df


class TargetDiscretizer:
    """Discretización temporal del target RTH (sólo para la minería)."""

    def transform(self, returns: pl.Series) -> list[str]:
        return [
            "RTH_ALCISTA_FUERTE" if r > BULL_THRESHOLD
            else "RTH_BAJISTA_FUERTE" if r < BEAR_THRESHOLD
            else "RTH_LATERAL"
            for r in returns.to_list()
        ]


class FPGrowthMiner:
    """FASE 4: FP-Growth por prefijo de modelo con antecedente = tokens previos.

    V4: poda de cardinalidad previa — los ítems discretizados (col=valor) cuyo
    soporte absoluto IS sea menor a 'min_item_support' se eliminan de la matriz
    de transacciones ANTES de FP-Growth, salvo que pertenezcan a una columna
    estructural core. Esto colapsa el espacio de itemsets y, por tanto, el
    denominador de Bonferroni.
    """

    def __init__(
        self,
        min_support: float = MIN_SUPPORT,
        min_confidence: float = MIN_CONFIDENCE,
        dedup_improvement: float = CONFIDENCE_IMPROVEMENT,
        min_item_support: float = MIN_ITEM_SUPPORT,
    ) -> None:
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.dedup_improvement = dedup_improvement
        self.min_item_support = min_item_support

    @staticmethod
    def _build_onehot(transactions: list[list[str]]):
        encoder = TransactionEncoder()
        encoded = encoder.fit_transform(transactions)
        frame = pl.DataFrame(encoded).to_pandas()
        frame.columns = encoder.columns_
        return frame

    def _filter_rare_items(
        self, transactions: list[list[str]], structural_cols: list[str], n: int
    ) -> list[list[str]]:
        """Poda de cardinalidad: elimina ítems con soporte absoluto < umbral.

        Los ítems de columnas estructurales core SIEMPRE se conservan; el resto
        sólo sobrevive si cuenta con al menos 'max(1, floor(min_item_support*n))'
        sesiones In-Sample. Los tokens de clase (sin '=') no se tocan.
        """
        threshold = max(1, int(np.floor(self.min_item_support * n)))
        structural = set(structural_cols)
        counts: dict[str, int] = {}
        for txn in transactions:
            for item in txn:
                if "=" in item:
                    counts[item] = counts.get(item, 0) + 1

        def keep(item: str) -> bool:
            if "=" not in item:
                return True
            col, _, _ = item.partition("=")
            return col in structural or counts.get(item, 0) >= threshold

        pruned = [[item for item in txn if keep(item)] for txn in transactions]
        n_removed = sum(
            1 for txn in transactions for item in txn
            if "=" in item and not keep(item)
        )
        log.info("  Filtro de frecuencia 12%%: %d ítems eliminados (soporte abs < %d).",
                 n_removed, threshold)
        return pruned

    def candidate_rules(
        self,
        is_df: pl.DataFrame,
        prefix: str,
        selected_cols: Optional[list[str]] = None,
        structural_cols: Optional[list[str]] = None,
    ) -> tuple[list[tuple], int]:
        token_cols = _token_columns(prefix)
        if selected_cols is not None:
            token_cols = [c for c in token_cols if c in set(selected_cols)]
        classes = TargetDiscretizer().transform(is_df[TARGET_COL])
        rows = is_df.select(token_cols).to_numpy().tolist()
        transactions = [
            sorted(f"{col}={value}" for col, value in zip(token_cols, row)) + [cls]
            for row, cls in zip(rows, classes)
        ]
        if self.min_item_support > 0.0 and structural_cols is not None:
            transactions = self._filter_rare_items(transactions, structural_cols, is_df.height)

        frame = self._build_onehot(transactions)
        frequent = fpgrowth(
            frame.astype(bool),
            min_support=self.min_support,
            use_colnames=True,
            max_len=10,
            verbose=0,
        )
        raw = self._derive_rules(frequent)
        # FASE 4.2: poda de parsimonia ANTES del tribunal. n_candidates (que
        # sirve de denominador en Bonferroni) pasa a ser el conjunto deduplicado.
        candidates = NestedRuleDedup(self.dedup_improvement).filter(raw)
        log.info("Modelo %s: %d reglas crudas FP-Growth -> %d tras deduplicación "
                 "por anidamiento (denominador Bonferroni reducido).",
                 prefix[-2], len(raw), len(candidates))
        return candidates, len(candidates)

    def _derive_rules(self, frequent) -> list[tuple]:
        """Convierte itemsets frecuentes en reglas tokens -> clase RTH.

        Sólo considera itemsets con EXACTAMENTE una clase de target RTH y al
        menos un token antecedente: {tokens} => {clase}. Confianza = soporte del
        itemset / soporte del antecedente (regla de asociación clásica).
        """
        target_items = {"RTH_ALCISTA_FUERTE", "RTH_LATERAL", "RTH_BAJISTA_FUERTE"}
        supports = {
            frozenset(rec["itemsets"]): float(rec["support"])
            for rec in frequent.to_dict("records")
        }
        rules: list[tuple] = []
        for itemset, support in supports.items():
            if len(itemset) < 2:
                continue
            target_members = itemset & target_items
            if len(target_members) != 1:
                continue
            cons = next(iter(target_members))
            ants = itemset - {cons}
            if not ants:
                continue
            conf = support / supports[frozenset(ants)]
            if conf <= self.min_confidence:
                continue
            rules.append((tuple(sorted(ants)), cons, support, conf))
        return rules


class NestedRuleDedup:
    """FASE 4.2: filtro de parsimonia — elimina la redundancia por anidamiento.

    FP-Growth emite 'A -> Target' y 'A + B -> Target' como reglas distintas
    cuando nacen del mismo evento macro. Este filtro se aplica justo después de
    la extracción y ANTES del tribunal de Monte Carlo:

    - Detección de clústeres: por cada clase de target (consecuente) se forman
      familias de reglas cuyos antecedentes se relacionan por subconjunto
      estricto (A ⊂ B). Los miembros conectados por la relación "es subconjunto
      de" pertenecen a la misma familia.
    - Criterio de poda: dentro de una familia se conserva la raíz (antecedente
      más corto) A MENOS QUE un superconjunto demuestre un incremento de la
      Confianza Absoluta superior al 10% respecto a la raíz
      (conf_superconjunto > conf_raíz * 1.10). Ej.: 70% -> 72% no justifica la
      regla larga; 70% -> 78% sí.
    - Impacto en Bonferroni: al eliminar mutaciones redundantes antes del
      Monte Carlo, el denominador del ajuste (total de reglas evaluadas) se
      reduce, haciendo el umbral de supervivencia matemáticamente más justo.
    """

    def __init__(self, improvement: float = CONFIDENCE_IMPROVEMENT) -> None:
        if not 0.0 < improvement < 1.0:
            raise ValueError(f"improvement debe estar en (0, 1); se recibió {improvement}.")
        self.improvement = improvement

    def _prune_class(self, rules: list[tuple]) -> list[tuple]:
        """Poda de todas las reglas de una misma clase de target."""
        n = len(rules)
        if n <= 1:
            return list(rules)

        antsets = [frozenset(rule[0]) for rule in rules]
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        # Familia = componente conexo bajo subconjunto estricto de antecedentes.
        for i in range(n):
            for j in range(i + 1, n):
                a, b = antsets[i], antsets[j]
                if a < b or b < a:
                    union(i, j)

        families: dict[int, list[int]] = {}
        for i in range(n):
            families.setdefault(find(i), []).append(i)

        kept: list[tuple] = []
        for members in families.values():
            root_i = min(members, key=lambda i: (len(antsets[i]), antsets[i]))
            root_conf = rules[root_i][3]
            threshold = root_conf * (1.0 + self.improvement)
            kept.append(rules[root_i])
            for i in members:
                if i == root_i:
                    continue
                if rules[i][3] > threshold:
                    kept.append(rules[i])
        return kept

    def filter(self, candidates: list[tuple]) -> list[tuple]:
        """Entrada: [(antecedentes, consecuente, support, confidence), ...].

        Devuelve las reglas que sobreviven al criterio de parsimonia,
        deduplicando las mutaciones anidadas de un mismo evento macro.
        """
        groups: dict[str, list[tuple]] = {}
        for cand in candidates:
            groups.setdefault(cand[1], []).append(cand)

        kept: list[tuple] = []
        for rules in groups.values():
            kept.extend(self._prune_class(rules))
        return kept


class MonteCarloTribunal:
    """FASE 4.5: Tribunal de permutación Monte Carlo VECTORIZADO (matricial).

    V4.5 — Control FDR Benjamini-Hochberg y escalado de resolución a 100k:

      1. Matriz global única de permutaciones con expansión NATIVA (sin bucle
         por candidato ni por iteración): 'rng.permuted' sobre el target
         broadcast, con forma (n_iteraciones, n_sesiones_is).
      2. Antecedentes codificados en una matriz binaria de activaciones A
         (n_sesiones, n_candidatos); el p-value de TODAS las reglas se estima
         en paralelo con un único producto matricial P @ A (por chunks para
         acotar memoria).
      3. El p-value mínimo resoluble es ESTRICTAMENTE 1/n_iterations: una regla
         que supera absolutamente todas las permutaciones del espacio nulo no
         recibe 0 ni 1e-9, sino el mínimo empírico del test permutacional.
      4. Control FDR (Benjamini-Hochberg) en 'batch_verdict': se elimina el
         escalado lineal p_adj = p_raw * n_candidatos. Se ordenan los p-values
         crudos, se asigna rango i=1..N, se computa umbral_bh = (i/N)*alpha y
         se identifican como sobrevivientes todas las hipótesis con rango <= k,
         donde k es el máximo índice con p(k) <= (k/N)*alpha.
    """

    # Chunk de reglas por producto matricial para acotar memoria: con
    # n_iter=100k, P @ A de (100k, chunk) float64 = chunk*800 KB.
    MAX_CHUNK = 200

    def __init__(self, n_iter: int = MC_ITERATIONS, alpha: float = ALPHA, seed: int = 42) -> None:
        self.n_iter = n_iter
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)

    def permutation_matrix(self, targets: np.ndarray) -> np.ndarray:
        """Matriz global única de permutaciones (n_iter, n) — expansión nativa.

        'rng.permuted' sobre el target broadcast genera n_iter permutaciones
        independientes en una única llamada vectorizada (sin bucle Python),
        escalando de forma nativa hasta 100_000+ iteraciones.
        """
        return self.rng.permuted(np.broadcast_to(targets, (self.n_iter, targets.size)), axis=1)

    def batch_p_values(self, perm_targets: np.ndarray, targets: np.ndarray, A: np.ndarray) -> np.ndarray:
        """p-value MC vectorizado de TODAS las reglas a la vez.

        A: (n_sesiones, n_reglas) binaria. Devuelve p_raw de forma (n_reglas,).
        Para cada regla r: obs = media(targets|A_r) - media(targets); el valor
        nulo es media(perm_fila, sesiones donde A_r=1) - media(targets). El
        p-value es la fracción de permutaciones con |nulo| >= |obs|, con piso
        ESTRICTO en 1/n_iterations (mínimo resoluble del test permutacional).
        """
        n = targets.size
        n_rules = A.shape[1]
        k = A.sum(axis=0)
        gmean = targets.mean()
        obs = (targets @ A) / np.maximum(k, 1.0) - gmean
        valid = (k >= 2) & ((n - k) >= 2) & (obs != 0.0)
        p_raw = np.ones(n_rules, dtype=np.float64)
        sel = np.where(valid)[0]
        if sel.size == 0:
            return p_raw
        p_floor = 1.0 / self.n_iter
        for start in range(0, sel.size, self.MAX_CHUNK):
            chunk = sel[start:start + self.MAX_CHUNK]
            kc = k[chunk]
            null_means = (perm_targets @ A[:, chunk]) / np.maximum(kc, 1.0)[None, :]
            null_means -= gmean
            exceed = (np.abs(null_means) >= np.abs(obs[chunk])[None, :]).sum(axis=0)
            p_raw[chunk] = np.clip(exceed / self.n_iter, p_floor, 1.0)
        return p_raw

    @staticmethod
    def reference_ttest(group: np.ndarray, rest: np.ndarray) -> Optional[float]:
        if group.size < 2 or rest.size < 2:
            return None
        try:
            return float(ttest_ind(group, rest, equal_var=False).pvalue)
        except (ValueError, FloatingPointError):
            return None

    @staticmethod
    def batch_verdict(p_raw: np.ndarray, alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
        """Control FDR Benjamini-Hochberg vectorizado.

        Devuelve (q_values, alive):
          - q_values: q-value FDR de cada hipótesis (mínimo alpha al que la
            hipótesis sería rechazada bajo BH).
          - alive: sobrevivientes = hipótesis con rango <= k, donde k es el
            máximo índice con p(k) <= (k/N)*alpha.
        No hay escalado lineal 'p_adj = p_raw * n_candidatos'.
        """
        n = p_raw.size
        if n == 0:
            return np.zeros(0), np.zeros(0, dtype=bool)
        order = np.argsort(p_raw, kind="stable")
        sorted_p = p_raw[order]
        ranks = np.arange(1, n + 1, dtype=np.float64)
        threshold = (ranks / n) * alpha
        below = sorted_p <= threshold
        idxs = np.where(below)[0]
        k = int(idxs[-1]) + 1 if idxs.size else 0

        alive_sorted = np.zeros(n, dtype=bool)
        alive_sorted[:k] = True
        alive = np.empty(n, dtype=bool)
        alive[order] = alive_sorted

        ratios = sorted_p * (n / ranks)
        q_sorted = np.minimum.accumulate(ratios[::-1])[::-1]
        q_values = np.empty(n, dtype=np.float64)
        q_values[order] = q_sorted
        return q_values, alive


class RuleMiner:
    """Orquestador: split -> poda MI+cardinalidad -> FP-Growth -> tribunal matricial."""

    def __init__(
        self,
        input_path: Path = DEFAULT_INPUT,
        oos_path: Path = OOS_LOCKED,
        output_json: Path = OUTPUT_JSON,
        min_support: float = MIN_SUPPORT,
        min_confidence: float = MIN_CONFIDENCE,
        dedup_improvement: float = CONFIDENCE_IMPROVEMENT,
        n_iter: int = MC_ITERATIONS,
        seed: Optional[int] = 42,
        min_mi: float = MIN_MI,
        min_item_support: float = MIN_ITEM_SUPPORT,
    ) -> None:
        self.input_path = Path(input_path)
        self.output_json = Path(output_json)
        self.miner = FPGrowthMiner(
            min_support, min_confidence, dedup_improvement, min_item_support
        )
        self.tribunal = MonteCarloTribunal(n_iter, seed=seed)
        self.mi_selector = MIFeatureSelector(min_mi=min_mi)
        self.oos_path = Path(oos_path)

    @staticmethod
    def _build_activation_matrix(is_df: pl.DataFrame, candidates: list[tuple]) -> np.ndarray:
        """Matriz binaria A (n_sesiones, n_candidatos): 1 si la sesión cumple el antecedente."""
        n = is_df.height
        n_rules = len(candidates)
        cols: set[str] = set()
        for ant, *_ in candidates:
            for item in ant:
                cols.add(item.partition("=")[0])
        arrays = {col: is_df[col].to_numpy() for col in cols}
        A = np.zeros((n, n_rules), dtype=np.float64)
        for j, (ant, *_rest) in enumerate(candidates):
            mask = np.ones(n, dtype=bool)
            for item in ant:
                col, _, val = item.partition("=")
                mask &= arrays[col] == val
            A[:, j] = mask
        return A

    def _finalize_rule(
        self,
        prefix: str,
        ant: tuple,
        cons: str,
        support: float,
        confidence: float,
        targets: np.ndarray,
        mask: np.ndarray,
        p_raw: float,
        q_value: float,
        rule_counter: int,
    ) -> Rule:
        group = targets[mask]
        rest = targets[~mask]
        direction = cons.removeprefix("RTH_")
        if direction == "ALCISTA_FUERTE":
            win = float((group > 0).mean())
        elif direction == "BAJISTA_FUERTE":
            win = float((group < 0).mean())
        else:
            win = float((np.abs(group) <= BULL_THRESHOLD).mean())
        p_ttest = self.tribunal.reference_ttest(group, rest)
        return Rule(
            rule_id=f"R_{prefix[-2].upper()}_{rule_counter:03d}",
            model=prefix[-2],
            antecedents=sorted(ant),
            consequents=[cons],
            support=float(support),
            confidence=float(confidence),
            occurrences=int(mask.sum()),
            win_rate=float(win),
            mean_return=float(group.mean()),
            p_raw=float(p_raw),
            p_fdr=float(q_value),
            p_ttest=p_ttest,
        )

    def run(self) -> list[Rule]:
        log.info("Cargando %s", self.input_path)
        df = pl.read_parquet(self.input_path)
        is_df = ChronoGuard(self.oos_path).split(df)

        targets = np.asarray(is_df[TARGET_COL].to_list(), dtype=float)
        global_mean = float(targets.mean())
        n = is_df.height

        perm_targets = self.tribunal.permutation_matrix(targets)
        log.info("Matriz global de permutaciones: %s (%.1f MB).",
                 perm_targets.shape, perm_targets.nbytes / 1e6)

        surviving: list[Rule] = []
        mi_rankings: dict[str, list[dict]] = {}
        n_candidates_by_model: dict[str, int] = {}
        for prefix in MODEL_PREFIXES:
            model = prefix[-2]
            token_cols = _token_columns(prefix)
            structural_cols = _structural_columns(prefix)
            mi_ranking = self.mi_selector.rank(is_df, token_cols)
            mi_rankings[model] = [
                {"feature": c, "mutual_info": round(s, 6)}
                for c, s in mi_ranking
            ]
            selected_cols = self.mi_selector.select(mi_ranking, structural_cols)
            dropped = set(token_cols) - set(selected_cols)
            log.info("Modelo %s: MI ranking %d tokens -> %d eliminados (mi<%.4f). "
                     "%d tokens superan el filtro.", model, len(token_cols),
                     len(dropped), self.mi_selector.min_mi, len(selected_cols))
            candidates, n_candidates = self.miner.candidate_rules(
                is_df, prefix, selected_cols, structural_cols
            )
            n_candidates_by_model[model] = n_candidates
            log.info("Modelo %s: %d reglas candidatas (FP-Growth tras poda) para el tribunal.",
                     model, n_candidates)
            if n_candidates == 0:
                continue

            A = self._build_activation_matrix(is_df, candidates)
            p_raw = self.tribunal.batch_p_values(perm_targets, targets, A)
            q_values, alive = self.tribunal.batch_verdict(p_raw)
            n_alive = int(alive.sum())
            log.info("Modelo %s: tribunal vectorizado sobre %d reglas en un solo paso "
                     "matricial -> %d superviven FDR-BH (alpha=%.2f, q<=alpha).",
                     model, n_candidates, n_alive, self.tribunal.alpha)
            for i, (ant, cons, support, confidence) in enumerate(candidates):
                if not bool(alive[i]):
                    continue
                rule = self._finalize_rule(
                    prefix, ant, cons, support, confidence, targets,
                    A[:, i].astype(bool), float(p_raw[i]), float(q_values[i]), i,
                )
                surviving.append(rule)
                log.info("  SUPERVIVE %s [%s] occ=%d q_fdr=%.4f ret=%.4f%%",
                         rule.antecedents, rule.consequents, rule.occurrences,
                         rule.p_fdr, 100.0 * rule.mean_return)

        self._save(surviving, mi_rankings, n_candidates_by_model)
        log.info("Certezas In-Sample finales: %d reglas. Media global IS retorno=%.4f%%.",
                 len(surviving), 100.0 * global_mean)
        return surviving

    def _save(
        self,
        rules: list[Rule],
        mi_rankings: Optional[dict] = None,
        n_candidates_by_model: Optional[dict] = None,
    ) -> None:
        self.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadatos": {
                "input": str(self.input_path),
                "oos_lock": str(self.oos_path),
                "min_support": self.miner.min_support,
                "min_confidence": self.miner.min_confidence,
                "dedup_improvement": self.miner.dedup_improvement,
                "min_item_support": self.miner.min_item_support,
                "mc_iteraciones": self.tribunal.n_iter,
                "metodo_ajuste": "fdr_bh",
                "alpha_fdr": self.tribunal.alpha,
                "min_mi": self.mi_selector.min_mi,
                "n_candidatos_por_modelo": n_candidates_by_model or {},
                "n_reglas_supervivientes": len(rules),
            },
            "mi_ranking_por_modelo": mi_rankings or {},
            "hipotesis_validadas": [r.to_dict() for r in rules],
        }
        self.output_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        log.info("Catálogo guardado: %s", self.output_json)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Minería de reglas + tribunal estadístico.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Secuencias multi-modelo.")
    parser.add_argument("--oos", default=str(OOS_LOCKED), help="Ruta del bloque OOS bloqueado.")
    parser.add_argument("--json", default=str(OUTPUT_JSON), help="Ruta del catálogo de hipótesis.")
    parser.add_argument("--min-support", type=float, default=MIN_SUPPORT)
    parser.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE)
    parser.add_argument("--dedup-improvement", type=float, default=CONFIDENCE_IMPROVEMENT,
                        help="Incremento de confianza exigido para conservar un superconjunto (ej. 0.10 = 10%%).")
    parser.add_argument("--iterations", type=int, default=MC_ITERATIONS,
                        help=f"Permutaciones del tribunal MC (default {MC_ITERATIONS}; p mín = 1/iterations).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-mi", type=float, default=MIN_MI,
                        help=f"Umbral de Información Mutua para filtrar tokens (default {MIN_MI}, mandatorio V4).")
    parser.add_argument("--min-item-support", type=float, default=MIN_ITEM_SUPPORT,
                        help=f"Soporte absoluto mínimo de un ítem discretizado col=valor (default {MIN_ITEM_SUPPORT}).")
    args = parser.parse_args(argv)

    miner = RuleMiner(
        input_path=args.input,
        oos_path=args.oos,
        output_json=args.json,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        dedup_improvement=args.dedup_improvement,
        n_iter=args.iterations,
        seed=args.seed,
        min_mi=args.min_mi,
        min_item_support=args.min_item_support,
    )
    rules = miner.run()
    for rule in rules:
        print(json.dumps(rule.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    raise SystemExit(main())
