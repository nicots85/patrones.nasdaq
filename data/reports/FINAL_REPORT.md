# INFORME FINAL CONSOLIDADO — Motor de Alpha Nasdaq-100
## De la hipótesis al veredicto honesto (V1 → V7.1)

| Campo | Valor |
|---|---|
| **Fecha** | 2026-08-08 |
| **Entorno** | Windows, Python 3.14, Polars, MetaTrader 5, descarga vía MCP |
| **Símbolo** | USTEC / NQ=F (Nasdaq-100 CFD), anclaje US/Eastern |
| **Auditor de datos** | `openai_compat:deepseek-v4-flash` (comité LLM) |
| **Veredicto global** | **1 SEÑAL CONSOLIDADA sobrevive** FDR-BH + comité + OOS con barreras ATR estructurales (WR OOS 83%, p=0.0017). Despliegue aún no autorizado (n=12 OOS, requiere re-validación con más muestra) |

---

## 1. Resumen ejecutivo

Se construyó, re-auditó y refactorizó un motor de descubrimiento de alpha
para el Nasdaq-100 con integridad científica estricta. La cadena completa
(ingesta → fragmentación → minería → tribunal estadístico → comité LLM →
backtest OOS ciego) **funciona y está validada**: la maquinaria recupera 8/8
señales inyectadas sintéticamente y su implementación del FDR-BH coincide con
`scipy.stats.false_discovery_control` (diferencia 0.0).

**V1→V6:** con 17 meses de datos, el tribunal FDR-BH rechazó todo (0 reglas;
la mejor alcanzó `q_fdr ≈ 0.16`). El catálogo de certezas estaba vacío.

**V7 (re-extracción vía MCP):** al duplicar la profundidad a ~26 meses (463
sesiones), el motor destrabó su **primer hallazgo genuino**:

```
macro_gex=GAMMA_NEGATIVA  ∧  rth_box_breakout=RUPTURA_ALCISTA
    →  RTH_ALCISTA_FUERTE
```

3 reglas (una por modelo A/B/C) sobrevivieron FDR-BH (q_fdr 0.003–0.015) y el
comité LLM (3/3 aprobadas).

**V7.1 (refactor de calibración):** se detectó y corrigió un defecto crítico
del backtest OOS — la triple barrera usaba `std_IS` (stop −5.26% inalcanzable),
forzando el cierre de todos los trades por la barrera vertical de 55 min y
generando un **falso WR 1.000**. Con la calibración estructural corregida
(SL = 1.5×ATR(14) M5 pre-señal, TP = 2×|SL|, vertical = cierre del RTH), la
señal consolidada sobrevive el OOS con **WR 0.833, p=0.0017** y causas de
cierre reales documentadas (STOP=2, TP=10).

El veredicto cambió de "0 anomalías" a **1 señal consolidada con edge OOS
significativo**, aún no autorizada para capital real por tamaño muestral.

---

## 2. Arquitectura (19 módulos)

| Módulo | Rol | Tamaño |
|---|---|---|
| `config.py` | Configuración central (símbolos, timeframes, rutas) | 1.3 KB |
| `extract_deep_history.py` | Extracción M5 profunda desde MT5 (paquete) | 6.0 KB |
| `extract_mcp_history.py` | **Extracción M5 vía MCP (re-extracción V7)** | nuevo |
| `tick_flow_mcp.py` | **Order Flow M5 histórico vía MCP (ticks bid/ask, Tick Rule)** | nuevo |
| `pipeline.py` | Orquestador de ingesta (MT5 M1 / institucional) | 6.3 KB |
| `data_ingest_institucional.py` | Volcado institucional + validación ≥17 meses | 9.6 KB |
| `mt5_ingest.py` | Ingesta M1 directa MT5 (tramos 30d) | 2.3 KB |
| `macro_ingest.py` | Cierres diarios yfinance | 2.9 KB |
| `macro_gex_ingest.py` | GEX diario (squeezemetrics) | 5.8 KB |
| `options_ingest.py` | Ingesta de opciones / derivados | 17.5 KB |
| `tick_flow_ingest.py` | Order flow / microstructure (M5) | 19.6 KB |
| `merge.py` | Fusión vectorial `join_asof` backward (cero lookahead) | 5.1 KB |
| `timezone_utils.py` | Anclaje Globex ET | 5.0 KB |
| `regime_encoder.py` | **Tokens V6 + Z-Score 60d + KER + fast paths** | 37.1 KB |
| `rule_miner.py` | FP-Growth + dedup + **tribunal FDR-BH / MC 100k** | 33.9 KB |
| `llm_risk_committee.py` | Auditoría LLM + Triple Barrera (**V7.1: ATR estructural**) | 22.9 KB |
| `oos_backtester.py` | Backtest OOS ciego + criterio de muerte (**V7.1: unificación + ATR por evento + SESSION_END**) | 18.3 KB |
| `live_sentinel.py` | Monitoreo 24/5 + file-drop MQL5 (**V7.1: tolera SESSION_END**) | 22.4 KB |
| `check_infrastructure.py` | Diagnóstico pre-MT5 | 5.3 KB |

**Invariantes de coherencia (en vigor desde V2):**
1. Z-Score contra 60 bloques previos cerrados; prohibido rolling sobre filas crudas.
2. Frontera de sesión Globex: `session_date = (time_et + 6h).date()`.
3. Cero re-implementación: `fragment_et`/`assign_block_et` y `ModelA/B/C` se importan de un único origen.
4. File-drop atómico (`os.replace()`).
5. **100% Polars vectorizado** — núcleo < 5s (bench V6: **0.71s**).
6. **V7.1: barreras horizontales estructurales por ATR, nunca por std_IS**; vertical ligada al consecuente.

---

## 3. Datos y artefactos (estado actual V7)

| Artefacto | Tamaño | Forma | Nulos |
|---|---|---|---|
| `raw/nasdaq_real.parquet` (M5) | 5.4 MB | **149 651 × 6** | 0 |
| `raw/nasdaq_orderflow_m5.parquet` | 6.5 MB | **149 354 × 8** | 0 |
| `fused/nasdaq_m1_macro_fused.parquet` | 6.1 MB | **143 151 × 29** | 0 |
| `processed/nasdaq_multi_model_sequences.parquet` | 0.13 MB | **463 × 78** | 0 |
| `processed/oos_locked.parquet` | 0.06 MB | **139 × 78** | 0 |
| `processed/validated_hypotheses.json` | 5.2 KB | **3 reglas** | — |
| `processed/execution_ready_hypotheses.json` | 6.2 KB | **3 aprobadas** | — |
| `processed/exclusions.log` | 116 KB | 1 906 exclusiones | — |
| `reports/final_edge_catalog.md/json` | — | **1 señal consolidada** | — |
| `reports/audit_report.md` | 14 KB | auditoría V2 | — |
| `reports/INFORME_V7_BASE_EXTENDIDA.md` | — | análisis V7 | — |

**Ventana:** `2024-07-22 → 2026-08-06` (463 sesiones; IS=324 hasta `2026-01-23`,
OOS=139 ciegas). M5 desde 2024-06-18 (límite del broker PXBT).

**Target `target_rth_return`** (retorno RTH 09:30–16:00 ET):

| Segmento | n | media | std | P(↑) |
|---|---|---|---|---|
| Total | 463 | +0.028% | 1.08% | 0.544 |
| IS | 324 | +0.030% | — | 0.552 |
| OOS | 139 | +0.026% | — | 0.525 |

**Exclusiones registradas:** 1 051 por historia insuficiente (<60d)/varianza
nula, 818 por bloque faltante o métrica indefinida, 19 por historia <20d, 18 por inicio.

**Re-extracción vía MCP (V7):** `extract_mcp_history.py` (M5, `get_chart_history`)
y `tick_flow_mcp.py` (ticks bid/ask paginados → M5 con Tick Rule y CVD de sesión,
idéntico a `tick_flow_ingest.py`). Límite del broker: M5/M1 solo desde 2024-06-18
(antes solo diario; D1 llega a 2012). Backups: `nasdaq_real_pre_mcp.parquet`.

---

## 4. Evolución del sistema (V1 → V7.1)

| Fase | Cambio | Resultado |
|---|---|---|
| **V1** | Anclaje por horas fijas ART | 10 hipótesis IS — **artefacto** (DST + familias anidadas) |
| **V2** | Anclaje US/Eastern + `NestedRuleDedup` + Bonferroni | 1 654 crudas → 292 evaluadas → **0 IS** |
| **V3** | Tribunal FDR-BH; MC 100k; validación vs `scipy`; inyección | **8/8** señales inyectadas recuperadas; diff 0.0 |
| **V4** | Ingesta microstructure/derivados | fused a **29 columnas** |
| **V5** | Fast paths: `rth_tick_accel`, `gex_momentum`, `rth_div_cvd`, VIX | 0 supervivientes; mejor `q_fdr≈0.16` |
| **V6** | Refactor `METHODOLOGY.md`: **caja overnight** + **cointegración Nikkei** + fix de fuga | 0 supervivientes; 463→(con V7) sesiones |
| **V7** | **Re-extracción vía MCP** (26 meses) + re-cascada completa | **3 reglas sobreviven FDR-BH** (q<0.02) + comité 3/3 + OOS |
| **V7.1** | **Refactor de calibración**: elimina `std_IS` (stop −5.26% irreal), barreras por ATR(14) M5, vertical SESSION_END, **unificación de señales** | **1 señal consolidada**, OOS WR 0.833 p=0.0017, causas de cierre reales |

---

## 5. Hallazgos clave de integridad

### 5.1 Fuga de lookahead detectada y corregida (V6) — la más crítica
El primer run V6 arrojó **99 supervivientes Model-C**, todos tautologías
(`rth_div_cvd=LIQUIDEZ_NEUTRA → RTH_LATERAL`) por usar `rth_ret_pct` (el propio
target). **Fix:** solo ventana temprana (`cvd_early`, `rth_ret_early`,
`z_cvd_early`). Tras el fix: 0 supervivientes. El patrón de tautologías fue la
señal que cazó la fuga.

### 5.2 Defecto de calibración OOS detectado y corregido (V7.1) — crítico
El `oos_backtester` original derivaba stop/TP de `std_IS`:
`stop = −2×std = −5.26%`, TP +7.89% — **inalcanzables intradía**. Los 12 trades
OOS cerraban todos por `VERTICAL` (55 min) y "ganaban" si el precio subía la
primera hora → **falso WR 1.000** (3 de 12 días tuvieron retorno diario
negativo). **Fix V7.1:**
- Stop = `1.5 × ATR(14)` de las velas M5 pre-señal (overnight+PRE), por evento.
- TP = `2 × |stop|`.
- Vertical = `SESSION_END` (cierre del RTH 16:00 ET) si el consecuente es de
  sesión completa.
- Causa real de cierre documentada por evento (`STOP`/`TAKE_PROFIT`/`VERTICAL_CLOSE`).
- Resultado honesto: WR 0.833 (10/12), p=0.0017, STOP=2 / TP=10.

### 5.3 Unificación de señales (V7.1)
Las 3 reglas idénticas de los modelos A/B/C (`R_A_469`, `R_B_298`, `R_C_1538`)
se colapsan por **firma lógica** (antecedente + consecuente, normalizando el
prefijo `model_X_`) en una única **Señal Consolidada** que reporta qué modelos
convergieron `[a, b, c]`.

### 5.4 Cointegración SPX/N225
- EG full-sample: **DF = −3.98** < crítica −3.34 (cointegrados 95%).
- DF rolling (w=60): 7.3% días → **artefacto de potencia**; fix con ventana
  expansiva → **235/447 días (60.9%)**.
- `nikkei_coint_dir` en 463 sesiones: ALCISTA 191 / BAJISTA 157 / DESACOPLADO 115.

### 5.5 Caja overnight (`rth_box_breakout`)
- Distribución (463): DENTRO_DE_CAJA **247** / RUPTURA_ALCISTA **117** /
  RUPTURA_BAJISTA **99** — 3-4× más rupturas que en 299 sesiones (38A/24B),
  lo que dio poder estadístico al hallazgo.
- **MI = 0.0273** (pasa filtro 0.025). Factor de mayor peso en METHODOLOGY.md.

---

## 6. Tribunal estadístico — el veredicto

### 6.1 Configuración (V7)
| Parámetro | Valor |
|---|---|
| Iteraciones Monte Carlo | 100 000 |
| Método de ajuste | FDR-BH |
| α | 0.05 |
| p-floor | `1/n_iter` = 1e-5 |
| `--min-support` | 0.05 |
| `--min-confidence` | 0.65 |
| `--dedup-improvement` | 0.10 |
| `min_item_support` | 0.12 |
| `min_mi` | 0.025 |

### 6.2 Candidatos y supervivientes
| Run | Candidatos (a/b/c) | Supervivientes |
|---|---|---|
| V2 (Bonferroni, 10k, dedup) | 292 evaluadas | **0** |
| V5 (FDR-BH, 100k, `min-support 0.03`) | 4 924 | **0** — mejor `q_fdr≈0.16` |
| V6 (FDR-BH, 100k, `min-support 0.05`) | 2 474 | **0** |
| **V7 (FDR-BH, 100k, `min-support 0.05`)** | **2 308 (470/299/1539)** | **3** (q_fdr 0.0047/0.0030/0.0154) |

### 6.3 La señal sobreviviente (V7 → V7.1)

```
macro_gex=GAMMA_NEGATIVA  ∧  rth_box_breakout=RUPTURA_ALCISTA → RTH_ALCISTA_FUERTE
```
- **FDR-BH:** q_fdr = 0.0030–0.0154 (3 modelos).
- **Comité LLM:** 3/3 aprobadas (justificación de gamma negativa + ruptura alcista).
- **Backtest OOS V7.1 (barreras estructurales):**

| Métrica | Valor |
|---|---|
| Eventos OOS | 12 |
| Win rate OOS | **0.833** (10/12) vs IS 0.857 |
| Delta WR | +0.024 (< 0.15 → sobrevive) |
| p-OOS (t) | **0.0017** |
| Retorno medio OOS | +0.25% |
| Sharpe empírico | 17.0 |
| Max DD OOS | 0.26% |
| Causas de cierre | **STOP=2, TAKE_PROFIT=10** |

Triple barrera V7.1: `stop = 1.5×ATR(14) M5 pre-señal (por evento)`,
`tp = 2×|stop|`, `vertical_mode = SESSION_END` (390 min).
Criterio de muerte OOS: `ΔWR>0.15` **ó** `p-OOS>0.05` **ó** `MaxDD>30%` del retorno.

---

## 7. Validación de la maquinaria (control positivo)

- **FDR-BH vs `scipy.stats.false_discovery_control`:** diferencia **0.0**.
- **Inyección de 8 señales:** recuperadas **8/8**.
- **V7.1:** la unificación colapsó correctamente 3 reglas → 1 firma; las barreras
  ATR por evento se aplicaron por fecha y las causas de cierre quedaron
  documentadas (STOP=2, TP=10) — el pipeline mide ahora el consecuente correcto.

Conclusión: el "0" de V2–V6 fue un falso negativo por falta de profundidad;
con 26 meses el motor encontró edge genuino, y el refactor V7.1 garantiza que
la validación OOS mida el consecuente real sin artefactos de calibración.

---

## 8. Limitaciones

1. **Muestra OOS pequeña:** 12 eventos para la señal; el edge (OR=4.35 en el
   consecuente directo, p=0.019 Fisher) es significativo pero frágil.
2. **Un solo régimen de mercado** en la ventana 2024-10→2026-08; sin separar
   bull/bear/vol.
3. **El consecuente binario (>0.5%) es exigente:** la validación OOS ahora usa
   barreras intradía; la concordancia con el consecuente diario no es 1:1.
4. **3 reglas = 1 señal** (ya unificada): la robustez entre modelos es buena
   pero es una sola configuración.
5. **Coarseza M5** en microstructure; sin tick fino en todo el espacio.

---

## 9. Recomendaciones (sin tocar el OOS)

1. **Más datos** (≥2 años o la profundidad máxima del broker; la M5 llega a
   junio-2024 en PXBT).
2. **Re-validación forward:** trackear la señal en vivo (Fase C de
   METHODOLOGY.md) antes de autorizar capital.
3. **Minería conjuntiva de 2 items** (caja overnight × GEX × cointegración).
4. **Separar por régimen** (VIX bajo/alto) antes de minar.
5. **Consolidar la señal en `live_sentinel`** una vez superado el mínimo de
   eventos forward.

**Prohibición explícita (heredada de V2):** no iterar parámetros sobre el OOS
hasta forzar supervivencia — convertiría el conjunto ciego en segundo set de
entrenamiento.

---

## 10. Veredicto final

> **V1→V6:** motor certificado con catálogo vacío (0 anomalías) — correcto pero
> limitado por la profundidad de datos.
>
> **V7:** al duplicar la ventana a ~26 meses (re-extracción vía MCP), el motor
> encontró su **primer hallazgo genuino**:
> `macro_gex=GAMMA_NEGATIVA ∧ rth_box_breakout=RUPTURA_ALCISTA → RTH_ALCISTA_FUERTE`
> (q_fdr < 0.02, comité 3/3).
>
> **V7.1:** corregida la calibración de la triple barrera (eliminado el falso
> WR 1.000 por `std_IS`), la **señal consolidada sobrevive el OOS** con barreras
> ATR estructurales: **WR 0.833, p=0.0017, STOP=2 / TP=10**.
>
> **Autorización de despliegue: AÚN NO.** El edge es el más sólido del proyecto
> y es reproducible, pero con n=12 OOS se exige re-validación forward (tracking
> en vivo) y más muestra antes de operar capital real. El sistema queda en modo
> "vigilar la señal en producción, sin ejecutar órdenes automáticas".
