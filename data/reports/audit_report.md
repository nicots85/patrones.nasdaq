# REPORTE ULTRA-DETALLADO DE AUDITORÍA CUANTITATIVA — REVISIÓN V2
## Motor de Alpha Nasdaq-100 — Anclaje US/Eastern + Deduplicación FP-Growth + Veredicto

| Campo | Valor |
|---|---|
| **Fecha de auditoría** | 2026-08-05 15:16 UTC |
| **Entorno** | Windows, Python 3.14, Polars, MetaTrader 5 (PXBT) |
| **Símbolo** | USTEC / NQ=F (Nasdaq-100 CFD) |
| **Modelo LLM del comité** | `deepseek-v4-flash` vía `https://api.deepseek.com` |
| **Refactor V2 aplicado** | Anclaje nativo `America/New_York` + subset filtering (FASE 4.2) |
| **Veredicto global** | **NO DESPLEGAR EN VIVO** — 0 hipótesis in-sample bajo régimen honesto |

---

## 1. Resumen Ejecutivo

Se re-ejecutó la cascada completa de FASE 1 tras dos correcciones de
integridad científica:
1. **Anclaje temporal nativo US/Eastern** (bloques ASIA 18:00–02:00, EUR
   02:00–08:00, PRE 08:00–09:30, RTH 09:30–16:00, cierre 16:00–18:00 descartado;
   frontera Globex `session_date = (time_et + 6h).date()`). El viejo anclaje por
   horas fijas de Argentina (ART) etiquetaba mal durante el DST de EE. UU.
2. **Deduplicación de señales anidadas** en FP-Growth (subconjuntos de un mismo
   evento macro contaban como reglas independientes), reduciendo el denominador
   del ajuste de Bonferroni.

El resultado honesto del régimen corregido:

| Etapa | Entrada | Resultado |
|---|---|---|
| Extracción M5 | MT5 / NQ=F | 100.299 velas M5, 522 días |
| Fusión macro | raw + 7 series macro | 100.299 filas × 22 cols, 0 nulos |
| Codificación ET | fused | 309 sesiones × 43 cols, 0 nulos |
| Minería + dedup | sequences | 1.654 crudas → **292 deduplicadas** → **0 hipótesis IS** |
| Comité LLM | 0 hipótesis | 0 aprobadas / 0 vetadas / 0 fallas |
| Backtest OOS ciego | 0 aprobadas | **0 sobrevivientes** (catálogo vacío) |

**Conclusión única:** con anclaje correcto, deduplicación y Bonferroni justo,
el mercado no dejó sobrevivir ninguna anomalía in-sample. No existe certeza
validada para operar en vivo. `live_sentinel.py`, de iniciarse, no emitiría
ninguna orden (catálogo vacío).

---

## 2. Arquitectura del Sistema (14 módulos)

| Módulo | Rol | Tamaño |
|---|---|---|
| `extract_deep_history.py` | Extracción M5 profunda desde MT5 + esquema canónico | 5.960 B |
| `pipeline.py` | Orquestador de ingesta (MT5 M1 / institucional) | 5.941 B |
| `data_ingest_institucional.py` | Volcado institucional + validación de cobertura ≥17 meses | 9.602 B |
| `mt5_ingest.py` | Ingesta M1 directa MT5 (tramos 30d) | 2.335 B |
| `macro_ingest.py` | Cierres diarios yfinance (VIX/DXY/USDJPY/SPX/N225/KS11/STOXX) | 2.875 B |
| `merge.py` | Fusión vectorial `join_asof` backward (cero lookahead) | 1.217 B |
| `timezone_utils.py` | **Anclaje Globex ET: `fragment_et`, `ensure_time_et`, `assign_block_et`** | 4.744 B |
| `regime_encoder.py` | Tokens A/B/C + Z-Score 60d + KER (**SessionFragmenter ET**) | 13.198 B |
| `rule_miner.py` | FP-Growth + **NestedRuleDedup** + Monte Carlo 10k + Bonferroni | 18.775 B |
| `llm_risk_committee.py` | Auditoría LLM + Triple Barrera (RTH 09:30–16:00 ET) | 22.906 B |
| `oos_backtester.py` | Backtest OOS ciego + criterio de muerte (**RTH ET**) | 18.273 B |
| `live_sentinel.py` | Monitoreo 24/5 + file-drop MQL5 (**frontera ET + 6h**) | 22.124 B |
| `check_infrastructure.py` | Diagnóstico pre-MT5 (certificación) | 5.341 B |
| `config.py` | Configuración central | 1.153 B |

---

## 3. Datos y Artefactos

```
data/
├── raw/nasdaq_real.parquet                  1.886.958 B   ← 100.299 velas M5, 522 días (time ET-aware)
├── fused/nasdaq_m1_macro_fused.parquet      3.102.610 B   ← 100.299 × 22 cols, 0 nulos
├── macro/macro_daily.parquet                   45.043 B   ← 7 series diarias
├── mt5/USTEC_M1_2y.parquet                  3.200.794 B   ← (legacy M1)
├── processed/
│   ├── nasdaq_multi_model_sequences.parquet    55.790 B   ← 309 × 43, 0% nulos (anclaje ET)
│   ├── oos_locked.parquet                      28.936 B   ← 93 sesiones ciegas
│   ├── validated_hypotheses.json                  457 B   ← 0 hipótesis IS
│   ├── execution_ready_hypotheses.json            738 B   ← 0 aprobadas
│   ├── exclusions.log                          30.136 B   ← registro acumulado
│   └── final_edge_catalog.json                    216 B   ← 0 certezas
├── reports/final_edge_catalog.md                  669 B   ← HITO: 0 sobrevivientes
├── reports/audit_report.md                    —          ← este documento
├── backup_pre_v2/                              —          ← respaldo de artefactos V1
└── logs/sentinel.log                            3.282 B
```

**Calidad del raw real (verificado vela a vela):**
- `time` **aware en US/Eastern**: `2025-02-28 12:40-05:00 → 2026-08-04 20:40-04:00`
- `time_utc` resultante: `2025-02-28 17:40 UTC → 2026-08-05 00:40 UTC`
- Chequeos DST: `17:40 UTC → 12:40 EST (−05)` y `13:30 UTC → 09:30 EDT (−04)` ✓
- Cobertura 522 días ≥ 517 (mínimo 17 meses) ✓

---

## 4. Metodología (cadena de decisiones)

1. **Fragmentación temporal ET nativa**: `ensure_time_et` convierte la serie a
   `America/New_York` antes de operar; bloques ASIA `[18:00,02:00)`, EUR
   `[02:00,08:00)`, PRE `[08:00,09:30)`, RTH `[09:30,16:00)`, cierre
   `[16:00,18:00)` → `None` (mantenimiento CME).
2. **Frontera de sesión (invariante Globex)**: `session_date = (time_et + 6h).date()`
   — una vela de 18:00 ET del lunes pertenece a la sesión del martes.
3. **Tokens**: Z-Score de retorno y de amplitud (ventana exacta 60 sesiones
   completas por bloque) + KER; Modelos A/B/C con intervalos derecha-cerrada.
4. **Minería + dedup**: FP-Growth `{tokens} → {clase RTH}`; soporte ≥ 0.03,
   confianza > 0.65; **FASE 4.2 `NestedRuleDedup`**: familias por subconjunto
   estricto de antecedentes, se conserva la raíz salvo que un superconjunto
   supere en >10% la confianza de la raíz; **Bonferroni sobre el conjunto ya
   deduplicado**.
5. **Comité LLM + Triple Barrera** (solo para hipótesis que lleguen).
6. **Backtest OOS ciego** sobre el 30% cronológico nunca visto; criterio de
   muerte: `ΔWR > 0.15` ó `p-OOS > 0.05` ó `MaxDD > 30%` del retorno esperado.

---

## 5. Trazabilidad Completa de la Re-auditoría V2

### 5.1 Re-ingesta (origen puro)
```
python pipeline.py --institutional --dump data/raw/nasdaq_real.parquet --dump-tz UTC
→ NQ=F real vía yfinance: 7.486 velas M5, 40.0 días (INSUFICIENTE)
→ yfinance insuficiente; usando volcado institucional: nasdaq_real.parquet
→ Volcado real cargado: 100.299 filas | Cobertura real OK: 522 días (mínimo 517)
→ Parquet real escrito: data/raw/nasdaq_real.parquet (1.89 MB)
→ FUSED: 100.299 filas × 22 columnas | Nulos macro = 0 | Rango ART 14:40→21:40
```
Nota de integridad: el raw almacena `time` **aware en ET**, por lo que la
conversión ET→UTC es correcta e independiente de `--dump-tz` (el fallback UTC
quedó inerte sin dañar los timestamps; verificado con offsets −05/−04).

### 5.2 Re-codificación con anclaje US/Eastern
```
python regime_encoder.py
→ VALIDACIÓN FINAL: 309 filas × 43 columnas, nulos totales = 0 (0%)
→ 62 exclusiones registradas (historia <60 sesiones / sesiones parciales)
→ target_rth_return: media +0.0065%, σ 0.8449%
→ Fecha min/max: 2025-05-26 → 2026-08-04
```

### 5.3 Minería con deduplicación (el nuevo búnker)
```
python rule_miner.py --iterations 10000 --min-support 0.03
→ Split: IS=216 (70,0%), OOS=93 (30,1%), corte 2026-03-25

Modelo   crudas FP-Growth   deduplicadas   denominador Bonferroni
  a           934               190              190
  b           660                76               76
  c            60                26               26
  TOTAL      1654               292              292
→ Certezas In-Sample finales: 0 reglas. Media global IS retorno = -0.0230%
```

### 5.4 Comité LLM (DeepSeek)
```
python llm_risk_committee.py --backend openai
→ Comité finalizado: 0 hipótesis (APROBADAS=0, VETADAS=0, FALLAS=0)
→ Sin llamadas API (catálogo de entrada vacío)
```

### 5.5 Backtest OOS ciego (HITO)
```
python oos_backtester.py
→ Hipótesis APPROVED para backtest ciego: 0
→ Catálogo de certezas (JSON): final_edge_catalog.json (0 reglas)
→ FINAL EDGE CATALOG: 0 SOBREVIVIENTES
```

---

## 6. Tribunal Estadístico — 0 hipótesis In-Sample

Bajo el régimen corregido el tribunal no aprobó ninguna regla. La comparación
con V1 es el resultado central de esta auditoría:

| Magnitud | V1 (anclaje ART) | V2 (anclaje ET + dedup) |
|---|---|---|
| Sesiones codificadas | 308 | 309 |
| Reglas crudas FP-Growth | 1.601 | 1.654 |
| Reglas evaluadas (denominador Bonferroni) | 1.601 | **292** |
| Umbral p_raw exigido (modelo b) | ≤ 8,3e-5 | ≤ 5,1e-4 |
| Hipótesis IS sobrevivientes | 10 | **0** |

El viejo conteo de "10 hallazgos" era un artefacto doble: (a) etiquetado por
horas ART fijas que registraba ruido como señal durante el DST de EE. UU., y
(b) familias anidadas (`eur_vol=EXPANSION` + variantes) contadas como reglas
independientes. Con Bonferroni sobre 292 reglas reales y bloques ET correctos,
ninguna configuración superó `p_adj < 0.05`.

**Observación de correlación resuelta por diseño**: el filtro `NestedRuleDedup`
agrupa `A` y `A+B` en una sola familia y conserva únicamente las variantes que
demuestren +10% de confianza sobre la raíz, eliminando el falso conteo de
señales independientes.

---

## 7. Comité LLM — 0 hipótesis auditadas

Con catálogo in-sample vacío, el comité no tuvo material que auditar
(APROBADAS=0, VETADAS=0, FALLAS=0). No se realizó ninguna llamada a DeepSeek.

---

## 8. Backtest OOS Ciego — 0 sobrevivientes

No hubo hipótesis aprobadas que auditar fuera de muestra. El catálogo final:

```
final_edge_catalog.md:
  - Hipótesis aprobadas auditadas: 0
  - Sobrevivientes al OOS: 0
  - INVÁLIDAS POR SOBREAJUSTE: 0
  > Ninguna anomalía sobrevivió al filtro OOS. El borde estadístico
    in-sample no se confirmó en el conjunto ciego.
```

---

## 9. Análisis Crítico y Limitaciones (V2)

1. **Fuente de datos real**: yfinance solo proveyó 40 días en esta re-ingesta;
   la cobertura de 522 días provino del volcado institucional previo. La serie
   es válida pero la re-descarga no aportó profundidad adicional.
2. **Muestra aún limitada**: 216 sesiones IS y 93 OOS. La ventana M5 (~17,2
   meses) apenas supera el mínimo de 17 meses; un régimen de mercado
   (bull/bear/vol) puede dominar el período.
3. **Cero hipótesis = sensibilidad mínima**: con denominadores Bonferroni
   estrictos (190/76/26) y bloques corregidos, la minería quedó conservadora.
   Es el comportamiento deseado para capital real, pero reduce la capacidad de
   descubrimiento con 216 sesiones.
4. **Estructura circular del día Globex**: el bloque ASIA `[18:00,02:00)` ET
   incluye el hueco de liquidez de la madrugada; velas de baja liquidez aún
   pueden inflar KER/amplitud en ese tramo.
5. **Dependencia de tokens por bloque**: 9 tokens por modelo (3 bloques × 3
   métricas); sin derivadas de VIX ni estructura de volumen en el espacio de
   minería.

---

## 10. Veredicto Final y Recomendaciones

### Veredicto
> **El sistema está certificado como máquina de investigación con anclaje
> temporal correcto y deduplicación de señales honesta. El catálogo de
> certezas está vacío. NO se autoriza despliegue de capital en vivo.**

`final_edge_catalog.md`: **0 sobrevivientes**. El hito de control del protocolo
indica: *"si está vacío, el mercado destruyó las anomalías"*.

### Recomendaciones (vías legítimas, sin mirar el OOS)
1. **Profundidad de datos**: ≥2 años de RTH M1/M5 limpio (Databento/HistData).
   La ventana actual es el límite inferior aceptable.
2. **Bloques por densidad de tick**: validar el tramo ASIA 02:00–04:00 ET
   (liquidez mínima) como posible fuente de ruido y evaluar su exclusión.
3. **Ampliar el espacio de features**: tokens de VIX/derivadas y de estructura
   de volumen (acumulación/distribución) además de las 9 métricas actuales.
4. **Minería con p-valor por familia**: tras el dedup, considerar un p-value
   combinado por familia para no penalizar a la raíz por sus variantes.
5. **Re-evaluar umbrales con más muestra**: con 216 sesiones IS, `min-support
   0.03` (≈6-7 eventos) sigue siendo frágil; exigir mayor soporte al crecer la
   ventana.

**Prohibición explícita**: no iterar parámetros hasta forzar un superviviente
OOS — convertiría el conjunto ciego en segundo set de entrenamiento.

---

## Apéndice A — Invariantes Críticas de Coherencia (en vigor)

1. **Baseline de sesiones completas**: Z-Score en vivo contra N=60 bloques
   previos cerrados; prohibido rolling sobre filas crudas.
2. **Frontera de sesión Globex**: `session_date = (time_et + 6h).date()`; una
   vela de 18:00 ET pertenece a la sesión del día siguiente.
3. **Cero re-implementación**: `fragment_et`/`assign_block_et` se importan de
   `timezone_utils.py`; `ModelA/B/C` de `regime_encoder.py` (consumidores de
   `oos_backtester`, `llm_risk_committee`, `live_sentinel` sincronizados).
4. **File-drop atómico**: `os.replace()` sobre `MQL5/Files/orden_ejecucion.json`.
5. **API residente**: `mt5.initialize()` previo a todo acceso; scheduler anclado
   a 09:30 US/Eastern, frontera de sesión en ET, sleep fragmentado.

## Apéndice B — Parámetros de Ejecución (V2)

| Parámetro | Valor |
|---|---|
| Ventana Z-Score | 60 sesiones |
| `--min-support` | 0.03 |
| `--min-confidence` | 0.65 |
| `--dedup-improvement` | 0.10 |
| Iteraciones Monte Carlo | 10.000 |
| α Bonferroni | 0.05 |
| Split IS/OOS | 216/93 (70/30, corte 2026-03-25) |
| Bloques ET | ASIA 18:00–02:00 · EUR 02:00–08:00 · PRE 08:00–09:30 · RTH 09:30–16:00 |
| Frontera de sesión | `(time_et + 6h).date()` |
| Criterio de muerte | ΔWR>0.15 ó p>0.05 ó MaxDD>30% ret. acum. |
