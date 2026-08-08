# INFORME DE RESULTADOS — RE-EXTRACCIÓN VÍA MCP + BASE EXTENDIDA (V7)
## Primer hallazgo genuino del motor + auditoría de integridad del OOS

| Campo | Valor |
|---|---|
| **Fecha** | 2026-08-08 |
| **Acción** | Re-descarga de USTEC vía MCP (MT5) + re-ejecución completa de la cascada |
| **Veredicto preliminar** | 3 reglas sobreviven FDR-BH (q<0.02) y muestran edge OOS significativo en el consecuente real — **PERO** el backtest triple-barrera está mal calibrado (WR 1.000 = artefacto) |
| **Estado** | Requiere decisión: corregir calibración TB y re-auditar, o documentar como está |

---

## 1. Resumen ejecutivo

Con la profundidad de datos que el MCP desbloqueó (~26 meses vs 17), el motor
cruzó un umbral crítico: **por primera vez, reglas sobreviven al tribunal
FDR-BH** (3, una por modelo, todas la misma configuración). La regla
`GAMMA_NEGATIVA + RUPTURA_ALCISTA → RTH_ALCISTA_FUERTE` muestra un edge
**estadísticamente significativo en OOS** cuando se evalúa contra su
consecuente real (retorno diario): Fisher exact p=0.019, OR=4.35, t-test
p=0.0086.

**Sin embargo**, el `oos_backtester` reportó WR OOS **1.000 (12/12)**, que es
**un artefacto de la triple barrera**: con stop −5.26% / TP +7.89% (barreras
inalcanzables en el RTH), los 12 trades cierran por `VERTICAL` (55 min) y
"ganan" solo si el precio sube en 55 minutos. En 3 de los 12 días el retorno
del día completo fue **negativo** (la triple barrera dio pnl positivo de todos
modos). La verificación honesta del consecuente da 8/12 (67%), no 12/12.

**Conclusión operativa:** el edge parece real (no es la tautología de V6), pero
el pipeline de validación OOS necesita corrección de calibración antes de poder
declarar la regla como certeza explotable.

---

## 2. Datos — qué se descargó y cómo

| Artefacto | Antes (V6) | Ahora (V7) | Delta |
|---|---|---|---|
| `raw/nasdaq_real.parquet` (M5) | 100,299 velas | **149,651 velas** | +49% |
| Rango raw | 2025-02-28 → 2026-08-04 | **2024-06-18 → 2026-08-06** | +14 meses |
| `raw/nasdaq_orderflow_m5.parquet` | 105,874 barras | **149,354 barras** | +41% |
| Rango orderflow | 2025-02-02 → 2026-08-05 | **2024-06-18 → 2026-08-05** | +14 meses |
| `fused/nasdaq_m1_macro_fused.parquet` | 100,299 × 29 | **143,151 × 29** | +43% |
| `processed/nasdaq_multi_model_sequences.parquet` | 299 × 78 | **463 × 78** | +55% sesiones |
| `processed/oos_locked.parquet` | 90 × 78 | **139 × 78** | +54% |

**Método de descarga (MCP):**
- `get_chart_history` (M5) del servidor MCP en `127.0.0.1:22346` — 149,662 velas.
- `get_chart_ticks_history` (bid/ask) paginado → agregado M5 con **Tick Rule**
  idéntica a `tick_flow_ingest.py` (CVD por sesión Globex) — cubre el tramo
  histórico que el paquete `MetaTrader5` no servía.
- Límites del broker: M5/M1 solo desde **2024-06-18**; antes solo diario.
  D1 llega a 2012. (Los "3 años" pedidos no existen a granularidad M5 en PXBT.)
- Scripts nuevos: `extract_mcp_history.py`, `tick_flow_mcp.py` (paginación
  robusta, reintentos, persistencia resumible).

**Calidad:** 0 nulos, 0 duplicados, 0.4% gaps >20min, schema canónico
`time(ns, US/Eastern) | OHLCV`.

**Exclusiones del encoder (acumulado):** 1,051 historia <60d/varianza nula ·
818 bloque faltante · 19 historia <20d · 18 inicio.

---

## 3. Resultado de la minería — el primer hallazgo genuino

Configuración del tribunal: FDR-BH, α=0.05, MC **100,000**, p-floor 1e-5,
`min-support 0.05`, `min-conf 0.65`, `min-mi 0.025`.

Corte cronológico recalibrado por la ventana: **2026-01-23** (IS=324, OOS=139).
(Antes: 2026-03-27, IS=209/OOS=90.)

| Modelo | Crudas FP-Growth | Candidatas (tras dedup) | Superviven FDR-BH |
|---|---|---|---|
| a | 915 | 470 | **1** |
| b | 1,079 | 299 | **1** |
| c | 3,288 | 1,539 | **1** |

**La regla (idéntica en los 3 modelos, solo cambia el prefijo `model_X`):**

```
macro_gex=GAMMA_NEGATIVA  ∧  rth_box_breakout=RUPTURA_ALCISTA
    →  RTH_ALCISTA_FUERTE   (retorno RTH > 0.5%)
```

| Métrica | Modelo A | Modelo B | Modelo C |
|---|---|---|---|
| rule_id | R_A_469 | R_B_298 | R_C_1538 |
| q_fdr | 0.00470 | 0.00299 | 0.01539 |
| p_raw (MC) | 1e-5 | 1e-5 | 1e-5 |
| Ocurrencias | 28 | 28 | 28 |
| Soporte (IS) | 5.86% | 5.86% | 5.86% |
| Confianza | 0.679 | 0.679 | 0.679 |
| Win rate IS | 85.7% | 85.7% | 85.7% |
| Retorno medio IS | +0.92% | +0.92% | +0.92% |

**Lectura económica:** GEX del día previo en el tercil bajo (gamma negativa:
los dealers de opciones amplifican movimientos) + ruptura alcista del rango
overnight → continuación alcista en el RTH. Coherente con la literatura de
microestructura de opciones.

---

## 4. Comité LLM — 3 aprobadas

```
llm_risk_committee.py --backend openai
→ 3 hipótesis: APROBADAS=3, VETADAS=0, FALLAS=0
```
Auditor: `openai_compat:deepseek-v4-flash`. Las 3 pasaron la auditoría LLM
(justificación institucional de la gamma negativa + ruptura alcista).

---

## 5. Backtest OOS — el problema de calibración (crítico)

### 5.1 Lo que reportó el backtester

```
R_A_469: 12 eventos OOS | WR 1.000 vs IS 0.857 | p=0.0000 | OOS_SURVIVED
R_B_298: 12 eventos OOS | WR 1.000 vs IS 0.857 | p=0.0000 | OOS_SURVIVED
R_C_1538: 12 eventos OOS | WR 1.000 vs IS 0.857 | p=0.0000 | OOS_SURVIVED
→ Catálogo: 3 sobrevivientes (final_edge_catalog.md)
```

### 5.2 Auditoría de integridad — el WR 1.000 es un artefacto

La triple barrera usó: **stop −5.26%, TP +7.89%, vertical 55 min** (derivados de
`stop_z_mult=2.0 × std_IS 2.63%`). Con un rango RTH diario de ~±1-2%, esas
barreras son inalcanzables en 55 minutos:

- **Los 12 trades OOS cerraron todos por `VERTICAL` (55 min)**, nunca por STOP/TP.
- El pnl es el retorno de la **primera hora del RTH**, no el retorno del día.
- **3 de 12 días** (2026-03-16, 2026-03-17, 2026-06-10) tuvieron retorno diario
  **negativo**, pero la triple barrera cerró con pnl positivo.

```
fecha        target_día   pnl_TB(55min)   concordancia
2026-03-16   -0.00109     +0.00241         DIVERGE
2026-03-17   -0.00190     +0.00245         DIVERGE
2026-06-10   -0.00873     +0.01122         DIVERGE
→ concordancia de signo: 9/12
```

**Consecuencia:** el backtest OOS **no está validando el consecuente que se
minó** (`RTH_ALCISTA_FUERTE` = retorno diario > 0.5%). Mide un trade intradiario
de 55 min con barreras irreales. El "12/12" es ilusorio.

### 5.3 El test honesto del consecuente real (recalculado)

Evaluando la regla contra su **consecuente real** (retorno RTH completo del día):

| Métrica | Regla (12 eventos) | Base OOS (139) |
|---|---|---|
| P(target > 0.5%) | **0.667** (8/12) | 0.345 |
| P(target > 0) | **0.750** | 0.525 |
| Retorno medio | **+0.60%** | +0.03% |

- **Fisher exact** (2×2, regla vs resto OOS, target >0.5%): **p=0.0186, OR=4.35**
- **t-test** (media > 0): **p=0.0086**
- n=12 OOS es pequeño; el edge es real pero con incertidumbre alta.

**Conclusión del auditor:** la regla tiene un edge OOS estadísticamente
significativo en el consecuente correcto, pero el pipeline de OOS actual lo
**sobre-estima** (12/12 falso) por la mala calibración de la triple barrera.

---

## 6. Distribuciones de features (base extendida, 463 sesiones)

| Feature | V6 (299) | V7 (463) | Ganancia de poder |
|---|---|---|---|
| rth_box_breakout RUPTURA_ALCISTA | 38 | **117** | 3× |
| rth_box_breakout RUPTURA_BAJISTA | 24 | **99** | 4× |
| rth_box_breakout DENTRO_DE_CAJA | 237 | 247 | — |
| nikkei_coint ALCISTA | 98 | **191** | 2× |
| nikkei_coint BAJISTA | 88 | **157** | 1.8× |
| nikkei_coint DESACOPLADO | 113 | 115 | — |

La base duplicada dio a las rupturas de caja (el factor con mayor evidencia
documental) un poder estadístico 3-4× mayor — lo que explica por qué ahora
emergió un hallazgo donde antes el tribunal solo veía ruido.

---

## 7. Estado de los artefactos (verificados)

| Artefacto | Estado | Nota |
|---|---|---|
| `data/raw/nasdaq_real.parquet` | ✅ | 149,651 velas, 0 nulos, 0 dup |
| `data/raw/nasdaq_orderflow_m5.parquet` | ✅ | 149,354 barras, 0 nulos |
| `data/fused/nasdaq_m1_macro_fused.parquet` | ✅ | 143,151 × 29, 0 nulos |
| `data/processed/nasdaq_multi_model_sequences.parquet` | ✅ | 463 × 78, 0 nulos |
| `data/processed/oos_locked.parquet` | ✅ | 139 × 78 (corte 2026-01-23) |
| `data/processed/validated_hypotheses.json` | ✅ | 3 reglas (q_fdr < 0.02) |
| `data/processed/execution_ready_hypotheses.json` | ✅ | 3 aprobadas por comité |
| `data/reports/final_edge_catalog.md/json` | ⚠️ | 3 sobrevivientes — **pero WR 1.000 = artefacto de calibración TB** |
| `data/reports/FINAL_REPORT.md` | ⏳ | **Desactualizado** (dice 0 supervivientes / no desplegar) |

Backups generados: `data/raw/nasdaq_real_pre_mcp.parquet` (raw previo).
El orderflow previo quedó fusionado (resumible); no se perdió nada.

---

## 8. Riesgos y limitaciones

1. **Calibración de la triple barrera** (bloqueante): stop/TP derivados de la
   std del retorno IS de la regla (2.63%) dan distancias irreales (5%/8%) que
   ningún RTH alcanza en 55 min → todo trade cierra por vertical y el WR es
   meaningless. Hay que derivar stop/TP del ATR RTH o del retorno diario típico.
2. **n=12 eventos OOS**: el edge (OR=4.35, p=0.019) es significativo pero frágil.
   Un par de reversiones más lo degradaría.
3. **3 reglas = 1 sola señal**: R_A/B/C son la misma configuración con distinto
   prefijo de modelo; el "3 supervivientes" es 1 hallazgo real contado 3 veces.
4. **Ventana extendida en un solo régimen**: 2024-10→2026-08 incluye
   condiciones de mercado específicas; sin separar bull/bear/vol.
5. **El consecuente binario (>0.5%) es exigente**: el backtest TB intradiario no
   lo replica; hay que decidir qué mide el OOS: ¿trade ejecutable o consecuente
   estadístico?

---

## 9. Decisiones pendientes para evaluar

**A. ¿Corregir la calibración de la triple barrera?**
   Recomendado. Ej.: stop = ATR RTH × 1.5 (de las velas del día), TP = stop ×
   1.5, vertical = ventana coherente con el consecuente (p.ej. cierre del RTH
   o 120 min). Luego re-auditar las 3 reglas y regenerar el catálogo.

**B. ¿Declarar la regla como certeza?**
   Aún NO, hasta re-validar con OOS corregido. Con n=12 y un OR=4.35, el
   dictamen honesto es "prometedor pero no desplegable todavía".

**C. ¿Actualizar FINAL_REPORT.md?**
   El informe maestro sigue diciendo "0 supervivientes". Hay que reflejar el
   nuevo estado (V7: primer hallazgo, con su caveat de calibración).

**D. ¿Unificar las 3 reglas en 1 señal?**
   Las 3 son la misma configuración; el catálogo debería reportarlas como una
   sola anomalía (o exigir que la señal sea estable en los 3 modelos, lo cual
   de hecho es un buen test de robustez: lo es).

---

## 10. Veredicto preliminar

> **La re-extracción vía MCP duplicó la profundidad de datos y destrabó el
> descubrimiento: por primera vez el tribunal FDR-BH aprueba reglas**
> (`GAMMA_NEGATIVA + RUPTURA_ALCISTA → RTH_ALCISTA_FUERTE`, q_fdr 0.003–0.015).
> El edge se mantiene en OOS contra el consecuente real (Fisher p=0.019,
> OR=4.35), lo que lo distingue de la tautología de V6.
>
> **PERO** el WR OOS 1.000 reportado es un artefacto de la mala calibración de
> la triple barrera (stop/TP irreales → cierre por vertical a los 55 min).
> **NO se recomienda desplegar capital todavía**: primero corregir la
> calibración TB y re-auditar. La señal es el hallazgo más sólido del proyecto
> hasta la fecha, pero requiere una validación OOS honesta antes de operarse.
