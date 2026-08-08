# Motor de Alpha Nasdaq-100 (USTEC/NQ=F)

Pipeline cuantitativo de descubrimiento de anomalías de microestructura para
el Nasdaq-100, con integridad estadística estricta: ingesta → fragmentación →
minería FP-Growth → tribunal FDR-BH (Monte Carlo) → comité LLM → backtest OOS
ciego. 100% vectorizado en **Polars** (cero bucles por fila, cero `.apply()`).

> **Estado actual:** V8 — incluye profundidad de mercado (L2 OBI), flujo
> institucional multitemporal (M1/M5/M15/M30), poda combinatoria a 12 tokens
> por modelo, y una señal consolidada validada en OOS.

---

## 1. Resultado principal (señal consolidada)

```
macro_gex = GAMMA_NEGATIVA  ∧  rth_box_breakout = RUPTURA_ALCISTA
    →  RTH_ALCISTA_FUERTE   (retorno RTH > 0.5%)
```

| Métrica | Valor |
|---|---|
| FDR-BH (100k MC, α=0.05) | q_fdr = 0.0001–0.0005 (3 modelos) |
| Comité LLM | 3/3 aprobadas |
| OOS (barreras ATR estructurales) | **WR 0.833** (10/12), p=0.0017 |
| Causas de cierre | STOP=2, TAKE_PROFIT=10 |
| Barreras | SL = 1.5×ATR(14) M5 pre-señal, TP = 2×\|SL\|, vertical = cierre RTH |

**Lectura económica:** con GEX del día previo en el tercil bajo (gamma
negativa, los dealers amplifican movimientos) y una ruptura alcista del rango
overnight, el flujo de cobertura de opciones tiende a extender el movimiento
alcista durante el RTH.

**Estado de despliegue:** NO autorizado para capital real — requiere
re-validación forward (tracking en vivo) y más muestra OOS (n=12).

---

## 2. Arquitectura

```
ingesta (MT5 / MCP / yfinance)
   │  extract_deep_history.py · extract_mcp_history.py · tick_flow_mcp.py
   │  tick_flow_ingest.py · l2_book_ingest.py · macro_ingest.py · options_ingest.py
   ▼
merge.py ─── fusiona macro + orderflow + GEX/DIX + L2 OBI (join_asof backward, sin lookahead)
   ▼
regime_encoder.py ─── fragmentación ET + tokens V1→V8 + multitemporal (M1/M5/M15/M30)
   ▼
nasdaq_multi_model_sequences.parquet   (463 sesiones × 72 columnas, 0 nulos)
   ▼
rule_miner.py ─── FP-Growth + dedup + tribunal FDR-BH (MC 100k) + poda MI
   ▼
llm_risk_committee.py ─── auditoría LLM + triple barrera estructural (ATR)
   ▼
oos_backtester.py ─── OOS ciego + unificación de señales + criterio de muerte
   ▼
final_edge_catalog.md/json   (señal consolidada)
```

### Invariantes de integridad
1. Anclaje temporal **US/Eastern** nativo (frontera Globex: `session_date = (time_et + 6h).date()`).
2. **Cero lookahead**: los tokens usan solo datos disponibles al momento de la señal
   (ventana temprana [08:00, 10:00) ET para microestructura; GEX del día previo).
3. **Cero re-implementación**: `fragment_et`, `assign_block_et` y `ModelA/B/C`
   provienen de una única fuente.
4. **100% Polars vectorizado** — núcleo del encoder < 5s.
5. OOS **bloqueado** cronológicamente antes de cualquier iteración de minería.

---

## 3. Datos

| Artefacto | Forma | Descripción |
|---|---|---|
| `data/raw/nasdaq_real.parquet` | 149 651 × 6 | M5 real del broker PXBT (2024-06-18 → 2026-08-06), descarga vía MCP |
| `data/raw/nasdaq_orderflow_m5.parquet` | 149 354 × 8 | Cinta clasificada por Tick Rule (buy/sell/delta/CVD por sesión) |
| `data/raw/nasdaq_l2_imbalance_m5.parquet` | 143 151 × 9 | OBI del libro limit (proxy MBP-10; reemplazar por MBP-10 real) |
| `data/fused/nasdaq_m1_macro_fused.parquet` | 143 151 × 35 | Fused multi-capa, 0 nulos |
| `data/processed/nasdaq_multi_model_sequences.parquet` | 463 × 78 | Tokens por sesión, 0 nulos |
| `data/processed/oos_locked.parquet` | 139 × 78 | OOS ciego (corte 2026-01-23) |

---

## 4. Metodología por fases (V1 → V8)

| Fase | Cambio | Resultado |
|---|---|---|
| **V1** | Anclaje por horas fijas ART | 10 hipótesis IS — **artefacto** (DST + familias anidadas) |
| **V2** | Anclaje US/Eastern + `NestedRuleDedup` + Bonferroni | **0** hipótesis reales IS |
| **V3** | Tribunal FDR-BH (MC 100k) + validación vs `scipy` + inyección | **8/8** señales inyectadas recuperadas; diff 0.0 |
| **V4** | Ingesta microstructure/derivados | fused a 29 columnas |
| **V5** | Fast paths: `rth_tick_accel`, `gex_momentum`, `rth_div_cvd`, VIX | 0 supervivientes (muestra corta) |
| **V6** | `METHODOLOGY.md`: caja overnight + cointegración Nikkei + fix de fuga | 0 supervivientes; base de 17 meses limitante |
| **V7** | Re-extracción vía **MCP** (26 meses) + re-cascada | **3 reglas sobreviven FDR-BH** (q<0.02) |
| **V7.1** | Refactor de calibración: elimina `std_IS` (falso WR 1.000), barreras ATR, vertical SESSION_END, **unificación de señales** | **1 señal consolidada**, OOS WR 0.833 p=0.0017 |
| **V8** | **L2 OBI** + flujo institucional multitemporal + **poda a 12 tokens/modelo** | q_fdr 100× más estricto (0.0001–0.0005) |

### Fuga de lookahead detectada (V6)
El primer run V6 arrojó 99 reglas Model-C, todas tautologías
(`rth_div_cvd → RTH_LATERAL`) porque usaban el retorno RTH completo (el target)
como insumo. **Fix:** microestructura solo con ventana temprana
(`cvd_early`, `rth_ret_early`, `z_cvd_early`). El patrón de tautologías fue la
señal que cazó la fuga — el sistema detectó su propio sesgo.

### Defecto de calibración OOS (V7.1)
El backtest original derivaba stop/TP de la std del retorno IS (`-2×std ≈
−5.26%`), inalcanzable intradía → todos los trades cerraban por la barrera
vertical de 55 min → **falso WR 1.000**. **Fix:** SL = 1.5×ATR(14) M5 pre-señal,
TP = 2×|SL|, vertical = cierre del RTH si el consecuente es de sesión completa.

---

## 5. Uso

### Instalación
```bash
pip install -r requirements.txt
# Copiar .env.example a .env y completar con las claves reales
copy .env.example .env
```

### Instalación en otra PC (reproducción del análisis)
El repo incluye los datos y el código; para reproducir la cascada en una
máquina nueva:

```bash
git clone https://github.com/nicots85/patrones.nasdaq.git
cd patrones.nasdaq
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env        # completar OPENAI_API_KEY real
python regime_encoder.py --bench    # verificar núcleo < 5s
python rule_miner.py --iterations 100000
python llm_risk_committee.py --backend openai
python oos_backtester.py
```

> **Notas para otra PC:**
> - `OPENAI_API_KEY` es necesaria para el comité LLM; sin ella usar `--backend offline`.
> - La **ingesta en vivo** (MT5/MCP) no es portable: requiere la terminal MT5 con
>   el servidor MCP local (`127.0.0.1:22346`) y los símbolos del broker.
> - Los parquet del repo son un snapshot; para datos frescos hay que re-correr
>   la ingesta en la máquina con MT5 y volver a subir.

### Cascada completa
```bash
python regime_encoder.py                    # tokens por sesión (V8)
python rule_miner.py --iterations 100000    # minería + tribunal FDR-BH
python llm_risk_committee.py --backend openai
python oos_backtester.py                    # OOS ciego + catálogo final
```

### Ingesta vía MCP (requiere terminal MT5 con servidor MCP en :22346)
```bash
python extract_mcp_history.py --start 2024-06-01   # M5 real
python tick_flow_mcp.py --start 2024-06-18         # orderflow (ticks bid/ask)
python l2_book_ingest.py --input MBP10.parquet     # L2 OBI (MBP-10 real)
```

### Utilerías
```bash
python regime_encoder.py --bench          # valida < 5s
python l2_book_ingest.py --selftest       # valida OBI offline
python check_infrastructure.py            # diagnóstico pre-MT5
```

---

## 6. Decisiones de diseño clave

1. **Poda a 12 tokens/modelo (V8):** protege el denominador FDR-BH. Los 12
   tokens se seleccionan por MI conservando el núcleo validado (`macro_gex`,
   `rth_box_breakout`) y los V8 (`rth_whale_activity`, `rth_whale_macro_m15`,
   `l2_obi_regime`).
2. **Unificación de señales (V7.1):** reglas idénticas de modelos A/B/C se
   colapsan por firma lógica (antecedente + consecuente) en una sola señal que
   reporta qué modelos convergieron.
3. **Barreras estructurales (V7.1):** nunca `std_IS`; siempre ATR de la cinta
   M5 pre-señal del evento.
4. **Multitemporal (V8):** `group_by_dynamic` proyecta la cinta en M1 (opcional),
   M5 (nativa), M15/M30 (macro) — sin bucles, compilación nativa Rust.

---

## 7. Limitaciones y próximos pasos

**Limitaciones**
- OOS pequeño (12 eventos para la señal); edge significativo pero frágil.
- L2 OBI es un **proxy calibrado** (sin MBP-10 real del broker); reemplazar el
  archivo al disponer de profundidad real.
- Ventana de un solo régimen de mercado (2024-10 → 2026-08).
- M1 desactivado hasta generar `nasdaq_orderflow_m1.parquet`.

**Próximos pasos**
1. Re-validación forward de la señal (tracking en vivo) antes de operar capital.
2. MBP-10 real → L2 OBI real.
3. Minería conjuntiva de 2 items (caja overnight × GEX × whale).
4. Separar por régimen de volatilidad (VIX bajo/alto).
