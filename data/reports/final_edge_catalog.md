# Catálogo Final de Anomalías — Backtest OOS Ciego

**Fecha de auditoría:** 2026-08-08 21:49 UTC

**Fuente:** C:\Users\Usuario\Desktop\patrones nasdaq\data\processed\execution_ready_hypotheses.json

**OOS bloqueado:** C:\Users\Usuario\Desktop\patrones nasdaq\data\processed\oos_locked.parquet

**Serie cruda (RTH M5/M1):** C:\Users\Usuario\Desktop\patrones nasdaq\data\fused\nasdaq_m1_macro_fused.parquet


## Resumen

- Señales consolidadas auditadas: **1**
- Sobrevivientes al OOS: **1**
- INVÁLIDAS POR SOBREAJUSTE: **0**

> V7.1: reglas idénticas de modelos distintos se colapsan en una única señal consolidada (firma lógica antecedente + consecuente).

## Certezas definitivas (sobrevivientes OOS)

### 1. Señal Consolidada — modelos: [a, b, c]

- **Reglas convergentes:** R_A_045, R_B_008, R_C_020
- **Antecedente:** ['model_a_macro_gex=GAMMA_NEGATIVA', 'model_a_rth_box_breakout=RUPTURA_ALCISTA']
- **Consecuente:** ['RTH_ALCISTA_FUERTE']
- **Eventos OOS:** 12 | Win Rate OOS: 83.33% (IS: 85.71%)
- **Delta Win Rate:** +0.024
- **Retorno medio OOS:** +0.0025 (σ=0.0023) | p-OOS (t): 0.0017
- **Sharpe empírico:** 17.02 | **Calmar:** 240.10 | **Payoff ratio:** 2.49
- **Max Drawdown OOS:** 0.26%
- **Barreras (ATR M5 pre-señal por evento):** SL = 1.5×ATR(14) | TP = 2×|SL| | Vertical = 390
- **Causas de cierre:** STOP=2, TAKE_PROFIT=10 (n=12)
- **Dictamen LLM:** La confluencia de GAMMA_NEGATIVA con ruptura alcista de rango tiene justificación institucional: un entorno de gamma negativa implica que los creadores de mercado/hedgers de opciones deben comprar el subyacente cuando el precio sube para cubrir su posición corta de gamma. Esto genera un mecanismo de retroalimentación positiva legítimo que puede amplificar una ruptura alcista y sostener el movimiento en la sesión RTH. Las métricas estadísticas son sólidas aunque provienen de muestra in-sample.

