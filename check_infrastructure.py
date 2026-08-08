"""Diagnóstico e integridad de entorno — comprobación pre-MT5 (Windows).

Valida la cadena completa antes de la fase de ejecución en MQL5:
    1. Archivo .env (OPENAI_API_KEY, LLM_BASE_URL, MQL5_FILES_PATH).
    2. Conexión directa a la terminal MetaTrader 5 (mt5.initialize + symbol_info).
    3. Escritura atómica real en MQL5/Files (os.replace + borrado inmediato).
    4. Catálogo de certezas listas para operar en vivo.

Si todo pasa: banner verde de certificación. Si algo falla: línea exacta del
problema y aborto con EXIT=1.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

try:
    import colorama
    colorama.init()
    GREEN, RED, YELLOW, RESET = (colorama.Fore.GREEN, colorama.Fore.RED,
                                 colorama.Fore.YELLOW, colorama.Style.RESET_ALL)
except Exception:  # noqa: BLE001
    GREEN = RED = YELLOW = RESET = ""

BASE_DIR = Path(__file__).resolve().parent
EXECUTION_JSON = BASE_DIR / "data" / "processed" / "execution_ready_hypotheses.json"
OOS_CATALOG_JSON = BASE_DIR / "data" / "reports" / "final_edge_catalog.json"
SYMBOL_CANDIDATES = ("US100", "USTEC", "US100.cash")
HANDSHAKE_TMP = "test_handshake.tmp"
HANDSHAKE_JSON = "test_handshake.json"

REQUIRED_ENV = ("OPENAI_API_KEY", "LLM_BASE_URL", "MQL5_FILES_PATH")


def lineno() -> int:
    return inspect.currentframe().f_back.f_lineno


def main() -> int:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")

    print(f"\n{'=' * 66}")
    print("  DIAGNÓSTICO DE INFRAESTRUCTURA CUANTITATIVA (PRE-MT5)")
    print(f"{'=' * 66}\n")

    # ---------- CHECK 1: .env ----------
    missing = [k for k in REQUIRED_ENV if not os.getenv(k, "").strip()]
    if missing:
        print(f"{RED}[FAIL] check_infrastructure.py:{lineno()} → variables ausentes o vacías en .env: {missing}{RESET}")
        print("       Edite el archivo .env en la raíz del proyecto.")
        return 1
    print(f"{GREEN}[ OK ]{RESET} .env cargado: "
          + ", ".join(f"{k}=<{len(os.getenv(k,'').strip())} chars>" for k in REQUIRED_ENV))

    # ---------- CHECK 2: MT5 ----------
    import MetaTrader5 as mt5
    if not mt5.initialize():
        print(f"{RED}[FAIL] check_infrastructure.py:{lineno()} → mt5.initialize() devolvió False.{RESET}")
        print("       ¿La terminal MetaTrader 5 está abierta y con sesión iniciada en Windows?")
        return 1

    symbol = next((s for s in SYMBOL_CANDIDATES if mt5.symbol_info(s) is not None), None)
    info = mt5.symbol_info(symbol) if symbol else None
    if info is None:
        print(f"{RED}[FAIL] check_infrastructure.py:{lineno()} → symbol_info() nulo para {symbol or SYMBOL_CANDIDATES}.{RESET}")
        print("       La API de Python no tiene lectura sobre el símbolo Nasdaq de la terminal.")
        mt5.shutdown()
        return 1
    tinfo = mt5.terminal_info()
    print(f"{GREEN}[ OK ]{RESET} MT5 comunicando: símbolo={symbol} | "
          f"terminal={tinfo.name if tinfo else 'n/d'} | datos={tinfo.data_path if tinfo else 'n/d'}")

    # ---------- CHECK 3: escritura atómica en MQL5/Files ----------
    files_dir = Path(os.getenv("MQL5_FILES_PATH", "").strip())
    if not files_dir.is_absolute():
        print(f"{YELLOW}[WARN]{RESET} MQL5_FILES_PATH no es ruta absoluta: {files_dir}")
    try:
        files_dir.mkdir(parents=True, exist_ok=True)
        tmp = files_dir / HANDSHAKE_TMP
        final = files_dir / HANDSHAKE_JSON
        tmp.write_text(json.dumps({"probe": "handshake"}), encoding="utf-8")
        os.replace(str(tmp), str(final))
        if not final.is_file():
            raise OSError("el renombrado atómico no produjo el archivo final")
        final.unlink()
        leftover = tmp.exists() or final.exists()
        if leftover:
            raise OSError("quedaron restos del handshake en MQL5/Files")
    except OSError as exc:
        print(f"{RED}[FAIL] check_infrastructure.py:{lineno()} → I/O denegado en {files_dir}: {exc}{RESET}")
        print("       El sistema operativo o la terminal MT5 bloquean la escritura (permisos/antivirus).")
        mt5.shutdown()
        return 1
    print(f"{GREEN}[ OK ]{RESET} escritura atómica certificada en {files_dir} "
          f"(tmp→os.replace→delete, sin restos).")

    # ---------- CHECK 4: catálogo de certezas ----------
    try:
        payload = json.loads(EXECUTION_JSON.read_text(encoding="utf-8"))
        hipotesis = payload.get("hipotesis_para_ejecucion", [])
        aprobadas = sum(1 for h in hipotesis if h.get("status") == "APPROVED")
        oos_count = 0
        if OOS_CATALOG_JSON.exists():
            oos_count = len(json.loads(OOS_CATALOG_JSON.read_text(encoding="utf-8"))
                            .get("reglas_certezas", []))
    except Exception as exc:  # noqa: BLE001
        print(f"{RED}[FAIL] check_infrastructure.py:{lineno()} → catálogo ilegible: {exc}{RESET}")
        mt5.shutdown()
        return 1
    print(f"{GREEN}[ OK ]{RESET} hipótesis APPROVED listas para operar: {aprobadas} "
          f"(certezas OOS confirmadas: {oos_count}).")

    mt5.shutdown()
    print(f"\n{GREEN}{'=' * 66}")
    print("  INFRAESTRUCTURA DE ALTA FRECUENCIA CONECTADA Y CERTIFICADA")
    print(f"{'=' * 66}{RESET}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
