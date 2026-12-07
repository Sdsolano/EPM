"""Aplica las migraciones SQL del módulo de ajustes (src/adjustments/sql/*.sql) de forma idempotente.

Pensado para el arranque del servicio: las migraciones se pueden re-aplicar (IF NOT EXISTS y bloques
condicionales) y un advisory lock evita carreras si arrancan varios workers o instancias a la vez.
La API normal usa `migrar_en_segundo_plano` (main.py); el modo demo llama a `aplicar_migraciones` (demo.py).
Para uso manual sigue existiendo scripts/apply_adjustments_schema.py.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import List, Optional

from src.adjustments.store import ENV_DSN

logger = logging.getLogger(__name__)

SQL_DIR = Path(__file__).resolve().parent / "sql"
_LOCK_KEY = 7_204_001  # clave arbitraria del advisory lock
_CONNECT_TIMEOUT_S = 10
_LOCK_TIMEOUT_MS = 5_000


def aplicar_migraciones(dsn: str, sql_dir: Path = SQL_DIR, intentos: int = 15, espera_s: float = 2.0,
                        connect_timeout_s: Optional[int] = None,
                        lock_timeout_ms: Optional[int] = None) -> List[str]:
    """Aplica en orden lexicográfico cada .sql (una transacción por archivo). Reintenta la conexión
    (la base puede tardar en estar lista al arrancar). Devuelve los archivos aplicados.

    `lock_timeout_ms` limita la espera de locks: 002 pide ACCESS EXCLUSIVE sobre las tablas aunque no
    haya nada que cambiar y, mientras espera, deja en cola a las consultas que llegan detrás."""
    import psycopg2

    archivos = sorted(Path(sql_dir).glob("*.sql"))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos .sql en {sql_dir}")
    ultimo: Exception | None = None
    for i in range(max(1, intentos)):
        try:
            opciones = {} if connect_timeout_s is None else {"connect_timeout": connect_timeout_s}
            conn = psycopg2.connect(dsn, **opciones)
            break
        except psycopg2.OperationalError as e:
            ultimo = e
            if i + 1 < intentos:
                time.sleep(espera_s)
    else:
        raise RuntimeError(f"No se pudo conectar a la base tras {intentos} intentos: {ultimo}")
    aplicados: List[str] = []
    try:
        with conn.cursor() as cur:
            if lock_timeout_ms is not None:
                cur.execute("SET lock_timeout = %s", (int(lock_timeout_ms),))
            cur.execute("SELECT pg_advisory_lock(%s)", (_LOCK_KEY,))
        conn.commit()
        try:
            for path in archivos:
                with conn:  # commit por archivo, rollback si falla
                    with conn.cursor() as cur:
                        cur.execute(path.read_text(encoding="utf-8"))
                aplicados.append(path.name)
        finally:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_KEY,))
            conn.commit()
    finally:
        conn.close()
    logger.info("[ajustes] migraciones aplicadas: %s", ", ".join(aplicados))
    return aplicados


def _describir_error(e: Exception) -> str:
    """Resumen apto para el log. El texto de un error de conexión o de DSN mal formado puede traer
    trozos de la URL (contraseña incluida), así que solo se copia el mensaje de errores del servidor SQL."""
    codigo = getattr(e, "pgcode", None)
    if codigo:
        return f"SQLSTATE {codigo}: {e.diag.message_primary}"
    if isinstance(e, RuntimeError):
        return "no se pudo conectar a la base"
    return type(e).__name__


def _migrar_sin_propagar(dsn: str) -> None:
    try:
        aplicar_migraciones(dsn, connect_timeout_s=_CONNECT_TIMEOUT_S, lock_timeout_ms=_LOCK_TIMEOUT_MS)
    except Exception as e:  # noqa: BLE001 — la API sigue sirviendo todo lo demás
        # Sin exc_info: el traceback incluiría el texto original de la excepción.
        logger.warning(
            "[ajustes] no se pudo aplicar el esquema al arrancar (%s). La API sigue funcionando; si el "
            "esquema no está al día, /adjustments fallará. Revisa %s y los permisos, y reinicia o ejecuta "
            "scripts/apply_adjustments_schema.py.", _describir_error(e), ENV_DSN)


def migrar_en_segundo_plano() -> Optional[threading.Thread]:
    """Si hay `AJUSTES_DATABASE_URL`, aplica las migraciones en un hilo aparte (no demora el arranque).
    Sin la variable no hace nada y devuelve None."""
    dsn = os.getenv(ENV_DSN)
    if not dsn:
        return None
    hilo = threading.Thread(target=_migrar_sin_propagar, args=(dsn,), name="migraciones-ajustes", daemon=True)
    hilo.start()
    return hilo
