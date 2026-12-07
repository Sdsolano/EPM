"""Tests de las migraciones automáticas al arrancar la API normal (sin modo demo).

Los tests con Postgres usan la base temporal de test_demo_mode (se saltan sin TEST_DATABASE_URL).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import psycopg2
import pytest

from src.adjustments import migrations
from tests.test_demo_mode import base_temporal  # noqa: F401  (fixture)

ARCHIVOS = ["001_init.sql", "002_versionado.sql"]


def test_sin_variable_no_intenta_conectar(monkeypatch):
    monkeypatch.delenv("AJUSTES_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:1/factores")  # no es la de ajustes
    llamadas = []
    monkeypatch.setattr(psycopg2, "connect", lambda *a, **k: llamadas.append(a))
    assert migrations.migrar_en_segundo_plano() is None
    assert llamadas == []


def test_no_bloquea_el_arranque(monkeypatch):
    monkeypatch.setenv("AJUSTES_DATABASE_URL", "postgresql://u:p@h/db")
    liberar, llamadas = threading.Event(), []

    def lenta(dsn, **opciones):
        llamadas.append((dsn, opciones))
        liberar.wait(10)

    monkeypatch.setattr(migrations, "aplicar_migraciones", lenta)
    hilo = migrations.migrar_en_segundo_plano()
    try:
        assert hilo.daemon and hilo.is_alive()  # volvió sin esperar a la base
    finally:
        liberar.set()
        hilo.join(10)
    dsn, opciones = llamadas[0]
    assert dsn == "postgresql://u:p@h/db"
    assert opciones["connect_timeout_s"] > 0 and opciones["lock_timeout_ms"] > 0


@pytest.mark.parametrize("dsn", [
    "postgresql://usuario:Secreto123%zz@127.0.0.1:1/db",  # mal formada: libpq cita el trozo erróneo
    "host=127.0.0.1 port=Secreto123 dbname=db",           # libpq cita el valor inválido
])
def test_fallo_deja_warning_sin_credenciales(monkeypatch, caplog, dsn):
    monkeypatch.setenv("AJUSTES_DATABASE_URL", dsn)
    monkeypatch.setattr(migrations.time, "sleep", lambda s: None)
    with caplog.at_level(logging.DEBUG):
        migrations.migrar_en_segundo_plano().join(60)
    avisos = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(avisos) == 1 and "no se pudo aplicar el esquema" in avisos[0].getMessage()
    assert avisos[0].exc_info is None
    assert "Secreto123" not in caplog.text


@pytest.mark.parametrize("demo, esperadas", [(None, 1), ("1", 0)])
def test_startup_de_la_api(monkeypatch, demo, esperadas):
    """La API normal migra al arrancar; en modo demo no (ya lo hace demo.py)."""
    from src.api import main

    assert main.startup_event in main.app.router.on_startup
    if demo is None:
        monkeypatch.delenv("DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("DEMO_MODE", demo)
    llamadas = []
    monkeypatch.setattr(main, "migrar_en_segundo_plano", lambda: llamadas.append(1))
    asyncio.run(main.startup_event())
    assert len(llamadas) == esperadas


# --- Con Postgres -----------------------------------------------------------

def test_varios_workers_a_la_vez(base_temporal):  # noqa: F811
    resultados = []
    hilos = [threading.Thread(target=lambda: resultados.append(
        migrations.aplicar_migraciones(base_temporal, intentos=1, lock_timeout_ms=5000))) for _ in range(4)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(30)
    assert resultados == [ARCHIVOS] * 4


def test_sql_compatible_con_postgres_12():
    """El servidor usa Postgres 12: gen_random_uuid() no existe ahí sin pgcrypto."""
    for ruta in migrations.SQL_DIR.glob("*.sql"):
        sentencias = [linea.split("--")[0] for linea in ruta.read_text(encoding="utf-8").splitlines()]
        assert "gen_random_uuid" not in "\n".join(sentencias), ruta.name


def test_reaplicar_sobre_datos_no_los_cambia(base_temporal):  # noqa: F811
    migrations.aplicar_migraciones(base_temporal, intentos=1)
    foto = """SELECT (SELECT jsonb_agg(to_jsonb(c) ORDER BY id) FROM ajustes.corrida c),
                     (SELECT jsonb_agg(to_jsonb(v) ORDER BY corrida_id) FROM ajustes.corrida_version v),
                     (SELECT count(*) FROM pg_constraint WHERE connamespace = 'ajustes'::regnamespace)"""
    conn = psycopg2.connect(base_temporal)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO ajustes.corrida (id, ucp, semana_inicio, fecha_corte, fecha_emision, estado)
                           VALUES ('00000000-0000-0000-0000-000000000001', 'U', '2026-01-05', '2026-01-01',
                                   '2026-01-02', 'aprobada')""")
        migrations.aplicar_migraciones(base_temporal, intentos=1)  # primera pasada: snapshot de la corrida
        with conn.cursor() as cur:
            cur.execute(foto)
            antes = cur.fetchone()
        migrations.aplicar_migraciones(base_temporal, intentos=1)
        with conn.cursor() as cur:
            cur.execute(foto)
            assert cur.fetchone() == antes
    finally:
        conn.close()


def test_lock_ocupado_no_espera_indefinidamente(base_temporal):  # noqa: F811
    migrations.aplicar_migraciones(base_temporal, intentos=1)
    otro = psycopg2.connect(base_temporal)
    try:
        with otro.cursor() as cur:
            cur.execute("SELECT * FROM ajustes.corrida")  # transacción abierta: ACCESS SHARE
        t0 = time.monotonic()
        with pytest.raises(psycopg2.errors.LockNotAvailable):
            migrations.aplicar_migraciones(base_temporal, intentos=1, lock_timeout_ms=300)
        assert time.monotonic() - t0 < 10
    finally:
        otro.close()
