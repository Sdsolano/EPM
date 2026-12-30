"""Modelo configurable, limpieza de enlaces y manejo de fallos/lentitud en las consultas a OpenAI. Sin red."""

from __future__ import annotations

import asyncio
import time
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.adjustments import eventos
from src.adjustments import router as router_mod
from src.api import main
from src.utils.openai_utils import ENV_MODELO, MODELO_DEFAULT, modelo_openai, quitar_enlaces

LUNES = date(2025, 9, 8)
RANGO = {"ucp": "X", "fecha_inicio": "2025-09-08", "fecha_fin": "2025-09-14"}


class ClienteFalso:
    def __init__(self, texto="{}"):
        self.pedidos = []
        self.texto = texto
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.pedidos.append(kw)
        return SimpleNamespace(output_text=self.texto)


@pytest.mark.parametrize("valor, esperado", [(None, MODELO_DEFAULT), ("  ", MODELO_DEFAULT), ("otro", "otro")])
def test_modelo_configurable(monkeypatch, valor, esperado):
    if valor is None:
        monkeypatch.delenv(ENV_MODELO, raising=False)
    else:
        monkeypatch.setenv(ENV_MODELO, valor)
    assert modelo_openai() == esperado
    cliente = ClienteFalso('{"2025-09-10": "Concierto"}')
    assert eventos.consultar_openai("X", "2025-09-08", "2025-09-14", client=cliente) == {"2025-09-10": "Concierto"}
    assert cliente.pedidos[0]["model"] == esperado


def test_cliente_de_eventos_usa_timeout_amplio(monkeypatch):
    creado = {}

    def falso(**kw):
        creado.update(kw)
        return ClienteFalso()

    monkeypatch.setenv("API_KEY", "prueba")
    monkeypatch.setattr("openai.OpenAI", falso)
    eventos.consultar_openai("X", "2025-09-08", "2025-09-14")
    assert creado["timeout"] == eventos.TIMEOUT_OPENAI == 60


@pytest.mark.parametrize("texto, esperado", [
    ("Fue festivo. ([submerce.co](https://www.submerce.co/a-b/?utm_source=openai)) Llovió.", "Fue festivo. Llovió."),
    ("Bajó ([a.co](https://a.co/x), [b.co](https://b.co/y)).", "Bajó."),
    ("Según [la feria](https://x.co/a_(b)) hubo cierre.", "Según la feria hubo cierre."),
    ("Ver https://x.co/a?b=1. Llovió.", "Ver. Llovió."),
    ("Bajó 6 % (festivo) en [Medellín].", "Bajó 6 % (festivo) en [Medellín]."),
    ("Bajó (ver https://x.co/a).", "Bajó."),
    ("Bajó (https://a.co/x; https://b.co/y).", "Bajó."),
    ("Ver https://x.co/A_(b) fin.", "Ver fin."),
    ("", ""),
])
def test_quitar_enlaces(texto, esperado):
    assert quitar_enlaces(texto) == esperado


def test_quitar_enlaces_no_se_congela_con_citas_sin_cerrar():
    inicio = time.perf_counter()
    quitar_enlaces("(" + "[x.co](https://x.co/a)  " * 300 + "y otros")
    assert time.perf_counter() - inicio < 2


def test_analisis_de_desvio_sin_enlaces_y_con_modelo(monkeypatch):
    cliente = ClienteFalso("El festivo redujo la industria. ([x.co](https://x.co/a)) Llovió en la zona.")
    monkeypatch.setenv("API_KEY", "prueba")
    monkeypatch.setenv(ENV_MODELO, "otro")
    monkeypatch.setattr(main, "OpenAI", lambda **kw: cliente)
    monkeypatch.setattr(main._xm_ido_client, "get_eventos_dna_para_fecha", lambda fecha: [])
    r = asyncio.run(main.analyze_deviation_with_openai("X", "2025-09-10", 6.0))
    assert r == "El festivo redujo la industria. Llovió en la zona."
    assert cliente.pedidos[0]["model"] == "otro"


def _falla(*args, **kwargs):
    raise eventos.EventosNoDisponibles("model_not_found")


def test_get_events_informa_el_fallo_y_distingue_vacio(monkeypatch, tmp_path):
    monkeypatch.setenv(eventos.ENV_CACHE_DIR, str(tmp_path))
    cliente = TestClient(main.app)

    monkeypatch.setattr(eventos, "consultar_openai", _falla)
    r = cliente.post("/get_events", json=RANGO)
    assert r.status_code == 502
    assert "OpenAI" in r.json()["message"] and "events" not in r.json()

    monkeypatch.setattr(eventos, "consultar_openai", lambda *a: {})
    r = cliente.post("/get_events", json=RANGO)
    assert r.status_code == 200 and r.json() == {"events": {}}


def test_get_events_con_fallo_usa_la_cache_vieja(monkeypatch, tmp_path):
    monkeypatch.setenv(eventos.ENV_CACHE_DIR, str(tmp_path))
    ruta = eventos._ruta_cache("X", LUNES, date(2025, 9, 14))
    ruta.write_text('{"ucp": "X", "inicio": "2025-09-08", "fin": "2025-09-14", '
                    '"generado": "2000-01-01T00:00:00+00:00", "eventos": {"2025-09-10": "Concierto"}}',
                    encoding="utf-8")
    monkeypatch.setattr(eventos, "consultar_openai", _falla)
    r = TestClient(main.app).post("/get_events", json=RANGO)
    assert r.status_code == 200 and r.json() == {"events": {"2025-09-10": "Concierto"}}


def test_consulta_lenta_termina_en_segundo_plano_y_se_comparte(monkeypatch):
    llamadas, terminadas = [], []

    async def lenta(ucp, lunes, **kw):
        llamadas.append(ucp)
        await asyncio.sleep(0.1)
        terminadas.append(ucp)
        return {"2025-09-10": "Concierto"}

    monkeypatch.setattr(router_mod.eventos, "eventos_de_semana", lenta)
    monkeypatch.setattr(router_mod, "EVENTOS_TIMEOUT", 0.01)

    async def caso():
        r = await asyncio.gather(*(router_mod._eventos_semana("X", LUNES) for _ in range(2)), return_exceptions=True)
        assert all(isinstance(x, asyncio.TimeoutError) for x in r)
        assert llamadas == ["X"] and terminadas == []
        await asyncio.sleep(0.2)
        assert terminadas == ["X"] and router_mod._EVENTOS_EN_CURSO == {}

    asyncio.run(caso())
