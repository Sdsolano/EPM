"""Descarga de demanda (src/pipeline/update_csv.py): las correcciones llegan al CSV."""
import os
import stat
from datetime import timedelta

import pandas as pd
import pytest

from src.pipeline import update_csv as U

PERIODOS = [f"P{i}" for i in range(1, 25)]
COLUMNAS = ["UCP", "VARIABLE", "FECHA", "Clasificador interno", "TIPO DIA"] + PERIODOS + ["TOTAL"]

HORARIO = ("datos.csv", U.regresar_nuevo_csv)
DIARIO = ("datos_diario.csv", U.regresar_nuevo_csv_diario)


def _guardada(fecha, valor, total):
    return ["X", "Demanda_Real", fecha, "NORMAL", "viernes"] + [valor] * 24 + [total]


def _api_horaria(fecha, valor, **extra):
    return {"fecha": f"{fecha}T05:00:00.000Z", **{f"p{i}": valor for i in range(1, 25)}, **extra}


def _api_diaria(fecha, total):
    return {"fecha": f"{fecha}T05:00:00.000Z", "total": total}


@pytest.fixture
def api(tmp_path, monkeypatch):
    """Sin red: `api.filas` es lo que responde la API; rutas dentro de tmp_path."""
    raiz = tmp_path / "src" / "pipeline"
    raiz.mkdir(parents=True)
    monkeypatch.setattr(U, "__file__", str(raiz / "update_csv.py"))

    class Api:
        filas, llamadas = [], []
        carpeta = tmp_path / "data" / "raw" / "X"

        def csv(self, nombre, filas):
            self.carpeta.mkdir(parents=True, exist_ok=True)
            ruta = self.carpeta / nombre
            pd.DataFrame(filas, columns=COLUMNAS).to_csv(ruta, index=False)
            return ruta

    falsa = Api()

    class Respuesta:
        def json(self):
            return {"data": falsa.filas}

    def get(url, **kwargs):
        falsa.llamadas.append((url, kwargs))
        return Respuesta()

    monkeypatch.setattr(U.requests, "get", get)
    return falsa


def test_horario_la_correccion_reemplaza_y_queda_ordenado(api):
    ruta = api.csv("datos.csv", [_guardada("2026-01-03", 3.0, 72.0),
                                 _guardada("2026-01-01", 1.0, 999.0),
                                 _guardada("2026-01-02", 2.0, 48.0)])
    api.filas = [_api_horaria("2026-01-04", 4.0), _api_horaria("2026-01-02", 5.0)]

    U.regresar_nuevo_csv("X")

    df = pd.read_csv(ruta)
    assert list(df.columns) == COLUMNAS
    assert df["FECHA"].tolist() == ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    # El TOTAL de una fila no descargada no se recalcula.
    assert df["TOTAL"].tolist() == [999.0, 120.0, 72.0, 96.0]
    assert df["P7"].tolist() == [1.0, 5.0, 3.0, 4.0]


def test_horario_un_nulo_no_borra_y_total_se_calcula_despues(api):
    ruta = api.csv("datos.csv", [_guardada("2026-01-02", 2.0, 48.0)])
    api.filas = [_api_horaria("2026-01-02", 5.0, p3=None)]

    U.regresar_nuevo_csv("X")

    fila = pd.read_csv(ruta).iloc[0]
    assert (fila["P2"], fila["P3"], fila["TOTAL"]) == (5.0, 2.0, 117.0)


def test_diario_reemplaza_y_un_nulo_no_borra(api):
    ruta = api.csv("datos_diario.csv", [_guardada("2026-01-02", 0.0, 100.0),
                                        _guardada("2026-01-01", 0.0, 90.0)])
    api.filas = [_api_diaria("2026-01-03", "130"), _api_diaria("2026-01-02", None),
                 _api_diaria("2026-01-01", 95)]

    U.regresar_nuevo_csv_diario("X")

    df = pd.read_csv(ruta)
    assert list(df.columns) == COLUMNAS
    assert df["FECHA"].tolist() == ["2026-01-01", "2026-01-02", "2026-01-03"]
    assert df["TOTAL"].tolist() == [95.0, 100.0, 130.0]


@pytest.mark.parametrize("nombre, actualizar, fila", [
    (*HORARIO, _api_horaria("2026-01-02", 1.0)),
    (*DIARIO, _api_diaria("2026-01-02", 1.0)),
])
def test_ventana_de_revision_y_timeout(api, nombre, actualizar, fila):
    api.filas = [fila]
    hoy = pd.Timestamp.today()
    ventana = timedelta(days=U.DIAS_REVISION_DEMANDA)

    actualizar("X")  # sin archivo: todo
    api.csv(nombre, [])
    actualizar("X")  # solo encabezado: todo
    api.csv(nombre, [_guardada("2026-01-02", 1.0, 24.0)])
    actualizar("X")
    api.csv(nombre, [_guardada((hoy + timedelta(days=30)).strftime("%Y-%m-%d"), 1.0, 24.0)])
    actualizar("X")  # fecha futura: se cuenta desde hoy

    assert [url.rsplit("/", 1)[1] for url, _ in api.llamadas] == [
        "2005-11-06", "2005-11-06", "2025-07-06", (hoy - ventana).strftime("%Y-%m-%d")]
    assert all(kw == {"timeout": U.TIMEOUT_API} for _, kw in api.llamadas)


def test_el_clima_tambien_lleva_timeout(api):
    api.filas = []

    U.req_clima_api("X")

    assert api.llamadas[0][1] == {"timeout": U.TIMEOUT_API}


def _falla_a_medias(self, ruta, **kwargs):
    with open(ruta, "w") as f:
        f.write("a medias")
    raise OSError("disco lleno")


@pytest.mark.parametrize("nombre, escribir", [
    ("datos.csv", lambda ruta: U.json_to_csv_power({"data": [_api_horaria("2026-01-02", 5.0)]}, "X", ruta)),
    ("datos_diario.csv", lambda ruta: U.json_to_csv_power_diario({"data": [_api_diaria("2026-01-02", 5.0)]}, "X", ruta)),
    ("clima_new.csv", lambda ruta: U.regresar_nuevo_csv_clima(
        {"data": [{"fecha": "2026-01-02", **{f"p{p}_{v}": 1 for p in range(1, 25) for v in "thvi"}}]}, ruta)),
])
def test_fallo_al_escribir_deja_el_original_y_sin_temporales(tmp_path, monkeypatch, nombre, escribir):
    ruta = tmp_path / nombre
    if nombre == "clima_new.csv":
        ruta.write_text("fecha,periodo,p_t,p_h,p_v,p_i\n2026-01-01,1,1,1,1,1\n")
    else:
        pd.DataFrame([_guardada("2026-01-01", 1.0, 24.0)], columns=COLUMNAS).to_csv(ruta, index=False)
    original = ruta.read_bytes()
    monkeypatch.setattr(pd.DataFrame, "to_csv", _falla_a_medias)

    with pytest.raises(OSError):
        escribir(ruta)

    assert ruta.read_bytes() == original
    assert os.listdir(tmp_path) == [nombre]


def test_la_escritura_conserva_los_permisos(tmp_path):
    df = pd.DataFrame({"a": [1]})
    normal = tmp_path / "normal.csv"
    normal.write_text("")
    nuevo = tmp_path / "nuevo.csv"

    U._guardar_csv(df, nuevo)

    assert stat.S_IMODE(nuevo.stat().st_mode) == stat.S_IMODE(normal.stat().st_mode)
    os.chmod(normal, 0o664)
    antes = stat.S_IMODE(normal.stat().st_mode)
    U._guardar_csv(df, normal)
    assert stat.S_IMODE(normal.stat().st_mode) == antes


def test_reemplazo_reintenta_si_el_archivo_esta_en_uso(tmp_path, monkeypatch):
    real, llamadas = U.os.replace, []

    def ocupado(origen, destino):
        llamadas.append(1)
        if len(llamadas) < 3:
            raise PermissionError("en uso")
        real(origen, destino)

    monkeypatch.setattr(U.os, "replace", ocupado)
    monkeypatch.setattr(U.time, "sleep", lambda _: None)
    ruta = tmp_path / "datos.csv"
    U._guardar_csv(pd.DataFrame({"a": [1]}), ruta)
    assert len(llamadas) == 3 and pd.read_csv(ruta)["a"].tolist() == [1]


def test_fusion_conserva_columnas_propias_y_avisa_los_dias_cambiados(tmp_path, capsys):
    ruta = tmp_path / "datos.csv"
    pd.DataFrame({"FECHA": ["2026-01-01"], "TOTAL": ["N/D"], "Evento": ["x"]}).to_csv(ruta, index=False)
    nuevo = pd.DataFrame({"FECHA": [pd.Timestamp("2026-01-01").date()], "TOTAL": [5.0]})
    U._fusionar_demanda(nuevo, ruta, ["TOTAL"])
    assert pd.read_csv(ruta).to_dict("records") == [{"FECHA": "2026-01-01", "TOTAL": 5.0, "Evento": "x"}]

    nuevo["TOTAL"] = 7.0
    U._fusionar_demanda(nuevo, ruta, ["TOTAL"])
    assert "cambió 1 días" in capsys.readouterr().out
