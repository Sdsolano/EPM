"""Descarga de clima (src/pipeline/update_csv.py): las correcciones llegan al CSV."""
import pandas as pd

from src.pipeline import update_csv as U

COLUMNAS = ["fecha", "periodo", "p_t", "p_h", "p_v", "p_i"]


def _dia(fecha, t, h, **extra):
    fila = {"fecha": f"{fecha}T05:00:00.000Z"}
    for p in range(1, 25):
        fila.update({f"p{p}_t": t, f"p{p}_h": h, f"p{p}_v": 1.0, f"p{p}_i": 3})
    fila.update(extra)
    return fila


def _csv(ruta, filas):
    pd.DataFrame(filas, columns=COLUMNAS).to_csv(ruta, index=False)


def test_lo_descargado_reemplaza_a_lo_guardado_y_conserva_el_historico(tmp_path):
    ruta = tmp_path / "clima_new.csv"
    # 2026-01-01 ya no está en la API; 2026-01-02 estaba mal y además duplicado.
    _csv(ruta, [["2026-01-01", 1, 20.0, 80.0, 1.0, 3],
                ["2026-01-02", 1, 18.0, 18.0, 1.0, 3],
                ["2026-01-02", 1, 19.0, 19.0, 1.0, 3]])

    U.regresar_nuevo_csv_clima({"data": [_dia("2026-01-02", 17.0, 90.0)]}, ruta)

    df = pd.read_csv(ruta)
    assert list(df.columns) == COLUMNAS
    assert len(df) == 25
    assert not df.duplicated(["fecha", "periodo"]).any()
    assert df.iloc[0].tolist() == ["2026-01-01", 1, 20.0, 80.0, 1.0, 3]
    assert df.iloc[1].tolist() == ["2026-01-02", 1, 17.0, 90.0, 1.0, 3]
    assert df["periodo"].tolist() == [1] + list(range(1, 25))


def test_un_nulo_de_la_api_no_borra_el_dato_guardado(tmp_path):
    ruta = tmp_path / "clima_new.csv"
    _csv(ruta, [["2026-01-02", 1, 18.0, 70.0, 1.0, 3]])

    U.regresar_nuevo_csv_clima({"data": [_dia("2026-01-02", 17.0, 90.0, p1_h=None)]}, ruta)

    primera = pd.read_csv(ruta).iloc[0]
    assert (primera["p_t"], primera["p_h"]) == (17.0, 70.0)


def test_vuelve_a_pedir_dias_ya_guardados(tmp_path, monkeypatch):
    raiz = tmp_path / "src" / "pipeline"
    raiz.mkdir(parents=True)
    monkeypatch.setattr(U, "__file__", str(raiz / "update_csv.py"))
    ruta = tmp_path / "data" / "raw" / "X" / "clima_new.csv"
    ruta.parent.mkdir(parents=True)
    _csv(ruta, [["2026-01-02", 1, 18.0, 18.0, 1.0, 3]])
    urls = []

    class Respuesta:
        def json(self):
            return {"data": [_dia("2026-01-02", 17.0, 90.0)]}

    monkeypatch.setattr(U.requests, "get", lambda url, **kw: urls.append(url) or Respuesta())

    U.req_clima_api("X")

    assert urls[0].endswith("/X/2025-07-06")  # 180 días antes del último guardado
    assert pd.read_csv(ruta).iloc[0]["p_h"] == 90.0


def test_sin_datos_en_la_api_no_toca_el_csv(tmp_path, monkeypatch):
    raiz = tmp_path / "src" / "pipeline"
    raiz.mkdir(parents=True)
    monkeypatch.setattr(U, "__file__", str(raiz / "update_csv.py"))

    class Respuesta:
        def json(self):
            return {"success": False}

    monkeypatch.setattr(U.requests, "get", lambda url, **kw: Respuesta())

    U.req_clima_api("Nuevo")

    df = pd.read_csv(tmp_path / "data" / "raw" / "Nuevo" / "clima_new.csv")
    assert list(df.columns) == COLUMNAS and df.empty
