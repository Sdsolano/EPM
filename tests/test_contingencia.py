"""Plan de contingencia: reporte XM en Python y carga de medidas XM."""
import sys
from datetime import date
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "contingencia"))

from medidas_xm import actualizar_historico, sumar_da_dna  # noqa: E402
from xm_reporte import (  # noqa: E402
    columna_potencia,
    generar_txt,
    generar_xlsx,
    nombre_base,
    redondeo_xm,
)


def _semana(lunes=date(2026, 12, 21), valor=1000.0):
    from datetime import timedelta

    return [
        {"fecha": str(lunes + timedelta(days=i)), **{f"p{p}": valor + p + i for p in range(1, 25)}}
        for i in range(7)
    ]


def test_redondeo_igual_al_backend():
    assert redondeo_xm(1234.56) == 1234.6
    assert redondeo_xm(3.141592) == 3.1416
    assert redondeo_xm(float("nan")) == 0.0


def test_columna_potencia_domingo_y_festivo_usan_potencia1():
    assert columna_potencia(date(2026, 12, 27), False) == "potencia1"  # domingo
    assert columna_potencia(date(2026, 12, 21), False) == "potencia2"  # lunes
    assert columna_potencia(date(2026, 12, 26), False) == "potencia7"  # sábado
    assert columna_potencia(date(2026, 12, 21), True) == "potencia1"  # festivo


def test_nombre_base_usa_inicio_de_semana():
    assert nombre_base("Antioquia", date(2026, 12, 27)) == "MCAntioquiaAGTE2112"


def test_xlsx_energia_y_potencia(tmp_path):
    potencias = [{"dia": 19, **{f"potencia{i}": 100.0 for i in range(1, 8)}}]
    ruta = generar_xlsx(_semana(), "Antioquia", tmp_path, "MCAntioquiaAGTE2112", potencias, festivos=["2026-12-25"])
    ws = openpyxl.load_workbook(ruta).active
    filas = list(ws.iter_rows(values_only=True))
    assert filas[0] == ("CodAbrevMC", "FECHA", "PERIODO", "PRONOSTICO", "CODIGOCOLECCION")
    assert len(filas) == 1 + 7 * 24 * 2
    assert filas[1] == ("MC-Antioquia", "21/12/2026", 1, 1001.0, "PROENCNDHMC")
    potencia_p19 = [f for f in filas if f[4] == "PROPOTCNDHMC" and f[1] == "21/12/2026" and f[2] == 19][0]
    assert potencia_p19[3] == 10.2  # 1019 / 100 = 10.19 -> 1 decimal (>= 10)
    sin_factor = [f for f in filas if f[4] == "PROPOTCNDHMC" and f[2] == 1][0]
    assert sin_factor[3] == 0.0


def test_txt_enteros_truncados_y_potencia(tmp_path):
    potencias = [{"dia": 19, **{f"potencia{i}": 10.0 for i in range(1, 8)}}]
    ruta = generar_txt(_semana(), "Antioquia", date(2026, 12, 21), date(2026, 12, 27), tmp_path, "MCAntioquiaAGTE2112", potencias)
    lineas = ruta.read_text(encoding="utf-8").split("\n")
    assert lineas[0] == "$ PRONOSTICO DEL MC Antioquia SEMANA DEL 21 DE DICIEMBRE DE 2026"
    assert lineas[1].split("\t") == ["1", "1001", "1002", "1003", "1004", "1005", "1006", "1007"]
    assert lineas[25].split("\t")[:3] == ["19", "101", "102"]  # 1019/10 y 1020/10, truncados
    assert len(lineas) == 1 + 24 + 1


def _xm(ruta, codigo, dias, valor):
    filas = []
    for d in dias:
        for h in range(1, 25):
            filas.append(
                {
                    "Código de colección": codigo, "Versión": 1, "MC": "X",
                    "Fecha inicio": pd.Timestamp(d), "Fecha fin": pd.Timestamp(d),
                    "Período": "Hora", "Valor período": h, "Valor": valor + h,
                }
            )
    pd.DataFrame(filas).to_excel(ruta, index=False)


def _historico(ruta):
    cols = ["UCP", "VARIABLE", "FECHA", "Clasificador interno", "TIPO DIA"] + [f"P{i}" for i in range(1, 25)] + ["TOTAL"]
    fila = ["Antioquia", "Demanda_Real", "2026-12-01", "NORMAL", "martes"] + [1.0] * 24 + [24.0]
    pd.DataFrame([fila], columns=cols).to_csv(ruta, index=False)


def test_actualizar_historico_suma_da_dna_y_respalda(tmp_path):
    da, dna, csv = tmp_path / "DA.xlsx", tmp_path / "DNA.xlsx", tmp_path / "datos.csv"
    _xm(da, "DAENHHIS", ["2026-12-02", "2026-12-03"], 100)
    _xm(dna, "DNH", ["2026-12-02", "2026-12-04"], 1)  # el 04 solo existe en DNA: se ignora
    _historico(csv)
    r = actualizar_historico(csv, "Antioquia", da, dna)
    final = pd.read_csv(csv)
    assert r["dias_cargados"] == 2 and r["con_dna"]
    assert list(final["FECHA"]) == ["2026-12-01", "2026-12-02", "2026-12-03"]
    p1_dia2 = final.loc[final["FECHA"] == "2026-12-02", "P1"].iloc[0]
    assert p1_dia2 == pytest.approx(101 + 2)  # (100+1) de DA + (1+1) de DNA
    assert final.loc[final["FECHA"] == "2026-12-03", "P1"].iloc[0] == pytest.approx(101)
    assert Path(r["respaldo"]).exists()


def test_actualizar_historico_rechaza_dia_incompleto(tmp_path):
    da, csv = tmp_path / "DA.xlsx", tmp_path / "datos.csv"
    _xm(da, "DAENHHIS", ["2026-12-02"], 100)
    df = pd.read_excel(da)
    df[df["Valor período"] != 7].to_excel(da, index=False)
    _historico(csv)
    with pytest.raises(ValueError, match="incompletos"):
        actualizar_historico(csv, "Antioquia", da)


# ───────── backups ─────────
def test_retencion_conserva_ultimos_dias_y_domingos(tmp_path):
    from datetime import timedelta

    import backup_empresas as be

    hoy = date.today()
    for i in range(30):
        (tmp_path / str(hoy - timedelta(days=i))).mkdir()
    (tmp_path / "otra_carpeta").mkdir()  # no es una fecha: no se toca
    borrados = be.aplicar_retencion(tmp_path, diarios=3, semanales=2)
    quedan = {d.name for d in tmp_path.iterdir()}
    assert "otra_carpeta" in quedan
    assert {str(hoy - timedelta(days=i)) for i in range(3)} <= quedan
    assert all(date.fromisoformat(n).weekday() == 6 or (hoy - date.fromisoformat(n)).days < 3 for n in quedan - {"otra_carpeta"})
    assert len(borrados) > 20


def test_config_rechaza_nombres_peligrosos_y_campos_faltantes(tmp_path):
    import json

    import backup_empresas as be

    base = {"destino": str(tmp_path), "empresas": [{"nombre": "A", "host": "h", "puerto": 1, "base": "b", "usuario": "u", "password_env": "X", "ucps": ["Antioquia'; DROP TABLE x;--"]}]}
    ruta = tmp_path / "c.json"
    ruta.write_text(json.dumps(base))
    with pytest.raises(be.ErrorConfig, match="no permitido"):
        be.cargar_config(ruta)
    del base["empresas"][0]["usuario"]
    base["empresas"][0]["ucps"] = []
    ruta.write_text(json.dumps(base))
    with pytest.raises(be.ErrorConfig, match="usuario"):
        be.cargar_config(ruta)


# ───────── subida a Google Cloud Storage (solo escritura) ─────────
class _Resp:
    def __init__(self, cuerpo: bytes):
        self._c = cuerpo

    def read(self):
        return self._c

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_urlopen(subidos, md5_falso=None):
    import base64
    import hashlib
    import json

    def fake(req, timeout=0):
        datos = req.data.read()
        subidos.append((req.full_url, req.get_header("Authorization"), datos))
        md5 = md5_falso or base64.b64encode(hashlib.md5(datos).digest()).decode()
        return _Resp(json.dumps({"md5Hash": md5}).encode())

    return fake


def test_subir_gcs_solo_archivos_de_la_corrida_y_con_ruta_completa(tmp_path, monkeypatch):
    import os
    import time

    import backup_empresas as be

    carpeta = tmp_path / "2026-12-17"
    (carpeta / "Afinia").mkdir(parents=True)
    viejo = carpeta / "Afinia" / "viejo.backup"
    viejo.write_bytes(b"v")
    os.utime(viejo, (1, 1))  # de una corrida anterior: no se vuelve a subir (la retención no deja reemplazarlo)
    (carpeta / "Afinia" / "nuevo.backup").write_bytes(b"datos")
    subidos = []
    monkeypatch.setattr(be, "_token_gcs", lambda: "TOKEN")
    monkeypatch.setattr(be.urllib.request, "urlopen", _fake_urlopen(subidos))
    n = be.subir_gcs(carpeta, "mi-bucket", "pref", desde=time.time() - 3600)
    assert n == 1
    url, auth, datos = subidos[0]
    assert "/b/mi-bucket/o" in url and "name=pref%2F2026-12-17%2FAfinia%2Fnuevo.backup" in url
    assert auth == "Bearer TOKEN" and datos == b"datos"


def test_subir_gcs_falla_si_el_md5_no_coincide(tmp_path, monkeypatch):
    import backup_empresas as be

    archivo = tmp_path / "a.backup"
    archivo.write_bytes(b"x")
    monkeypatch.setattr(be.urllib.request, "urlopen", _fake_urlopen([], md5_falso="AAAA"))
    with pytest.raises(RuntimeError, match="md5"):
        be.subir_archivo_gcs(archivo, "b", "p/a.backup", "T")


def test_gcloud_se_busca_en_rutas_habituales_cuando_cron_no_trae_snap_en_el_path(tmp_path, monkeypatch):
    import backup_empresas as be

    falso = tmp_path / "gcloud"
    falso.write_text("#!/bin/sh\nexit 0\n")
    falso.chmod(0o755)
    monkeypatch.setattr(be.shutil, "which", lambda _n: None)
    monkeypatch.setattr(be, "RUTAS_GCLOUD", (str(tmp_path / "no-existe"), str(falso)))
    assert be._ruta_gcloud() == str(falso)


def test_sin_gcloud_el_error_es_claro_y_no_un_traceback(monkeypatch):
    import backup_empresas as be

    monkeypatch.setattr(be.shutil, "which", lambda _n: None)
    monkeypatch.setattr(be, "RUTAS_GCLOUD", ("/no/existe/gcloud",))
    with pytest.raises(RuntimeError, match="no se encontró gcloud"):
        be._token_gcs()


def test_subir_reporte_gcs_sube_la_carpeta_bajo_reportes_ucp_carpeta(tmp_path, monkeypatch):
    import backup_empresas as be
    import generar_reporte_contingencia as g

    destino = tmp_path / "20261221_105318"
    destino.mkdir()
    (destino / "MCAntioquiaAGTE2112.txt").write_bytes(b"txt")
    (destino / "manifiesto.json").write_bytes(b"{}")
    subidos = []
    monkeypatch.setattr(be, "_token_gcs", lambda: "TOKEN")
    monkeypatch.setattr(be.urllib.request, "urlopen", _fake_urlopen(subidos))
    assert g.subir_reporte_gcs(destino, "Antioquia", "mi-bucket") == 2
    nombres = sorted(u for u, _, _ in subidos)
    assert all("/b/mi-bucket/o" in u for u in nombres)
    assert any("name=reportes%2FAntioquia%2F20261221_105318%2Fmanifiesto.json" in u for u in nombres)


def test_subir_reporte_gcs_propaga_el_error_si_falta_gcloud(tmp_path, monkeypatch):
    import backup_empresas as be
    import generar_reporte_contingencia as g

    (tmp_path / "a.txt").write_bytes(b"x")
    monkeypatch.setattr(be.shutil, "which", lambda _n: None)
    monkeypatch.setattr(be, "RUTAS_GCLOUD", ())
    with pytest.raises(RuntimeError, match="gcloud"):
        g.subir_reporte_gcs(tmp_path, "Antioquia", "b")
