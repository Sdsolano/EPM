"""
Actualiza el histórico del modelo (data/raw/<UCP>/datos.csv) con los archivos
oficiales de XM, sin pasar por la plataforma web.

Equivale a "DA XM Oficial" de Actualización de datos: DA obligatoria y DNA
opcional (se suma a la DA por fecha y periodo; los días solo-DNA se ignoran).
"""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

COLUMNAS_P = [f"P{i}" for i in range(1, 25)]
DIAS_ES = {
    0: "lunes", 1: "martes", 2: "miércoles", 3: "jueves",
    4: "viernes", 5: "sábado", 6: "domingo",
}


def leer_medidas_xm(ruta: Path) -> pd.DataFrame:
    """Devuelve una tabla ancha: índice FECHA, columnas 1..24 (MWh)."""
    df = pd.read_excel(ruta)
    requeridas = {"Fecha inicio", "Valor período", "Valor"}
    faltan = requeridas - set(df.columns)
    if faltan:
        raise ValueError(f"{ruta.name}: faltan columnas {sorted(faltan)}; ¿es un archivo DA/DNA de XM?")
    df = df.copy()
    df["FECHA"] = pd.to_datetime(df["Fecha inicio"]).dt.date
    df["PERIODO"] = pd.to_numeric(df["Valor período"], errors="coerce")
    df["VALOR"] = pd.to_numeric(df["Valor"], errors="coerce")
    df = df.dropna(subset=["PERIODO", "VALOR"])
    # Si el archivo trae varias versiones de un mismo dato, queda la última.
    if "Versión" in df.columns:
        df = df.sort_values("Versión")
    df = df.drop_duplicates(subset=["FECHA", "PERIODO"], keep="last")
    return df.pivot(index="FECHA", columns="PERIODO", values="VALOR").sort_index()


def sumar_da_dna(da: pd.DataFrame, dna: pd.DataFrame | None) -> pd.DataFrame:
    if dna is None:
        return da
    comunes = da.index.intersection(dna.index)
    resultado = da.copy()
    resultado.loc[comunes] = (da.loc[comunes] + dna.loc[comunes].reindex(columns=da.columns).fillna(0)).round(8)
    return resultado


def actualizar_historico(
    csv_historico: Path,
    ucp: str,
    ruta_da: Path,
    ruta_dna: Path | None = None,
) -> dict:
    """Agrega/reemplaza en datos.csv los días del archivo XM. Hace copia de respaldo antes."""
    ancho = sumar_da_dna(leer_medidas_xm(ruta_da), leer_medidas_xm(ruta_dna) if ruta_dna else None)
    incompletos = [str(f) for f, fila in ancho.iterrows() if fila.reindex(range(1, 25)).isna().any()]
    if incompletos:
        raise ValueError(f"Días con periodos incompletos en el archivo XM: {', '.join(incompletos[:5])}")

    nuevas = pd.DataFrame(
        {
            "UCP": ucp,
            "VARIABLE": "Demanda_Real",
            "FECHA": ancho.index,
            "Clasificador interno": "NORMAL",
            "TIPO DIA": [DIAS_ES[pd.Timestamp(f).weekday()] for f in ancho.index],
        }
    )
    for p in range(1, 25):
        nuevas[f"P{p}"] = ancho[p].to_numpy()
    nuevas["TOTAL"] = nuevas[COLUMNAS_P].sum(axis=1)

    actual = pd.read_csv(csv_historico)
    actual["FECHA"] = pd.to_datetime(actual["FECHA"]).dt.date
    respaldo = csv_historico.with_name(f"{csv_historico.name}.bak-{datetime.now():%Y%m%d%H%M%S}")
    shutil.copy2(csv_historico, respaldo)

    final = pd.concat([actual, nuevas], ignore_index=True)
    final = final.drop_duplicates(subset=["FECHA"], keep="last").sort_values("FECHA")
    final.to_csv(csv_historico, index=False)
    return {
        "dias_cargados": len(nuevas),
        "desde": str(min(ancho.index)),
        "hasta": str(max(ancho.index)),
        "con_dna": ruta_dna is not None,
        "respaldo": str(respaldo),
    }
