import pandas as pd
import json
from datetime import datetime, timedelta
import requests
import os
import shutil
import time
import uuid
from pathlib import Path

# Nombres de día en español sin depender del locale del SO: "es_ES.utf8" solo
# existe en Linux; en macOS el locale se llama "es_ES.UTF-8" y day_name(locale=...)
# falla con "unsupported locale setting".
_DIAS_ES = {
    "Monday": "lunes", "Tuesday": "martes", "Wednesday": "miércoles",
    "Thursday": "jueves", "Friday": "viernes", "Saturday": "sábado",
    "Sunday": "domingo",
}


def _dia_semana_es(fechas):
    return pd.to_datetime(fechas).dt.day_name().map(_DIAS_ES)

# PRONOSTICOS_API_BASE_URL (.env, no versionado) para apuntar al backend
# local en desarrollo sin tocar el default de producción — se lee dentro de
# la función (no a nivel de módulo) porque este archivo se importa antes de
# que main.py llame a load_dotenv().
def _pronosticos_base_url():
    return os.getenv("PRONOSTICOS_API_BASE_URL", "https://pronosticos.jmdatalabs.co")

# (conexión, lectura): lectura holgada porque la carga completa desde 2005 es grande.
TIMEOUT_API = (10, 300)
# Días hacia atrás (desde el último guardado, sin pasar de hoy) que se vuelven
# a pedir de demanda, para recoger correcciones de la fuente.
DIAS_REVISION_DEMANDA = 180


def _fecha_inicio(fechas, dias):
    # No basta pedir desde la última fecha guardada: las correcciones de días
    # anteriores nunca llegarían. Sin datos guardados se pide todo.
    ultima = pd.to_datetime(fechas).max()
    if pd.isna(ultima):
        return "2005-11-06"
    # El CSV puede llegar a fechas futuras: se cuenta desde hoy.
    return (min(ultima, pd.Timestamp.today()) - timedelta(days=dias)).strftime("%Y-%m-%d")


def _reemplazar(origen, destino, intentos=5):
    # En Windows os.replace falla mientras otra petición está leyendo el destino.
    for intento in range(intentos):
        try:
            return os.replace(origen, destino)
        except PermissionError:
            if intento == intentos - 1:
                raise
            time.sleep(0.2)


def _guardar_csv(df, ruta):
    # Escritura atómica: si algo falla a medias, el archivo original queda intacto.
    ruta = Path(ruta)
    temporal = ruta.with_name(f".{ruta.name}.{uuid.uuid4().hex}.tmp")
    try:
        df.to_csv(temporal, index=False)  # permisos normales de un archivo nuevo
        if ruta.exists():
            shutil.copymode(ruta, temporal)
        _reemplazar(temporal, ruta)
    finally:
        temporal.unlink(missing_ok=True)


def _fusionar_demanda(df, archivo, cols_valor):
    # Lo recién descargado reemplaza lo guardado por FECHA (la fuente corrige
    # datos hacia atrás), pero un nulo de la API no borra un valor guardado.
    viejo = pd.read_csv(archivo)
    viejo["FECHA"] = pd.to_datetime(viejo["FECHA"]).dt.date
    viejo = viejo.drop_duplicates(subset=["FECHA"])
    df = df.drop_duplicates(subset=["FECHA"], keep="last").set_index("FECHA")
    anterior = viejo.set_index("FECHA").reindex(df.index)
    guardado = anterior[cols_valor].apply(pd.to_numeric, errors="coerce")
    df[cols_valor] = df[cols_valor].apply(pd.to_numeric).fillna(guardado)
    # Columnas que solo existen en el archivo (la API no las trae) se conservan.
    for col in anterior.columns.difference(df.columns).drop("TOTAL", errors="ignore"):
        df[col] = anterior[col]
    # Deja rastro de qué días guardados cambian (p. ej. una carga manual de XM).
    cambia = guardado.notna().any(axis=1) & ((df[cols_valor] - guardado).abs() > 1e-6).any(axis=1)
    if cambia.any():
        print(f"La fuente cambió {int(cambia.sum())} días ya guardados: "
              f"{', '.join(str(f) for f in df.index[cambia])}")
    # En horario TOTAL no viene de la API: se suma después del relleno.
    if "TOTAL" not in cols_valor:
        df["TOTAL"] = df[cols_valor].sum(axis=1)
    df_final = pd.concat([viejo, df.reset_index()], axis=0, ignore_index=True)
    df_final = df_final.drop_duplicates(subset=["FECHA"], keep="last").sort_values("FECHA")
    _guardar_csv(df_final, archivo)


#-- 1. Función para convertir JSON a CSV y guardarlo ---
def json_to_csv_power(data_json,ucp_name,archivo,variable="Demanda_Real",clasificador="NORMAL"):
    df = pd.DataFrame(data_json["data"])
    # --- 3. Convertir fecha a YYYY-MM-DD ---
    df["FECHA"] = pd.to_datetime(df["fecha"]).dt.date
    df.drop(columns=["fecha"], inplace=True)
    # --- 4. Renombrar p1..p24 a P1..P24 ---
    df.rename(columns={f"p{i}": f"P{i}" for i in range(1, 25)}, inplace=True)

    cols_p = [f"P{i}" for i in range(1, 25)]

    # --- 5. Crear columnas que no estaban en el JSON ---
    df["UCP"] = ucp_name
    df["VARIABLE"] = variable
    df["Clasificador interno"] = clasificador

    # --- 6. Obtener día de la semana en español ---
    # Esto devuelve nombres como: Monday→lunes, Tuesday→martes, etc.
    df["TIPO DIA"] = _dia_semana_es(df["FECHA"])

    # --- 7. Fusionar con el histórico y guardar (calcula TOTAL) ---
    final_cols = ['UCP', 'VARIABLE', 'FECHA', 'Clasificador interno', 'TIPO DIA'] + cols_p
    _fusionar_demanda(df[final_cols], archivo, cols_p)

    print("CSV generado correctamente.")

#-- 2. Función para solicitar datos y generar CSV ---
def _actualizar_demanda(ucp, nombre_csv, endpoint, convertir):
    path = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / ucp / nombre_csv

    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df=pd.DataFrame([],columns=["UCP","VARIABLE","FECHA","Clasificador interno","TIPO DIA"]+[f'P{i}' for i in range(1,25)]+["TOTAL"])
        _guardar_csv(df, path)

    fecha_inicio = _fecha_inicio(pd.read_csv(path)["FECHA"], DIAS_REVISION_DEMANDA)
    base_url = _pronosticos_base_url()
    url = f"{base_url}/api/v1/admin/configuracion-interna/{endpoint}/{ucp}/{fecha_inicio}"
    response = requests.get(url, timeout=TIMEOUT_API)
    response_json = response.json()
    print(f"Demanda de {ucp} desde {fecha_inicio}: {len(response_json.get('data') or [])} días recibidos.")
    convertir(response_json, ucp, path)

def regresar_nuevo_csv(ucp):
    _actualizar_demanda(ucp, "datos.csv", "cargarPeriodosxUCPDesdeFecha", json_to_csv_power)
#-- 3. Función para solicitar datos climáticos, pasar de json a CSV y guardarlo---
def regresar_nuevo_csv_clima(response_json,ruta):
    df = pd.DataFrame(response_json["data"])
    df["fecha"] = pd.to_datetime(df["fecha"])
    filas = []
    for _, row in df.iterrows():
        fecha = row["fecha"]
        
        for p in range(1, 25):
            
            fila = {
                "fecha": fecha.strftime("%Y-%m-%d"),
                "periodo": p,
                "p_t": row[f"p{p}_t"],
                "p_h": row[f"p{p}_h"],
                "p_v": row[f"p{p}_v"],
                "p_i": row[f"p{p}_i"]
            }
            filas.append(fila)
    df_final = pd.DataFrame(filas)
    df_inicial= pd.read_csv(ruta)
    df_concat= pd.concat([df_inicial,df_final],axis=0, ignore_index=True)
    # Una sola fila por (fecha, periodo): lo recién descargado reemplaza a lo
    # guardado (jano-proxy corrige datos hacia atrás). last() toma el último
    # valor no nulo, así un hueco en la API no borra un dato que ya teníamos.
    df_concat= df_concat.groupby(["fecha","periodo"], as_index=False).last()
    _guardar_csv(df_concat, ruta)
# Días hacia atrás (desde el último guardado, sin pasar de hoy) que se vuelven
# a pedir, para recoger correcciones de datos ya descargados.
DIAS_REVISION_CLIMA = 180

#-- 4. Función para solicitar datos climáticos y generar CSV ---
def req_clima_api(ucp):
    path = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / ucp / "clima_new.csv"

    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df=pd.DataFrame(columns=["fecha","periodo","p_t","p_h","p_v","p_i"])
        _guardar_csv(df, path)

    fecha_inicio = _fecha_inicio(pd.read_csv(path)["fecha"], DIAS_REVISION_CLIMA)
    base_url = _pronosticos_base_url()
    url = f"{base_url}/api/v1/admin/configuracion-interna/cargarVariablesClimaticasxUCPDesdeFecha/{ucp}/{fecha_inicio}"
    response = requests.get(url, timeout=TIMEOUT_API)
    response_json = response.json()
    # Un mercado nuevo puede no tener clima ingestado todavía (ej. sin
    # ciudad asociada en jano-proxy) — sin esto, un mercado sin clima
    # tumbaba TODO el flujo (hourly y diario) con KeyError: 'data' acá.
    # El pipeline sigue con lo que haya en el CSV (o sin clima) en vez de fallar.
    if response_json.get("data"):
        print(f"Clima de {ucp}: {len(response_json['data'])} días recibidos.")
        regresar_nuevo_csv_clima(response_json, path)
    else:
        print(f"Sin datos climáticos para {ucp} — se continúa con lo que ya había.")



#todo el proceso
def full_update_csv(ucp):
    regresar_nuevo_csv(ucp)
    req_clima_api(ucp)
    print("Proceso de actualización de CSV completado.")
# Descomentar para actualizar manualmente
# full_update_csv('Atlantico')

#-- 5. Temporalidad diaria: histórico es fecha/total (sin p1..p24) ---
# El módulo "Pronóstico Diario" (endpoint /predict-daily) reentrena con
# mercados que solo reportan un total por día (ver issue "Desarrollar
# módulo pronostico en la Temporalidad Diaria"), no con periodos horarios.
# json_to_csv_power (arriba) no sirve para esto: calcula TOTAL sumando
# P1..P24, que acá no existen. Se guarda en un CSV aparte
# (datos_diario.csv, no datos.csv) para no mezclar con un eventual
# histórico horario real del mismo UCP.
def json_to_csv_power_diario(data_json, ucp_name, archivo, variable="Demanda_Real", clasificador="NORMAL"):
    df = pd.DataFrame(data_json["data"])
    df["FECHA"] = pd.to_datetime(df["fecha"]).dt.date
    df["TOTAL"] = pd.to_numeric(df["total"])
    df.drop(columns=["fecha", "total"], inplace=True)

    # P1..P24 no existen para datos diarios. Se llenan en 0 (no NaN): la
    # limpieza del pipeline (cleaning.py) descarta filas con NaN en esas
    # columnas, así que NaN borraría todo el histórico. El modelo diario
    # entrena sobre TOTAL, no sobre los periodos, así que esto no afecta
    # la predicción — solo deja sin efecto las features de pico horario
    # (P8/P12/P18/P20), que ya se saltan solas si la columna no aporta.
    for i in range(1, 25):
        df[f"P{i}"] = 0.0
    cols_p = [f"P{i}" for i in range(1, 25)]

    df["UCP"] = ucp_name
    df["VARIABLE"] = variable
    df["Clasificador interno"] = clasificador

    # Igual que json_to_csv_power: si tipo_dia viene vacío, se recalcula
    # desde la fecha para no dejar el campo crítico en null.
    dia_semana = _dia_semana_es(df["FECHA"])
    if "tipo_dia" in df.columns:
        df["TIPO DIA"] = df["tipo_dia"].fillna(dia_semana)
        df.drop(columns=["tipo_dia"], inplace=True)
    else:
        df["TIPO DIA"] = dia_semana

    final_cols = ['UCP', 'VARIABLE', 'FECHA', 'Clasificador interno', 'TIPO DIA'] + cols_p + ["TOTAL"]
    _fusionar_demanda(df[final_cols], archivo, ["TOTAL"])

    print("CSV diario generado correctamente.")

def regresar_nuevo_csv_diario(ucp):
    _actualizar_demanda(ucp, "datos_diario.csv", "cargarDemandaDiariaPorUCPDesdeFecha", json_to_csv_power_diario)

def full_update_csv_diario(ucp):
    regresar_nuevo_csv_diario(ucp)
    req_clima_api(ucp)
    print("Proceso de actualización de CSV diario completado.")