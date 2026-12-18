#!/usr/bin/env python3
"""
Plan de contingencia — reporte semanal de pronóstico SIN la plataforma web.

Corre el modelo de pronóstico directamente (sin backend, sin frontend, sin red)
con el histórico y los modelos que hay en disco, y arma el reporte en formato
XM (Excel VECTORIAL + TXT). El resultado es el que devuelve el modelo, sin
edición manual ni ajustes de ningún tipo.

Ejemplos (desde la carpeta pronosticos_modelos/):

  # Semana que inicia el próximo lunes, con el histórico que ya hay en disco
  python contingencia/generar_reporte_contingencia.py --ucp Antioquia

  # Primero actualizar el histórico con los archivos de XM (DA y, opcional, DNA)
  python contingencia/generar_reporte_contingencia.py --ucp Antioquia \
      --medidas ~/Descargas/DA.xlsx --dna ~/Descargas/DNA.xlsx

  # Semana específica (debe ser un lunes)
  python contingencia/generar_reporte_contingencia.py --ucp Antioquia --semana 2026-12-21

  # Además de dejarlo en disco, copiarlo al bucket (reportes/<UCP>/<carpeta>/); usa el bucket de empresas.json
  python contingencia/generar_reporte_contingencia.py --ucp Antioquia --subir-gcs
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from medidas_xm import actualizar_historico  # noqa: E402
from xm_reporte import generar_txt, generar_xlsx, nombre_base  # noqa: E402

log = logging.getLogger("contingencia")


def _proximo_lunes(desde: date) -> date:
    return desde + timedelta(days=(7 - desde.weekday()) % 7 or 7)


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _cargar_json(ruta: Path, defecto):
    if not ruta.exists():
        return defecto
    return json.loads(ruta.read_text(encoding="utf-8"))


def _festivos(ucp: str, desde: str = "2005-01-01", hasta: str = "2100-12-31") -> tuple[list[str], str]:
    """
    Festivos del mercado SIN la web. Orden de preferencia:
      1. export de la BD de la empresa (contingencia/config/festivos_<UCP>.json, lo deja el backup);
      2. calendario oficial de Colombia (librería `holidays`);
      3. config/festivos.json (solo 2024-2025).
    Devuelve (fechas, fuente).
    """
    propios = _cargar_json(RAIZ / "contingencia" / "config" / f"festivos_{ucp}.json", None)
    if propios is not None:
        fechas = [str(f["fecha"])[:10] if isinstance(f, dict) else str(f)[:10] for f in propios]
        return [f for f in fechas if desde <= f <= hasta], "export de la base de datos"
    try:
        import holidays

        ini, fin = int(desde[:4]), int(hasta[:4])
        cal = holidays.Colombia(years=range(ini, min(fin, ini + 40) + 1))
        return sorted(str(d) for d in cal if desde <= str(d) <= hasta), "calendario oficial de Colombia (librería holidays)"
    except ImportError:
        nacionales = _cargar_json(RAIZ / "config" / "festivos.json", {})
        return [f for f in nacionales.get("festivos", []) if desde <= f <= hasta], "config/festivos.json (solo 2024-2025)"


def _ejecutar_modelo(ucp: str, n_dias: int, fin_datos: str):
    """
    Corre /predict como función, sin servidor y sin tocar la web:
      - full_update_csv anulado (no baja histórico ni clima de la API);
      - festivos desde disco en vez de la API (FestivosAPIClient.get_festivos).
    """
    os.chdir(RAIZ)  # el pipeline usa rutas relativas (data/raw/...)
    import src.api.main as api  # noqa: WPS433
    from src.prediction.festivos_api import FestivosAPIClient

    api.full_update_csv = lambda _ucp: log.info("Actualización por API omitida (modo contingencia).")

    def festivos_locales(self, start_date, end_date, ucp_):
        fechas, _ = _festivos(ucp_, start_date, end_date)
        return fechas

    FestivosAPIClient.get_festivos = festivos_locales
    peticion = api.PredictRequest(ucp=ucp, n_days=n_dias, end_date=fin_datos, force_retrain=False)
    return asyncio.run(api.run_predict_flow(peticion))


PREFIJO_REPORTES_GCS = "reportes"


def _bucket_configurado() -> str | None:
    """Bucket de contingencia/config/empresas.json (el mismo de los respaldos), si existe."""
    cfg = _cargar_json(RAIZ / "contingencia" / "config" / "empresas.json", {})
    return cfg.get("gcs_bucket") or None


def subir_reporte_gcs(destino: Path, ucp: str, bucket: str, prefijo: str = PREFIJO_REPORTES_GCS) -> int:
    """
    Sube los archivos de la carpeta del reporte a gs://<bucket>/<prefijo>/<UCP>/<carpeta>/ con la misma
    función de los respaldos (API JSON, solo exige crear objetos, verifica md5). Devuelve cuántos subió.
    """
    from backup_empresas import _token_gcs, subir_archivo_gcs

    token = _token_gcs()
    n = 0
    for ruta in sorted(p for p in destino.iterdir() if p.is_file()):
        subir_archivo_gcs(ruta, bucket, f"{prefijo}/{ucp}/{destino.name}/{ruta.name}", token)
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ucp", required=True, help="Mercado de comercialización, igual que la carpeta data/raw/<UCP>.")
    ap.add_argument("--semana", help="Lunes de la semana a reportar (YYYY-MM-DD). Por defecto, el próximo lunes.")
    ap.add_argument("--medidas", type=Path, help="Archivo DA de XM para actualizar el histórico antes de pronosticar.")
    ap.add_argument("--dna", type=Path, help="Archivo DNA de XM (opcional; se suma a la DA). Solo con --medidas.")
    ap.add_argument("--salida", type=Path, default=RAIZ / "contingencia" / "salidas", help="Carpeta de salida.")
    ap.add_argument("--solo-csv", action="store_true", help="Solo el CSV del pronóstico, sin Excel/TXT de XM.")
    ap.add_argument(
        "--subir-gcs",
        nargs="?",
        const="",
        metavar="BUCKET",
        help="Copia el reporte a Google Cloud Storage al terminar. Sin valor usa gcs_bucket de "
        "contingencia/config/empresas.json. Solo funciona donde esté configurada la cuenta de respaldo (el servidor); "
        "si falla, el reporte queda igual en disco.",
    )
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.dna and not args.medidas:
        ap.error("--dna requiere --medidas (la DA).")

    csv_historico = RAIZ / "data" / "raw" / args.ucp / "datos.csv"
    if not csv_historico.exists():
        log.error("No existe el histórico %s. Restaure el backup de los CSV del modelo (ver README).", csv_historico)
        return 2

    advertencias: list[str] = []
    resumen_medidas = None
    if args.medidas:
        resumen_medidas = actualizar_historico(csv_historico, args.ucp, args.medidas, args.dna)
        log.info("Histórico actualizado: %s", resumen_medidas)

    import pandas as pd

    ultimo_dato = pd.to_datetime(pd.read_csv(csv_historico, usecols=["FECHA"])["FECHA"]).max().date()
    lunes = date.fromisoformat(args.semana) if args.semana else _proximo_lunes(date.today())
    if lunes.weekday() != 0:
        log.error("--semana debe ser un lunes (se recibió %s).", lunes)
        return 2
    domingo = lunes + timedelta(days=6)
    n_dias = (domingo - ultimo_dato).days
    if n_dias < 1:
        log.error("El histórico llega hasta %s, que ya cubre la semana pedida (%s a %s).", ultimo_dato, lunes, domingo)
        return 2
    if n_dias > 90:
        log.error("La semana pedida queda a %s días del último dato (%s); el modelo admite hasta 90.", n_dias, ultimo_dato)
        return 2
    if (lunes - ultimo_dato).days > 7:
        advertencias.append(
            f"El último dato real es {ultimo_dato}: faltan {(lunes - ultimo_dato).days - 1} días antes de la semana. "
            "Cargue los archivos XM más recientes (--medidas) para que el pronóstico sea el oficial."
        )
    log.info("Último dato real: %s · semana %s a %s · días a pronosticar: %s", ultimo_dato, lunes, domingo, n_dias)

    _, fuente_festivos_modelo = _festivos(args.ucp)
    csv_clima = RAIZ / "data" / "raw" / args.ucp / "clima_new.csv"
    if csv_clima.exists():
        ultimo_clima = pd.to_datetime(pd.read_csv(csv_clima, usecols=["fecha"])["fecha"]).max().date()
        if ultimo_clima < domingo:
            advertencias.append(
                f"El clima guardado llega hasta {ultimo_clima} (la semana termina {domingo}): sin la web no se "
                "baja el pronóstico del clima; el modelo usa lo que haya en clima_new.csv."
            )
    else:
        advertencias.append(f"No existe {csv_clima}; el modelo corre sin clima.")
    respuesta = _ejecutar_modelo(args.ucp, n_dias, str(ultimo_dato))
    filas = []
    for p in respuesta.predictions:
        d = p.model_dump() if hasattr(p, "model_dump") else p.dict()
        fila = {"fecha": d["fecha"], **{f"p{i}": d[f"P{i}"] for i in range(1, 25)}}
        filas.append(fila)
    semana = [f for f in filas if lunes <= date.fromisoformat(f["fecha"][:10]) <= domingo]
    if len(semana) != 7:
        log.error("El modelo devolvió %s días dentro de la semana (se esperaban 7).", len(semana))
        return 3

    base = nombre_base(args.ucp, domingo)
    destino = args.salida / args.ucp / f"{lunes:%Y%m%d}_{datetime.now():%H%M%S}"
    destino.mkdir(parents=True, exist_ok=True)

    csv_salida = destino / f"{base}_pronostico_modelo.csv"
    pd.DataFrame(semana).to_csv(csv_salida, index=False)
    archivos = [csv_salida]

    potencias = _cargar_json(RAIZ / "contingencia" / "config" / f"potencias_{args.ucp}.json", [])
    if not args.solo_csv:
        if not potencias:
            advertencias.append(
                f"No hay factores de potencia en contingencia/config/potencias_{args.ucp}.json: "
                "los periodos de potencia (PROPOTCNDHMC) salen en 0. Restaure el export del backup o "
                "complételos con los factores compartidos al inicio del proyecto."
            )
        festivos, fuente_festivos = _festivos(args.ucp)
        log.info("Festivos tomados de: %s", fuente_festivos)
        archivos.append(generar_xlsx(semana, args.ucp, destino, base, potencias, festivos))
        archivos.append(generar_txt(semana, args.ucp, lunes, domingo, destino, base, potencias, festivos))

    manifiesto = {
        "generado": datetime.now().isoformat(timespec="seconds"),
        "modo": "contingencia (sin plataforma web, sin ajustes manuales)",
        "ucp": args.ucp,
        "semana": {"inicio": str(lunes), "fin": str(domingo)},
        "ultimo_dato_real": str(ultimo_dato),
        "modelo": (respuesta.metadata or {}).get("modelo_usado"),
        "historico_sha256": _sha256(csv_historico),
        "fuente_festivos": fuente_festivos_modelo,
        "medidas_xm": resumen_medidas,
        "advertencias": advertencias,
        "archivos": [a.name for a in archivos],
    }
    (destino / "manifiesto.json").write_text(json.dumps(manifiesto, ensure_ascii=False, indent=2), encoding="utf-8")

    for a in advertencias:
        log.warning(a)
    log.info("Reporte listo en %s", destino)
    for a in archivos:
        log.info("  %s", a.name)

    if args.subir_gcs is not None:
        bucket = args.subir_gcs or _bucket_configurado()
        if not bucket:
            log.error("No se subió a la nube: indique el bucket (--subir-gcs BUCKET) o defina gcs_bucket en empresas.json. "
                      "El reporte quedó en disco.")
            return 4
        try:
            n = subir_reporte_gcs(destino, args.ucp, bucket)
            log.info("Subido a gs://%s/%s/%s/%s/ (%s archivos, md5 verificado)", bucket, PREFIJO_REPORTES_GCS, args.ucp, destino.name, n)
        except (RuntimeError, OSError) as exc:
            log.error("No se pudo subir a la nube (%s). El reporte quedó en disco: %s", exc, destino)
            return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
