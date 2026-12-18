#!/usr/bin/env python3
"""
Plan de contingencia — respaldo programado de las bases de datos de cada empresa
y de los archivos que usa el modelo (CSV de histórico y clima, modelos entrenados).

Qué deja cada corrida, en <destino>/<YYYY-MM-DD>/ :
  <empresa>/<empresa>_<hora>.backup      pg_dump -Fc de la BD de la empresa (se verifica con pg_restore --list)
  modelo/modelo_<hora>.tar.gz            data/raw, models, config y contingencia/config del modelo
  manifiesto.json                        tamaños, SHA-256 y resultado por empresa

Además exporta, por mercado (UCP), los factores de potencia y los festivos de la BD
a contingencia/config/ — son los que usa generar_reporte_contingencia.py sin la web.

Las contraseñas NUNCA van en el archivo de configuración: se leen de variables de
entorno (campo "password_env") y no se escriben en logs.

Uso:
  python contingencia/backup_empresas.py                       # respaldar todo
  python contingencia/backup_empresas.py --empresa Afinia      # solo una empresa
  python contingencia/backup_empresas.py verificar             # revisar el último respaldo
  python contingencia/backup_empresas.py --config otra.json
Código de salida: 0 todo bien · 1 falló alguna empresa o la verificación · 2 error de configuración.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CONFIG_DEFECTO = RAIZ / "contingencia" / "config" / "empresas.json"
SEGURO = re.compile(r"^[\w .\-áéíóúüñÁÉÍÓÚÜÑ]+$")  # nombres de UCP/empresa permitidos en SQL y rutas
log = logging.getLogger("backup")


class ErrorConfig(Exception):
    pass


# ───────────────────────── utilidades ─────────────────────────
def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def cargar_config(ruta: Path) -> dict:
    if not ruta.exists():
        raise ErrorConfig(f"No existe {ruta}. Copie contingencia/config/empresas.example.json a empresas.json y complételo.")
    cfg = json.loads(ruta.read_text(encoding="utf-8"))
    for campo in ("destino", "empresas"):
        if campo not in cfg:
            raise ErrorConfig(f"Falta el campo '{campo}' en {ruta}.")
    for e in cfg["empresas"]:
        for campo in ("nombre", "host", "puerto", "base", "usuario", "password_env"):
            if campo not in e:
                raise ErrorConfig(f"Empresa {e.get('nombre', '?')}: falta '{campo}'.")
        for valor in [e["nombre"], *e.get("ucps", [])]:
            if not SEGURO.match(valor):
                raise ErrorConfig(f"Nombre no permitido: {valor!r}")
    return cfg


def _comando_pg(e: dict, herramienta: str, *args: str, entrada: bool = False) -> tuple[list[str], dict]:
    """Arma pg_dump/psql/pg_restore, directo o dentro de un contenedor Docker si la empresa lo indica."""
    password = os.environ.get(e["password_env"])
    if password is None:
        raise ErrorConfig(f"Falta la variable de entorno {e['password_env']} (contraseña de {e['nombre']}).")
    conexion = ["-h", e["host"], "-p", str(e["puerto"]), "-U", e["usuario"]]
    if herramienta == "pg_restore":
        conexion = []
    entorno = os.environ.copy()
    if e.get("contenedor_docker"):
        cmd = ["docker", "exec", *(["-i"] if entrada else []), "-e", "PGPASSWORD", e["contenedor_docker"], herramienta, *conexion, *args]
        entorno["PGPASSWORD"] = password
        # dentro del contenedor el servidor es local
        if herramienta != "pg_restore":
            cmd[cmd.index("-h") + 1] = "localhost"
            cmd[cmd.index("-p") + 1] = "5432"
        return cmd, entorno
    entorno["PGPASSWORD"] = password
    return [herramienta, *conexion, *args], entorno


# ───────────────────────── respaldo de una empresa ─────────────────────────
def respaldar_bd(e: dict, carpeta: Path, ts: str) -> dict:
    carpeta.mkdir(parents=True, exist_ok=True)
    salida = carpeta / f"{e['nombre']}_{ts}.backup"
    cmd, env = _comando_pg(e, "pg_dump", "-d", e["base"], "-Fc", "--no-owner")
    with salida.open("wb") as f:
        r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.PIPE)
    if r.returncode != 0:
        salida.unlink(missing_ok=True)
        raise RuntimeError(f"pg_dump falló ({r.returncode}): {r.stderr.decode(errors='replace').strip()[:400]}")
    verificar_backup(e, salida)
    return {"archivo": salida.name, "bytes": salida.stat().st_size, "sha256": sha256(salida)}


def verificar_backup(e: dict, archivo: Path) -> None:
    """El backup debe poder leerse con pg_restore --list (detecta archivos truncados o corruptos)."""
    cmd, env = _comando_pg(e, "pg_restore", "--list", entrada=True)
    with archivo.open("rb") as f:
        r = subprocess.run(cmd, env=env, stdin=f, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"pg_restore --list falló: {r.stderr.decode(errors='replace').strip()[:400]}")


def exportar_config_mercado(e: dict, destino_config: Path) -> list[str]:
    """Factores de potencia y festivos de cada UCP, para generar el reporte sin la web."""
    destino_config.mkdir(parents=True, exist_ok=True)
    escritos = []
    consultas = {
        "potencias": "SELECT COALESCE(json_agg(t ORDER BY t.dia), '[]'::json) FROM (SELECT * FROM datos_potencias WHERE ucp = '{u}') t",
        "festivos": "SELECT COALESCE(json_agg(to_char(fecha::date, 'YYYY-MM-DD') ORDER BY fecha), '[]'::json) FROM festivos WHERE ucp = '{u}'",
    }
    for ucp in e.get("ucps", []):
        for nombre, sql in consultas.items():
            cmd, env = _comando_pg(e, "psql", "-d", e["base"], "-At", "-c", sql.format(u=ucp))
            r = subprocess.run(cmd, env=env, capture_output=True)
            if r.returncode != 0:
                log.warning("%s: no se pudo exportar %s de %s: %s", e["nombre"], nombre, ucp, r.stderr.decode(errors="replace").strip()[:200])
                continue
            datos = json.loads(r.stdout.decode().strip() or "[]")
            ruta = destino_config / f"{nombre}_{ucp}.json"
            ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
            escritos.append(ruta.name)
    return escritos


# ───────────────────────── archivos del modelo ─────────────────────────
def respaldar_modelo(modelos_dir: Path, carpeta: Path, ts: str) -> dict:
    """Los CSV y modelos NO están en git (.gitignore): este tar.gz es su única copia fuera del servidor."""
    carpeta.mkdir(parents=True, exist_ok=True)
    salida = carpeta / f"modelo_{ts}.tar.gz"
    incluir = ["data/raw", "models", "config", "contingencia/config"]
    with tarfile.open(salida, "w:gz") as tar:
        for rel in incluir:
            origen = modelos_dir / rel
            if origen.exists():
                tar.add(origen, arcname=rel, filter=lambda ti: None if ti.name.endswith(".pyc") else ti)
            else:
                log.warning("modelo: no existe %s, se omite.", origen)
    with tarfile.open(salida) as tar:  # se relee para confirmar que no quedó truncado
        n = len(tar.getnames())
    return {"archivo": salida.name, "bytes": salida.stat().st_size, "sha256": sha256(salida), "entradas": n}


# ───────────────────────── retención y subida ─────────────────────────
def aplicar_retencion(destino: Path, diarios: int, semanales: int) -> list[str]:
    """Conserva los últimos N días y los domingos de las últimas M semanas. Solo toca carpetas YYYY-MM-DD."""
    hoy = date.today()
    dias = sorted((d for d in destino.iterdir() if d.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name)), reverse=True)
    conservar = {d.name for d in dias[:diarios]}
    for d in dias:
        fecha = date.fromisoformat(d.name)
        if fecha.weekday() == 6 and (hoy - fecha) <= timedelta(weeks=semanales):
            conservar.add(d.name)
    borrados = []
    for d in dias:
        if d.name not in conservar:
            shutil.rmtree(d)
            borrados.append(d.name)
    return borrados


RUTAS_GCLOUD = ("/snap/bin/gcloud", "/usr/bin/gcloud", "/usr/local/bin/gcloud", "/usr/lib/google-cloud-sdk/bin/gcloud")


def _ruta_gcloud() -> str:
    """cron corre con un PATH mínimo (sin /snap/bin): además del PATH se prueban las rutas habituales."""
    encontrado = shutil.which("gcloud")
    if encontrado:
        return encontrado
    for ruta in RUTAS_GCLOUD:
        if os.path.isfile(ruta) and os.access(ruta, os.X_OK):
            return ruta
    raise RuntimeError("no se encontró gcloud (ni en el PATH ni en " + ", ".join(RUTAS_GCLOUD) + ")")


def _token_gcs() -> str:
    """Token de acceso de la cuenta activa de gcloud (usa CLOUDSDK_CONFIG si está definida)."""
    try:
        r = subprocess.run([_ruta_gcloud(), "auth", "print-access-token"], capture_output=True)
    except OSError as exc:
        raise RuntimeError(f"no se pudo ejecutar gcloud: {exc}") from exc
    if r.returncode != 0:
        raise RuntimeError(f"gcloud no entregó token: {r.stderr.decode(errors='replace').strip()[:200]}")
    return r.stdout.decode().strip()


def _md5_base64(ruta: Path) -> str:
    h = hashlib.md5()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return base64.b64encode(h.digest()).decode()


def subir_archivo_gcs(ruta: Path, bucket: str, objeto: str, token: str) -> None:
    """
    Sube UN archivo con la API JSON (solo exige storage.objects.create): así el bucket puede darle a
    la cuenta del servidor el rol «solo escritura» (objectCreator). `gcloud storage cp` no sirve ahí:
    antes de subir consulta si el destino existe (storage.objects.get) y recibe 403.
    La respuesta trae el md5; se compara con el del archivo local para confirmar la subida sin poder leerla.
    """
    url = (
        f"https://storage.googleapis.com/upload/storage/v1/b/{urllib.parse.quote(bucket, safe='')}/o"
        f"?uploadType=media&name={urllib.parse.quote(objeto, safe='')}"
    )
    with ruta.open("rb") as f:
        req = urllib.request.Request(
            url,
            data=f,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
                "Content-Length": str(ruta.stat().st_size),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                respuesta = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detalle = exc.read().decode(errors="replace")[:200]
            raise RuntimeError(f"{objeto}: HTTP {exc.code} {detalle}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"{objeto}: {exc.reason}") from exc
    if respuesta.get("md5Hash") != _md5_base64(ruta):
        raise RuntimeError(f"{objeto}: el md5 que devolvió Google no coincide con el del archivo local")


def subir_gcs(carpeta: Path, bucket: str, prefijo: str = "sphaerai-backups", desde: float = 0.0) -> int:
    """Sube los archivos de la carpeta del día modificados desde `desde` (los de esta corrida). Devuelve cuántos."""
    token = _token_gcs()
    n = 0
    for ruta in sorted(p for p in carpeta.rglob("*") if p.is_file() and p.stat().st_mtime >= desde):
        objeto = f"{prefijo}/{carpeta.name}/{ruta.relative_to(carpeta).as_posix()}"
        subir_archivo_gcs(ruta, bucket, objeto, token)
        n += 1
    return n


# ───────────────────────── comandos ─────────────────────────
def cmd_respaldar(cfg: dict, solo: str | None, retencion: bool) -> int:
    destino = Path(cfg["destino"]).expanduser()
    inicio_corrida = datetime.now().timestamp() - 1
    ts = datetime.now().strftime("%H%M%S")
    carpeta_dia = destino / date.today().isoformat()
    carpeta_dia.mkdir(parents=True, exist_ok=True)
    modelos_dir = Path(cfg.get("modelos_dir", RAIZ)).expanduser()
    manifiesto = {"fecha": datetime.now().isoformat(timespec="seconds"), "empresas": {}, "modelo": None}
    fallos = 0

    for e in cfg["empresas"]:
        if solo and e["nombre"] != solo:
            continue
        try:
            info = respaldar_bd(e, carpeta_dia / e["nombre"], ts)
            info["config_mercado"] = exportar_config_mercado(e, modelos_dir / "contingencia" / "config")
            info["estado"] = "ok"
            log.info("%s: OK (%.1f MB)", e["nombre"], info["bytes"] / 1e6)
        except (RuntimeError, ErrorConfig, OSError) as exc:
            info = {"estado": "error", "detalle": str(exc)}
            fallos += 1
            log.error("%s: FALLÓ — %s", e["nombre"], exc)
        manifiesto["empresas"][e["nombre"]] = info

    if not solo:
        try:  # va después de exportar la config de mercado para que quede dentro del tar
            manifiesto["modelo"] = {**respaldar_modelo(modelos_dir, carpeta_dia / "modelo", ts), "estado": "ok"}
            log.info("modelo: OK (%.1f MB)", manifiesto["modelo"]["bytes"] / 1e6)
        except (OSError, tarfile.TarError) as exc:
            manifiesto["modelo"] = {"estado": "error", "detalle": str(exc)}
            fallos += 1
            log.error("modelo: FALLÓ — %s", exc)

    manifiesto_ruta = carpeta_dia / f"manifiesto_{ts}.json"
    bucket = cfg.get("gcs_bucket")
    prefijo = cfg.get("gcs_prefijo", "sphaerai-backups")
    if bucket and fallos == 0:  # no se sube un respaldo incompleto como si fuera bueno
        try:
            n = subir_gcs(carpeta_dia, bucket, prefijo, inicio_corrida)
            manifiesto["gcs"] = {"estado": "ok", "bucket": f"gs://{bucket}/{prefijo}/{carpeta_dia.name}/", "archivos": n}
            log.info("Subido a gs://%s/%s/%s/ (%s archivos, md5 verificado)", bucket, prefijo, carpeta_dia.name, n)
        except (RuntimeError, OSError) as exc:
            manifiesto["gcs"] = {"estado": "error", "detalle": str(exc)}
            fallos += 1
            log.error("Subida a Google Cloud Storage FALLÓ — %s", exc)
    elif bucket:
        manifiesto["gcs"] = {"estado": "omitido", "detalle": "hubo fallos en el respaldo local"}
        log.warning("No se sube a Google Cloud Storage: el respaldo local tuvo fallos.")

    manifiesto_ruta.write_text(json.dumps(manifiesto, ensure_ascii=False, indent=2), encoding="utf-8")
    if bucket and fallos == 0:  # el manifiesto se escribe después de subir (lleva el resultado); se sube aparte
        try:
            subir_archivo_gcs(manifiesto_ruta, bucket, f"{prefijo}/{carpeta_dia.name}/{manifiesto_ruta.name}", _token_gcs())
        except (RuntimeError, OSError) as exc:
            fallos += 1
            log.error("No se pudo subir el manifiesto: %s", exc)

    if retencion and fallos == 0:
        r = cfg.get("retencion", {})
        borrados = aplicar_retencion(destino, int(r.get("diarios", 14)), int(r.get("semanales", 8)))
        if borrados:
            log.info("Retención: eliminadas %s carpeta(s) antiguas.", len(borrados))
    log.info("Terminó con %s fallo(s).", fallos)
    return 1 if fallos else 0


def cmd_verificar(cfg: dict) -> int:
    destino = Path(cfg["destino"]).expanduser()
    dias = sorted((d for d in destino.iterdir() if d.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name)), reverse=True)
    if not dias:
        log.error("No hay respaldos en %s", destino)
        return 1
    ultimo = dias[0]
    log.info("Verificando %s", ultimo)
    manifiestos = sorted(ultimo.glob("manifiesto_*.json"))
    if not manifiestos:
        log.error("Sin manifiesto en %s", ultimo)
        return 1
    m = json.loads(manifiestos[-1].read_text(encoding="utf-8"))
    por_nombre = {e["nombre"]: e for e in cfg["empresas"]}
    malos = 0
    for nombre, info in m["empresas"].items():
        if info.get("estado") != "ok":
            log.error("%s: el respaldo quedó en error (%s)", nombre, info.get("detalle"))
            malos += 1
            continue
        archivo = ultimo / nombre / info["archivo"]
        try:
            if not archivo.exists() or sha256(archivo) != info["sha256"]:
                raise RuntimeError("falta o su SHA-256 no coincide")
            if nombre in por_nombre:
                verificar_backup(por_nombre[nombre], archivo)
            log.info("%s: OK", nombre)
        except (RuntimeError, ErrorConfig) as exc:
            log.error("%s: %s", nombre, exc)
            malos += 1
    mod = m.get("modelo")
    if mod and mod.get("estado") == "ok":
        archivo = ultimo / "modelo" / mod["archivo"]
        if archivo.exists() and sha256(archivo) == mod["sha256"]:
            log.info("modelo: OK")
        else:
            log.error("modelo: falta o su SHA-256 no coincide")
            malos += 1
    return 1 if malos else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("accion", nargs="?", default="respaldar", choices=["respaldar", "verificar"])
    ap.add_argument("--config", type=Path, default=CONFIG_DEFECTO)
    ap.add_argument("--empresa", help="Respaldar solo esta empresa (no incluye los archivos del modelo).")
    ap.add_argument("--sin-retencion", action="store_true", help="No borrar respaldos antiguos.")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        cfg = cargar_config(args.config)
        if args.accion == "verificar":
            return cmd_verificar(cfg)
        return cmd_respaldar(cfg, args.empresa, not args.sin_retencion)
    except ErrorConfig as exc:
        log.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
