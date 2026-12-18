# Plan de contingencia — pronóstico de demanda sin la plataforma web

Complementa el documento *Plan de contingencia predicción de la demanda de energía* (v1.0).
Cubre las tres situaciones de su tabla:

| Situación | Qué se usa | Sección |
|---|---|---|
| Indisponibilidad de la aplicación | `generar_reporte_contingencia.py` (modelo directo en Python) | 3 |
| Indisponibilidad de la base de datos | backups de `backup_empresas.py` + último archivo XM | 4 |
| Falla del módulo de reportes | Excel y TXT en formato XM generados por el mismo script | 3 |

El resultado es **el que devuelve el modelo, sin edición manual ni ajustes**.

## 1. Contenido

| Archivo | Para qué |
|---|---|
| `generar_reporte_contingencia.py` | Corre el modelo sin web y arma el reporte semanal (CSV + Excel XM + TXT). |
| `xm_reporte.py` | Formato XM (hoja `VECTORIAL`, TXT). Réplica de `backend/src/utils/reportGenerator.js`. |
| `medidas_xm.py` | Actualiza el histórico con los archivos DA (y DNA) de XM. |
| `backup_empresas.py` | Respaldo de la BD de cada empresa y de los archivos del modelo; verificación y retención. |
| `deploy/run_backup.sh`, `deploy/cron.sphaerai-backup` | Programación en el servidor (cron). |
| `deploy/traer_backups_local.sh` | Copia los respaldos a un equipo de JM Data Labs. |
| `deploy/GCS_SETUP.md`, `deploy/gcs_lifecycle.json` | Configurar el bucket de Google Cloud Storage (versionado, retención, cuenta de solo escritura). |
| `deploy/subir_a_github.sh` | Tercera copia semanal, fuera de Google, a un repo privado de GitHub (último respaldo de cada empresa). |
| `../.github/workflows/backup-programado.yml` | Pipeline diario que dispara el respaldo y falla si algo sale mal. |
| `config/empresas.example.json` | Plantilla de configuración (la real, `empresas.json`, no se versiona). |

## 2. Preparación (una sola vez)

1. **Entorno Python** en el servidor y en el equipo de contingencia:
   `python -m venv .venv && .venv/bin/pip install -r requirements.txt`
2. **Configurar las empresas**: copiar `config/empresas.example.json` a `config/empresas.json` y completar, por
   empresa, `host`, `puerto`, `base`, `usuario`, `password_env` y los `ucps` (mercados) que le pertenecen.
   Si Postgres corre en Docker, agregar `"contenedor_docker": "nombre_del_contenedor"`.
3. **Contraseñas**: archivo `/etc/sphaerai/backup.env` (permiso `600`, fuera del repo) con una línea por
   `password_env`, por ejemplo `PGPASSWORD_AFINIA=...`. Las contraseñas nunca van en el JSON ni en el repositorio.
4. **Programar** (elegir una o ambas):
   - *Cron*: copiar `deploy/cron.sphaerai-backup` a `/etc/cron.d/sphaerai-backup` (respaldo diario 00:00 y
     verificación semanal).
   - *Pipeline de GitHub*: crear la variable `BACKUP_HABILITADO=true` y los secretos `BACKUP_SSH_HOST`,
     `BACKUP_SSH_USER`, `BACKUP_SSH_KEY`, `BACKUP_SSH_KNOWN_HOSTS`. Corre a las 00:15 (hora Colombia) y queda en
     rojo si el respaldo o la verificación fallan.
5. **Copia fuera del servidor** (el plan pide el backup en equipos de JM Data Labs):
   `SERVIDOR=usuario@host deploy/traer_backups_local.sh ~/SphaerAI_backups` (diario o semanal), y/o
   `"gcs_bucket": "mi-bucket"` en la configuración para subir a Google Cloud Storage (guía paso a paso en
   `deploy/GCS_SETUP.md`; la cuenta del servidor solo escribe, el script sube con la API y verifica el md5). Esquema recomendado: servidor (retención corta) + bucket (principal) + copia semanal
   fuera de Google con `deploy/subir_a_github.sh`.
6. **Primera corrida de prueba**: `deploy/run_backup.sh` y luego `deploy/run_backup.sh verificar`.

### Qué queda respaldado

Por corrida, en `<destino>/<AAAA-MM-DD>/`:

- `<empresa>/<empresa>_<hora>.backup` — `pg_dump` formato custom de la BD de cada empresa, validado con `pg_restore --list`.
- `modelo/modelo_<hora>.tar.gz` — `data/raw` (histórico `datos.csv` y clima `clima_new.csv` por mercado), `models`
  (modelos entrenados), `config` y `contingencia/config`. **Estos CSV y modelos no están en git** (`.gitignore`);
  este archivo es su única copia fuera del servidor.
- `manifiesto_<hora>.json` — tamaños, SHA-256 y estado de cada pieza.
- Dentro del `tar.gz` y en `contingencia/config/`: `potencias_<UCP>.json` y `festivos_<UCP>.json`, exportados de la
  BD (factores de potencia de los periodos 19, 20 y 21, y festivos), para armar el reporte sin base de datos.

Retención por defecto: últimos 14 días + los domingos de las últimas 8 semanas (`retencion` en la configuración).
El código de salida es distinto de 0 si algo falla.

## 3. Aplicación o módulo de reportes caído → generar el reporte con Python

Desde `pronosticos_modelos/` (con el entorno activado y los CSV/modelos en su lugar):

```bash
# 1) Actualizar el histórico con el último archivo de XM (DA obligatorio, DNA opcional) y generar la semana
python contingencia/generar_reporte_contingencia.py --ucp Antioquia \
    --medidas ~/Descargas/DA.xlsx --dna ~/Descargas/DNA.xlsx

# Solo con el histórico que ya hay en disco
python contingencia/generar_reporte_contingencia.py --ucp Antioquia

# Semana específica (debe ser lunes) o solo el CSV del modelo
python contingencia/generar_reporte_contingencia.py --ucp Antioquia --semana 2026-12-21
python contingencia/generar_reporte_contingencia.py --ucp Antioquia --solo-csv

# Además, copiar el reporte al bucket (gs://<bucket>/reportes/<UCP>/<carpeta>/). Usa gcs_bucket de empresas.json.
# En el servidor cargar antes la cuenta de respaldo:  set -a; . /etc/sphaerai/backup.env; set +a
python contingencia/generar_reporte_contingencia.py --ucp Antioquia --subir-gcs
```

Salida en `contingencia/salidas/<UCP>/<lunes>_<hora>/`:

- `MC<UCP>AGTE<ddmm>.xlsx` — hoja `VECTORIAL` (`PROENCNDHMC` energía y `PROPOTCNDHMC` potencia, últimos 7 días).
- `MC<UCP>AGTE<ddmm>.txt` — mismo reporte en TXT.
- `MC<UCP>AGTE<ddmm>_pronostico_modelo.csv` — P1…P24 por día, tal cual lo devuelve el modelo.
- `manifiesto.json` — modelo usado, último dato real, SHA-256 del histórico, fuente de los festivos y **advertencias**.

Lea siempre las advertencias del manifiesto: indican si falta cargar datos de XM, si el clima guardado no cubre
la semana o si faltan los factores de potencia.

**Validación** (según el plan): abrir el `.xlsx`/CSV en Excel, compararlo con la semana anterior y con el pronóstico
de la plataforma si estaba disponible. Cualquier ajuste por conocimiento experto es una decisión posterior y
manual: el script no aplica ninguno. Después, el responsable de EPM publica el reporte en el formato de XM.

El script no usa la red: no baja histórico ni clima de la API, y los festivos salen de `festivos_<UCP>.json`
(export de la BD) o, si no existe, del calendario oficial de Colombia.

## 4. Base de datos caída → restaurar desde el backup

1. Traer el último respaldo (`deploy/traer_backups_local.sh`) y verificarlo: `python contingencia/backup_empresas.py verificar`.
2. Restaurar los **CSV y modelos** en la carpeta del modelo:
   `tar -xzf modelo_<hora>.tar.gz -C /ruta/pronosticos_modelos`
3. (Solo si se necesita la BD) restaurar la base de la empresa en un Postgres local:
   ```bash
   createdb -h localhost -U <usuario> <base>
   pg_restore -h localhost -U <usuario> -d <base> --no-owner --no-privileges Afinia_<hora>.backup
   ```
   En Docker: `docker exec -i <contenedor> pg_restore -U <usuario> -d <base> --no-owner --no-privileges < Afinia_<hora>.backup`.
4. Agregar el último archivo de XM enviado por EPM con `--medidas` (sección 3) y generar el reporte.

## 5. Límites

- Sin la web no se descarga el **pronóstico de clima** de los días próximos: el modelo usa lo que haya en
  `clima_new.csv` (el manifiesto lo advierte). Con el clima guardado al día en el último respaldo, el efecto es pequeño.
- Si la BD tiene festivos propios del mercado, solo se reflejan si existe `festivos_<UCP>.json` (lo deja el backup).
- Si cambia el formato del reporte en `backend/src/utils/reportGenerator.js`, hay que actualizar `xm_reporte.py`.
- El script usa el modelo vigente (`models/<UCP>/registry/champion_model.joblib`); no reentrena.

## 6. Simulacro recomendado (trimestral)

1. En un equipo limpio: clonar, crear el entorno, restaurar el último `modelo_*.tar.gz`.
2. Correr la sección 3 con los archivos XM de la semana y comparar con lo publicado.
3. Confirmar que el último `verificar` del servidor terminó en 0 y que hay copia en el equipo local o en el bucket.

## Pruebas

`python -m pytest tests/test_contingencia.py`
