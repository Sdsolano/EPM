#!/usr/bin/env bash
# Envoltorio para cron/systemd: carga las contraseñas desde un archivo fuera del repo
# y corre el respaldo. El archivo /etc/sphaerai/backup.env debe ser 600 (solo el usuario del servicio):
#   PGPASSWORD_AFINIA=...
#   PGPASSWORD_EPM=...
set -euo pipefail

REPO="${SPHAERAI_MODELOS_DIR:-/opt/sphaerai/pronosticos_modelos}"
ENV_FILE="${SPHAERAI_BACKUP_ENV:-/etc/sphaerai/backup.env}"
PYTHON="${SPHAERAI_PYTHON:-$REPO/.venv/bin/python}"

if [[ ! -r "$ENV_FILE" ]]; then
  echo "No se puede leer $ENV_FILE (contraseñas de las bases)." >&2
  exit 2
fi
set -a; . "$ENV_FILE"; set +a

cd "$REPO"
"$PYTHON" contingencia/backup_empresas.py "$@"
