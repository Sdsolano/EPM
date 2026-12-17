#!/usr/bin/env bash
# Copia los respaldos del servidor a este equipo (el "equipo de JM Data Labs" del plan de contingencia).
# Uso: SERVIDOR=usuario@host ./traer_backups_local.sh [carpeta_local]
set -euo pipefail
: "${SERVIDOR:?Defina SERVIDOR=usuario@host}"
REMOTO="${REMOTO:-/var/backups/sphaerai/}"
LOCAL="${1:-$HOME/SphaerAI_backups}"
mkdir -p "$LOCAL"
rsync -av --partial "$SERVIDOR:$REMOTO" "$LOCAL/"
echo "Listo: $LOCAL"
