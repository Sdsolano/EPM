#!/usr/bin/env bash
# Tercera copia, fuera de Google: sube a un repo PRIVADO de GitHub el ÚLTIMO respaldo de cada empresa.
# Pensado para correr una vez por semana (no a diario: los binarios hacen crecer el historial de git).
#
# Uso:
#   REPO_URL=https://github.com/nikiclan16/Backups_Pronosticos.git \
#   ORIGEN=/var/backups/sphaerai \
#   deploy/subir_a_github.sh
#
# Estructura en el repo: <Empresa>/AAAA/MM/DD/<archivo>.backup (igual que Backups_Pronosticos).
# Autenticación: la del usuario (llave SSH/deploy key, o `gh auth login` en la Mac). Nunca ponga tokens en el comando.
set -euo pipefail

: "${REPO_URL:?Defina REPO_URL (repo privado de backups)}"
ORIGEN="${ORIGEN:-/var/backups/sphaerai}"
RAMA="${RAMA:-main}"
TRABAJO="$(mktemp -d)"
trap 'rm -rf "$TRABAJO"' EXIT

ULTIMO_DIA="$(ls -1 "$ORIGEN" | grep -E '^[0-9]{4}-[0-9]{2}-[0-9]{2}$' | sort | tail -1)"
[[ -n "$ULTIMO_DIA" ]] || { echo "No hay respaldos en $ORIGEN" >&2; exit 1; }
IFS=- read -r ANIO MES DIA <<<"$ULTIMO_DIA"

# Clon "ligero": sin historial ni archivos viejos (solo lo necesario para empujar un commit).
git clone --quiet --depth 1 --filter=blob:none --no-checkout --branch "$RAMA" "$REPO_URL" "$TRABAJO/repo"
cd "$TRABAJO/repo"
git sparse-checkout init --no-cone >/dev/null
git sparse-checkout set README.md >/dev/null
git checkout --quiet "$RAMA"

N=0
for dir in "$ORIGEN/$ULTIMO_DIA"/*/; do
  empresa="$(basename "$dir")"
  [[ "$empresa" == "modelo" ]] && continue          # los CSV/modelos no van a GitHub (datos del modelo, pesan y cambian)
  ultimo="$(ls -1t "$dir"*.backup 2>/dev/null | head -1 || true)"
  [[ -n "$ultimo" ]] || continue
  destino="$empresa/$ANIO/$MES/$DIA"
  mkdir -p "$destino"
  cp "$ultimo" "$destino/"
  N=$((N + 1))
done
[[ "$N" -gt 0 ]] || { echo "Nada para subir." >&2; exit 1; }

git add --sparse -A
if git diff --cached --quiet; then echo "Sin cambios."; exit 0; fi
git -c user.name="${GIT_AUTHOR_NAME:-Backups SphaerAI}" -c user.email="${GIT_AUTHOR_EMAIL:-backups@localhost}" \
  commit --quiet -m "Backups $ULTIMO_DIA ($N bases)"
git push --quiet origin "$RAMA"
echo "Subidos $N respaldos de $ULTIMO_DIA a $REPO_URL"
