#!/usr/bin/env bash
set -euo pipefail

# Nightly backup helper for Doremon persistent state.
# Keeps data/doremon.db (SQLite online backup), uploads/, chroma_db/, and .secret_key.
# Usage: ./scripts/backup.sh [backup_dir]

BACKUP_ROOT="${1:-./backups}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DEST="${BACKUP_ROOT}/${STAMP}"
mkdir -p "${DEST}"

if [ -f "data/doremon.db" ]; then
  python3 - <<PY
import sqlite3
src = sqlite3.connect("data/doremon.db")
dst = sqlite3.connect("${DEST}/doremon.db")
with dst:
    src.backup(dst)
src.close()
dst.close()
PY
fi

for dir in uploads chroma_db; do
  if [ -d "${dir}" ]; then
    cp -a "${dir}" "${DEST}/${dir}"
  fi
done

if [ -f ".secret_key" ]; then
  cp -p ".secret_key" "${DEST}/.secret_key"
  chmod 600 "${DEST}/.secret_key"
fi

echo "Backup written to ${DEST}"
