#!/usr/bin/env bash
set -euo pipefail

# Doremon Server Installer (Linux VPS — Ubuntu / Debian / Fedora)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/The-VibeCoders/AI-Bot/main/install-server.sh | sudo bash -s -- --domain bot.example.com --preset website-bot
#
# Options:
#   --dir <path>         Install directory (default: /opt/doremon)
#   --domain <host>      Public domain for automatic HTTPS via Caddy (optional)
#   --preset <name>      minimal | website-bot | developer | full (default: website-bot)
#   --port <num>         Local host port (default: 8000)
#   --no-backup          Skip installing nightly backup cron job
#   --yes                Non-interactive defaults

REPO_URL="${DOREMON_REPO_URL:-https://github.com/The-VibeCoders/AI-Bot.git}"
INSTALL_DIR="/opt/doremon"
DOMAIN=""
PRESET="website-bot"
PORT="8000"
SETUP_BACKUP=1
YES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --domain) DOMAIN="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --no-backup) SETUP_BACKUP=0; shift ;;
    --yes|-y) YES=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

case "${PRESET}" in
  minimal) MODULES="chat" ;;
  website-bot) MODULES="chat,website_bot,rag" ;;
  developer) MODULES="chat,coding_agent,web,rag" ;;
  full) MODULES="all" ;;
  *) echo "Error: unknown preset '${PRESET}' (minimal|website-bot|developer|full)" >&2; exit 1 ;;
esac

echo "==> Doremon Server Installer"
echo "    Directory: ${INSTALL_DIR}"
echo "    Preset:    ${PRESET} (${MODULES})"

if ! command -v git >/dev/null 2>&1; then
  echo "Error: git is required. Install git and re-run." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  if [[ "${EUID}" -eq 0 ]]; then
    echo "==> Docker not found; installing via get.docker.com..."
    curl -fsSL https://get.docker.com | sh
    systemctl enable --now docker || true
  else
    echo "Error: docker is not installed. Re-run with sudo or install Docker first." >&2
    exit 1
  fi
fi

if ! docker compose version >/dev/null 2>&1; then
  echo "Error: Docker Compose plugin ('docker compose') is required." >&2
  exit 1
fi

if [[ "${YES}" -eq 0 && -z "${DOMAIN}" ]]; then
  read -r -p "Public domain for automatic HTTPS (leave blank for localhost:${PORT}): " DOMAIN || true
fi

if [[ -d "${INSTALL_DIR}/.git" ]]; then
  echo "==> Updating existing installation in ${INSTALL_DIR}..."
  git -C "${INSTALL_DIR}" pull --ff-only
else
  mkdir -p "$(dirname "${INSTALL_DIR}")"
  git clone --depth 1 "${REPO_URL}" "${INSTALL_DIR}"
fi

cd "${INSTALL_DIR}"
mkdir -p data uploads chroma_db images pdfs

# Detect GPU for full/image preset
DOCKERFILE="Dockerfile"
if [[ "${PRESET}" == "full" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  DOCKERFILE="Dockerfile.gpu"
  echo "==> NVIDIA GPU detected — using ${DOCKERFILE}"
fi

ORIGINS="http://127.0.0.1:${PORT},http://localhost:${PORT}"
if [[ -n "${DOMAIN}" ]]; then
  ORIGINS="https://${DOMAIN}"
fi

if [[ ! -f ".env" ]]; then
  cat > .env <<EOF
DOREMON_HOST=0.0.0.0
DOREMON_PORT=${PORT}
DOREMON_ENABLED_MODULES=${MODULES}
DOREMON_AUTH_REQUIRED=true
DOREMON_ALLOWED_ORIGINS=${ORIGINS}
DOREMON_RATE_LIMIT_RPM=60
DOREMON_LOG_LEVEL=INFO
DOREMON_LOG_FORMAT=json
DOREMON_SECRET_KEY_PATH=/app/data/.secret_key
DOREMON_DOCKERFILE=${DOCKERFILE}
EOF
  chmod 600 .env
  echo "==> Wrote hardened .env (chmod 600)"
else
  echo "==> Keeping existing .env"
fi

# Configure Caddyfile if domain provided
COMPOSE_ARGS=(-f docker-compose.prod.yml)
if [[ -n "${DOMAIN}" ]]; then
  cat > Caddyfile <<EOF
${DOMAIN} {
    encode gzip
    reverse_proxy doremon:8000 {
        flush_interval -1
    }
    header {
        X-Content-Type-Options nosniff
        Referrer-Policy strict-origin-when-cross-origin
    }
}
EOF
  COMPOSE_ARGS+=(--profile ssl)
  echo "==> Wrote Caddyfile for https://${DOMAIN} (auto SSL + unbuffered SSE)"
fi

echo "==> Building and starting containers..."
docker compose "${COMPOSE_ARGS[@]}" up -d --build

echo "==> Waiting for readiness..."
READY=0
for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${PORT}/ready" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 2
done
if [[ "${READY}" -eq 1 ]]; then
  echo "==> Server is READY!"
else
  echo "Warning: /ready did not respond yet. Check: docker compose -f docker-compose.prod.yml logs -f"
fi

# Bootstrap first admin tenant & key if database has no tenants yet
TENANT_COUNT="$(docker compose -f docker-compose.prod.yml exec -T doremon python -c "from app.core.tenancy import TenancyStore; print(len(TenancyStore().list_tenants()))" 2>/dev/null || echo "0")"
if [[ "${TENANT_COUNT}" == "0" ]]; then
  echo ""
  echo "==> Creating initial admin tenant & API key (save this key — shown only once!):"
  docker compose -f docker-compose.prod.yml exec -T doremon python -m app.cli_entry server bootstrap-admin --name "Admin" --origin "${ORIGINS}"
fi

# Optional nightly backup cron
if [[ "${SETUP_BACKUP}" -eq 1 && -f "${INSTALL_DIR}/scripts/backup.sh" ]] && command -v crontab >/dev/null 2>&1; then
  CRON_LINE="0 3 * * * cd ${INSTALL_DIR} && ./scripts/backup.sh >> ${INSTALL_DIR}/backups/backup.log 2>&1"
  mkdir -p "${INSTALL_DIR}/backups"
  (crontab -l 2>/dev/null | grep -v "scripts/backup.sh" || true; echo "${CRON_LINE}") | crontab -
  echo "==> Installed nightly 03:00 UTC backup cron job"
fi

echo ""
echo "Doremon Server installed!"
if [[ -n "${DOMAIN}" ]]; then
  echo "  Portal: https://${DOMAIN}/portal"
  echo "  Health: https://${DOMAIN}/ready"
else
  echo "  Portal: http://127.0.0.1:${PORT}/portal"
  echo "  Health: http://127.0.0.1:${PORT}/ready"
fi
echo "  Logs:   cd ${INSTALL_DIR} && docker compose -f docker-compose.prod.yml logs -f"
