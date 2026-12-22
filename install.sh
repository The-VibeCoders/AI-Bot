#!/usr/bin/env bash
set -euo pipefail

# Doremon one-line installer (Linux / macOS)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/The-VibeCoders/AI-Bot/main/install.sh | bash
# Options:
#   --dir <path>         Install directory (default: ~/.doremon)
#   --preset <name>      minimal | website-bot | developer | full
#   --modules <csv>      e.g. chat,website_bot,rag
#   --yes                Non-interactive setup using preset/default

REPO_URL="${DOREMON_REPO_URL:-https://github.com/The-VibeCoders/AI-Bot.git}"
INSTALL_DIR="${DOREMON_HOME:-$HOME/.doremon}"
PRESET=""
MODULES=""
YES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    --modules) MODULES="$2"; shift 2 ;;
    --yes|-y) YES=1; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

echo "==> Installing Doremon into ${INSTALL_DIR}"

if ! command -v git >/dev/null 2>&1; then
  echo "Error: git is required. Install git and re-run." >&2
  exit 1
fi

if [[ -d "${INSTALL_DIR}/.git" ]]; then
  echo "==> Existing installation found, updating..."
  git -C "${INSTALL_DIR}" pull --ff-only
else
  mkdir -p "$(dirname "${INSTALL_DIR}")"
  git clone --depth 1 "${REPO_URL}" "${INSTALL_DIR}"
fi

# Prefer uv for fast Python 3.13 + wheel handling; fall back to python3 -m venv
if command -v uv >/dev/null 2>&1; then
  echo "==> Using uv"
  if [[ ! -d "${INSTALL_DIR}/.venv" ]]; then
    uv venv --python 3.13 "${INSTALL_DIR}/.venv" || uv venv "${INSTALL_DIR}/.venv"
  fi
  uv pip install --python "${INSTALL_DIR}/.venv/bin/python" -e "${INSTALL_DIR}"
else
  echo "==> Using python3 venv (install uv for faster setup)"
  PY_BIN="$(command -v python3.13 || command -v python3)"
  if [[ -z "${PY_BIN}" ]]; then
    echo "Error: Python 3.11+ is required." >&2
    exit 1
  fi
  if [[ ! -d "${INSTALL_DIR}/.venv" ]]; then
    "${PY_BIN}" -m venv "${INSTALL_DIR}/.venv"
  fi
  "${INSTALL_DIR}/.venv/bin/pip" install --upgrade pip
  "${INSTALL_DIR}/.venv/bin/pip" install -e "${INSTALL_DIR}"
fi

# Create convenient launcher in ~/.local/bin/doremon
mkdir -p "${HOME}/.local/bin"
cat > "${HOME}/.local/bin/doremon" <<EOF
#!/usr/bin/env bash
exec "${INSTALL_DIR}/.venv/bin/doremon" "\$@"
EOF
chmod +x "${HOME}/.local/bin/doremon"

SETUP_ARGS=(setup --dir "${INSTALL_DIR}" --install-deps)
[[ -n "${PRESET}" ]] && SETUP_ARGS+=(--preset "${PRESET}")
[[ -n "${MODULES}" ]] && SETUP_ARGS+=(--modules "${MODULES}")
[[ "${YES}" -eq 1 ]] && SETUP_ARGS+=(--non-interactive)

"${INSTALL_DIR}/.venv/bin/doremon" "${SETUP_ARGS[@]}"

if [[ ":${PATH}:" != *":${HOME}/.local/bin:"* ]]; then
  echo ""
  echo "Add ~/.local/bin to your PATH to run 'doremon' from any terminal:"
  echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
fi
