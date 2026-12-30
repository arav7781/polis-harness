#!/usr/bin/env bash
# Install Polis Studio on a Linux server you control (bare metal or a VM).
#
#   sudo bash deploy/onprem/install.sh          # asks before changing anything
#   sudo bash deploy/onprem/install.sh --yes    # no questions (installs Docker if missing)
#
# What it does:
#   1. Checks for Docker and the compose plugin. If either is missing it says
#      what it would run and asks first (Docker's official script, get.docker.com).
#   2. Uses deploy/.env if it exists (e.g. saved from the setup wizard);
#      otherwise writes one with a new access token and vault key.
#   3. Creates the data folder (default /var/lib/polis) and starts
#      docker compose (backend on :8080, web app on :3000).
set -euo pipefail

ASSUME_YES=0
for arg in "$@"; do
  case "$arg" in
    -y|--yes) ASSUME_YES=1 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPLOY_DIR="$REPO_DIR/deploy"
ENV_FILE="$DEPLOY_DIR/.env"
DATA_DIR="${POLIS_DATA_HOST:-/var/lib/polis}"

say() { printf '\033[1mpolis:\033[0m %s\n' "$*"; }

confirm() {
  # confirm "question" -> 0 for yes. Reads the terminal even when piped.
  if [ "$ASSUME_YES" = 1 ]; then return 0; fi
  local answer=""
  if [ -r /dev/tty ]; then
    read -r -p "$1 [y/N] " answer < /dev/tty || true
  else
    echo "$1 (no terminal to ask; re-run with --yes to agree)" >&2
  fi
  case "$answer" in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
}

if [ "$(id -u)" -ne 0 ]; then
  echo "Run this as root (sudo bash deploy/onprem/install.sh)." >&2
  exit 1
fi
if [ "$(uname -s)" != "Linux" ]; then
  echo "This installer is for Linux servers. On macOS or Windows, use Docker Desktop and" >&2
  echo "  docker compose -f deploy/docker-compose.yml up -d --build" >&2
  exit 1
fi

# --- 1. Docker ---------------------------------------------------------------
if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  say "Docker $(docker --version | awk '{print $3}' | tr -d ,) with compose is installed."
else
  say "Docker Engine with the compose plugin is not installed."
  echo "  To install it, this script will run Docker's official install script:"
  echo "    curl -fsSL https://get.docker.com | sh"
  echo "  It adds Docker's package repository for your distribution and installs"
  echo "  docker-ce, docker-ce-cli, containerd.io and docker-compose-plugin,"
  echo "  then enables the docker service."
  if ! confirm "Install Docker now?"; then
    echo "Not installing Docker. Install it yourself (https://docs.docker.com/engine/install/) and run this again." >&2
    exit 1
  fi
  command -v curl >/dev/null 2>&1 || { echo "curl is needed to download the Docker installer." >&2; exit 1; }
  curl -fsSL https://get.docker.com | sh
  systemctl enable --now docker 2>/dev/null || true
  docker compose version >/dev/null 2>&1 || { echo "Docker installed but 'docker compose' is missing." >&2; exit 1; }
fi

# --- 2. Settings -------------------------------------------------------------
gen_token() { head -c 32 /dev/urandom | base64 | tr '+/' '-_' | tr -d '=\n'; }
gen_key() { head -c 32 /dev/urandom | base64 | tr '+/' '-_' | tr -d '\n'; }

if [ -f "$ENV_FILE" ]; then
  say "Using settings in $ENV_FILE"
else
  host_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
  host_ip="${host_ip:-localhost}"
  say "Writing new settings to $ENV_FILE (new access token and vault key)"
  umask 077
  cat > "$ENV_FILE" <<ENVEOF
# Written by deploy/onprem/install.sh. Keep private.
POLIS_STUDIO_TOKEN=$(gen_token)
POLIS_VAULT_KEY=$(gen_key)
POLIS_STUDIO_ORIGINS=http://${host_ip}:3000,http://localhost:3000
POLIS_ENGRAM_SHARDS=16
POLIS_DEPLOY_MODE=onprem
POLIS_DEPLOY_TARGET=bare-metal
POLIS_DATA_HOST=${DATA_DIR}
ENVEOF
fi
chmod 600 "$ENV_FILE"

# Use the data folder named in .env, if any.
env_data="$(grep -E '^POLIS_DATA_HOST=' "$ENV_FILE" | tail -n 1 | cut -d= -f2- || true)"
case "$env_data" in
  /*)
    mkdir -p "$env_data"
    chown 10001:10001 "$env_data"
    say "Data folder: $env_data (owned by uid 10001, the container user)"
    ;;
  *) say "Data is kept in the Docker volume ${env_data:-polis-data}" ;;
esac

# --- 3. Start ----------------------------------------------------------------
say "Building and starting Polis (the first build takes several minutes)"
cd "$REPO_DIR"
docker compose --env-file "$ENV_FILE" -f deploy/docker-compose.yml up -d --build

if ! command -v curl >/dev/null 2>&1; then
  say "Started. Check it with: docker compose -f deploy/docker-compose.yml ps"
  exit 0
fi
say "Waiting for the backend to report healthy"
port="$(grep -E '^POLIS_BACKEND_PORT=' "$ENV_FILE" | tail -n 1 | cut -d= -f2- || true)"
port="${port:-8080}"
for attempt in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${port}/api/health" >/dev/null 2>&1; then
    say "Backend is up: http://$(hostname -I 2>/dev/null | awk '{print $1}'):${port}"
    say "Web app:        http://$(hostname -I 2>/dev/null | awk '{print $1}'):3000"
    say "Access token:   POLIS_STUDIO_TOKEN in $ENV_FILE"
    exit 0
  fi
  sleep 5
done
echo "The backend did not become healthy in 5 minutes. Look at:" >&2
echo "  docker compose -f deploy/docker-compose.yml logs backend" >&2
exit 1
