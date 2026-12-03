#!/usr/bin/env bash
# Build images locally, ship to server, restart stack.
# Run from project root on your laptop (NOT on the server).
#
# Usage:
#   bash infra/server/deploy.sh                    # full deploy
#   SKIP_BUILD=1 bash infra/server/deploy.sh       # skip rebuild, just ship + restart
#   SKIP_MODELS=1 bash infra/server/deploy.sh      # skip model rsync (already there)
#   DRY_RUN=1 bash infra/server/deploy.sh          # print what would happen, do nothing
#
# Required env (or edit defaults below):
#   SERVER_HOST  — IP or DNS of the droplet
#   SSH_PORT     — sshd port (default 2222)
#   SSH_USER     — login user (default deploy)
#   REMOTE_DIR   — app dir on server (default /srv/pump)

set -euo pipefail

# ─── CONFIG ──────────────────────────────────────────────────────────────────
SERVER_HOST="${SERVER_HOST:-}"
SSH_PORT="${SSH_PORT:-2222}"
SSH_USER="${SSH_USER:-deploy}"
REMOTE_DIR="${REMOTE_DIR:-/srv/pump}"
COMPOSE_FILES="-f docker-compose.yml -f docker-compose.prod.yml"
IMAGES=(pump-api:latest pump-dashboard:latest)
TARBALL="pump-images.tar.gz"
# ─────────────────────────────────────────────────────────────────────────────

if [[ -z "$SERVER_HOST" ]]; then
  echo "ERROR: SERVER_HOST not set." >&2
  echo "  Usage: SERVER_HOST=1.2.3.4 bash infra/server/deploy.sh" >&2
  exit 1
fi

# Run from project root.
if [[ ! -f docker-compose.yml ]] || [[ ! -f docker-compose.prod.yml ]]; then
  echo "ERROR: run from project root (docker-compose.yml not found here)." >&2
  exit 1
fi

SSH="ssh -p $SSH_PORT $SSH_USER@$SERVER_HOST"
RSYNC_SSH="ssh -p $SSH_PORT"

run() {
  echo "  + $*"
  if [[ "${DRY_RUN:-0}" != "1" ]]; then "$@"; fi
}

# ─── 1. PRE-FLIGHT ───────────────────────────────────────────────────────────
echo "==> Pre-flight checks"
run command -v docker >/dev/null
run command -v rsync >/dev/null
run command -v ssh >/dev/null

if [[ ! -f infra/docker/traefik/users.htpasswd ]]; then
  echo "ERROR: infra/docker/traefik/users.htpasswd missing (Traefik dashboard auth)." >&2
  echo "  htpasswd -nbB admin 'YOUR_PASSWORD' > infra/docker/traefik/users.htpasswd" >&2
  exit 1
fi
if [[ ! -f infra/docker/traefik/traefik.yml ]]; then
  echo "ERROR: infra/docker/traefik/traefik.yml missing." >&2
  echo "  cp infra/docker/traefik/traefik.yml.example infra/docker/traefik/traefik.yml  # then set ACME email" >&2
  exit 1
fi

if [[ ! -d models ]] || [[ -z "$(ls -A models 2>/dev/null | grep -v plots || true)" ]]; then
  echo "ERROR: models/ is empty. Run 'python train_all.py' first." >&2
  exit 1
fi

# Verify SSH reachable before doing 5 minutes of work.
if ! $SSH -o ConnectTimeout=5 -o BatchMode=yes true 2>/dev/null; then
  echo "ERROR: cannot SSH to $SSH_USER@$SERVER_HOST:$SSH_PORT" >&2
  exit 1
fi

# ─── 2. BUILD ────────────────────────────────────────────────────────────────
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  echo "==> Building images"
  run docker compose $COMPOSE_FILES build
else
  echo "==> SKIP_BUILD=1, using existing local images"
fi

# Sanity check: images exist.
for img in "${IMAGES[@]}"; do
  if ! docker image inspect "$img" >/dev/null 2>&1; then
    echo "ERROR: image $img not found locally. Run without SKIP_BUILD=1." >&2
    exit 1
  fi
done

# ─── 3. SAVE TARBALL ─────────────────────────────────────────────────────────
echo "==> Saving images to $TARBALL"
run bash -c "docker save ${IMAGES[*]} | gzip > $TARBALL"
SIZE=$(du -h "$TARBALL" 2>/dev/null | cut -f1 || echo "?")
echo "    tarball size: $SIZE"

# ─── 4. ENSURE REMOTE DIRS ───────────────────────────────────────────────────
echo "==> Ensuring remote directories"
run $SSH "sudo mkdir -p $REMOTE_DIR/code/infra/docker/traefik $REMOTE_DIR/code/models && \
          sudo chown -R $SSH_USER:$SSH_USER $REMOTE_DIR"

# ─── 5. SHIP TARBALL ─────────────────────────────────────────────────────────
echo "==> Shipping tarball to $SERVER_HOST"
run rsync -avzP -e "$RSYNC_SSH" "$TARBALL" "$SSH_USER@$SERVER_HOST:$REMOTE_DIR/"

# ─── 6. SHIP COMPOSE + TRAEFIK CONFIG ────────────────────────────────────────
echo "==> Shipping compose + traefik config"
run rsync -avz -e "$RSYNC_SSH" \
  docker-compose.yml docker-compose.prod.yml \
  "$SSH_USER@$SERVER_HOST:$REMOTE_DIR/code/"
run rsync -avz -e "$RSYNC_SSH" \
  infra/docker/traefik/traefik.yml infra/docker/traefik/dynamic.yml \
  infra/docker/traefik/users.htpasswd \
  "$SSH_USER@$SERVER_HOST:$REMOTE_DIR/code/infra/docker/traefik/"

# ─── 7. SHIP MODELS ──────────────────────────────────────────────────────────
if [[ "${SKIP_MODELS:-0}" != "1" ]]; then
  echo "==> Shipping models (delete-after to remove stale)"
  run rsync -avz --delete-after --exclude 'plots/' -e "$RSYNC_SSH" \
    models/ "$SSH_USER@$SERVER_HOST:$REMOTE_DIR/code/models/"
else
  echo "==> SKIP_MODELS=1, leaving remote models/ untouched"
fi

# ─── 8. ONE-TIME REMOTE PREP ─────────────────────────────────────────────────
echo "==> Ensuring docker network + acme.json on server"
run $SSH "sudo docker network inspect proxy >/dev/null 2>&1 || sudo docker network create proxy"
run $SSH "test -f $REMOTE_DIR/code/infra/docker/traefik/acme.json || \
          (sudo touch $REMOTE_DIR/code/infra/docker/traefik/acme.json && \
           sudo chmod 600 $REMOTE_DIR/code/infra/docker/traefik/acme.json)"

# ─── 9. LOAD + RESTART ───────────────────────────────────────────────────────
echo "==> Loading images on server"
run $SSH "sudo docker load < $REMOTE_DIR/$TARBALL"

echo "==> Restarting stack"
run $SSH "cd $REMOTE_DIR/code && sudo docker compose $COMPOSE_FILES up -d --remove-orphans"

# ─── 10. VERIFY ──────────────────────────────────────────────────────────────
echo "==> Verifying"
run $SSH "cd $REMOTE_DIR/code && sudo docker compose $COMPOSE_FILES ps"
sleep 5
run $SSH "cd $REMOTE_DIR/code && sudo docker compose $COMPOSE_FILES exec -T api \
          python -c 'import urllib.request; print(urllib.request.urlopen(\"http://localhost:8000/health\").read().decode())'" \
  || echo "    WARNING: api health check failed — check logs"

# ─── 11. CLEANUP ─────────────────────────────────────────────────────────────
echo "==> Cleaning up local tarball"
run rm -f "$TARBALL"

echo ""
echo "═══════════════════════════════════════════════════════════════════════"
echo "  DEPLOY COMPLETE"
echo "═══════════════════════════════════════════════════════════════════════"
echo "  API:       https://pump-api.arsham.codes/health"
echo "  Dashboard: https://pump.arsham.codes"
echo "  Logs:      ssh -p $SSH_PORT $SSH_USER@$SERVER_HOST 'cd $REMOTE_DIR/code && sudo docker compose logs -f'"
