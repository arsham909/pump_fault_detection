# Pump — Podman Quadlet (rootful) deployment

Authoritative source-of-truth for the Podman+systemd units running on
**pump-server**. Replaces the old
Docker compose stack as of 2026-05-07 (Phase D of the fleet rollout).

## Architecture

```
external client → main Traefik (main server) → tailnet  
                                                       ↓
                                       pump-server (TAILSCALE_IP)
                                            ┌──────────────────┐
                                            │ pump.network     │
                                            │ ┌─────────────┐  │
                                            │ │  pump-api   │ ←┴── TAILSCALE_IP:8000
                                            │ │  10.89.0.x  │  │
                                            │ └─────────────┘  │
                                            │ ┌─────────────┐  │
                                            │ │pump-dashboard│←─── TAILSCALE_IP:8501
                                            │ │  10.89.0.x  │  │
                                            │ └─────────────┘  │
                                            │  aardvark-dns    │
                                            └──────────────────┘
```

## Files

| File | Purpose |
|---|---|
| `pump.network` | Quadlet network unit. DNS-enabled bridge `pump`, no IPv6. |
| `pump-api.container` | FastAPI inference service. Image `localhost/pump-api:latest`. Port-binds **only** to Tailscale IPv4. |
| `pump-dashboard.container` | Streamlit UI. Talks to `pump-api` via aardvark-dns. Port-binds **only** to Tailscale IPv4. |

## Deploy steps (manual until Phase F Ansible)

On a fresh pump-server box (or after a rebuild):

```bash
# 1. Install Podman + netavark (idempotent)
sudo apt update && sudo apt install -y \
  podman netavark aardvark-dns uidmap slirp4netns fuse-overlayfs

# 2. Configure rootful netavark backend
sudo install -d -m 0755 /etc/containers /etc/containers/systemd
printf '[network]\nnetwork_backend = "netavark"\n' \
  | sudo tee /etc/containers/containers.conf >/dev/null

# 3. CRITICAL: open the podman bridge in UFW.
# Without this, container→host DNS (aardvark-dns on 10.89.0.1:53) is dropped
# by UFW INPUT policy, breaking inter-container hostname resolution. The
# symptom is `socket.gaierror: [Errno -3] Temporary failure in name resolution`
# inside the dashboard, even though the network is up and the alias is
# registered. This was hit live 2026-05-07 during Phase D.
sudo ufw allow in on podman1 comment 'podman bridge — container DNS via aardvark'

# 4. Build images (until GHCR pulls in Phase F)
cd /srv/pump/code  # source code on box
sudo podman build -f infra/docker/Dockerfile.api       -t localhost/pump-api:latest .
sudo podman build -f infra/docker/Dockerfile.dashboard -t localhost/pump-dashboard:latest .

# 5. Install Quadlets (TAILSCALE_IP placeholder → this node's Tailscale IPv4)
TS_IP=$(tailscale ip -4)
sudo install -m 0644 -o root -g root pump.network /etc/containers/systemd/
for u in pump-api.container pump-dashboard.container; do
  sed "s/TAILSCALE_IP/$TS_IP/" "$u" | sudo tee "/etc/containers/systemd/$u" >/dev/null
done

# 6. Start
sudo systemctl daemon-reload
sudo systemctl start pump-network pump-api pump-dashboard

# 7. Verify
sudo systemctl is-active pump-network pump-api pump-dashboard
sudo podman ps --format 'table {{.Names}}\t{{.Status}}'
sudo podman exec pump-dashboard python3 -c \
  'import urllib.request; print(urllib.request.urlopen("http://pump-api:8000/health").read().decode())'
```

## Rebuild flow

After code changes (until CI/CD lands in Phase F):

```bash
cd /srv/pump/code && git pull
sudo podman build -f infra/docker/Dockerfile.api       -t localhost/pump-api:latest .
sudo podman build -f infra/docker/Dockerfile.dashboard -t localhost/pump-dashboard:latest .
sudo systemctl restart pump-api pump-dashboard
```

## Why these specific design choices

- **Rootful** Podman (not rootless): bind-mounted `/srv/pump/code/{models,samples}`
  are owned by the `deploy` user; running rootless under a different `app`
  account would require chmoding model/sample dirs world-readable. Rootful
  matches the previous Docker daemon's posture without lowering security on
  this single-purpose host. Phase F's Ansible role can revisit if rootless is
  desired (e.g. when GHCR pulls remove the build-on-box requirement).
- **`Network=pump.network:alias=<name>`** instead of bare `Network=pump.network`:
  Podman 4.9.3 Quadlet on Ubuntu 24.04 does NOT auto-register the
  `ContainerName` as a DNS alias on the network. The `:alias=` suffix is the
  only way to get aardvark-dns to know `pump-api` and `pump-dashboard` as
  resolvable hostnames within the `pump` network. The newer `NetworkAlias=`
  Quadlet directive only exists in Podman 5.x+, so we use the older syntax.
- **`PublishPort=TAILSCALE_IP:8000`** binds to the Tailscale interface only.
  No `0.0.0.0` exposure — main's Traefik reaches both services over the
  tailnet, and the public ufw on pump-server is locked down to `2222/tcp`
  (SSH) only.
- **No `traefik.container`**: pump-server runs apps only. Edge TLS + routing
  is consolidated on main's Traefik; routes for `pump.arsham.codes` and
  `pump-api.arsham.codes` live in main's `infra/traefik/dynamic/pump.yml`.
