#!/usr/bin/env bash
# VPS initial setup script — run as root on a fresh DigitalOcean Ubuntu 24.04 droplet.
# Idempotent: safe to re-run.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/YOURUSER/YOURREPO/main/infra/server/setup.sh | bash
#   OR: scp infra/server/setup.sh root@YOUR_IP:/tmp/ && ssh root@YOUR_IP bash /tmp/setup.sh
#
# After running:
#   - SSH back in as the new user: ssh deploy@YOUR_IP -p 2222
#   - Root login disabled, fail2ban active, UFW configured

set -euo pipefail

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DEPLOY_USER="deploy"
SSH_PORT="2222"
APP_DIR="/srv/pump"
SWAP_SIZE="1G"
# SSH key resolution order:
#   1. $SSH_PUBLIC_KEY env var (one key, single line)
#   2. /root/.ssh/authorized_keys (DigitalOcean injects keys here at droplet creation)
SSH_PUBLIC_KEY="${SSH_PUBLIC_KEY:-}"
# ─────────────────────────────────────────────────────────────────────────────

if [[ $EUID -ne 0 ]]; then
  echo "Run as root" >&2; exit 1
fi

# Resolve SSH key — fail loud BEFORE we lock down sshd, otherwise we lock ourselves out.
if [[ -z "$SSH_PUBLIC_KEY" ]] && [[ -s /root/.ssh/authorized_keys ]]; then
  echo "==> Reusing keys from /root/.ssh/authorized_keys"
  SSH_PUBLIC_KEY="$(cat /root/.ssh/authorized_keys)"
fi
if [[ -z "$SSH_PUBLIC_KEY" ]]; then
  echo "ERROR: no SSH key found." >&2
  echo "  Either pass SSH_PUBLIC_KEY=... env var, or attach an SSH key when creating the droplet." >&2
  exit 1
fi

echo "==> Updating packages"
apt-get update -qq
apt-get upgrade -y -qq
apt-get install -y --no-install-recommends \
  curl wget git htop tmux vim unzip \
  ufw fail2ban \
  ca-certificates gnupg \
  libsndfile1 libgomp1

echo "==> Creating user $DEPLOY_USER"
id "$DEPLOY_USER" 2>/dev/null || useradd -m -s /bin/bash "$DEPLOY_USER"
usermod -aG sudo "$DEPLOY_USER"

# Passwordless sudo. User has no password set (key-only login), so prompted sudo would always fail.
echo "==> Granting passwordless sudo to $DEPLOY_USER"
echo "$DEPLOY_USER ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/$DEPLOY_USER"
chmod 440 "/etc/sudoers.d/$DEPLOY_USER"
visudo -c -f "/etc/sudoers.d/$DEPLOY_USER"

echo "==> Installing SSH key for $DEPLOY_USER"
mkdir -p "/home/$DEPLOY_USER/.ssh"
# Avoid duplicate appends on re-run.
touch "/home/$DEPLOY_USER/.ssh/authorized_keys"
while IFS= read -r key; do
  [[ -z "$key" ]] && continue
  grep -qxF "$key" "/home/$DEPLOY_USER/.ssh/authorized_keys" || echo "$key" >> "/home/$DEPLOY_USER/.ssh/authorized_keys"
done <<< "$SSH_PUBLIC_KEY"
chmod 700 "/home/$DEPLOY_USER/.ssh"
chmod 600 "/home/$DEPLOY_USER/.ssh/authorized_keys"
chown -R "$DEPLOY_USER:$DEPLOY_USER" "/home/$DEPLOY_USER/.ssh"

echo "==> Hardening SSH"
cp /etc/ssh/sshd_config /etc/ssh/sshd_config.bak 2>/dev/null || true
cat > /etc/ssh/sshd_config.d/hardened.conf <<EOF
Port $SSH_PORT
PermitRootLogin no
PasswordAuthentication no
PubkeyAuthentication yes
AuthorizedKeysFile .ssh/authorized_keys
AllowUsers $DEPLOY_USER
MaxAuthTries 3
LoginGraceTime 30
X11Forwarding no
AllowTcpForwarding no
ClientAliveInterval 300
ClientAliveCountMax 2
EOF

# Ubuntu 22.04+ ships ssh.socket which binds port 22 and IGNORES the Port directive in sshd_config.
# Without disabling it, sshd never listens on $SSH_PORT and you get "connection refused" on 2222.
echo "==> Disabling ssh.socket (overrides Port directive on Ubuntu 22.04+)"
systemctl disable --now ssh.socket 2>/dev/null || true
systemctl enable ssh.service

# ssh.service needs /run/sshd (privilege separation dir). When only ssh.socket was used previously,
# this dir is never created and sshd refuses to start with "Missing privilege separation directory".
# /run is tmpfs (wiped on reboot) so we also install a tmpfiles.d entry to recreate it on boot.
mkdir -p /run/sshd
chmod 755 /run/sshd
echo 'd /run/sshd 0755 root root -' > /etc/tmpfiles.d/sshd.conf
systemd-tmpfiles --create /etc/tmpfiles.d/sshd.conf

systemctl daemon-reload
sshd -t  # validate config before restart, fail fast if broken
systemctl restart ssh.service

# Verify sshd is actually listening on the new port BEFORE we open the firewall and lock things down.
sleep 1
if ! ss -tlnp 2>/dev/null | grep -q ":$SSH_PORT "; then
  echo "ERROR: sshd is not listening on port $SSH_PORT after restart." >&2
  ss -tlnp | grep -i ssh >&2 || true
  exit 1
fi
echo "==> sshd listening on $SSH_PORT (verified)"

echo "==> Configuring UFW firewall"
ufw --force reset
ufw default deny incoming
ufw default allow outgoing
ufw allow "$SSH_PORT/tcp" comment "SSH"
ufw allow 80/tcp comment "HTTP"
ufw allow 443/tcp comment "HTTPS"
ufw allow 51820/udp comment "WireGuard"
ufw --force enable

echo "==> Configuring fail2ban"
cat > /etc/fail2ban/jail.local <<EOF
[DEFAULT]
bantime  = 1h
findtime = 10m
maxretry = 5
backend  = systemd

[sshd]
enabled  = true
port     = $SSH_PORT
logpath  = %(sshd_log)s
EOF
systemctl enable fail2ban
systemctl restart fail2ban

echo "==> Enabling unattended security upgrades"
apt-get install -y unattended-upgrades
dpkg-reconfigure -f noninteractive unattended-upgrades

echo "==> Creating swap ($SWAP_SIZE)"
if [[ ! -f /swapfile ]]; then
  fallocate -l "$SWAP_SIZE" /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
  sysctl vm.swappiness=10
  echo 'vm.swappiness=10' >> /etc/sysctl.conf
fi

echo "==> Creating app directory"
mkdir -p "$APP_DIR/models"
chown -R "$DEPLOY_USER:$DEPLOY_USER" "$APP_DIR"

echo "==> Setting hostname and timezone"
hostnamectl set-hostname pump-server
timedatectl set-timezone UTC

echo ""
echo "=== DONE ==="
echo "SSH back in: ssh $DEPLOY_USER@YOUR_IP -p $SSH_PORT"
echo "Next: install Docker or Podman, then deploy the app."
