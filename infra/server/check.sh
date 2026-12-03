#!/usr/bin/env bash
# Verify setup.sh applied cleanly. Read-only — does not change system state.
#
# Usage (as root on server):
#   bash /tmp/check.sh
#   curl -fsSL https://raw.githubusercontent.com/YOURUSER/YOURREPO/main/infra/server/check.sh | bash
#
# Exits 0 if all checks pass, 1 if any failed.

set -uo pipefail

DEPLOY_USER="deploy"
SSH_PORT="2222"
APP_DIR="/srv/pump"

if [[ $EUID -ne 0 ]]; then
  echo "Run as root" >&2; exit 1
fi

PASS=0
FAIL=0
FAILED_SECTIONS=()

check() {
  local name="$1"; shift
  if "$@" >/dev/null 2>&1; then
    printf "  [PASS] %s\n" "$name"
    PASS=$((PASS+1))
  else
    printf "  [FAIL] %s\n" "$name"
    FAIL=$((FAIL+1))
    FAILED_SECTIONS+=("$name")
  fi
}

section() {
  echo ""
  echo "=== $1 ==="
}

# ─── 1. PACKAGES ─────────────────────────────────────────────────────────────
section "Packages"
for pkg in curl git ufw fail2ban unattended-upgrades libsndfile1 libgomp1; do
  check "$pkg installed" dpkg -s "$pkg"
done

# ─── 2. DEPLOY USER ──────────────────────────────────────────────────────────
section "Deploy user"
check "user $DEPLOY_USER exists" id "$DEPLOY_USER"
check "user in sudo group" bash -c "id $DEPLOY_USER | grep -qw sudo"
check "passwordless sudo file" test -f "/etc/sudoers.d/$DEPLOY_USER"
check "passwordless sudo works" sudo -u "$DEPLOY_USER" sudo -n true

# ─── 3. SSH KEY ──────────────────────────────────────────────────────────────
section "SSH key"
check ".ssh dir exists" test -d "/home/$DEPLOY_USER/.ssh"
check "authorized_keys exists" test -s "/home/$DEPLOY_USER/.ssh/authorized_keys"
check ".ssh dir perms 700" bash -c "[[ \$(stat -c '%a' /home/$DEPLOY_USER/.ssh) == 700 ]]"
check "authorized_keys perms 600" bash -c "[[ \$(stat -c '%a' /home/$DEPLOY_USER/.ssh/authorized_keys) == 600 ]]"
check ".ssh owned by $DEPLOY_USER" bash -c "[[ \$(stat -c '%U' /home/$DEPLOY_USER/.ssh) == $DEPLOY_USER ]]"

# ─── 4. SSHD CONFIG ──────────────────────────────────────────────────────────
section "SSHD config"
check "config syntax valid" sshd -t
check "Port = $SSH_PORT" bash -c "sshd -T 2>/dev/null | grep -q '^port $SSH_PORT\$'"
check "PermitRootLogin no" bash -c "sshd -T 2>/dev/null | grep -q '^permitrootlogin no\$'"
check "PasswordAuthentication no" bash -c "sshd -T 2>/dev/null | grep -q '^passwordauthentication no\$'"
check "PubkeyAuthentication yes" bash -c "sshd -T 2>/dev/null | grep -q '^pubkeyauthentication yes\$'"
check "AllowUsers $DEPLOY_USER" bash -c "sshd -T 2>/dev/null | grep -q '^allowusers $DEPLOY_USER\$'"

# ─── 5. SSHD RUNTIME ─────────────────────────────────────────────────────────
section "SSHD runtime"
check "ssh.service active" systemctl is-active --quiet ssh.service
check "ssh.service enabled" systemctl is-enabled --quiet ssh.service
check "ssh.socket inactive" bash -c "! systemctl is-active --quiet ssh.socket"
check "ssh.socket disabled" bash -c "! systemctl is-enabled --quiet ssh.socket 2>/dev/null"
check "listening on :$SSH_PORT" bash -c "ss -tln | grep -q ':$SSH_PORT '"
check "/run/sshd exists" test -d /run/sshd
check "tmpfiles entry exists" test -f /etc/tmpfiles.d/sshd.conf

# ─── 6. UFW FIREWALL ─────────────────────────────────────────────────────────
section "UFW firewall"
check "ufw active" bash -c "ufw status | grep -q 'Status: active'"
check "rule for $SSH_PORT/tcp" bash -c "ufw status | grep -q '$SSH_PORT/tcp.*ALLOW'"
check "rule for 80/tcp" bash -c "ufw status | grep -q '80/tcp.*ALLOW'"
check "rule for 443/tcp" bash -c "ufw status | grep -q '443/tcp.*ALLOW'"
check "rule for 51820/udp" bash -c "ufw status | grep -q '51820/udp.*ALLOW'"

# ─── 7. FAIL2BAN ─────────────────────────────────────────────────────────────
section "fail2ban"
check "fail2ban active" systemctl is-active --quiet fail2ban
check "fail2ban enabled" systemctl is-enabled --quiet fail2ban
check "jail.local exists" test -f /etc/fail2ban/jail.local
check "sshd jail running" bash -c "fail2ban-client status sshd >/dev/null 2>&1"

# ─── 8. UNATTENDED UPGRADES ──────────────────────────────────────────────────
section "Unattended upgrades"
check "package installed" dpkg -s unattended-upgrades

# ─── 9. SWAP ─────────────────────────────────────────────────────────────────
section "Swap"
check "/swapfile exists" test -f /swapfile
check "swap active" bash -c "swapon --show | grep -q /swapfile"
check "fstab entry" grep -q '/swapfile' /etc/fstab
check "swappiness=10" bash -c "[[ \$(sysctl -n vm.swappiness) == 10 ]]"

# ─── 10. APP DIR ─────────────────────────────────────────────────────────────
section "App directory"
check "$APP_DIR exists" test -d "$APP_DIR"
check "$APP_DIR/models exists" test -d "$APP_DIR/models"
check "owned by $DEPLOY_USER" bash -c "[[ \$(stat -c '%U' $APP_DIR) == $DEPLOY_USER ]]"

# ─── 11. HOSTNAME / TZ ───────────────────────────────────────────────────────
section "Hostname & timezone"
check "hostname = pump-server" bash -c "[[ \$(hostnamectl --static) == pump-server ]]"
check "timezone = UTC" bash -c "timedatectl show -p Timezone --value | grep -q '^UTC$'"

# ─── SUMMARY ─────────────────────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════════════════════"
echo "  PASS: $PASS    FAIL: $FAIL"
echo "═══════════════════════════════════════════════════════════════════════"
if [[ $FAIL -gt 0 ]]; then
  echo ""
  echo "Failed checks:"
  for s in "${FAILED_SECTIONS[@]}"; do
    echo "  - $s"
  done
  echo ""
  echo "To fix: re-run setup.sh (idempotent — skips done steps)."
  echo "  SSH_PUBLIC_KEY=\"\$(cat /root/.ssh/authorized_keys)\" bash /tmp/setup.sh"
  exit 1
fi
echo ""
echo "All checks passed. Server ready."
