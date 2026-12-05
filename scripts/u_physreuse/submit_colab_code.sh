#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="/mnt/nas/zhiweiw/scratch/logs/colab_daemon"
mkdir -p "${LOG_DIR}"

if [ "${1:-}" = "--drive-done" ]; then
  touch "${LOG_DIR}/gdrive_auth_confirmed.txt"
  echo "[OK] Signaled Google Drive authorization completion to Colab daemon."
  exit 0
fi

if [ "${1:-}" = "--status" ] || [ -z "${1:-}" ]; then
  echo "=== Colab Daemon Status ==="
  cat "${LOG_DIR}/status.json" 2>/dev/null || echo "(status.json not created yet)"
  echo ""
  echo "=== Recent Alerts ==="
  tail -n 20 "${LOG_DIR}/alerts.log" 2>/dev/null || echo "(no alerts yet)"
  exit 0
fi

printf '%s\n' "$1" > "${LOG_DIR}/oauth_code.txt"
chmod 600 "${LOG_DIR}/oauth_code.txt"
echo "[OK] Submitted OAuth authorization code to ${LOG_DIR}/oauth_code.txt. Daemon will exchange it within 2 seconds."
