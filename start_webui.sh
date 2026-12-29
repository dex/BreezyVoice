#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

PORT="${PORT:-8765}"
URL="http://127.0.0.1:${PORT}"

echo "啟動 BreezyVoice Local Studio: ${URL}"
echo "按 Ctrl+C 停止伺服器"

(
  sleep 1.5
  open "${URL}" >/dev/null 2>&1 || true
) &

exec .venv/bin/uvicorn app:app --host 127.0.0.1 --port "${PORT}"
