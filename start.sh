#!/usr/bin/env bash
# Serve one local Qwen4 Hyperflare core on GPU 0.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh start
exec "$launcher_python" -EBs tools/qwen4_service.py start "$@"
