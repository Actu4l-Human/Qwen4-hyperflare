#!/usr/bin/env bash
# Stop the managed native Flare process, retaining the prepared core.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh stop
exec python3 -EBs tools/qwen4_service.py stop "$@"
