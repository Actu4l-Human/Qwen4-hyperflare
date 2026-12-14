#!/usr/bin/env bash
# CPU-only: no model download, signing key, running server or GPU required.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENSPEC_TELEMETRY=0 OPENSPEC_NO_UPDATE_CHECK=1

for script in start.sh stop.sh scripts/*.sh; do
  bash -n "$script"
done
python3 -B -m unittest discover -s tools -p 'test_*.py'
# This is a standalone integration check, not a unittest module.
python3 -B tools/test_bench_stats.py
openspec validate --specs --strict
