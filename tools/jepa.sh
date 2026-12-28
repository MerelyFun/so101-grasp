#!/usr/bin/env bash
# The panel and command line both use the same offline check and locked launcher.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
unset PYTHONHOME PYTHONPATH SO101_PANEL_CONFIG
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec python3 -B tools/jepa_environment.py "$@"
