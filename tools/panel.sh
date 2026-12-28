#!/usr/bin/env bash
# The dashboard itself needs only Python's standard library.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( EUID == 0 )); then
    echo '请在 Ubuntu 中使用普通用户打开训练面板。' >&2
    exit 2
fi
if [[ -f .wsl/pi05-oneclick.sh && -f run-lerobot.cmd && -x "$HOME/LeRobotProj/.venv/bin/python" ]]; then
    # Match the local one-click entry. Portable kits use tools/study11.sh discovery.
    export SO101_VENV="$HOME/LeRobotProj/.venv"
    export SO101_PYTHONPATH="$HOME/LeRobotProj/.pi05-peft"
fi
exec python3 -B tools/training_panel.py "$@"
