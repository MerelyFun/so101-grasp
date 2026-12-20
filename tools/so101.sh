#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
mode=${1:-verify}
if (($#)); then shift; fi
case "$mode" in
  viewer) unset MUJOCO_GL PYOPENGL_PLATFORM; exec python -m mujoco.viewer --mjcf=assets/so101/scene_box.xml ;;
  snacks) unset MUJOCO_GL PYOPENGL_PLATFORM; exec python assets/so101/snack_viewer.py "$@" ;;
  verify) exec python tools/verify_handoff.py ;;
esac
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
case "$mode" in
  sort) exec python assets/so101/sort_demo.py --headless "$@" ;;
  sort-ai) exec python assets/so101/sort_ai.py --headless "$@" ;;
  demo) exec python assets/so101/snack_viewer.py --headless --demo "$@" ;;
  smol-sort) exec python assets/so101/smolvla_eval.py --checkpoint models/so101_smolvla "$@" ;;
  pi-fruit) exec python assets/so101/pi05_snacks_eval.py --adapter models/so101_pi05_snacks_v3/adapter.safetensors \
    --visual-adapter models/so101_pi05_snacks_v4/visual_adapter.npz --attempts 1 "$@" ;;
  *) echo "Use verify, viewer, snacks, sort, sort-ai, demo, smol-sort, or pi-fruit"; exit 2 ;;
esac
