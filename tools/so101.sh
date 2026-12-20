#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
mode=${1:-verify}
if (($#)); then shift; fi
case "$mode" in
  prepare) unset HF_HUB_OFFLINE; exec python tools/prepare_models.py "$@" ;;
  devices)
    shopt -s nullglob
    serial=(/dev/ttyUSB* /dev/ttyACM* /dev/serial/by-id/*)
    cameras=(/dev/video*)
    echo "Serial candidates: ${serial[*]:-none}"
    echo "Camera candidates: ${cameras[*]:-none}"
    echo "Enumeration only. No devices opened."
    exit ;;
  blocks) exec bash tools/so101.sh smol-sort --task "${1:-both}" --seed 10000 --trials 1 --video ;;
  fruit)
    case "${1:-apple}" in apple|banana) ;; *) echo 'Use apple or banana'; exit 2 ;; esac
    exec bash tools/so101.sh pi-fruit --task "${1:-apple}" --seed 36202 ;;
  help|-h|--help) echo 'Use verify, prepare smol|pi05|all, blocks both|red|blue, fruit apple|banana, devices, viewer, snacks, sort, sort-ai, demo, smol-sort, pi-fruit. Training: bash tools/train.sh help'; exit ;;
esac
export HF_HUB_OFFLINE=1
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
