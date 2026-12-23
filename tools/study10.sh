#!/usr/bin/env bash
# Ubuntu 24.04 / WSL2. Keep training and evaluation under the same lock as train.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { echo "$*" >&2; exit 2; }
mode=${1:-help}
model=models/study-dual-10
case "$mode" in
  help|-h|--help)
    echo 'bash tools/study10.sh run | setup | prepare | check | probe | start | resume | status | eval [256|512|1024|2048|all]'
    echo 'run = setup if needed, prepare, then start a new 2048-step run. See docs/STUDY10.md.'
    exit ;;
  status)
    if [[ -s "$model/training.jsonl" ]]; then
      tail -n 1 "$model/training.jsonl"
      if [[ -f "$model/finished.json" ]]; then cat "$model/finished.json"; fi
    else
      echo "No completed study-10 update logged yet."
    fi
    exit ;;
  eval)
    [[ $# -le 2 ]] || fail "Expected one step or all"
    case ${2:-all} in
      all) steps=(256 512 1024 2048) ;;
      256|512|1024|2048) steps=("$2") ;;
      *) fail "Expected 256, 512, 1024, 2048 or all" ;;
    esac ;;
  run|setup|prepare|check|probe|start|resume) [[ $# -eq 1 ]] || fail "Unexpected arguments" ;;
  *) fail "See bash tools/study10.sh help" ;;
esac
mkdir -p models
exec 9>models/.study.lock
flock -n 9 || fail "A training or evaluation process already holds models/.study.lock"
if [[ $mode == start || $mode == run ]]; then
  [[ ! -e "$model" && ! -e outputs/study-10 ]] || fail "Study 10 exists. Check status or use resume."
fi
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
if [[ $mode == setup || ( $mode == run && ! -e .venv/bin/activate ) ]]; then
  if [[ ! -e .venv/bin/activate ]]; then python3.12 -m venv .venv; fi
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install torch==2.15.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
  python -m pip install -r requirements-pi05.txt
  python -m pip check
  python -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda") + 1)'
  if [[ $mode == setup ]]; then exit; fi
elif [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi
command -v python >/dev/null || fail 'Run bash tools/study10.sh setup first'
if [[ $mode == prepare || $mode == run ]]; then
  python tools/prepare_study10.py
  bash tools/so101.sh prepare pi05
fi
export HF_HUB_OFFLINE=1
study() { python -B assets/so101/study_10.py "$@"; }
[[ -f models/pi05_base/model.safetensors && -f outputs/study-fruits-05/index.json ]] ||
  fail 'Missing inputs. Run bash tools/study10.sh prepare'
case "$mode" in
  prepare|check) study check ;;
  probe|start|run|resume)
    study check
    if [[ $mode == run ]]; then mode=start; fi
    study "$mode" ;;
  eval)
    for step in "${steps[@]}"; do
      [[ -f "$model/step-$step.safetensors" ]] || fail "Missing study-10 step $step"
    done
    for step in "${steps[@]}"; do
      python tools/prepare_study10.py --reference "$step"
      output="outputs/eval-10-$step-$(date +%Y%m%d-%H%M%S)-$$"
      study eval --step "$step" --output "$output"
    done ;;
esac
