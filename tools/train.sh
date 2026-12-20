#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -e .venv/bin/activate ]]; then source .venv/bin/activate; fi
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
fail() { echo "$*" >&2; exit 2; }
mode=${1:-help}
case "$mode" in
  help|-h|--help)
    echo 'bash tools/train.sh import ZIP [08|09] | check [08|09] | restore 09 | resume [08|09] | start 08 | eval 09 512 | eval 08 2048'
    exit ;;
  import)
    [[ $# -ge 2 && $# -le 3 ]] || fail "import ZIP [08|09]"
    zip=$2
    [[ -f "$zip" ]] || fail "Missing training ZIP. See docs/TRAINING.md"
    echo "71993c3e56cee3043e0be6b54b2af37adb0a8b34e78f037d658fd2aece58f0b7  $zip" | sha256sum -c -
    for d in models/study-{dual-08,dual-09,expert-01} outputs/{native-replay-01,native-bowl-03,study-fruits-05,study-relative-fruits-05,study-08,study-09}; do
      [[ ! -e "$d" ]] || fail "$d exists. Use a clean copy or run check instead."
    done
    python - "$zip" "${3:-09}" <<'PY'
import sys, zipfile
if sys.argv[2] not in ("08", "09"):
    sys.exit("Use 08 or 09")
with zipfile.ZipFile(sys.argv[1]) as z:
    for name in z.namelist():
        if sys.argv[2] == "09" or not name.startswith("models/study-dual-"):
            z.extract(name)
PY
    echo 'Imported. Run check with the same study number.'
    exit ;;
  check|restore|resume|start|eval) ;;
  *) fail "Unknown mode. See bash tools/train.sh help" ;;
esac
id=${2:-09}
flags=()
case "$id" in
  08) ;;
  09) flags+=(--extend) ;;
  *) fail "Use 08 or 09" ;;
esac
model=models/study-dual-$id
[[ -f outputs/study-fruits-05/index.json ]] || fail "Import the training ZIP first. See docs/TRAINING.md"
[[ -f models/pi05_base/config.json ]] || fail "Run python tools/prepare_models.py pi05"
if [[ $id == 09 && ! -f $model/expert-resume.pt ]]; then fail "Missing study 09 checkpoint"; fi
exec 9>models/.study.lock
flock -n 9 || fail "Training or evaluation already running in this directory"
run() { python -B assets/so101/study_08.py "$@" "${flags[@]}"; }
case "$mode" in
  check) run check ;;
  restore)
    [[ $id == 09 ]] || fail "Use restore 09"
    run check
    python -B tools/check_resume.py ;;
  start)
    [[ $id == 08 && ! -e $model && ! -e outputs/study-08 ]] || fail "Use start 08 in a clean 08 import"
    run check
    run train ;;
  resume)
    [[ -f $model/expert-resume.pt && ! -e $model/finished.json ]] || fail "Missing checkpoint or training already finished"
    run check
    run train --resume ;;
  eval)
    step=${3:-2048}
    case "$step" in 256|512|1024|2048) ;; *) fail "Use 256, 512, 1024 or 2048" ;; esac
    [[ -f $model/step-$step.safetensors ]] || fail "Missing $model/step-$step.safetensors"
    output=outputs/eval-$id-$step-$(date +%Y%m%d-%H%M%S)-$$
    run compare --checkpoint "$step" --output "$output"
    echo "$output/weighted-$step/development.json" ;;
esac
