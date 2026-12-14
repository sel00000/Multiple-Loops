#!/usr/bin/env bash
# Run trusted simulations under an inherited Linux socket filter. No root needed.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ $# -lt 2 || ( "$1" != "-m" && "$1" != "-c" ) ]]; then
    echo "usage: bash scripts/offline_autonomy.sh {-m module | -c code} [args...]" >&2
    exit 2
fi
if [[ -n "${ASSEMBLY_PYTHON:-}" ]]; then
    runtime="$ASSEMBLY_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    runtime="$PWD/.venv/bin/python"
elif [[ -x "$HOME/.venvs/assembly-campaign41/bin/python" ]]; then
    runtime="$HOME/.venvs/assembly-campaign41/bin/python"
else
    runtime=python3
fi
runtime="$(command -v -- "$runtime")"
case "${ASSEMBLY_DEVICE:-cpu}" in
    cpu) device=(ASSEMBLY_DEVICE=cpu CUDA_VISIBLE_DEVICES="" LIBGL_ALWAYS_SOFTWARE=1) ;;
    cuda) device=(ASSEMBLY_DEVICE=cuda CUDA_VISIBLE_DEVICES=0
                  HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}") ;;
    *) echo "ASSEMBLY_DEVICE must be cpu or cuda" >&2; exit 2 ;;
esac
scratch="$(mktemp -d /tmp/assembly-offline.XXXXXXXX)"
trap 'rm -rf -- "$scratch"' EXIT
env -i HOME="$scratch" TMPDIR="$scratch" XDG_RUNTIME_DIR="$scratch" LANG=C.UTF-8 \
    PATH="$(dirname -- "$runtime"):/usr/bin:/bin" \
    PYTHONPATH="$PWD/scripts/airgap:$PWD" PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ASSEMBLY_OFFLINE=1 \
    MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
    TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled "${device[@]}" \
    "$runtime" -I -S "$PWD/scripts/airgap/sitecustomize.py" "$@" </dev/null
