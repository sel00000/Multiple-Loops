#!/usr/bin/env bash
# Starts MuJoCo only. No network or hardware driver.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${ASSEMBLY_PYTHON:-}" ]]; then
    runtime="$ASSEMBLY_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    runtime=.venv/bin/python
elif [[ -x "$HOME/.venvs/assembly-campaign41/bin/python" ]]; then
    runtime="$HOME/.venvs/assembly-campaign41/bin/python"
else
    runtime=python
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=3
export ASSEMBLY_DEVICE=cpu
mode="${1:-both}"
case "$mode" in table|pair|both) ;; *) echo "usage: bash scripts/demo.sh [both|table|pair] [--headless]" >&2; exit 2 ;; esac
table_args=()
pair_args=(--wide)
case "${2:-}" in
    --headless) export MUJOCO_GL=egl; table_args=(--headless); pair_args=() ;;
    "") export MUJOCO_GL=glfw ;;
    *) echo "unknown option $2" >&2; exit 2 ;;
esac
if [[ "$mode" != pair ]]; then
    "$runtime" -m assembly.lab language --root runs/table --fixed-task --task panel_mount \
        --policy guided --apriltag --split test --index 0 "${table_args[@]}"
fi
if [[ "$mode" != table ]]; then
    "$runtime" -m assembly.fit_eval --checkpoint results/campaign/pair.npz --coupler-margin .0005 \
        --apriltag --seed 62000 "${pair_args[@]}"
fi
