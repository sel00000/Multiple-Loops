#!/usr/bin/env bash
# Local simulation only. The headless path also enforces process network isolation.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mode="${1:-view}"
speed="${2:-1.5}"
if [[ -n "${ASSEMBLY_PYTHON:-}" ]]; then
    runtime="$ASSEMBLY_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    runtime=.venv/bin/python
elif [[ -x "$HOME/.venvs/assembly-campaign41/bin/python" ]]; then
    runtime="$HOME/.venvs/assembly-campaign41/bin/python"
else
    runtime=python3
fi
export ASSEMBLY_DEVICE=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run_demo() {
    if [[ "$mode" == "--headless" ]]; then
        bash scripts/offline_autonomy.sh -m scripts.assemble "$@"
    elif [[ "$mode" == "view" ]]; then
        MUJOCO_GL=glfw "$runtime" -m scripts.assemble "$@" --view --speed "$speed"
    else
        echo "usage: bash scripts/autonomous_demo.sh [view|--headless] [speed]" >&2
        exit 2
    fi
}
run_demo '위성 본체를 결합하고 태양광 패널을 장착한 다음 커넥터를 끼워 줘' --index 0 --world examples/autonomy/power.json
run_demo '양팔로 두 블록을 동시에 소켓에 끼워 줘' --index 62000
