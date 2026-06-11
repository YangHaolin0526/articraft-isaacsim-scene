#!/usr/bin/env bash
# Open the interactive scene in Isaac Sim.
#
# This script launches Isaac Sim (GUI or headless) with the pre-built
# interactive_scene.usd containing assembled textured assets.
#
# REQUIREMENTS:
#   - NVIDIA driver >= 550.90.07 (for RTX rendering)
#   - conda env 'isaacsim_render' with isaacsim 6.x installed
#   - USD stage built via: python build_interactive_scene.py
#
# Usage:
#   ./open_in_isaacsim.sh                  # GUI mode (default)
#   ./open_in_isaacsim.sh --headless       # Headless mode
#   ./open_in_isaacsim.sh --gpu 2          # Use specific GPU
#   ./open_in_isaacsim.sh --headless --gpu 0  # Headless on GPU 0
#
# FALLBACK (works on current server with driver 535):
#   CUDA_VISIBLE_DEVICES=2 /disk5/kmwu/blender-4.1.1-linux-x64/blender \
#       --python view_interactive_scene.py

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USD_FILE="${SCRIPT_DIR}/output/isaacsim/interactive_scene.usd"
CONDA_ENV="isaacsim_render"
MIN_DRIVER="550"

# Defaults
HEADLESS=false
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --headless)
            HEADLESS=true
            shift
            ;;
        --gpu)
            GPU_ID="$2"
            shift 2
            ;;
        --help|-h)
            head -20 "$0" | grep "^#" | sed 's/^# \?//'
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Check NVIDIA driver version
check_driver() {
    local driver_version
    driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [[ -z "$driver_version" ]]; then
        echo "[ERROR] nvidia-smi not found or no GPU detected."
        exit 1
    fi

    local major
    major=$(echo "$driver_version" | cut -d. -f1)
    echo "[INFO] NVIDIA driver: $driver_version"

    if [[ "$major" -lt "$MIN_DRIVER" ]]; then
        echo ""
        echo "================================================================"
        echo "  WARNING: Driver $driver_version is below the minimum ($MIN_DRIVER)"
        echo "  Isaac Sim 6.x RTX rendering requires driver >= 550.90.07"
        echo ""
        echo "  Current driver will NOT support RTX/PathTracing rendering."
        echo ""
        echo "  FALLBACK: Use Blender for interactive viewing:"
        echo "    CUDA_VISIBLE_DEVICES=$GPU_ID /disk5/kmwu/blender-4.1.1-linux-x64/blender \\"
        echo "        --python ${SCRIPT_DIR}/view_interactive_scene.py"
        echo "================================================================"
        echo ""
        read -rp "Continue anyway (USD stage will load but render may fail)? [y/N] " answer
        if [[ "${answer,,}" != "y" ]]; then
            exit 0
        fi
    fi
}

# Verify USD file exists
check_usd_file() {
    if [[ ! -f "$USD_FILE" ]]; then
        echo "[INFO] USD stage not found. Building it now..."
        conda run -n "$CONDA_ENV" python "${SCRIPT_DIR}/build_interactive_scene.py"
    fi

    if [[ ! -f "$USD_FILE" ]]; then
        echo "[ERROR] Failed to build USD stage at: $USD_FILE"
        exit 1
    fi
    echo "[INFO] USD stage: $USD_FILE"
}

# Launch Isaac Sim
launch() {
    export OMNI_KIT_ACCEPT_EULA=YES
    export CUDA_VISIBLE_DEVICES="$GPU_ID"

    echo "[INFO] GPU: $GPU_ID"
    echo "[INFO] Mode: $(if $HEADLESS; then echo headless; else echo GUI; fi)"
    echo ""

    if $HEADLESS; then
        conda run -n "$CONDA_ENV" python -c "
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'renderer': 'PathTracing', 'width': 1920, 'height': 1080})
import omni.usd
omni.usd.get_context().open_stage('${USD_FILE}')
for _ in range(60):
    app.update()
print('Scene loaded in headless mode. Use omni.replicator for captures.')
app.close()
"
    else
        # GUI mode — launch isaacsim with the stage
        conda run -n "$CONDA_ENV" python -c "
from isaacsim import SimulationApp
app = SimulationApp({'headless': False, 'renderer': 'PathTracing', 'width': 1920, 'height': 1080})
import omni.usd
omni.usd.get_context().open_stage('${USD_FILE}')
print('Scene loaded. Navigate with:')
print('  Right-click drag  → orbit')
print('  Middle-click drag → pan')
print('  Scroll            → zoom')
print('  F                 → focus selected')
while app.is_running():
    app.update()
app.close()
"
    fi
}

# Main
echo "============================================================"
echo "  Isaac Sim Interactive Scene Launcher"
echo "============================================================"
echo ""

check_driver
check_usd_file
launch
