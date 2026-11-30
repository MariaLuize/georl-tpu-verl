#!/usr/bin/env bash
# Start a 2-slice Ray cluster across two Cloud TPU VMs for GeoRL-TPU (VeRL GRPO).
# VeRL's TPU plugin requires separate (non-colocated) TPU slices for Trainer and Rollout,
# labeled `tpu-group-0` (trainer) and `tpu-group-1` (rollout).
#
# Usage:
#   On trainer VM (head node, slice 0):
#     ./scripts/start_ray_tpu.sh head [CHIPS_PER_HOST=1]
#
#   On rollout VM (worker node, slice 1):
#     ./scripts/start_ray_tpu.sh worker <TRAINER_INTERNAL_IP> [CHIPS_PER_HOST=1]
#
#   Check cluster status:
#     ./scripts/start_ray_tpu.sh status
#
#   Stop Ray on this VM:
#     ./scripts/start_ray_tpu.sh stop

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.venv/bin/activate"
fi

MODE="${1:-}"
RAY_PORT="${RAY_PORT:-6379}"

case "${MODE}" in
    head)
        CHIPS="${2:-1}"
        SLICE_LABEL="${SLICE_LABEL:-tpu-group-0}"
        INTERNAL_IP="$(hostname -I | awk '{print $1}')"
        echo "[GeoRL-TPU] Stopping any existing Ray daemon..."
        ray stop --force >/dev/null 2>&1 || true
        echo "[GeoRL-TPU] Starting Ray HEAD on ${INTERNAL_IP}:${RAY_PORT} (TPU=${CHIPS}, label=${SLICE_LABEL})..."
        ray start --head \
            --node-ip-address="${INTERNAL_IP}" \
            --port="${RAY_PORT}" \
            --dashboard-host=0.0.0.0 \
            --resources="{\"TPU\": ${CHIPS}, \"${SLICE_LABEL}\": 1}"
        echo ""
        echo "============================================================"
        echo " Ray HEAD ready!"
        echo " On your ROLLOUT TPU VM, run:"
        echo "   ./scripts/start_ray_tpu.sh worker ${INTERNAL_IP} ${CHIPS}"
        echo "============================================================"
        ;;
    worker)
        HEAD_IP="${2:-}"
        if [[ -z "${HEAD_IP}" ]]; then
            echo "ERROR: Missing <TRAINER_INTERNAL_IP>."
            echo "Usage: $0 worker <TRAINER_INTERNAL_IP> [CHIPS_PER_HOST=1]"
            exit 1
        fi
        CHIPS="${3:-1}"
        SLICE_LABEL="${SLICE_LABEL:-tpu-group-1}"
        INTERNAL_IP="$(hostname -I | awk '{print $1}')"
        echo "[GeoRL-TPU] Stopping any existing Ray daemon..."
        ray stop --force >/dev/null 2>&1 || true
        echo "[GeoRL-TPU] Joining Ray HEAD at ${HEAD_IP}:${RAY_PORT} from ${INTERNAL_IP} (TPU=${CHIPS}, label=${SLICE_LABEL})..."
        ray start \
            --address="${HEAD_IP}:${RAY_PORT}" \
            --node-ip-address="${INTERNAL_IP}" \
            --resources="{\"TPU\": ${CHIPS}, \"${SLICE_LABEL}\": 1}"
        echo "[GeoRL-TPU] Joined Ray cluster! Run 'ray status' on the head node to verify."
        ;;
    status)
        ray status
        ;;
    stop)
        ray stop --force
        ;;
    *)
        echo "Usage:"
        echo "  $0 head [CHIPS_PER_HOST=1]"
        echo "  $0 worker <TRAINER_INTERNAL_IP> [CHIPS_PER_HOST=1]"
        echo "  $0 status"
        echo "  $0 stop"
        exit 1
        ;;
esac
