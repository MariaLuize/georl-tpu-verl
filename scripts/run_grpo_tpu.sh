#!/usr/bin/env bash
# Launch GeoRL-TPU GRPO post-training on Cloud TPUs via VeRL
# Wraps VeRL's TPU GRPO stack (TorchTitan trainer + vLLM-TorchTPU rollout sampler)
#
# Usage:
#   ./scripts/run_grpo_tpu.sh                      # Launch training with defaults
#   DRY_RUN=1 ./scripts/run_grpo_tpu.sh            # Print resolved VeRL command without executing
#   MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct TPU_CHIPS=8 ./scripts/run_grpo_tpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_FILE="${CONFIG_FILE:-${REPO_ROOT}/configs/grpo_geospatial_tpu.yaml}"

# Prefer project venv if present, else fallback to active python3
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

# Configurable hyperparameters (override via env vars)
# Note: torchtitan_tpu supports Qwen3 flavors: 0.6B, 1.7B, 4B, 8B, 14B, 32B
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-1.7B}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_1_7b_grpo_geospatial}"
TRAIN_FILE="${TRAIN_FILE:-${REPO_ROOT}/data/train.parquet}"
VAL_FILE="${VAL_FILE:-${REPO_ROOT}/data/val.parquet}"
REWARD_PATH="${REWARD_PATH:-${REPO_ROOT}/src/reward_geo.py}"
REWARD_NAME="${REWARD_NAME:-compute_score}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/checkpoints/${EXPERIMENT_NAME}}"

TPU_CHIPS="${TPU_CHIPS:-4}"
NNODES="${NNODES:-1}"
GROUP_SIZE="${GROUP_SIZE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
LR="${LR:-1e-6}"
KL_COEF="${KL_COEF:-0.001}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-15}"
SAVE_FREQ="${SAVE_FREQ:-5}"
TEST_FREQ="${TEST_FREQ:-5}"
DRY_RUN="${DRY_RUN:-0}"

# Ensure geospatial reward sandbox uses deterministic single-threaded BLAS & offline PROJ
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
export VERL_PLATFORM="${VERL_PLATFORM:-tpu}"
export PJRT_DEVICE="${PJRT_DEVICE:-TPU}"
export VERL_USE_EXTERNAL_MODULES="${VERL_USE_EXTERNAL_MODULES:-verl_hardware_plugin}"
export VERL_LOGGING_LEVEL="${VERL_LOGGING_LEVEL:-INFO}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PROJ_NETWORK=OFF
if [[ -n "${PROJ_LIB:-}" && ! -d "${PROJ_LIB}" ]]; then
    unset PROJ_LIB
fi
if [[ -n "${PROJ_DATA:-}" && ! -d "${PROJ_DATA}" ]]; then
    unset PROJ_DATA
fi

# Auto-generate train/val Parquet files if missing
if [[ ! -f "${TRAIN_FILE}" || ! -f "${VAL_FILE}" ]]; then
    echo "[GeoRL-TPU] Generating verifiable geospatial train/val datasets..."
    "${PYTHON_BIN}" "${REPO_ROOT}/data/generate_dataset.py" --out-dir "${REPO_ROOT}/data"
fi

# Build VeRL TPU GRPO invocation (compatible with VeRL examples/tpu/grpo & verl.trainer.main_ppo)
CMD=(
    "${PYTHON_BIN}" -m verl.trainer.main_ppo
    "model_engine=torchtitan"
    "algorithm.adv_estimator=grpo"
    "algorithm.use_kl_in_reward=False"
    "data.train_files=${TRAIN_FILE}"
    "data.val_files=${VAL_FILE}"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.max_prompt_length=512"
    "data.max_response_length=1024"
    "data.filter_overlong_prompts=True"
    "data.truncation=error"
    "actor_rollout_ref.model.path=${MODEL_PATH}"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.model.enable_gradient_checkpointing=True"
    "actor_rollout_ref.actor.strategy=torchtitan"
    "actor_rollout_ref.actor.optim.lr=${LR}"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BATCH_SIZE}"
    "actor_rollout_ref.actor.use_kl_loss=True"
    "actor_rollout_ref.actor.kl_loss_coef=${KL_COEF}"
    "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
    "actor_rollout_ref.actor.torchtitan.data_parallel_shard_size=${TPU_CHIPS}"
    "actor_rollout_ref.actor.torchtitan.tensor_parallel_size=1"
    "actor_rollout_ref.hybrid_engine=False"
    "actor_rollout_ref.rollout.name=vllm"
    "actor_rollout_ref.rollout.checkpoint_engine.backend=${WEIGHT_SYNC_BACKEND:-ray-plasma-store}"
    "actor_rollout_ref.rollout.n=${GROUP_SIZE}"
    "actor_rollout_ref.rollout.temperature=0.8"
    "actor_rollout_ref.rollout.top_p=0.95"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=1"
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.65"
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8"
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8"
    "reward_model.enable=False"
    "custom_reward_function.path=${REWARD_PATH}"
    "custom_reward_function.name=${REWARD_NAME}"
    "trainer.device=tpu"
    "trainer.project_name=georl-tpu-verl"
    "trainer.experiment_name=${EXPERIMENT_NAME}"
    "trainer.logger=[console,wandb]"
    "trainer.nnodes=${NNODES}"
    "trainer.n_gpus_per_node=${TPU_CHIPS}"
    "trainer.total_epochs=${TOTAL_EPOCHS}"
    "trainer.save_freq=${SAVE_FREQ}"
    "trainer.test_freq=${TEST_FREQ}"
    "trainer.val_before_train=True"
    "trainer.default_local_dir=${OUTPUT_DIR}"
    "$@"
)

echo "============================================================"
echo " GeoRL-TPU GRPO Launch"
echo "   Config ref  : ${CONFIG_FILE}"
echo "   Model       : ${MODEL_PATH}"
echo "   Train / Val : ${TRAIN_FILE} | ${VAL_FILE}"
echo "   Reward      : ${REWARD_PATH}:${REWARD_NAME}"
echo "   Topology    : nnodes=${NNODES}, chips/node=${TPU_CHIPS}, G=${GROUP_SIZE}"
echo "   Output dir  : ${OUTPUT_DIR}"
echo "============================================================"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN=1] Resolved command:"
    printf '  %q \\\n' "${CMD[@]}"
    exit 0
fi

mkdir -p "${OUTPUT_DIR}"
exec "${CMD[@]}"
