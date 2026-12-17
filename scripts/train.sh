#!/usr/bin/env bash

# Do not run this file with `sh train.sh`: it intentionally uses Bash features.
if [ -z "${BASH_VERSION:-}" ]; then
  printf 'ERROR: this script requires Bash; run: bash train.sh\n' >&2
  exit 1
fi
set -Eeuo pipefail

# Qwen3.5-27B-FP8 teacher (swift deploy API on :7100)
# -> Qwen3.5-4B student (swift rollout on :7200)
# One-epoch Online GKD + LoRA training run for ms-swift 4.6.0.

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
note() { printf '[train.sh] %s\n' "$*" >&2; }

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
else
  die "python3/python was not found in the current environment or container"
fi
command -v swift >/dev/null 2>&1 || die "swift was not found in the current environment or container"
command -v curl >/dev/null 2>&1 || die "curl is required"
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is required"

SWIFT_VERSION="$("$PYTHON_BIN" -c 'import importlib.metadata as m; print(m.version("ms-swift"))' 2>/dev/null || true)"
[[ "$SWIFT_VERSION" == "4.6.0" ]] || die "ms-swift 4.6.0 is required; detected '${SWIFT_VERSION:-unknown}'"
VLLM_VERSION="$("$PYTHON_BIN" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null || true)"
[[ -n "$VLLM_VERSION" ]] || die "vLLM is required by the ms-swift external-rollout client but is not installed in this environment"
"$PYTHON_BIN" -c 'import vllm' >/dev/null 2>&1 || die "the installed vLLM package cannot be imported in this environment"

MODEL="${MODEL:-/models/qwen3.5-4b}"
TRAIN_DATA="${TRAIN_DATA:-}"
VAL_DATA="${VAL_DATA:-}"
TEACHER_URL="${TEACHER_URL:-http://127.0.0.1:7100}"
ROLLOUT_HOST="${ROLLOUT_HOST:-127.0.0.1}"
ROLLOUT_PORT="${ROLLOUT_PORT:-7200}"
GPU_IDS="${GPU_IDS:-0,1}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/qwen35-4b-gkd-1epoch}"
MIN_FREE_MIB="${MIN_FREE_MIB:-18000}"

[[ -n "$TRAIN_DATA" ]] || die "set TRAIN_DATA to the local JSON/JSONL dataset path"
[[ -n "$VAL_DATA" ]] || die "set VAL_DATA to the validation JSON/JSONL dataset path"
[[ -f "$MODEL/config.json" ]] || die "student model config not found: $MODEL/config.json"
[[ -e "$TRAIN_DATA" ]] || die "training dataset not found: $TRAIN_DATA"
[[ -e "$VAL_DATA" ]] || die "validation dataset not found: $VAL_DATA"
[[ "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)?$ ]] || die "GPU_IDS must contain one or two physical GPU indexes, for example 0 or 0,1"
[[ "$MIN_FREE_MIB" =~ ^[0-9]+$ ]] || die "MIN_FREE_MIB must be an integer"

# Confirm the installed entry point can construct its 4.6.0 argument parser.
# Do not grep individual flags here: `swift rlhf --help` only prints a subset of
# inherited arguments in some 4.6.0 installations,
# even though those options are accepted by the actual parser.
swift rlhf --help >/dev/null 2>&1 || die "'swift rlhf --help' failed in the active environment"

TEACHER_MODELS="$(curl --connect-timeout 3 --max-time 10 -fsS "$TEACHER_URL/v1/models")" \
  || die "teacher is not healthy at $TEACHER_URL/v1/models"
"$PYTHON_BIN" -c 'import json,sys; d=json.load(sys.stdin); assert d.get("data"), "empty model list"' \
  <<<"$TEACHER_MODELS" || die "teacher /v1/models response is invalid or empty"
TEACHER_PATHS="$(curl --connect-timeout 3 --max-time 10 -fsS "$TEACHER_URL/openapi.json")" \
  || die "teacher OpenAPI document is unavailable at $TEACHER_URL/openapi.json"
"$PYTHON_BIN" -c 'import json,sys; p=json.load(sys.stdin).get("paths", {}); assert "/infer" in p or "/infer/" in p, "missing /infer endpoint"' \
  <<<"$TEACHER_PATHS" || die "teacher is not a compatible swift deploy service: /infer endpoint missing"

ROLLOUT_HEALTH="$(curl --connect-timeout 3 --max-time 10 -fsS "http://$ROLLOUT_HOST:$ROLLOUT_PORT/health")" \
  || die "student rollout is not healthy at http://$ROLLOUT_HOST:$ROLLOUT_PORT/health"
"$PYTHON_BIN" -c 'import json,sys; assert json.load(sys.stdin).get("status") == "ok"' \
  <<<"$ROLLOUT_HEALTH" || die "student rollout health response is not {\"status\":\"ok\"}"

IFS=',' read -r -a SELECTED_GPUS <<<"$GPU_IDS"
if (( ${#SELECTED_GPUS[@]} == 2 )) && [[ "${SELECTED_GPUS[0]}" == "${SELECTED_GPUS[1]}" ]]; then
  die "GPU_IDS contains the same physical GPU twice: $GPU_IDS"
fi
declare -a LOW_GPUS=()
for gpu in "${SELECTED_GPUS[@]}"; do
  FREE_MIB="$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d '[:space:]')"
  [[ "$FREE_MIB" =~ ^[0-9]+$ ]] || die "cannot read free memory for physical GPU $gpu"
  note "physical GPU $gpu: ${FREE_MIB} MiB free"
  (( FREE_MIB >= MIN_FREE_MIB )) || LOW_GPUS+=("$gpu:${FREE_MIB}MiB")
done
if (( ${#LOW_GPUS[@]} )); then
  if [[ "${ACK_LOW_VRAM:-0}" != "1" ]]; then
    die "free VRAM below ${MIN_FREE_MIB} MiB on ${LOW_GPUS[*]}. Do not stop unknown jobs. Free memory, choose other GPUs, or explicitly retry with ACK_LOW_VRAM=1"
  fi
  note "WARNING: continuing with low VRAM because ACK_LOW_VRAM=1 (${LOW_GPUS[*]})"
fi

mkdir -p "$OUTPUT_DIR"
# In the Docker external-rollout path, the container may intentionally expose
# both the Trainer GPU and Rollout peer GPUs so NCCL P2P can resolve peer device
# ordinals. The Trainer still uses local device 0 because NPROC_PER_NODE=1.
if [[ "${PRESERVE_CONTAINER_GPU_VISIBILITY:-0}" != "1" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU_IDS"
else
  [[ -n "${CONTAINER_CUDA_VISIBLE_DEVICES:-}" ]] \
    || die "CONTAINER_CUDA_VISIBLE_DEVICES is required when preserving peer GPU visibility"
  export CUDA_VISIBLE_DEVICES="$CONTAINER_CUDA_VISIBLE_DEVICES"
  note "cross-container CUDA order=$CUDA_VISIBLE_DEVICES; Trainer uses cuda:0"
fi
export NPROC_PER_NODE="${#SELECTED_GPUS[@]}"
export MASTER_PORT="${MASTER_PORT:-29501}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

note "python=$PYTHON_BIN; ms-swift=$SWIFT_VERSION; vLLM=$VLLM_VERSION; GPUs=$GPU_IDS; output=$OUTPUT_DIR"
note "Teacher must have been started with max_logprobs >= 64. Starting one-epoch training run."

exec swift rlhf \
  --rlhf_type gkd \
  --model "$MODEL" \
  --model_type qwen3_5 \
  --template qwen3_5 \
  --enable_thinking false \
  --teacher_model_server "$TEACHER_URL" \
  --gkd_logits_topk 64 \
  --lmbda 1.0 \
  --beta 0.5 \
  --temperature 1.0 \
  --tuner_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --use_vllm true \
  --vllm_mode server \
  --vllm_server_host "$ROLLOUT_HOST" \
  --vllm_server_port "$ROLLOUT_PORT" \
  --vllm_server_timeout 600 \
  --dataset "$TRAIN_DATA" \
  --val_dataset "$VAL_DATA" \
  --torch_dtype bfloat16 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --gradient_checkpointing true \
  --learning_rate 2e-5 \
  --max_length 1280 \
  --max_completion_length 256 \
  --num_train_epochs 1 \
  --logging_steps 10 \
  --eval_strategy epoch \
  --save_strategy steps \
  --save_steps 500 \
  --save_total_limit 2 \
  --save_only_model false \
  --attn_impl sdpa \
  --report_to tensorboard \
  --output_dir "$OUTPUT_DIR"

