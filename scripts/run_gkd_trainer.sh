#!/usr/bin/env bash
set -Eeuo pipefail

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
note() { printf '[run_gkd_trainer] %s\n' "$*" >&2; }

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TRAINER_IMAGE="${TRAINER_IMAGE:-ms-swift-gkd-trainer:4.6.0-vllm0.24.0}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen-gkd-trainer}"
TRAINER_GPU="${TRAINER_GPU:-0}"
ROLLOUT_CONTAINER="${ROLLOUT_CONTAINER:-qwen-gkd-rollout}"
GKD_ROOT="${GKD_ROOT:-/data/gkd}"
STUDENT_MODEL_HOST="${STUDENT_MODEL_HOST:-/models/qwen3.5-4b}"
TRAIN_FILE="${TRAIN_FILE:-$GKD_ROOT/dataset/train.jsonl}"
VAL_FILE="${VAL_FILE:-$GKD_ROOT/dataset/validation.jsonl}"
HOST_OUTPUT_ROOT="${HOST_OUTPUT_ROOT:-$GKD_ROOT/output}"
HOST_LOG="${HOST_LOG:-$GKD_ROOT/train_gkd.log}"
MIN_FREE_MIB="${MIN_FREE_MIB:-18000}"
TEACHER_URL="${TEACHER_URL:-http://127.0.0.1:7100}"
ROLLOUT_PORT="${ROLLOUT_PORT:-7200}"

command -v docker >/dev/null 2>&1 || die "docker is not installed"
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is not installed"
command -v curl >/dev/null 2>&1 || die "curl is not installed"
[[ "$TRAINER_GPU" =~ ^[0-9]+$ ]] || die "TRAINER_GPU must be one physical GPU index"
[[ -f "$STUDENT_MODEL_HOST/config.json" ]] || die "student model not found: $STUDENT_MODEL_HOST/config.json"
[[ -f "$TRAIN_FILE" ]] || die "training file not found: $TRAIN_FILE"
[[ -f "$VAL_FILE" ]] || die "validation file not found: $VAL_FILE"

# Mount the complete HF repository so snapshot symlinks into ../../blobs work.
MODEL_MOUNT_SOURCE="$STUDENT_MODEL_HOST"
MODEL_MOUNT_TARGET="/models/student"
MODEL_CONTAINER_PATH="$MODEL_MOUNT_TARGET"
SNAPSHOTS_DIR="$(dirname -- "$STUDENT_MODEL_HOST")"
MODEL_REPO_HOST="$(dirname -- "$SNAPSHOTS_DIR")"
if [[ "$(basename -- "$SNAPSHOTS_DIR")" == "snapshots" && -d "$MODEL_REPO_HOST/blobs" ]]; then
  SNAPSHOT_NAME="$(basename -- "$STUDENT_MODEL_HOST")"
  MODEL_MOUNT_SOURCE="$MODEL_REPO_HOST"
  MODEL_MOUNT_TARGET="/models/student-repo"
  MODEL_CONTAINER_PATH="$MODEL_MOUNT_TARGET/snapshots/$SNAPSHOT_NAME"
fi

docker image inspect "$TRAINER_IMAGE" >/dev/null 2>&1 \
  || die "trainer image not found: $TRAINER_IMAGE; run build_gkd_image.sh first"
docker inspect "$ROLLOUT_CONTAINER" >/dev/null 2>&1 \
  || die "rollout container not found: $ROLLOUT_CONTAINER"
[[ "$(docker inspect -f '{{.State.Running}}' "$ROLLOUT_CONTAINER")" == "true" ]] \
  || die "rollout container is not running: $ROLLOUT_CONTAINER"
if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  die "a container named $CONTAINER_NAME already exists; inspect or remove it before retrying"
fi

# External vLLM weight synchronization uses NCCL. Both ranks need compatible IPC.
ROLLOUT_IPC_MODE="$(docker inspect -f '{{.HostConfig.IpcMode}}' "$ROLLOUT_CONTAINER")"
case "$ROLLOUT_IPC_MODE" in
  host) TRAINER_IPC_MODE="host" ;;
  shareable) TRAINER_IPC_MODE="container:$ROLLOUT_CONTAINER" ;;
  container:*) TRAINER_IPC_MODE="$ROLLOUT_IPC_MODE" ;;
  private|"")
    die "$ROLLOUT_CONTAINER uses private IPC. Recreate it with --ipc host (recommended) or --ipc shareable before external NCCL weight sync"
    ;;
  *) die "unsupported Rollout IPC mode: $ROLLOUT_IPC_MODE" ;;
esac

curl --connect-timeout 3 --max-time 10 -fsS "$TEACHER_URL/v1/models" >/dev/null \
  || die "teacher is unavailable: $TEACHER_URL/v1/models"
curl --connect-timeout 3 --max-time 10 -fsS "http://127.0.0.1:$ROLLOUT_PORT/health" >/dev/null \
  || die "rollout is unavailable: http://127.0.0.1:$ROLLOUT_PORT/health"

TRAINER_UUID="$(nvidia-smi -i "$TRAINER_GPU" --query-gpu=uuid --format=csv,noheader | head -n1 | tr -d '[:space:]')"
[[ -n "$TRAINER_UUID" ]] || die "cannot resolve physical GPU $TRAINER_GPU"

# Compare actual container PIDs against nvidia-smi compute PIDs, not visibility.
ROLLOUT_PIDS=" $(docker top "$ROLLOUT_CONTAINER" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ') "
declare -a ROLLOUT_ACTIVE_UUIDS=()
while IFS=',' read -r app_pid app_uuid; do
  app_pid="$(tr -d '[:space:]' <<<"$app_pid")"
  app_uuid="$(tr -d '[:space:]' <<<"$app_uuid")"
  [[ -n "$app_pid" && -n "$app_uuid" ]] || continue
  [[ "$ROLLOUT_PIDS" == *" $app_pid "* ]] && ROLLOUT_ACTIVE_UUIDS+=("$app_uuid")
done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader,nounits 2>/dev/null || true)

if printf '%s\n' "${ROLLOUT_ACTIVE_UUIDS[@]:-}" | grep -Fxq "$TRAINER_UUID"; then
  die "physical GPU $TRAINER_GPU ($TRAINER_UUID) is actively used by $ROLLOUT_CONTAINER; choose another Trainer GPU"
fi
if (( ${#ROLLOUT_ACTIVE_UUIDS[@]} )); then
  note "rollout active GPU UUIDs: ${ROLLOUT_ACTIVE_UUIDS[*]}"
else
  note "WARNING: no active rollout GPU process was resolved; relying on free VRAM"
fi

FREE_MIB="$(nvidia-smi -i "$TRAINER_GPU" --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d '[:space:]')"
[[ "$FREE_MIB" =~ ^[0-9]+$ ]] || die "cannot read free VRAM for GPU $TRAINER_GPU"
if (( FREE_MIB < MIN_FREE_MIB )) && [[ "${ACK_LOW_VRAM:-0}" != "1" ]]; then
  die "GPU $TRAINER_GPU has ${FREE_MIB} MiB free, below ${MIN_FREE_MIB} MiB; free memory or explicitly set ACK_LOW_VRAM=1"
fi

mkdir -p "$HOST_OUTPUT_ROOT"
note "image=$TRAINER_IMAGE; physical GPU=$TRAINER_GPU; free=${FREE_MIB}MiB"
note "rollout IPC=$ROLLOUT_IPC_MODE; trainer IPC=$TRAINER_IPC_MODE"
note "Trainer container is restricted to physical GPU $TRAINER_GPU"
note "model=$STUDENT_MODEL_HOST -> $MODEL_CONTAINER_PATH"
note "model mount=$MODEL_MOUNT_SOURCE -> $MODEL_MOUNT_TARGET"
note "train dataset=$TRAIN_FILE"
note "validation dataset=$VAL_FILE"
note "output=$HOST_OUTPUT_ROOT; log=$HOST_LOG"

CONTAINER_ID="$(docker run -d \
  --name "$CONTAINER_NAME" \
  --network host \
  --ipc "$TRAINER_IPC_MODE" \
  --gpus "device=$TRAINER_GPU" \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --env MODEL="$MODEL_CONTAINER_PATH" \
  --env TRAIN_DATA=/data/train.jsonl \
  --env VAL_DATA=/data/validation.jsonl \
  --env OUTPUT_DIR=/output/qwen35-4b-gkd-1epoch \
  --env GPU_IDS=0 \
  --env MIN_FREE_MIB="$MIN_FREE_MIB" \
  --env ACK_LOW_VRAM="${ACK_LOW_VRAM:-0}" \
  --env TEACHER_URL="$TEACHER_URL" \
  --env ROLLOUT_HOST=127.0.0.1 \
  --env ROLLOUT_PORT="$ROLLOUT_PORT" \
  --env NCCL_DEBUG="${NCCL_DEBUG:-INFO}" \
  --env NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,P2P,SHM,NET}" \
  --env NCCL_P2P_DISABLE=1 \
  --env NCCL_SHM_DISABLE=1 \
  --env NCCL_CUMEM_ENABLE=0 \
  --env NCCL_IB_DISABLE=1 \
  --env NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}" \
  --volume "$MODEL_MOUNT_SOURCE:$MODEL_MOUNT_TARGET:ro" \
  --volume "$TRAIN_FILE:/data/train.jsonl:ro" \
  --volume "$VAL_FILE:/data/validation.jsonl:ro" \
  --volume "$HOST_OUTPUT_ROOT:/output" \
  "$TRAINER_IMAGE")"

note "Trainer started in background"
note "container=$CONTAINER_NAME"
note "container_id=$CONTAINER_ID"
note "follow logs: docker logs -f $CONTAINER_NAME"
