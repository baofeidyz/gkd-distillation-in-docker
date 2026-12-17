#!/usr/bin/env bash
set -Eeuo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-qwen-gkd-teacher}"
IMAGE="${IMAGE:-ms-swift-rollout:4.6.0}"
GPU="${TEACHER_GPU:-3}"
PORT="${TEACHER_PORT:-7100}"

MODEL_HOST="${TEACHER_MODEL:-/models/qwen3.5-27b-fp8}"
MODEL_CONTAINER="/models/teacher"

BACKUP_NAME="${CONTAINER_NAME}-backup-$(date +%Y%m%d-%H%M%S)"

log() {
  printf '[run_teacher_docker] %s\n' "$*"
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

command -v docker >/dev/null 2>&1 ||
  die "docker not found"

[[ -d "$MODEL_HOST" ]] ||
  die "Teacher model directory not found: $MODEL_HOST"

[[ -f "$MODEL_HOST/config.json" ]] ||
  die "Teacher config.json not found: $MODEL_HOST/config.json"

docker image inspect "$IMAGE" >/dev/null 2>&1 ||
  die "Docker image not found: $IMAGE"

if docker ps -a \
    --format '{{.Names}}' \
    | grep -Fxq "$CONTAINER_NAME"; then
  log "retaining old container as $BACKUP_NAME"

  docker stop "$CONTAINER_NAME" >/dev/null 2>&1 || true
  docker rename "$CONTAINER_NAME" "$BACKUP_NAME"
fi

log "image=$IMAGE"
log "GPU=$GPU; port=$PORT"
log "model=$MODEL_HOST -> $MODEL_CONTAINER"

if ! docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus "device=${GPU}" \
  --ipc=host \
  --network=host \
  -e NCCL_P2P_DISABLE=1 \
  -e NCCL_SHM_DISABLE=1 \
  -e NCCL_CUMEM_ENABLE=0 \
  -e NCCL_IB_DISABLE=1 \
  -e NCCL_SOCKET_IFNAME=eth0 \
  -v "$MODEL_HOST:$MODEL_CONTAINER:ro" \
  --entrypoint /bin/bash \
  "$IMAGE" \
  -lc "
    exec swift deploy \
      --model '$MODEL_CONTAINER' \
      --model_type qwen3_5 \
      --template qwen3_5 \
      --infer_backend vllm \
      --served_model_name Qwen3.5-27B-FP8 \
      --host 0.0.0.0 \
      --port '$PORT' \
      --max_logprobs 64 \
      --max_length 4096 \
      --vllm_max_model_len 4096 \
      --vllm_tensor_parallel_size 1 \
      --vllm_gpu_memory_utilization 0.5 \
      --vllm_max_num_seqs 4 \
      --vllm_enforce_eager true
  "; then
  die "failed to create Teacher container"
fi

log "waiting for Teacher service..."

READY=0

for attempt in $(seq 1 120); do
  if ! docker ps \
      --format '{{.Names}}' \
      | grep -Fxq "$CONTAINER_NAME"; then
    log "new Teacher container exited"
    break
  fi

  if curl -fsS \
      --max-time 3 \
      "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi

  if (( attempt % 10 == 0 )); then
    log "still loading: attempt=$attempt/120"
    docker logs --tail 10 "$CONTAINER_NAME" 2>&1 || true
  fi

  sleep 5
done

if [[ "$READY" != "1" ]]; then
  log "new Teacher failed; recent logs:"
  docker logs --tail 200 "$CONTAINER_NAME" 2>&1 || true

  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

  if docker ps -a \
      --format '{{.Names}}' \
      | grep -Fxq "$BACKUP_NAME"; then
    log "restoring old Teacher: $BACKUP_NAME"
    docker rename "$BACKUP_NAME" "$CONTAINER_NAME"
    docker start "$CONTAINER_NAME" >/dev/null
  fi

  die "new Teacher did not become healthy; old Teacher restored"
fi

log "Teacher health check passed"

OPENAPI_PATHS="$(
  curl -fsS "http://127.0.0.1:${PORT}/openapi.json" |
    jq -r '.paths | keys[]'
)"

if ! printf '%s\n' "$OPENAPI_PATHS" |
    grep -Eq '^/infer/?$'; then
  log "available API paths:"
  printf '%s\n' "$OPENAPI_PATHS" | sort

  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

  if docker ps -a \
      --format '{{.Names}}' \
      | grep -Fxq "$BACKUP_NAME"; then
    log "required /infer endpoint missing; restoring old Teacher"
    docker rename "$BACKUP_NAME" "$CONTAINER_NAME"
    docker start "$CONTAINER_NAME" >/dev/null
  fi

  die "swift deploy started without the required /infer endpoint"
fi

log "Teacher is ready and exposes /infer"
log "URL=http://127.0.0.1:${PORT}"
log "backup container retained as: $BACKUP_NAME"
