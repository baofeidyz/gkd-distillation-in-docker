#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_IMAGE="${BASE_IMAGE:-ms-swift-rollout:4.6.0}"
TRAINER_IMAGE="${TRAINER_IMAGE:-ms-swift-gkd-trainer:4.6.0-vllm0.24.0}"

command -v docker >/dev/null 2>&1 || { echo "ERROR: docker is not installed" >&2; exit 1; }
docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || {
  echo "ERROR: local base image not found: $BASE_IMAGE" >&2
  exit 1
}

echo "Building $TRAINER_IMAGE from $BASE_IMAGE"
docker build \
  --pull=false \
  --build-arg "BASE_IMAGE=$BASE_IMAGE" \
  --tag "$TRAINER_IMAGE" \
  --file "$SCRIPT_DIR/Dockerfile.gkd" \
  "$SCRIPT_DIR"

docker run --rm \
  --entrypoint /usr/bin/python3 \
  "$TRAINER_IMAGE" \
  -c 'import importlib.metadata as m, torch, vllm; print("torch=", torch.__version__); print("torch_cuda=", torch.version.cuda); print("vllm=", vllm.__version__); print("ms-swift=", m.version("ms-swift"))'

echo "Built and verified: $TRAINER_IMAGE"
