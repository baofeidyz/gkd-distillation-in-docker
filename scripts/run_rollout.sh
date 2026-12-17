#!/usr/bin/env bash
set -e

docker rm -f qwen-gkd-rollout 2>/dev/null || true

docker run -d \
  --name qwen-gkd-rollout \
  --restart unless-stopped \
  --gpus '"device=0"' \
  --ipc=host \
  --network=host \
  --entrypoint swift \
  -v /models/qwen3.5-4b-hf-cache:/models/hf-cache:ro \
  ms-swift-rollout:4.6.0 \
  rollout \
  --model /models/qwen3.5-4b \
  --model_type qwen3_5 \
  --template qwen3_5 \
  --host 0.0.0.0 \
  --port 7200 \
  --infer_backend vllm \
  --enable_thinking false \
  --vllm_tensor_parallel_size 1 \
  --vllm_gpu_memory_utilization 0.2 \
  --vllm_max_model_len 4096 \
  --vllm_max_num_seqs 4 \
  --vllm_enforce_eager true \
  --vllm_enable_lora true \
  --vllm_max_lora_rank 32
