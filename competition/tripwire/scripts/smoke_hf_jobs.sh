#!/usr/bin/env bash
# Smoke test: 3 online-GRPO steps of Qwen3-4B on GSM8K, on Hugging Face Jobs.
# Halo's documented two-job recipe (human-docs/huggingface-jobs.md): a vLLM rollout
# server job and a trainer job in one network group.
# Needs: `hf auth login` done, HF Jobs credits, HF_USER set in .env.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
: "${HF_USER:?set HF_USER in .env}"

HALO_VER=1.3.0
GROUP=tripwire-smoke-$(date +%s)
MODEL=Qwen/Qwen3-4B-Instruct-2507

echo "== starting vLLM rollout server (network group $GROUP)"
hf jobs run --detach \
  --name tripwire-vllm \
  --flavor h200 \
  --timeout 1h \
  --network-group "$GROUP" \
  --network-alias vllm \
  -e VLLM_SERVER_DEV_MODE=1 \
  --secrets HF_TOKEN \
  "public.ecr.aws/whitecircle/halo:vllm-0.32.0-${HALO_VER}" -- \
  vllm serve "$MODEL" \
    --port 8000 \
    --dtype auto \
    --weight-transfer-config '{"backend":"nccl"}' \
    --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs \
    --enable-prefix-caching

echo "== starting trainer"
hf jobs run --detach \
  --name tripwire-trainer \
  --flavor h200 \
  --timeout 1h \
  --network-group "$GROUP" \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "public.ecr.aws/whitecircle/halo:hopper-${HALO_VER}" -- \
  bash -lc "uvx whitehalo==${HALO_VER} launch grpo/online \
    examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml --nproc 1 -- \
    --vllm_server_host=\"\${HF_NETWORK_GROUP_PREFIX}vllm\" \
    --vllm_server_port=8000 \
    --output_dir=/tmp/smoke"

echo "== both jobs submitted. Watch them with:  hf jobs ps   and   hf jobs logs <job-id>"
echo "== when the trainer finishes, cancel the server:  hf jobs cancel <vllm-job-id>"
