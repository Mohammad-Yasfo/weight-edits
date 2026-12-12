#!/usr/bin/env bash
# A short GPU check before the real run: setup, split, damage, small vLLM passes, reads, sandbox.
# No Bedrock calls. About an hour on a g6.2xlarge.
set -euo pipefail
cd ~/weight-edits

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv sync --extra gpu
uv run python -c "import torch, vllm, transformers; print(torch.__version__, vllm.__version__, transformers.__version__, torch.cuda.is_available())"
uv run hf download Qwen/Qwen3.5-2B --local-dir models/qwen3.5-2b

uv run weight-edits split --out data/split.json
uv run weight-edits corrupt --model-dir models/qwen3.5-2b --out models/qwen3.5-2b-damaged

# Small censuses through the full vLLM path: base and damaged, 32 problems, 4,096 tokens.
uv run weight-edits census --weights models/qwen3.5-2b --work work/smoke-base --n 32 --max-tokens 4096
uv run weight-edits census --weights models/qwen3.5-2b-damaged --work work/smoke-damaged --n 32 --max-tokens 4096

uv run python infra/smoke.py
