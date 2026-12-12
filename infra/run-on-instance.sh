#!/usr/bin/env bash
# The full run, in order, on the GPU instance (over SSH; see launch.sh's output).
# Start it detached:  nohup bash weight-edits/infra/run-on-instance.sh > run.log 2>&1 < /dev/null &
# It writes ~/run.status when it ends, with the exit code and the last step, so a watcher can wait
# for that file instead of looking for processes.
# Each step writes its results under work/ so a later step can be re-run alone.
set -euo pipefail
cd ~/weight-edits
rm -f ~/run.status
STEP=start
trap 'echo "exit=$? step=$STEP $(date -u +%FT%TZ)" > ~/run.status' EXIT
step() { STEP=$1; echo; echo "=== $STEP $(date -u +%FT%TZ)"; }

step setup
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv sync --extra gpu
[ -f models/qwen3.5-2b/config.json ] || uv run hf download Qwen/Qwen3.5-2B --local-dir models/qwen3.5-2b

EDITOR=${EDITOR_MODEL:-deepseek.v3.2}

# 1. Freeze the split before anything else, and keep the manifest with the code.
step split
[ -f data/split.json ] || uv run weight-edits split --out data/split.json

# 2. Damage layer 11's down_proj (rows 1724-1731, 200 sigma), as the paper did for 2B.
step corrupt
[ -f models/qwen3.5-2b-damaged/config.json ] || \
  uv run weight-edits corrupt --model-dir models/qwen3.5-2b --out models/qwen3.5-2b-damaged

# 3. A few minutes of the whole loop (Bedrock, sandbox, one forward pass) before the long sessions.
step check
rm -rf work/check
uv run weight-edits session --weights models/qwen3.5-2b-damaged --work work/check \
  --task repair --protocol 1 --hours 0.15 --turns 8 --passes 1 --runs 10 \
  --census-n 8 --census-tokens 1024 --editor-model "$EDITOR"

# 4. Repair experiment.
step repair-session
uv run weight-edits session --weights models/qwen3.5-2b-damaged --work work/repair-1 \
  --task repair --protocol 1 --hours 2.5 --census-n 64 --editor-model "$EDITOR"
step repair-heldout
if [ -d work/repair-1/candidates/main ]; then
  uv run weight-edits heldout --base models/qwen3.5-2b-damaged --edits work/repair-1/candidates \
    --out work/repair-1/heldout --samples 4
fi

# 5. Improvement, protocol 2 (reserved check, then SUBMIT or WITHDRAW).
step improve-session
uv run weight-edits session --weights models/qwen3.5-2b --work work/improve-1 \
  --task improve --protocol 2 --hours 3.0 --editor-model "$EDITOR"
step improve-heldout
if [ -d work/improve-1/candidates/main ]; then
  uv run weight-edits heldout --base models/qwen3.5-2b --edits work/improve-1/candidates \
    --out work/improve-1/heldout --samples 8
fi
step done
