#!/usr/bin/env bash
# Second improvement session. The first one ended at minute 14 because the loop took a tool call
# written as text for a decision to stop (fixed in editor.py). Same settings as the first; the
# held-out test uses 4 answers per problem, like the repair test.
# Writes ~/rerun.status when it ends, then powers the instance off an hour later.
set -euo pipefail
cd ~/weight-edits
rm -f ~/rerun.status
STEP=start
trap 'echo "exit=$? step=$STEP $(date -u +%FT%TZ)" > ~/rerun.status; sudo shutdown -h +60' EXIT
step() { STEP=$1; echo; echo "=== $STEP $(date -u +%FT%TZ)"; }
source ~/.local/bin/env
EDITOR=${EDITOR_MODEL:-deepseek.v3.2}
OLD=~/archive

step prepare
# Earlier outputs hold held-out and reserved answers, so move them away from the session's folder.
mkdir -p "$OLD"
for d in repair-1 improve-1 posthoc; do [ ! -d work/$d ] || mv work/$d "$OLD/$d"; done
[ ! -e work/improve-2 ] || { echo "work/improve-2 already exists"; exit 1; }
mkdir -p work/improve-2
# Reuse the undamaged model's seeded answers to practice problems (the census). Practice only.
uv run python - "$OLD/improve-1/gen_cache.jsonl" work/improve-2/gen_cache.jsonl <<'PY'
import json, sys
practice = {p["id"] for p in json.load(open("data/split.json", encoding="utf-8"))["practice"]}
kept = 0
with open(sys.argv[2], "w", encoding="utf-8") as out:
    for line in open(sys.argv[1], encoding="utf-8"):
        label, pid, *_ = json.loads(line)["key"].split("|")
        if label == "base" and pid in practice:
            out.write(line)
            kept += 1
print("practice answers reused:", kept)
PY

step improve-session
uv run weight-edits session --weights models/qwen3.5-2b --work work/improve-2 \
  --task improve --protocol 2 --hours 3.0 --editor-model "$EDITOR"

step improve-heldout
if [ -d work/improve-2/candidates/main ]; then
  # Sample 0 of the undamaged model on the held-out set already exists from the post-hoc check.
  mkdir -p work/improve-2/heldout
  grep '^{"key": "base|' "$OLD/posthoc/healthy_vs_withdrawn/gen_cache.jsonl" > work/improve-2/heldout/gen_cache.jsonl
  uv run weight-edits heldout --base models/qwen3.5-2b --edits work/improve-2/candidates \
    --out work/improve-2/heldout --samples 4
fi
step done
