"""GPU smoke checks that need neither Bedrock nor a full run.

1. Seeded pairing: the same seeded requests twice through vLLM give the same text.
2. Reads: hidden states and MLP inputs on the GPU with transformers.
3. Sandbox: the editor's Python session can read a real tensor.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from transformers import AutoTokenizer

from weight_edits.data import load_split
from weight_edits.generation import GenRequest, VLLMGenerator
from weight_edits.prompts import math_prompt
from weight_edits.reader import Reader
from weight_edits.sandbox import Sandbox

BASE = Path("models/qwen3.5-2b")
ok = True


def check(name: str, passed: bool, detail: str = "") -> None:
    global ok
    ok &= passed
    print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}", flush=True)


def main() -> bool:
    split = load_split("data/split.json")
    tok = AutoTokenizer.from_pretrained(BASE)
    problems = split["practice"][:8]
    reqs = [GenRequest(p["id"], 0, math_prompt(tok, p["problem"])) for p in problems]

    t = time.time()
    gen = VLLMGenerator()
    a = gen.generate(BASE, reqs, 1024)
    b = gen.generate(BASE, reqs, 1024)
    same = sum(x.text == y.text for x, y in zip(a, b))
    check("seeded pairing", same == len(reqs), f"{same}/{len(reqs)} identical, {time.time() - t:.0f}s")

    t = time.time()
    reader = Reader("cuda")
    texts = [{"prompt": r.prompt, "completion": x.text[:2000]} for r, x in zip(reqs[:4], a[:4])]
    h = reader.read(BASE, texts, "hidden", layers=[0, 11, 23], positions="answer")
    m = reader.read(BASE, texts, "mlp", layers=[11], positions="last_k", k=4)
    lp = reader.read(BASE, texts[:2], "logprobs")
    hs = getattr(h["data"], "shape", None)
    check("hidden read", hs is not None and hs[-1] == 2048, f"shape {tuple(hs) if hs is not None else None}")
    mshape = [tuple(x.shape) for x in m["data"]] if isinstance(m["data"], list) else getattr(m["data"], "shape", None)
    check("mlp read", m["data"] is not None, f"shapes {mshape}")
    check("logprob read", lp["data"] is not None, f"{time.time() - t:.0f}s")
    reader.release()

    with tempfile.TemporaryDirectory() as tmp:
        box = Sandbox(BASE, Path(tmp) / "candidates", Path(tmp), split["practice"][:16])
        try:
            out = box.run("w = W('model.language_model.layers.11.mlp.down_proj.weight')\n"
                          "print(tuple(w.shape), w.dtype, float(w.float().std()))")
        finally:
            box.close()
    check("sandbox tensor read", "(2048, 6144)" in out, out.strip()[:200])

    print(json.dumps({"all_passed": ok}))
    return ok


# The sandbox starts its worker with "spawn", which re-imports this file; the guard stops a second run.
if __name__ == "__main__":
    sys.exit(0 if main() else 1)
