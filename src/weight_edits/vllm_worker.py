"""Run one generation pass with vLLM. Called as a subprocess by VLLMGenerator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .generation import TEMPERATURE, TOP_K, TOP_P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    reqs = [json.loads(line) for line in Path(a.requests).read_text(encoding="utf-8").splitlines() if line]
    llm = LLM(model=a.weights, dtype="bfloat16", seed=0, max_model_len=a.max_tokens + 2048,
              gpu_memory_utilization=a.gpu_memory_utilization, max_num_seqs=a.max_num_seqs,
              limit_mm_per_prompt={"image": 0, "video": 0})
    params = [SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K,
                             max_tokens=a.max_tokens, seed=r["seed"]) for r in reqs]
    outs = llm.generate([r["prompt"] for r in reqs], params)
    with open(a.out, "w", encoding="utf-8") as f:
        for r, o in zip(reqs, outs):
            c = o.outputs[0]
            f.write(json.dumps({"problem_id": r["problem_id"], "sample": r["sample"], "text": c.text,
                                "truncated": c.finish_reason == "length",
                                "n_tokens": len(c.token_ids)}) + "\n")


if __name__ == "__main__":
    main()
