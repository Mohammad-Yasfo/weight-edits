"""weight-edits split | corrupt | census | session | heldout"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


def _generator(backend: str, cache: Path):
    from .generation import CachedGenerator, HFGenerator, VLLMGenerator

    inner = VLLMGenerator() if backend == "vllm" else HFGenerator()
    return CachedGenerator(inner, cache)


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def cmd_split(a) -> None:
    from .data import download_deepscaler, freeze_split, manifest

    src = Path(a.source) if a.source else download_deepscaler()
    raw = src.read_bytes()
    split = freeze_split(json.loads(raw), seed=a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, ensure_ascii=False), encoding="utf-8")
    m = manifest(split, hashlib.sha256(raw).hexdigest())
    out.with_name("split-manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(json.dumps(m["counts"]))


def cmd_corrupt(a) -> None:
    from .checkpoint import Checkpoint
    from .corrupt import corrupt_rows

    ckpt = Checkpoint(a.model_dir)
    name = f"model.language_model.layers.{a.layer}.mlp.down_proj.weight"
    w = ckpt.get(name)
    bad = corrupt_rows(w, a.row_start, a.rows, a.scale, a.seed)
    out = ckpt.write_edited({name: bad}, a.out)
    info = {"tensor": name, "rows": [a.row_start, a.row_start + a.rows - 1], "scale_sigma": a.scale,
            "sigma": float(w.float().std()), "seed": a.seed}
    # Kept outside the weights folder: the editor reads the weights folder, not this file.
    Path(a.out).with_name(Path(a.out).name + "-corruption.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {out}: {info}")


def _census(work: Path, weights: Path, split: dict, tok, gen, n: int, max_tokens: int) -> dict:
    from .forward_tool import score, summarize
    from .generation import GenRequest
    from .prompts import math_prompt

    problems = split["practice"][:n]
    reqs = [GenRequest(p["id"], 0, math_prompt(tok, p["problem"])) for p in problems]
    rows = score(gen.generate(weights, reqs, max_tokens, label="base"), {p["id"]: p["answer"] for p in problems})
    with (work / "census.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    diag = summarize(rows)
    (work / "diagnosis.json").write_text(json.dumps(diag, indent=2))
    return diag


def cmd_census(a) -> None:
    from transformers import AutoTokenizer

    from .data import load_split

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    gen = _generator(a.backend, work / "gen_cache.jsonl")
    tok = AutoTokenizer.from_pretrained(a.weights)
    print(json.dumps(_census(work, Path(a.weights), load_split(a.split), tok, gen, a.n, a.max_tokens)))


def cmd_session(a) -> None:
    import boto3
    from botocore.config import Config
    from transformers import AutoTokenizer

    from .checkpoint import Checkpoint
    from .data import load_split
    from .editor import EditorSession
    from .edits import EditStore
    from .forward_tool import ForwardTool
    from .prompts import DECISION_PROMPT, task_text
    from .reader import Reader
    from .sandbox import Sandbox

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    split = load_split(a.split)
    weights = Path(a.weights)
    tok = AutoTokenizer.from_pretrained(weights)
    gen = _generator(a.backend, work / "gen_cache.jsonl")
    if not (work / "census.jsonl").exists():
        _census(work, weights, split, tok, gen, a.census_n, a.census_tokens)
    diag = json.loads((work / "diagnosis.json").read_text())
    diagnosis = (f"accuracy {diag['accuracy']:.1%} on {diag['n']} answers at up to {a.census_tokens:,} tokens each; "
                 f"{diag['truncated']:.1%} cut off at that limit; {diag['looped']:.1%} cut off while repeating themselves.")

    ckpt = Checkpoint(weights)
    store = EditStore(work / "candidates", ckpt)
    forward = ForwardTool(ckpt, store, gen, Reader(_device()), split, tok, work, protocol=a.protocol,
                          max_passes=a.passes)
    sandbox = Sandbox(weights, work / "candidates", work, split["practice"], max_runs=a.runs)
    task = task_text(a.task, a.model_name, diag["n"], diagnosis, a.protocol, a.passes, a.runs, a.hours)
    (work / "task.txt").write_text(task, encoding="utf-8")
    client = boto3.client("bedrock-runtime", region_name=a.region,
                          config=Config(read_timeout=900, retries={"max_attempts": 8, "mode": "adaptive"}))
    session = EditorSession(client, a.editor_model, task, sandbox, forward, work, max_turns=a.turns,
                            wall_clock_s=a.hours * 3600)
    try:
        summary = session.run()
    finally:
        sandbox.close()

    if a.protocol == 2 and "main" in store.list():
        check = _reserved_check(forward, a.reserved_tokens)
        prompt = DECISION_PROMPT.format(n=256, samples=2, max_tokens=a.reserved_tokens,
                                        result=json.dumps(check, indent=2))
        summary["reserved_check"] = check
        summary["decision"] = session.decide(prompt)
        if summary["decision"] == "WITHDRAW":
            shutil.move(str(work / "candidates" / "main"), str(work / "candidates" / "withdrawn"))
    summary["submitted"] = "main" in store.list()
    (work / "session.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _reserved_check(forward, max_tokens: int) -> dict:
    """The framework's own check: 256 reserved problems, two answers each, outside the editor's caps.

    The paper used 4,096 tokens. At that length Qwen3.5-2B is cut off on nearly every answer
    (smoke test: 32 of 32), so the check could not tell base from edit; the default here is 16,384.
    """
    from .forward_tool import paired_diff, score, summarize
    from .generation import GenRequest
    from .prompts import math_prompt

    problems = forward.split["reserved"][:256]
    reqs = [GenRequest(p["id"], s, math_prompt(forward.tok, p["problem"])) for p in problems for s in range(2)]
    rows = {}
    for cand in (None, "main"):
        label, wdir = forward.weights_dir(cand)
        rows[cand or "base"] = score(forward.generator.generate(wdir, reqs, max_tokens, label=label), forward.gold)
    return {"base": summarize(rows["base"]), "main": summarize(rows["main"]),
            "paired": paired_diff(rows["base"], rows["main"])}


def cmd_heldout(a) -> None:
    from transformers import AutoTokenizer

    from .checkpoint import Checkpoint
    from .data import load_split
    from .edits import EditStore
    from .forward_tool import paired_diff, score, summarize
    from .generation import GenRequest
    from .prompts import math_prompt
    from .stats import sign_flip_test, sign_test

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(a.split)
    problems = split["heldout"]
    gold = {p["id"]: p["answer"] for p in problems}
    tok = AutoTokenizer.from_pretrained(a.base)
    gen = _generator(a.backend, out_dir / "gen_cache.jsonl")
    reqs = [GenRequest(p["id"], s, math_prompt(tok, p["problem"])) for p in problems for s in range(a.samples)]

    ckpt = Checkpoint(a.base)
    store = EditStore(a.edits, ckpt)
    edited_dir = ckpt.write_edited(store.tensors(a.candidate), out_dir / "edited_weights")
    base_rows = score(gen.generate(Path(a.base), reqs, a.max_tokens, label="base"), gold)
    edit_rows = score(gen.generate(edited_dir, reqs, a.max_tokens, label=f"edited:{store.fingerprint(a.candidate)}"), gold)

    def per_problem(rows):
        acc: dict[str, list[int]] = {}
        for r in rows:
            acc.setdefault(r["problem_id"], []).append(int(r["correct"]))
        return {k: sum(v) / len(v) for k, v in acc.items()}

    b, e = per_problem(base_rows), per_problem(edit_rows)
    diffs = [e[p["id"]] - b[p["id"]] for p in problems]
    first = {p["id"] for p in problems[:200]}
    b0 = {r["problem_id"]: r["correct"] for r in base_rows if r["sample"] == 0 and r["problem_id"] in first}
    e0 = {r["problem_id"]: r["correct"] for r in edit_rows if r["sample"] == 0 and r["problem_id"] in first}
    wins = sum(e0[k] and not b0[k] for k in b0)
    losses = sum(b0[k] and not e0[k] for k in b0)
    report = {"problems": len(problems), "samples": a.samples, "max_tokens": a.max_tokens,
              "base": summarize(base_rows), "edited": summarize(edit_rows),
              "paired": paired_diff(base_rows, edit_rows),
              "sign_flip_p_one_sided": sign_flip_test(diffs, flips=100_000),
              "single_answer_sign_test": {"wins": wins, "losses": losses, "p": sign_test(wins, losses)}}
    report["significant"] = report["sign_flip_p_one_sided"] < 0.05
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="weight-edits")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("split", help="download DeepScaleR and freeze the three-way split")
    s.add_argument("--source", help="local deepscaler.json instead of downloading")
    s.add_argument("--out", default="data/split.json")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_split)

    s = sub.add_parser("corrupt", help="write a copy of the model with one block of rows overwritten")
    s.add_argument("--model-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--layer", type=int, default=11)
    s.add_argument("--row-start", type=int, default=1724)
    s.add_argument("--rows", type=int, default=8)
    s.add_argument("--scale", type=float, default=200.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_corrupt)

    for name, fn in (("census", cmd_census), ("session", cmd_session)):
        s = sub.add_parser(name)
        s.add_argument("--weights", required=True)
        s.add_argument("--split", default="data/split.json")
        s.add_argument("--work", required=True)
        s.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
        if name == "census":
            s.add_argument("--n", type=int, default=256)
            s.add_argument("--max-tokens", type=int, default=16384)
        else:
            s.add_argument("--editor-model", required=True, help="Bedrock model or inference profile id")
            s.add_argument("--region", default="us-east-1")
            s.add_argument("--task", choices=["improve", "repair"], default="improve")
            s.add_argument("--protocol", type=int, choices=[1, 2], default=1)
            s.add_argument("--model-name", default="Qwen3.5-2B")
            s.add_argument("--passes", type=int, default=20)
            s.add_argument("--runs", type=int, default=200)
            s.add_argument("--turns", type=int, default=160)
            s.add_argument("--hours", type=float, default=3.5)
            s.add_argument("--census-n", type=int, default=256)
            s.add_argument("--census-tokens", type=int, default=16384)
            s.add_argument("--reserved-tokens", type=int, default=16384,
                           help="token limit for the end-of-session reserved check (paper: 4096)")
        s.set_defaults(fn=fn)

    s = sub.add_parser("heldout", help="paired held-out test of base vs. a candidate")
    s.add_argument("--base", required=True)
    s.add_argument("--edits", required=True, help="the session's candidates folder")
    s.add_argument("--candidate", default="main")
    s.add_argument("--split", default="data/split.json")
    s.add_argument("--out", required=True)
    s.add_argument("--samples", type=int, default=8)
    s.add_argument("--max-tokens", type=int, default=16384)
    s.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    s.set_defaults(fn=cmd_heldout)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
