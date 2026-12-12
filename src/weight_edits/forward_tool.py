"""The editor's forward-pass tool: seeded generation passes and unsampled reads."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .checkpoint import Checkpoint
from .edits import EditStore
from .generation import CachedGenerator, GenRequest
from .grading import is_correct, looks_looped
from .prompts import math_prompt
from .reader import Reader
from .stats import mean_and_se

MAX_ANSWERS, MAX_RESERVED_ANSWERS, MAX_CANDIDATES, MAX_GEN_TOKENS = 512, 128, 4, 16384


class ToolError(ValueError):
    pass


def score(results, gold: dict[str, str]) -> list[dict]:
    return [{"problem_id": r.problem_id, "sample": r.sample, "text": r.text,
             "correct": is_correct(r.text, gold[r.problem_id]), "truncated": r.truncated,
             "looped": r.truncated and looks_looped(r.text), "n_tokens": r.n_tokens} for r in results]


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n,
            "accuracy": round(sum(r["correct"] for r in rows) / n, 4) if n else None,
            "truncated": round(sum(r["truncated"] for r in rows) / n, 4) if n else None,
            "looped": round(sum(r["looped"] for r in rows) / n, 4) if n else None}


def paired_diff(base: list[dict], edited: list[dict]) -> dict:
    """Mean per-problem accuracy difference (edited - base) and its standard error."""
    def per_problem(rows):
        acc: dict[str, list[int]] = {}
        for r in rows:
            acc.setdefault(r["problem_id"], []).append(int(r["correct"]))
        return {k: sum(v) / len(v) for k, v in acc.items()}
    b, e = per_problem(base), per_problem(edited)
    diffs = [e[k] - b[k] for k in b if k in e]
    m, se = mean_and_se(diffs)
    return {"diff": round(m, 4), "se": round(se, 4), "problems": len(diffs)}


class ForwardTool:
    def __init__(self, ckpt: Checkpoint, store: EditStore, generator: CachedGenerator, reader: Reader,
                 split: dict, tokenizer, work: Path, protocol: int = 1, max_passes: int = 20):
        self.ckpt, self.store, self.generator, self.reader = ckpt, store, generator, reader
        self.split, self.tok, self.work = split, tokenizer, Path(work)
        self.protocol, self.max_passes = protocol, max_passes
        self.passes = 0
        self.gold = {p["id"]: p["answer"] for k in ("practice", "reserved") for p in split[k]}
        self._edited_dirs: dict[str, tuple[str, Path]] = {}
        for sub in ("passes", "reads", "edited_weights"):
            (self.work / sub).mkdir(parents=True, exist_ok=True)

    # weights -----------------------------------------------------------------
    def weights_dir(self, candidate: str | None) -> tuple[str, Path]:
        """(label, path) for base or for a candidate's edited copy, rebuilt when its edits change."""
        if candidate is None:
            return "base", self.ckpt.path
        tensors = self.store.tensors(candidate)
        if not tensors:
            raise ToolError(f"candidate {candidate!r} has no saved edits")
        fp = self.store.fingerprint(candidate)
        label = f"{candidate}:{fp}"
        cached = self._edited_dirs.get(candidate)
        if cached is None or cached[0] != label:
            out = self.ckpt.write_edited(tensors, self.work / "edited_weights" / candidate)
            self._edited_dirs[candidate] = (label, out)
            self.reader.release()
        return self._edited_dirs[candidate]

    # entry point ----------------------------------------------------------------
    def __call__(self, request: dict) -> dict:
        if self.passes >= self.max_passes:
            raise ToolError(f"the budget of {self.max_passes} forward passes is used up")
        kind = request.get("kind")
        if kind not in ("generate", "read"):
            raise ToolError('kind must be "generate" or "read"')
        result = self.generate(request) if kind == "generate" else self.read(request)
        self.passes += 1
        result["passes_left"] = self.max_passes - self.passes
        return result

    def _problems(self, request: dict, split_name: str) -> list[dict]:
        pool = self.split[split_name]
        if "problem_ids" in request:
            if split_name == "reserved":
                raise ToolError("reserved problems cannot be chosen by id")
            by_id = {p["id"]: p for p in pool}
            missing = [i for i in request["problem_ids"] if i not in by_id]
            if missing:
                raise ToolError(f"unknown practice ids: {missing[:5]}")
            return [by_id[i] for i in request["problem_ids"]]
        n, off = int(request.get("n_problems", 64)), int(request.get("offset", 0))
        return pool[off:off + n]

    def generate(self, request: dict) -> dict:
        split_name = request.get("split", "practice")
        if split_name not in ("practice", "reserved"):
            raise ToolError('split must be "practice" or "reserved"')
        if split_name == "reserved" and self.protocol != 2:
            raise ToolError("reserved problems exist only in protocol 2")
        weights = request.get("weights", "both")
        cands = request.get("candidates", ["main"])
        if weights == "base":
            cands = []
        if len(cands) > MAX_CANDIDATES:
            raise ToolError(f"at most {MAX_CANDIDATES} candidates per pass")
        samples = int(request.get("samples", 1))
        max_tokens = min(int(request.get("max_tokens", 4096)), MAX_GEN_TOKENS)
        problems = self._problems(request, split_name)
        runs = (0 if weights == "edited" else 1) + len(cands)
        total = len(problems) * samples * runs
        cap = MAX_RESERVED_ANSWERS if split_name == "reserved" else MAX_ANSWERS
        if total == 0 or total > cap:
            raise ToolError(f"this pass asks for {total} answers; the limit is {cap}")

        reqs = [GenRequest(p["id"], s, math_prompt(self.tok, p["problem"]))
                for p in problems for s in range(samples)]
        out: dict = {"split": split_name, "problems": len(problems), "samples": samples,
                     "max_tokens": max_tokens}
        rows_by: dict[str, list[dict]] = {}
        targets = ([] if weights == "edited" else [None]) + list(cands)
        for cand in targets:
            label, wdir = self.weights_dir(cand)
            self.reader.release()
            rows_by[cand or "base"] = score(self.generator.generate(wdir, reqs, max_tokens, label=label),
                                             self.gold)
        out["results"] = {k: summarize(v) for k, v in rows_by.items()}
        if "base" in rows_by:
            out["paired_vs_base"] = {k: paired_diff(rows_by["base"], v) for k, v in rows_by.items() if k != "base"}
        if split_name == "practice":
            path = self.work / "passes" / f"pass_{self.passes}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for k, rows in rows_by.items():
                    for r in rows:
                        f.write(json.dumps({"weights": k, **r}) + "\n")
            out["answers_file"] = f"passes/{path.name}"  # relative to WORK, the session's current folder
        return out

    def read(self, request: dict) -> dict:
        weights = request.get("weights", "base")
        cand = None if weights == "base" else request.get("candidate", "main")
        _, wdir = self.weights_dir(cand)
        res = self.reader.read(wdir, request.get("texts", []), request.get("what", "hidden"),
                               request.get("layers"), request.get("positions", "answer"),
                               int(request.get("k", 8)))
        path = self.work / "reads" / f"read_{self.passes}.pt"
        torch.save(res, path)
        data = res["data"]
        shape = list(data.shape) if isinstance(data, torch.Tensor) else [len(data), "varies"]
        return {"read": self.passes, "what": res["what"], "layers": res["layers"], "shape": shape,
                "load_with": f"load_read({self.passes})"}
