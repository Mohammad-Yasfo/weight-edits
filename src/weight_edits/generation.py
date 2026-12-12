"""Sampled answers from a set of weights, with per-answer seeds so base and edited runs pair up."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

TEMPERATURE, TOP_P, TOP_K = 0.6, 0.95, 20


@dataclass
class GenRequest:
    problem_id: str
    sample: int
    prompt: str

    @property
    def seed(self) -> int:
        digest = hashlib.sha256(f"{self.problem_id}/{self.sample}".encode()).digest()
        return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


@dataclass
class GenResult:
    problem_id: str
    sample: int
    text: str
    truncated: bool
    n_tokens: int


class Generator(Protocol):
    def generate(self, weights_dir: Path, requests: list[GenRequest], max_tokens: int) -> list[GenResult]: ...


class HFGenerator:
    """Transformers generation, one answer at a time. For CPU tests and tiny models."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._loaded: tuple[str, object, object] | None = None

    def _model(self, weights_dir: Path):
        from transformers import AutoTokenizer

        from .reader import load_model

        key = str(weights_dir)
        if self._loaded is None or self._loaded[0] != key:
            self._loaded = None
            tok = AutoTokenizer.from_pretrained(weights_dir)
            self._loaded = (key, load_model(weights_dir, self.device), tok)
        return self._loaded[1], self._loaded[2]

    def generate(self, weights_dir, requests, max_tokens):
        import torch

        model, tok = self._model(Path(weights_dir))
        out = []
        for r in requests:
            ids = tok(r.prompt, return_tensors="pt").input_ids.to(self.device)
            torch.manual_seed(r.seed)
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=max_tokens, do_sample=True,
                                     temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            new = gen[0, ids.shape[1]:]
            eos = tok.eos_token_id
            finished = eos is not None and (new == eos).any().item()
            out.append(GenResult(r.problem_id, r.sample, tok.decode(new, skip_special_tokens=False),
                                 truncated=not finished and len(new) >= max_tokens, n_tokens=len(new)))
        return out


class VLLMGenerator:
    """vLLM in a fresh subprocess per set of weights, so GPU memory is released between passes."""

    def __init__(self, gpu_memory_utilization: float = 0.85, max_num_seqs: int = 256):
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_num_seqs = max_num_seqs

    def generate(self, weights_dir, requests, max_tokens):
        with tempfile.TemporaryDirectory() as tmp:
            req_path, out_path = Path(tmp) / "req.jsonl", Path(tmp) / "out.jsonl"
            req_path.write_text("\n".join(json.dumps({**asdict(r), "seed": r.seed}) for r in requests),
                                encoding="utf-8")
            subprocess.run([sys.executable, "-m", "weight_edits.vllm_worker", "--weights", str(weights_dir),
                            "--requests", str(req_path), "--out", str(out_path),
                            "--max-tokens", str(max_tokens),
                            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
                            "--max-num-seqs", str(self.max_num_seqs)], check=True)
            rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]
        return [GenResult(**r) for r in rows]


class CachedGenerator:
    """Remembers answers per (weights label, problem, sample, max_tokens).

    The base model answers each seeded request once per session, which roughly
    halves the cost of "both" passes.
    """

    def __init__(self, inner: Generator, cache_file: Path):
        self.inner = inner
        self.cache_file = Path(cache_file)
        self.cache: dict[str, dict] = {}
        if self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row.pop("key")] = row

    def generate(self, weights_dir, requests, max_tokens, label: str):
        def key(r):
            return f"{label}|{r.problem_id}|{r.sample}|{max_tokens}"

        todo = [r for r in requests if key(r) not in self.cache]
        if todo:
            fresh = self.inner.generate(Path(weights_dir), todo, max_tokens)
            with self.cache_file.open("a", encoding="utf-8") as f:
                for r, res in zip(todo, fresh):
                    self.cache[key(r)] = asdict(res)
                    f.write(json.dumps({"key": key(r), **asdict(res)}) + "\n")
        return [GenResult(**self.cache[key(r)]) for r in requests]
