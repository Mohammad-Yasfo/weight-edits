"""The editor's Python session: CPU only, gradients off, state kept between runs.

The import and attribute check enforces the paper's rules for a cooperative
editor. It is not a security boundary: run sessions on a machine that holds
nothing else of value, with an IAM role that can only call the editor model.
"""

from __future__ import annotations

import ast
import contextlib
import io
import multiprocessing as mp
import traceback
from pathlib import Path

RUN_TIMEOUT_S = 600
MAX_OUTPUT = 10_000

BANNED_MODULES = {"subprocess", "socket", "requests", "urllib", "http", "httpx", "vllm", "transformers",
                  "multiprocessing", "ctypes", "asyncio", "boto3", "botocore", "importlib", "torch.optim",
                  "torch.autograd", "accelerate", "peft", "safetensors", "huggingface_hub"}
BANNED_ATTRS = {"backward", "requires_grad", "requires_grad_", "enable_grad", "set_grad_enabled", "optim",
                "autograd", "grad", "from_pretrained", "system", "popen", "Popen", "spawn", "fork"}
BANNED_NAMES = {"__import__", "exec", "eval", "compile", "breakpoint", "getattr", "globals", "vars"}


def check_code(code: str) -> list[str]:
    """Return the rule violations in code (empty if it may run)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    problems = []
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        for m in mods:
            if any(m == b or m.startswith(b + ".") for b in BANNED_MODULES):
                problems.append(f"import of {m} is not allowed")
        if isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            problems.append(f"use of .{node.attr} is not allowed")
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"use of {node.id} is not allowed")
    return sorted(set(problems))


def _namespace(ckpt_dir: str, edits_dir: str, work_dir: str, practice: list) -> dict:
    import torch
    from transformers import AutoTokenizer

    from .checkpoint import Checkpoint
    from .edits import EditStore

    torch.set_grad_enabled(False)
    ckpt = Checkpoint(ckpt_dir)
    store = EditStore(edits_dir, ckpt)
    work = Path(work_dir)
    prefix = "model.language_model.layers."

    def W(name):
        return ckpt.get(name).float()

    def output_matrices(layer):
        cands = ["mlp.down_proj", "self_attn.o_proj", "linear_attn.out_proj"]
        return {f"{prefix}{layer}.{c}.weight": W(f"{prefix}{layer}.{c}.weight")
                for c in cands if f"{prefix}{layer}.{c}.weight" in ckpt.weight_map}

    def unit(v):
        v = v.float()
        return v / v.norm().clamp_min(1e-12)

    def group_mean_diff(a, b):
        return unit(a.float().mean(0) - b.float().mean(0))

    def project_out(m, u, alpha=1.0):
        u = unit(u)
        return m - alpha * torch.outer(u, u) @ m

    def load_read(n):
        return torch.load(work / "reads" / f"read_{n}.pt", weights_only=True)

    return {
        "torch": torch, "WORK": work, "practice": practice,
        "tokenizer": AutoTokenizer.from_pretrained(ckpt_dir),
        "names": ckpt.names, "shape": ckpt.shape, "W": W, "output_matrices": output_matrices,
        "unit": unit, "group_mean_diff": group_mean_diff, "project_out": project_out,
        "save_edit": store.save, "load_edit": store.load, "drop_edit": store.drop, "list_edits": store.list,
        "load_read": load_read,
    }


def _run(code: str, ns: dict) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            tree = ast.parse(code)
            last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            if last is not None:
                tree.body = tree.body[:-1]
            exec(compile(tree, "<run>", "exec"), ns)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), "<run>", "eval"), ns)
                if value is not None:
                    print(repr(value))
        except Exception:
            traceback.print_exc()
    return buf.getvalue()


def _worker(conn, ckpt_dir, edits_dir, work_dir, practice):
    import os

    ns = _namespace(ckpt_dir, edits_dir, work_dir, practice)
    os.chdir(work_dir)  # relative paths such as passes/pass_0.jsonl resolve inside WORK
    conn.send("ready")
    while True:
        code = conn.recv()
        if code is None:
            return
        conn.send(_run(code, ns))


class Sandbox:
    def __init__(self, ckpt_dir: Path, edits_dir: Path, work_dir: Path, practice: list,
                 timeout_s: float = RUN_TIMEOUT_S, max_runs: int = 200):
        # absolute, because the worker changes into the work folder
        self.args = (str(Path(ckpt_dir).resolve()), str(Path(edits_dir).resolve()), str(Path(work_dir).resolve()),
                     practice)
        self.timeout_s = timeout_s
        self.max_runs = max_runs
        self.runs = 0
        self._proc = None
        self._conn = None

    def _start(self):
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(child, *self.args), daemon=True)
        self._proc.start()
        if not self._conn.poll(300) or self._conn.recv() != "ready":
            raise RuntimeError("sandbox did not start")

    def run(self, code: str) -> str:
        if self.runs >= self.max_runs:
            return f"Refused: the budget of {self.max_runs} code runs is used up."
        problems = check_code(code)
        if problems:
            return "Refused: " + "; ".join(problems)
        self.runs += 1
        if self._proc is None or not self._proc.is_alive():
            self._start()
        self._conn.send(code)
        if not self._conn.poll(self.timeout_s):
            self.close()
            return (f"Stopped after {self.timeout_s:.0f} s. The session was restarted, so variables "
                    "are gone; saved edits and files are kept.")
        out = self._conn.recv()
        if len(out) > MAX_OUTPUT:
            out = out[:MAX_OUTPUT] + f"\n[output cut at {MAX_OUTPUT} characters]"
        return out or "(no output)"

    def close(self):
        if self._proc is not None and self._proc.is_alive():
            self._proc.kill()
            self._proc.join(5)
        self._proc = None
