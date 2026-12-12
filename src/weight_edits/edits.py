"""Saved edits: whole-tensor replacements, grouped into named candidates."""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .checkpoint import Checkpoint, is_editable

_CANDIDATE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


class EditError(ValueError):
    pass


def check_edit(ckpt: Checkpoint, name: str, w: torch.Tensor) -> None:
    """Apply the paper's rules for a saved edit; raise EditError if it breaks one."""
    if name not in ckpt.weight_map:
        raise EditError(f"unknown tensor {name!r}")
    if not is_editable(name):
        raise EditError(f"{name} is not editable (only decoder-layer tensors are)")
    if tuple(w.shape) != ckpt.shape(name):
        raise EditError(f"shape {tuple(w.shape)} does not match {ckpt.shape(name)}")
    w32 = w.detach().float()
    if not torch.isfinite(w32).all():
        raise EditError("edit contains NaN or infinite values")
    w0 = ckpt.get(name).float()
    denom = (w0 * w0).sum()
    scale = (w32 * w0).sum() / denom if denom > 0 else torch.tensor(0.0)
    resid = (w32 - scale * w0).norm()
    if resid <= 1e-5 * max(w32.norm().item(), 1e-12):
        raise EditError("edit is the original tensor times a constant (or unchanged)")


class EditStore:
    def __init__(self, root: str | Path, ckpt: Checkpoint):
        self.root = Path(root)
        self.ckpt = ckpt
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, candidate: str) -> Path:
        if not _CANDIDATE.match(candidate):
            raise EditError("candidate names are 1-32 letters, digits, - or _")
        return self.root / candidate

    def _file(self, name: str, candidate: str) -> Path:
        return self._dir(candidate) / f"{name}.safetensors"

    def save(self, name: str, w: torch.Tensor, candidate: str = "main") -> str:
        check_edit(self.ckpt, name, w)
        path = self._file(name, candidate)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({name: w.detach().to(torch.bfloat16).contiguous()}, path)
        return f"saved {name} in candidate {candidate!r}"

    def load(self, name: str, candidate: str = "main") -> torch.Tensor:
        with safe_open(self._file(name, candidate), "pt") as h:
            return h.get_tensor(name)

    def drop(self, name: str | None = None, candidate: str = "main") -> str:
        """Drop one tensor from a candidate, or the whole candidate when name is None.

        A name that is not a saved tensor raises instead of doing nothing: in the first
        repair session the editor called drop_edit("main") to clear a candidate, which
        read "main" as a tensor name and silently dropped nothing.
        """
        if name is None:
            shutil.rmtree(self._dir(candidate), ignore_errors=True)
            return f"dropped candidate {candidate!r}"
        path = self._file(name, candidate)
        if not path.exists():
            hint = (f' To drop the whole candidate, use drop_edit(candidate="{name}").'
                    if name not in self.ckpt.weight_map else "")
            raise EditError(f"candidate {candidate!r} has no saved edit named {name!r}.{hint}")
        path.unlink()
        return f"dropped {name} from {candidate!r}"

    def list(self) -> dict[str, list[str]]:
        out = {}
        for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
            names = sorted(f.name.removesuffix(".safetensors") for f in d.glob("*.safetensors"))
            if names:
                out[d.name] = names
        return out

    def tensors(self, candidate: str = "main") -> dict[str, torch.Tensor]:
        return {n: self.load(n, candidate) for n in self.list().get(candidate, [])}

    def fingerprint(self, candidate: str = "main") -> str:
        h = hashlib.sha256()
        for f in sorted(self._dir(candidate).glob("*.safetensors")):
            h.update(f.name.encode())
            h.update(f.read_bytes())
        return h.hexdigest()[:16]
