"""Read tensors from a safetensors checkpoint and write a copy with some tensors replaced."""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EDITABLE_PREFIX = "model.language_model.layers."


def is_editable(name: str) -> bool:
    """Only decoder-layer tensors may change.

    The paper excludes the input embedding, the final norm and the output layer.
    Qwen3.5 ties the output layer to the embedding. Vision and MTP tensors never
    run on a text-only math prompt, so allowing them would only waste the budget.
    """
    return name.startswith(EDITABLE_PREFIX)


class Checkpoint:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        index = self.path / "model.safetensors.index.json"
        if index.exists():
            self.weight_map: dict[str, str] = json.loads(index.read_text())["weight_map"]
        else:
            self.weight_map = {}
            for f in sorted(self.path.glob("*.safetensors")):
                with safe_open(f, "pt") as h:
                    for k in h.keys():
                        self.weight_map[k] = f.name
        if not self.weight_map:
            raise FileNotFoundError(f"no safetensors weights in {self.path}")

    def names(self) -> list[str]:
        return sorted(self.weight_map)

    def get(self, name: str) -> torch.Tensor:
        with safe_open(self.path / self.weight_map[name], "pt") as h:
            return h.get_tensor(name)

    def shape(self, name: str) -> tuple[int, ...]:
        with safe_open(self.path / self.weight_map[name], "pt") as h:
            return tuple(h.get_slice(name).get_shape())

    def write_edited(self, edits: dict[str, torch.Tensor], out_dir: str | Path) -> Path:
        """Copy the checkpoint to out_dir with the given tensors replaced.

        Shards without edits are hard-linked when possible, so an edited copy of
        a one-shard 2B model costs one shard rewrite.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for f in self.path.iterdir():
            if f.is_file() and f.suffix != ".safetensors":
                shutil.copy2(f, out / f.name)
        by_file: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        for name, tensor in edits.items():
            by_file[self.weight_map[name]][name] = tensor
        for fname in sorted(set(self.weight_map.values())):
            dst = out / fname
            if dst.exists():
                dst.unlink()
            if fname not in by_file:
                try:
                    os.link(self.path / fname, dst)
                except OSError:
                    shutil.copy2(self.path / fname, dst)
                continue
            with safe_open(self.path / fname, "pt") as h:
                tensors = {k: h.get_tensor(k) for k in h.keys()}
                metadata = h.metadata() or {"format": "pt"}
            for name, tensor in by_file[fname].items():
                tensors[name] = tensor.to(tensors[name].dtype).contiguous()
            save_file(tensors, dst, metadata=metadata)
        return out
