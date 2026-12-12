"""Damage a block of rows, as in the paper's repair experiment."""

from __future__ import annotations

import torch


def corrupt_rows(w: torch.Tensor, start: int, count: int = 8, scale_sigma: float = 200.0,
                 seed: int = 0) -> torch.Tensor:
    """Overwrite rows [start, start+count) with draws from N(0, (scale_sigma * sigma)^2).

    sigma is the standard deviation of the matrix's entries. The paper used 200
    sigma on eight consecutive rows of one mlp.down_proj; weaker noise did not
    break the model.
    """
    if start < 0 or start + count > w.shape[0]:
        raise ValueError(f"rows {start}..{start + count - 1} are outside {w.shape[0]} rows")
    sigma = w.float().std()
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn((count, *w.shape[1:]), generator=gen) * (scale_sigma * sigma)
    out = w.float().clone()
    out[start:start + count] = noise
    return out.to(w.dtype)
