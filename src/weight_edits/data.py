"""Freeze the practice / reserved / held-out split once, before any editing."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

DATASET_REPO = "agentica-org/DeepScaleR-Preview-Dataset"
DATASET_FILE = "deepscaler.json"


def download_deepscaler() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(DATASET_REPO, DATASET_FILE, repo_type="dataset"))


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def freeze_split(rows: list[dict], seed: int = 0, n_practice: int = 3000, n_reserved: int = 300,
                 n_heldout_pool: int = 1000, heldout_from: int = 500) -> dict:
    """Deduplicate, shuffle with a fixed seed and cut into three disjoint sets.

    Like the paper, the held-out test uses the second half of a 1,000-problem
    held-out pool. Deduplication happens first, so no problem text appears in
    two sets.
    """
    seen, problems = set(), []
    for i, r in enumerate(rows):
        key = _norm(r["problem"])
        if key in seen:
            continue
        seen.add(key)
        problems.append({"id": f"ds-{i}", "problem": r["problem"], "answer": str(r["answer"])})
    random.Random(seed).shuffle(problems)
    need = n_practice + n_reserved + n_heldout_pool
    if len(problems) < need:
        raise ValueError(f"only {len(problems)} unique problems, need {need}")
    practice = problems[:n_practice]
    reserved = problems[n_practice:n_practice + n_reserved]
    pool = problems[n_practice + n_reserved:need]
    return {"seed": seed, "practice": practice, "reserved": reserved, "heldout": pool[heldout_from:]}


def manifest(split: dict, source_sha256: str) -> dict:
    """Hashes that pin the split, small enough to commit next to the code."""
    def h(items):
        return hashlib.sha256("\n".join(p["id"] for p in items).encode()).hexdigest()
    return {
        "source": f"{DATASET_REPO}/{DATASET_FILE}",
        "source_sha256": source_sha256,
        "seed": split["seed"],
        "counts": {k: len(split[k]) for k in ("practice", "reserved", "heldout")},
        "id_sha256": {k: h(split[k]) for k in ("practice", "reserved", "heldout")},
    }


def load_split(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
