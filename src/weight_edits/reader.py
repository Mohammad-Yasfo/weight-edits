"""Unsampled reads: hidden states, MLP activations or token log-probs under a set of weights."""

from __future__ import annotations

from pathlib import Path

import torch

MAX_TEXTS, MAX_TOKENS = 256, 8192


def load_model(weights_dir: Path, device: str = "cpu"):
    from transformers import AutoModelForImageTextToText

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModelForImageTextToText.from_pretrained(weights_dir, dtype=dtype).to(device)
    model.eval()
    return model


def decoder_layers(model):
    return model.model.language_model.layers


def _positions(n_tokens: int, answer_start: int, mode: str, k: int) -> torch.Tensor:
    if mode == "answer":
        idx = torch.arange(answer_start, n_tokens)
        return idx if len(idx) else torch.arange(n_tokens)
    if mode == "all":
        return torch.arange(n_tokens)
    if mode == "last_k":
        return torch.arange(max(0, n_tokens - k), n_tokens)
    if mode == "every_k":
        return torch.arange(0, n_tokens, max(1, k))
    raise ValueError(f"unknown positions mode {mode!r}")


class Reader:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self._loaded: tuple[str, object, object] | None = None

    def _model(self, weights_dir: Path):
        from transformers import AutoTokenizer

        if self._loaded is None or self._loaded[0] != str(weights_dir):
            self.release()
            self._loaded = (str(weights_dir), load_model(weights_dir, self.device),
                            AutoTokenizer.from_pretrained(weights_dir))
        return self._loaded[1], self._loaded[2]

    def release(self) -> None:
        self._loaded = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def read(self, weights_dir: Path, texts: list, what: str, layers: list[int] | None = None,
             positions: str = "answer", k: int = 8) -> dict:
        if len(texts) > MAX_TEXTS:
            raise ValueError(f"at most {MAX_TEXTS} texts per read")
        if what not in ("hidden", "mlp", "logprobs"):
            raise ValueError("what must be hidden, mlp or logprobs")
        model, tok = self._model(Path(weights_dir))
        blocks = decoder_layers(model)
        layers = list(range(len(blocks))) if layers is None else [int(l) for l in layers]
        if any(l < 0 or l >= len(blocks) for l in layers):
            raise ValueError(f"layers run from 0 to {len(blocks) - 1}")

        captured: dict[int, torch.Tensor] = {}
        hooks = []
        if what == "mlp":
            for l in layers:
                def pre(_m, args, l=l):
                    captured[l] = args[0][0].float().cpu()
                hooks.append(blocks[l].mlp.down_proj.register_forward_pre_hook(pre))
        items = []
        try:
            for t in texts:
                if isinstance(t, dict):
                    prompt_ids = tok(t["prompt"]).input_ids
                    ids = tok(t["prompt"] + t["completion"]).input_ids
                    start = len(prompt_ids)
                else:
                    ids, start = tok(t).input_ids, 0
                ids = ids[:MAX_TOKENS]
                x = torch.tensor([ids], device=self.device)
                out = model(input_ids=x, output_hidden_states=(what == "hidden"))
                pos = _positions(len(ids), min(start, len(ids)), positions, k)
                if what == "hidden":
                    # hidden_states[l + 1] is the residual stream after decoder layer l.
                    vals = torch.stack([out.hidden_states[l + 1][0].float().cpu()[pos] for l in layers])
                elif what == "mlp":
                    vals = torch.stack([captured[l][pos] for l in layers])
                else:
                    logp = torch.log_softmax(out.logits[0, :-1].float(), -1)
                    tok_logp = logp.gather(-1, x[0, 1:, None])[:, 0].cpu()
                    pos = pos[pos >= 1]
                    vals = tok_logp[pos - 1]
                if positions == "answer":
                    # Averaged over answer positions: [layers, dim], or one mean log-prob.
                    vals = vals.mean() if what == "logprobs" else vals.mean(dim=1)
                items.append(vals)
        finally:
            for h in hooks:
                h.remove()
        # Averaged reads stack into one tensor; per-position reads differ in length per text.
        data = torch.stack(items) if positions == "answer" else items
        return {"what": what, "layers": layers, "positions": positions, "k": k, "data": data}
