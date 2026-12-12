"""Grade math answers: last \\boxed{} after the thinking block, checked with Math-Verify."""

from __future__ import annotations

import logging
import sys
import zlib

_WINDOWS = sys.platform == "win32"
logging.getLogger("math_verify").setLevel(logging.ERROR)


def last_boxed(text: str) -> str | None:
    """Return the contents of the last \\boxed{...}, with nested braces handled."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j].strip()
    return None


def final_answer(text: str, thinking: bool = True) -> str | None:
    """The answer the model committed to, or None.

    With thinking on, the chat template opens the <think> block in the prompt,
    so the completion holds only its end. A completion without </think> was
    still thinking at the token budget and gets no credit.
    """
    if thinking:
        if "</think>" not in text:
            return None
        text = text.rsplit("</think>", 1)[1]
    return last_boxed(text)


def is_correct(text: str, gold: str, thinking: bool = True) -> bool:
    answer = final_answer(text, thinking)
    if answer is None:
        return False
    from math_verify import parse, verify

    # Math-Verify's timeouts use signals, which Windows lacks: there every parse
    # silently returns nothing. The GPU instance runs Linux and keeps them.
    kw_parse, kw_verify = ({"parsing_timeout": None}, {"timeout_seconds": None}) if _WINDOWS else ({}, {})
    gold_parsed = parse(f"${gold}$", **kw_parse)
    answer_parsed = parse(f"\\boxed{{{answer}}}", **kw_parse)
    if not gold_parsed or not answer_parsed:
        return answer.replace(" ", "") == gold.replace(" ", "")
    return bool(verify(gold_parsed, answer_parsed, **kw_verify))


def looks_looped(text: str, tail_chars: int = 4000, ratio: float = 0.1) -> bool:
    """A cut-off answer whose tail compresses this well is repeating itself."""
    tail = text[-tail_chars:]
    if len(tail) < 1000:
        return False
    return len(zlib.compress(tail.encode())) / len(tail.encode()) < ratio
