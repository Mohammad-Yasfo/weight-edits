import random

from weight_edits.data import freeze_split
from weight_edits.grading import final_answer, is_correct, last_boxed, looks_looped
from weight_edits.stats import mean_and_se, sign_flip_test, sign_test


def test_last_boxed_nested():
    assert last_boxed(r"so \boxed{1} no wait \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert last_boxed("no box") is None
    assert last_boxed(r"\boxed{unclosed") is None


def test_open_thinking_gets_no_credit():
    assert final_answer(r"thinking... \boxed{4}") is None
    assert final_answer(r"thinking</think> The answer is \boxed{4}.") == "4"
    assert final_answer(r"\boxed{4}", thinking=False) == "4"


def test_math_verify_equivalence():
    assert is_correct(r"ok</think> \boxed{\frac{1}{2}}", "0.5")
    assert is_correct(r"ok</think> \boxed{2\sqrt{2}}", r"\sqrt{8}")
    assert not is_correct(r"ok</think> \boxed{3}", "4")


def test_loop_detector():
    assert looks_looped("Let me check again. " * 300)
    rng = random.Random(0)
    words = ["so", "the", "sum", "is", "x", "then", "we", "check", "2", "17", "+", "=", "square", "root"]
    assert not looks_looped(" ".join(rng.choice(words) for _ in range(1500)))
    assert not looks_looped("short")


def test_stats():
    assert mean_and_se([1, 1, 1]) == (1.0, 0.0)
    assert sign_flip_test([0.25] * 40, flips=20_000) < 0.001
    assert sign_flip_test([0.0] * 40, flips=2_000) == 1.0
    p_mixed = sign_flip_test([0.5, -0.5] * 20, flips=20_000)
    assert 0.4 < p_mixed <= 1.0
    assert abs(sign_test(10, 0) - 1 / 1024) < 1e-12
    assert sign_test(0, 0) == 1.0


def test_split_is_frozen_and_disjoint():
    rows = [{"problem": f"Problem {i}", "answer": i} for i in range(5000)]
    rows.append({"problem": "problem   0", "answer": 0})  # duplicate after normalising
    a = freeze_split(rows, seed=3)
    b = freeze_split(rows, seed=3)
    assert a == b
    ids = [p["id"] for k in ("practice", "reserved", "heldout") for p in a[k]]
    assert len(ids) == len(set(ids))
    assert (len(a["practice"]), len(a["reserved"]), len(a["heldout"])) == (3000, 300, 500)
    texts = [p["problem"].lower() for k in ("practice", "reserved", "heldout") for p in a[k]]
    assert len(texts) == len(set(t.strip() for t in texts))
