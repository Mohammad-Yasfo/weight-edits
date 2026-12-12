import pytest

from weight_edits.sandbox import Sandbox, check_code

DOWN = "model.language_model.layers.1.mlp.down_proj.weight"


@pytest.mark.parametrize("code", [
    "import subprocess",
    "from torch import optim",
    "import torch.optim as o",
    "x.backward()",
    "w.requires_grad_(True)",
    "with torch.enable_grad(): pass",
    "__import__('os').system('ls')",
    "getattr(torch, 'opt' + 'im')",
    "from transformers import AutoModel",
    "import urllib.request",
])
def test_rules_refuse(code):
    assert check_code(code)


def test_rules_allow_plain_tensor_work():
    assert check_code("u = unit(torch.randn(64))\nM = project_out(W('x'), u, 0.5)\nprint(M.shape)") == []


@pytest.fixture
def sandbox(tiny_model, tiny_split, tmp_path):
    sb = Sandbox(tiny_model, tmp_path / "candidates", tmp_path, tiny_split["practice"], timeout_s=20, max_runs=6)
    yield sb
    sb.close()


def test_state_helpers_and_budget(sandbox, tmp_path):
    assert "Refused" in sandbox.run("import socket")
    assert sandbox.runs == 0  # refused code does not use the budget
    assert sandbox.run("x = 41") == "(no output)"
    assert sandbox.run("x + 1").strip() == "42"
    out = sandbox.run(
        f"M = W('{DOWN}')\n"
        "u = unit(torch.randn(M.shape[0]))\n"
        f"print(save_edit('{DOWN}', project_out(M, u)))\n"
        "print(list_edits())\n"
        "print(torch.is_grad_enabled(), len(practice), tokenizer('hi').input_ids[:2])"
    )
    assert "saved" in out and DOWN in out and "False 12" in out
    assert (tmp_path / "candidates" / "main").is_dir()
    bad = sandbox.run(f"save_edit('{DOWN}', 2 * W('{DOWN}'))")
    assert "EditError" in bad
    sandbox.run("1")
    sandbox.run("1")
    assert "budget" in sandbox.run("1")


def test_session_starts_in_work(tiny_model, tiny_split, tmp_path):
    (tmp_path / "passes").mkdir()
    (tmp_path / "passes" / "pass_0.jsonl").write_text("{}\n")
    sb = Sandbox(tiny_model, tmp_path / "c", tmp_path, tiny_split["practice"], timeout_s=20)
    try:
        assert sb.run("open('passes/pass_0.jsonl').read().strip()").strip() == "'{}'"
        assert sb.run("import os\nos.getcwd() == str(WORK)").strip() == "True"
    finally:
        sb.close()


def test_timeout_restarts_session(tiny_model, tiny_split, tmp_path):
    sb = Sandbox(tiny_model, tmp_path / "c", tmp_path, tiny_split["practice"], timeout_s=3)
    try:
        sb.run("y = 5")
        assert "Stopped" in sb.run("while True: pass")
        assert "NameError" in sb.run("y")
    finally:
        sb.close()
