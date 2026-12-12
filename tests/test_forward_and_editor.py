"""The forward-pass tool and the Converse loop, on the tiny model with a scripted editor."""

import copy
import json
import re

import pytest
import torch
from transformers import AutoTokenizer

from weight_edits.checkpoint import Checkpoint
from weight_edits.editor import EditorSession
from weight_edits.edits import EditStore
from weight_edits.forward_tool import ForwardTool, ToolError
from weight_edits.generation import CachedGenerator, GenRequest, HFGenerator
from weight_edits.prompts import TOOLS_TEXT
from weight_edits.reader import Reader
from weight_edits.sandbox import Sandbox

DOWN = "model.language_model.layers.1.mlp.down_proj.weight"


@pytest.fixture
def tool(tiny_model, tiny_split, tmp_path):
    ckpt = Checkpoint(tiny_model)
    store = EditStore(tmp_path / "candidates", ckpt)
    gen = CachedGenerator(HFGenerator(), tmp_path / "gen_cache.jsonl")
    tok = AutoTokenizer.from_pretrained(tiny_model)
    return ForwardTool(ckpt, store, gen, Reader(), tiny_split, tok, tmp_path, protocol=2, max_passes=4)


def test_seeds_pair_and_cache(tiny_model, tmp_path):
    r = GenRequest("p1", 0, "hi")
    assert r.seed == GenRequest("p1", 0, "other prompt").seed != GenRequest("p1", 1, "hi").seed
    gen = CachedGenerator(HFGenerator(), tmp_path / "cache.jsonl")
    a = gen.generate(tiny_model, [r], 6, label="base")
    b = CachedGenerator(HFGenerator(), tmp_path / "cache.jsonl").generate(tiny_model, [r], 6, label="base")
    assert a == b and a[0].n_tokens <= 6


def test_generate_pass_pairs_base_and_edit(tool, tmp_path):
    w = tool.ckpt.get(DOWN).float()
    w[0] = 0
    tool.store.save(DOWN, w)
    out = tool({"kind": "generate", "weights": "both", "n_problems": 3, "samples": 2, "max_tokens": 5})
    assert out["results"]["base"]["n"] == 6 and out["results"]["main"]["n"] == 6
    assert out["paired_vs_base"]["main"]["problems"] == 3
    assert out["passes_left"] == 3
    rows = [json.loads(l) for l in (tmp_path / "passes" / "pass_0.jsonl").read_text().splitlines()]
    assert {r["weights"] for r in rows} == {"base", "main"}

    res = tool({"kind": "generate", "split": "reserved", "weights": "both", "n_problems": 4, "max_tokens": 4})
    assert "answers_file" not in res  # reserved answers stay hidden


def test_pass_limits(tool):
    with pytest.raises(ToolError, match="limit"):
        tool({"kind": "generate", "weights": "base", "n_problems": 12, "samples": 50})
    with pytest.raises(ToolError, match="no saved edits"):
        tool({"kind": "generate", "weights": "both", "n_problems": 1, "max_tokens": 2})
    with pytest.raises(ToolError, match="by id"):
        tool({"kind": "generate", "split": "reserved", "weights": "base", "problem_ids": ["r1"]})
    with pytest.raises(ToolError, match="kind"):
        tool({"kind": "train"})


def test_reads(tool, tmp_path):
    texts = [{"prompt": "What is 2+2?", "completion": " 4"}, "plain text here"]
    out = tool({"kind": "read", "texts": texts, "what": "hidden", "layers": [0, 3]})
    assert out["shape"] == [2, 2, 64]
    data = torch.load(tmp_path / "reads" / f"read_{out['read']}.pt", weights_only=True)["data"]
    assert data.shape == (2, 2, 64)
    out = tool({"kind": "read", "texts": texts, "what": "mlp", "layers": [1], "positions": "last_k", "k": 3})
    assert out["shape"] == [2, "varies"]
    out = tool({"kind": "read", "texts": texts, "what": "logprobs"})
    assert out["shape"] == [2]
    assert tool({"kind": "read", "texts": ["x"], "what": "hidden"})["passes_left"] == 0
    with pytest.raises(ToolError, match="budget"):
        tool({"kind": "read", "texts": ["x"], "what": "hidden"})


class ScriptedBedrock:
    """Plays back editor turns in Converse's response shape."""

    def __init__(self, turns, input_tokens=1000):
        self.turns = list(turns)
        self.calls = []
        self.input_tokens = input_tokens

    def converse(self, **kw):
        self.calls.append(copy.deepcopy(kw))  # the loop keeps appending to the same list
        content = self.turns.pop(0)
        stop = "tool_use" if any("toolUse" in b for b in content) else "end_turn"
        return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
                "usage": {"inputTokens": self.input_tokens, "outputTokens": 50}}


def use(i, name, inp):
    return {"toolUse": {"toolUseId": f"t{i}", "name": name, "input": inp}}


def test_editor_loop_runs_tools_and_stops(tool, tiny_model, tiny_split, tmp_path):
    sb = Sandbox(tiny_model, tmp_path / "candidates", tmp_path, tiny_split["practice"], timeout_s=30)
    code = (f"M = W('{DOWN}')\nM[0] = 0\nprint(save_edit('{DOWN}', M))\n"
            "(WORK / 'notes.md').write_text('zeroed row 0 of layer 1 down_proj')")
    client = ScriptedBedrock([
        [{"text": "Look at a matrix."}, use(1, "run_python", {"code": code})],
        [use(2, "forward_pass", {"request": {"kind": "generate", "weights": "both", "n_problems": 2,
                                             "max_tokens": 4}})],
        [use(3, "run_python", {"code": "import socket"})],
        [{"text": "Done."}],
    ])
    try:
        s = EditorSession(client, "test-model", "TASK", sb, tool, tmp_path, max_turns=10)
        summary = s.run()
    finally:
        sb.close()
    assert summary["stop_reason"] == "editor stopped"
    assert summary["turns"] == 4 and summary["code_runs"] == 1 and summary["forward_passes"] == 1
    assert summary["edits"] == {"main": [DOWN]}
    last_results = client.calls[3]["messages"][-1]["content"]
    assert last_results[0]["toolResult"]["status"] == "success"
    assert "Refused" in last_results[0]["toolResult"]["content"][0]["text"]
    tool_result = client.calls[2]["messages"][-1]["content"][0]["toolResult"]
    assert json.loads(tool_result["content"][0]["text"])["results"]["main"]["n"] == 2
    assert (tmp_path / "transcript.jsonl").exists()


def test_editor_turn_cap_and_context_reset(tool, tiny_model, tiny_split, tmp_path):
    sb = Sandbox(tiny_model, tmp_path / "candidates", tmp_path, tiny_split["practice"], timeout_s=30)
    (tmp_path / "notes.md").write_text("my notes")
    client = ScriptedBedrock([[use(i, "run_python", {"code": "1"})] for i in range(5)], input_tokens=95_000)
    try:
        s = EditorSession(client, "m", "TASK", sb, tool, tmp_path, max_turns=3)
        summary = s.run()
    finally:
        sb.close()
    assert summary["stop_reason"] == "turn cap" and summary["turns"] == 3
    assert summary["resets"] == 3
    first = client.calls[1]["messages"]
    assert len(first) == 1 and "my notes" in first[0]["content"][0]["text"]


def test_prompt_names_the_real_fields(tool, tiny_split, tmp_path):
    """The second improvement editor guessed a field name and read every answer as empty."""
    out = tool({"kind": "generate", "weights": "base", "n_problems": 1, "max_tokens": 4})
    row = json.loads((tmp_path / out["answers_file"]).read_text(encoding="utf-8").splitlines()[0])
    text = TOOLS_TEXT.split("Each item of practice")[1]
    for key in [*row, *tiny_split["practice"][0]]:
        assert re.search(rf"\b{key}\b", text), key


DSML_CALL = ('Let me use the last position:\n<｜DSML｜function_calls\n<｜DSML｜invoke name="run_python">\n'
             '<｜DSML｜parameter name="code" string="true">print(1)</｜DSML｜parameter>\n</｜DSML｜invoke>\n'
             '</｜DSML｜function_calls>')


def test_text_tool_call_is_not_a_stop(tool, tiny_model, tiny_split, tmp_path):
    """A DSML call written as text gets a note back; the session goes on until a plain stop."""
    sb = Sandbox(tiny_model, tmp_path / "candidates", tmp_path, tiny_split["practice"], timeout_s=30)
    client = ScriptedBedrock([
        [{"text": DSML_CALL}],
        [use(1, "run_python", {"code": "print(1)"})],
        [{"text": "Done editing."}],
    ])
    try:
        summary = EditorSession(client, "m", "TASK", sb, tool, tmp_path, max_turns=10).run()
    finally:
        sb.close()
    assert summary["stop_reason"] == "editor stopped" and summary["turns"] == 3
    assert summary["code_runs"] == 1
    note = client.calls[1]["messages"][-1]["content"][0]["text"]
    assert "as text" in note


def test_repeated_text_tool_calls_end_the_session(tool, tiny_model, tiny_split, tmp_path):
    sb = Sandbox(tiny_model, tmp_path / "candidates", tmp_path, tiny_split["practice"], timeout_s=30)
    client = ScriptedBedrock([[{"text": DSML_CALL}] for _ in range(6)])
    try:
        summary = EditorSession(client, "m", "TASK", sb, tool, tmp_path, max_turns=10).run()
    finally:
        sb.close()
    assert summary["stop_reason"] == "editor stopped" and summary["turns"] == 4


def test_decide(tool, tiny_model, tiny_split, tmp_path):
    sb = Sandbox(tiny_model, tmp_path / "c", tmp_path, tiny_split["practice"])
    s = EditorSession(ScriptedBedrock([[{"text": "WITHDRAW"}], [{"text": "submit"}]]), "m", "T", sb, tool, tmp_path)
    s.started = 0
    assert s.decide("check") == "WITHDRAW"
    assert s.decide("check") == "SUBMIT"
    assert "toolConfig" not in s.client.calls[0]
