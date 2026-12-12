import pytest
import torch

from weight_edits.checkpoint import Checkpoint, is_editable
from weight_edits.corrupt import corrupt_rows
from weight_edits.edits import EditError, EditStore

DOWN = "model.language_model.layers.1.mlp.down_proj.weight"


def test_tensor_names_match_qwen35(tiny_model):
    names = Checkpoint(tiny_model).names()
    assert DOWN in names
    assert "model.language_model.embed_tokens.weight" in names
    assert "model.language_model.layers.0.linear_attn.out_proj.weight" in names
    assert "model.language_model.layers.3.self_attn.o_proj.weight" in names


def test_editable_rule():
    assert is_editable(DOWN)
    assert not is_editable("model.language_model.embed_tokens.weight")
    assert not is_editable("model.language_model.norm.weight")
    assert not is_editable("model.visual.blocks.0.mlp.linear_fc1.weight")


def test_refused_edits(tiny_model, tmp_path):
    ckpt = Checkpoint(tiny_model)
    store = EditStore(tmp_path / "c", ckpt)
    w = ckpt.get(DOWN).float()
    with pytest.raises(EditError, match="not editable"):
        store.save("model.language_model.embed_tokens.weight", ckpt.get("model.language_model.embed_tokens.weight"))
    with pytest.raises(EditError, match="shape"):
        store.save(DOWN, w[:-1])
    bad = w.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(EditError, match="NaN"):
        store.save(DOWN, bad)
    with pytest.raises(EditError, match="constant"):
        store.save(DOWN, 0.7 * w)
    with pytest.raises(EditError, match="constant"):
        store.save(DOWN, w)
    with pytest.raises(EditError, match="unknown"):
        store.save("nope", w)


def test_save_load_and_write_edited(tiny_model, tmp_path):
    ckpt = Checkpoint(tiny_model)
    store = EditStore(tmp_path / "c", ckpt)
    w = ckpt.get(DOWN).float()
    w2 = w.clone()
    w2[0] = 0.0
    store.save(DOWN, w2, candidate="a")
    assert store.list() == {"a": [DOWN]}
    assert torch.equal(store.load(DOWN, "a"), w2.to(torch.bfloat16))
    fp = store.fingerprint("a")
    out = Checkpoint(ckpt.write_edited(store.tensors("a"), tmp_path / "edited"))
    assert torch.equal(out.get(DOWN), w2.to(torch.bfloat16))
    other = "model.language_model.layers.0.mlp.down_proj.weight"
    assert torch.equal(out.get(other), ckpt.get(other))
    assert (tmp_path / "edited" / "config.json").exists()
    store.drop(candidate="a")
    assert store.list() == {}
    assert fp


def test_drop_refuses_a_name_it_does_not_hold(tiny_model, tmp_path):
    ckpt = Checkpoint(tiny_model)
    store = EditStore(tmp_path / "c", ckpt)
    w2 = ckpt.get(DOWN).float().clone()
    w2[0] = 0.0
    store.save(DOWN, w2)
    with pytest.raises(EditError, match='drop_edit\\(candidate="main"\\)'):
        store.drop("main")  # a candidate name passed as the tensor name
    with pytest.raises(EditError):
        store.drop("model.language_model.layers.0.mlp.down_proj.weight")
    assert store.list() == {"main": [DOWN]}
    store.drop(DOWN)
    assert store.list() == {}


def test_corrupt_rows():
    w = torch.randn(32, 16, dtype=torch.bfloat16)
    bad = corrupt_rows(w, start=10, count=8, scale_sigma=200, seed=1)
    assert torch.equal(bad[:10], w[:10]) and torch.equal(bad[18:], w[18:])
    assert bad[10:18].float().std() > 50 * w.float().std()
    assert torch.equal(bad, corrupt_rows(w, start=10, count=8, scale_sigma=200, seed=1))
    with pytest.raises(ValueError):
        corrupt_rows(w, start=30, count=8)
