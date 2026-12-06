import pytest

from minimol import research_llm_pilot as pilot
from minimol.hub.core import write_json


class Tokenizer:
    eos_token_id = 1
    chat_template = "native <|im_end|> boundary"

    def get_vocab(self):
        return {"<|im_end|>": 2}

    def apply_chat_template(self, *a, **kw):
        return [9, 2, 9, 2, 3]

    def decode(self, ids):
        return "\n" if ids == [3] else "invalid trailing text"


def test_native_turn_boundary_is_distinct_from_base_eos():
    assert pilot.turn_end_ids(Tokenizer()) == [1, 2]
    t = Tokenizer()
    t.chat_template = "unreviewed"
    with pytest.raises(ValueError, match="native Qwen"):
        pilot.turn_end_ids(t)
    t = Tokenizer()
    t.decode = lambda ids: "extra assistant content"
    with pytest.raises(ValueError, match="terminate"):
        pilot.turn_end_ids(t)


def test_explicit_device_must_match_saved_config_without_touching_gpu(tmp_path, monkeypatch):
    import minimol.hub.core as core

    monkeypatch.setattr(core, "WORKSPACE", tmp_path)
    run = tmp_path / "artifacts/model"
    run.mkdir(parents=True)
    write_json(run / "config.json", dict(device="cuda:0"))
    with pytest.raises(ValueError, match="explicit device"):
        pilot.admit(run, "cpu")
    with pytest.raises(ValueError, match="GPU0"):
        pilot.admit(run, "cuda:1")


def test_response_likelihood_uses_only_completion_and_correct_shift():
    from types import SimpleNamespace

    import torch

    from minimol import research_llm_binary as binary

    logits = torch.zeros(1, 3, 4)
    logits[0, 0, 2] = 2.0
    logits[0, 1, 3] = 3.0

    class Model:
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=logits)

    value = binary.loglikelihood(Model(), [1, 2, 3], 1, "cpu")
    expected = logits[0, :2].log_softmax(-1)[[0, 1], [2, 3]].sum().item()
    assert value == pytest.approx(expected)
