import pytest


def test_hf_lora_cpu_resume_preserves_weights_optimizer_rng(tmp_path):
    pytest.importorskip('peft')
    pytest.importorskip('transformers')
    from minimol.training.decision_resume import prove_cpu_resume
    result=prove_cpu_resume(tmp_path/'proof')
    assert result['weights_changed'] is True
    assert result['bit_exact'] is True
    assert result['max_absolute_difference']==0
