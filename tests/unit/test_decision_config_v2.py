import math

import pytest

from minimol.training.decision_config import resolve_decision_run


def test_single_validated_default_table_and_rank_scaling():
    assert resolve_decision_run({'rank':8})['alpha']==16
    assert resolve_decision_run({'eval_steps':2})['eval_steps']==2


@pytest.mark.parametrize('payload',[{'lr':math.nan},{'lr':math.inf},{'rank':True},{'max_steps':0},
                                    {'eval_steps':0},{'batch_size':0},{'epochs':-1},{'unknown':1}])
def test_invalid_training_configs_fail_before_model_loading(payload):
    with pytest.raises(ValueError):
        resolve_decision_run(payload)


def test_cli_overrides_yaml_without_loading_model(monkeypatch,tmp_path):
    import importlib.util
    import sys
    from pathlib import Path

    import yaml

    spec=importlib.util.spec_from_file_location('decision_runner_v2_test',Path('scripts/tune_decision_lora_v2.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config=tmp_path/'config.yaml'
    config.write_text(yaml.safe_dump({'rank':16,'alpha':None,'seed':11,'lr':.0003}))
    called=[]
    monkeypatch.setattr(module,'train',lambda args:called.append(args))
    monkeypatch.setattr(sys,'argv',['runner','train','--data','not_loaded.jsonl','--out',str(tmp_path/'out'),
                                   '--config',str(config),'--rank','8','--seed','23'])
    module.main()
    assert len(called)==1
    assert called[0].rank==8 and called[0].seed==23
    assert called[0].resolved['alpha']==16 and called[0].lr==.0003
    assert not (tmp_path/'out').exists()
