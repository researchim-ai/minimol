import importlib.util
import json
import sys
from pathlib import Path

import pytest


def module():
    spec=importlib.util.spec_from_file_location('decision_quality_cli_test',Path('scripts/report_decision_quality.py'))
    loaded=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_followup_source_drift_stops_before_evaluation(monkeypatch,tmp_path):
    cli=module()
    source=tmp_path/'source.py'
    source.write_text('changed')
    manifest=tmp_path/'followup.json'
    manifest.write_text(json.dumps({'input_hashes':{str(source):'0'*64}}))
    output=tmp_path/'quality/report.json'
    monkeypatch.setattr(sys,'argv',['quality','--stage',str(tmp_path/'stage'),'--out',str(output),
                                   '--followup-manifest',str(manifest)])
    with pytest.raises(ValueError,match='inputs changed'):
        cli.main()
    value=json.loads(output.read_text())
    assert value['watcher_status']=='inputs_changed'
    assert value['release_decision']=='NOT_READY'


def test_post_audits_do_not_start_while_training_runs(monkeypatch,tmp_path):
    cli=module()
    report={'development_decision':'INCONCLUSIVE','release_decision':'NOT_READY','gates':{},
            'workflow':{'status':'running','current_job':'train'}}
    monkeypatch.setattr(cli,'inspect',lambda *args,**kwargs:dict(report))
    launched=[]
    monkeypatch.setattr(cli.subprocess,'run',lambda *args,**kwargs:launched.append(args))
    output=tmp_path/'quality/report.json'
    monkeypatch.setattr(sys,'argv',['quality','--stage',str(tmp_path/'stage'),'--out',str(output),
                                   '--post-audits','--model-run',str(tmp_path/'run')])
    cli.main()
    assert not launched
    assert json.loads(output.read_text())['watcher_status']=='snapshot'


def test_post_audits_wait_for_comparator_workflow(monkeypatch,tmp_path):
    cli=module()
    report={'development_decision':'INCONCLUSIVE','release_decision':'NOT_READY','gates':{},
            'workflow':{'status':'completed','current_job':None}}
    monkeypatch.setattr(cli,'inspect',lambda *args,**kwargs:dict(report))
    launched=[]
    monkeypatch.setattr(cli.subprocess,'run',lambda *args,**kwargs:launched.append(args))
    auxiliary=tmp_path/'baseline_status.json'
    auxiliary.write_text(json.dumps({'status':'running'}))
    output=tmp_path/'quality/report.json'
    monkeypatch.setattr(sys,'argv',['quality','--stage',str(tmp_path/'stage'),'--out',str(output),
                                   '--post-audits','--model-run',str(tmp_path/'run'),
                                   '--baseline-journal',str(auxiliary)])
    cli.main()
    assert not launched
    assert json.loads(output.read_text())['baseline_workflow']['status']=='running'
