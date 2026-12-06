import json
import subprocess
import sys
import time

import pytest

from minimol.decision_lora import fingerprint
from minimol.training.decision_workflow import StagePlan, run_stage


def plan(tmp_path, jobs):
    source=tmp_path/'source.txt'
    source.write_text('frozen')
    value={'version':2,'gpu':'','journal_dir':'journal','input_hashes':{'source.txt':fingerprint(source)},
           'max_wall_seconds':10,'jobs':jobs}
    target=tmp_path/'plan.json'
    target.write_text(json.dumps(value))
    return target


def job(name, code, output, timeout=3):
    return {'name':name,'argv':[sys.executable,'-c',code],'timeout_seconds':timeout,'expected_outputs':[output]}


def test_completed_resume_verifies_receipts_without_replaying(tmp_path):
    p=plan(tmp_path,[job('one',"from pathlib import Path; Path('output.json').write_text('{}'); Path('count').write_text('once')",'output.json')])
    first=run_stage(p,workspace=tmp_path)
    second=run_stage(p,workspace=tmp_path,resume=True)
    assert first['status']==second['status']=='completed'
    assert len(second['attempts'])==1
    assert (tmp_path/'count').read_text()=='once'
    (tmp_path/'output.json').write_text('{"modified":true}')
    with pytest.raises(ValueError,match='completed artifact changed'):
        run_stage(p,workspace=tmp_path,resume=True)


def test_failed_stage_resumes_only_unfinished_job(tmp_path):
    code="from pathlib import Path; import sys; sys.exit(3) if not Path('allow').exists() else Path('second.json').write_text('{}')"
    p=plan(tmp_path,[job('first',"from pathlib import Path; Path('first.json').write_text('{}')",'first.json'),
                     job('second',code,'second.json')])
    with pytest.raises(subprocess.CalledProcessError):
        run_stage(p,workspace=tmp_path)
    (tmp_path/'allow').touch()
    result=run_stage(p,workspace=tmp_path,resume=True)
    assert result['status']=='completed'
    assert [a['job'] for a in result['attempts']]==['first','second','second']


def test_input_changes_detected_before_dependent_job(tmp_path):
    p=plan(tmp_path,[job('mutator',"from pathlib import Path; Path('source.txt').write_text('changed'); Path('first.json').write_text('{}')",'first.json'),
                     job('next',"from pathlib import Path; Path('second.json').write_text('{}')",'second.json')])
    with pytest.raises(ValueError,match='frozen input changed'):
        run_stage(p,workspace=tmp_path)
    assert not (tmp_path/'second.json').exists()


def test_timeout_cleans_process_and_records_attempt(tmp_path):
    p=plan(tmp_path,[job('sleep','import time; time.sleep(30)','unused.json',timeout=.1)])
    started=time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_stage(p,workspace=tmp_path)
    state=json.loads((tmp_path/'journal/status.json').read_text())
    assert state['status']=='failed' and state['child'] is None
    assert state['attempts'][0]['elapsed_seconds']>=.1
    assert time.monotonic()-started<6


def test_plan_cannot_overwrite_frozen_input(tmp_path):
    p=plan(tmp_path,[job('bad','pass','source.txt')])
    with pytest.raises(ValueError,match='overwrite frozen inputs'):
        StagePlan.model_validate_json(p.read_text())


def test_successful_leader_cannot_leave_worker_running(tmp_path):
    code=("import subprocess,sys,json; from pathlib import Path; "
          "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
          "Path('output.json').write_text(json.dumps({'pid':child.pid}))")
    p=plan(tmp_path,[job('spawns_worker',code,'output.json')])
    result=run_stage(p,workspace=tmp_path)
    assert result['status']=='completed'
    pid=json.loads((tmp_path/'output.json').read_text())['pid']
    from minimol.training.decision_workflow import _start_token
    for _ in range(30):
        if _start_token(pid) is None:
            break
        time.sleep(.01)
    assert _start_token(pid) is None
