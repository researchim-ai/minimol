import json
import runpy
import sys
import time
from types import SimpleNamespace

import minimol.evaluation.decision_repair as receipts


def test_follower_waits_for_parent_journal_creation(tmp_path, monkeypatch):
    parent, out = tmp_path/'parent', tmp_path/'out'
    parent.mkdir()
    calls = []
    state = {'status': 'completed', 'elapsed_seconds': 0}

    def publish_journal(seconds):
        calls.append(seconds)
        journal = parent/'execution/status.json'
        journal.parent.mkdir(parents=True)
        journal.write_text(json.dumps(state))

    monkeypatch.setattr(time, 'sleep', publish_journal)
    monkeypatch.setattr(receipts, 'verify_receipts', lambda _: (SimpleNamespace(max_wall_seconds=100), state))
    monkeypatch.setattr(sys, 'argv', ['follow', '--parent', str(parent), '--out', str(out)])
    runpy.run_path('scripts/follow_reg_architecture_v2.py', run_name='__main__')
    assert calls == [15]
    assert json.loads((out/'status.json').read_text())['status'] == 'NO_GO_BUDGET'
    assert not (out/'execution_plan.json').exists()
