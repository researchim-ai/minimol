import hashlib
import json
from pathlib import Path

import pytest

from minimol.decision_lora import canonical, fingerprint, generate_policy_benchmark, load_records
from minimol.evaluation.decision_benchmark import evaluate
from minimol.evaluation.decision_readiness import QualityPolicy, audit_frozen_stage, readiness


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def stage(tmp_path):
    root=tmp_path/'stage'
    root.mkdir()
    data=root/'train_dev_cal.jsonl'
    generate_policy_benchmark(data,40)
    all_records=[r for r in load_records(data) if r.split!='test']
    data.write_text(''.join(canonical(r.model_dump())+'\n' for r in all_records))
    records=[r for r in load_records(data) if r.split=='development']
    digest=fingerprint(data)
    write(root/'manifest.json',{'data_sha256':digest})
    write(root/'execution_plan.json',{'input_hashes':{str(data):digest}})
    write(root/'execution/status.json',{'status':'completed','plan_sha256':fingerprint(root/'execution_plan.json')})
    candidate=[{'id':r.id,'codes':[o.code for o in r.options],
                'probabilities':[float(o.code==r.answer) for o in r.options]} for r in records]
    baseline=[{'id':r.id,'codes':[o.code for o in r.options],
                'probabilities':[1/len(r.options)]*len(r.options)} for r in records]
    write(root/'initial_metrics.json',{'data_sha256':digest,'split':'development','metrics':evaluate(records,baseline),'predictions':baseline})
    runs,reports=[],{}
    for seed in [11,23]:
        run=root/f'seed{seed}'
        weight=run/'adapter/adapter_model.safetensors'
        weight.parent.mkdir(parents=True)
        weight.write_bytes(str(seed).encode())
        write(run/'run.json',{'signature':{'seed':seed,'out':str(run),'rank':2,'data_sha256':digest}})
        write(run/'status.json',{'status':'completed'})
        raw=root/f'raw{seed}.json'
        write(raw,{'scoring_identity':{'adapter_sha256':fingerprint(weight)}})
        report={'data_sha256':digest,'split':'development','metrics':evaluate(records,candidate),
                'predictions':candidate,'source':str(raw)}
        write(run/'quality_metrics.json',report)
        if seed==11:
            write(root/'candidate_metrics.json',report)
        runs.append(str(run))
        reports[str(run)]=str(run/'quality_metrics.json')
    identity=json.loads((root/'raw11.json').read_text())['scoring_identity']
    version='minimol-decision-'+hashlib.sha256(canonical(identity).encode()).hexdigest()[:12]
    write(root/'consistency.json',{'data_sha256':digest,'model_version':version,'groups':4,'metrics':{name:{'semantic_consistency':1.}
          for name in ['reverse_options','rotate_codes','irrelevant_note','injected_note']}})
    write(root/'sdk_api_smoke.json',{'sdk_api_parity':True,'model_version':version})
    write(root/'semantics.json',{'data_sha256':digest,'model_version':version,'groups':4,
          'batch_equivalence_rate':1.,'threshold_monotonicity_rate':1.})
    policy=QualityPolicy(required_baselines=['initial_adapter'],min_groups=2,min_seeds=2,min_consistency_groups=2,
                         required_tasks=['synthetic_policy/constrained_choice'])
    return root,runs,reports,policy


def test_good_development_does_not_automatically_clear_release(stage):
    root,runs,reports,policy=stage
    result=readiness(root,policy=policy,seed_runs=runs,seed_reports=reports)
    assert result['development_decision']=='GO_FOR_LOCKED_EVALUATION'
    assert result['release_decision']=='NOT_READY'
    assert result['gates']['license_clearance']['status']=='PENDING'


def test_missing_seed_evaluations_and_empty_consistency_cannot_pass(stage):
    root,runs,reports,policy=stage
    Path(reports[runs[1]]).unlink()
    write(root/'consistency.json',{'metrics':{}})
    result=readiness(root,policy=policy,seed_runs=runs,seed_reports=reports)
    assert result['gates']['seeds']['status']=='PENDING'
    assert result['gates']['consistency']['status']=='PENDING'
    assert result['release_decision']=='NOT_READY'


def test_source_drift_is_a_failed_gate(stage):
    root,_,_,_=stage
    with (root/'train_dev_cal.jsonl').open('a') as handle:
        handle.write('\n')
    assert audit_frozen_stage(root)['status']=='FAIL'


def test_tampered_aggregates_are_rejected(stage):
    root,runs,reports,policy=stage
    value=json.loads((root/'candidate_metrics.json').read_text())
    value['metrics'][policy.primary_task]['accuracy']=.123
    write(root/'candidate_metrics.json',value)
    with pytest.raises(ValueError,match='aggregate metrics'):
        readiness(root,policy=policy,seed_runs=runs,seed_reports=reports)


def test_duplicate_adapter_does_not_count_as_independent_seed(stage):
    root,runs,reports,policy=stage
    path0=Path(runs[0])/'adapter/adapter_model.safetensors'
    path1=Path(runs[1])/'adapter/adapter_model.safetensors'
    path1.write_bytes(path0.read_bytes())
    result=readiness(root,policy=policy,seed_runs=runs,seed_reports=reports)
    assert result['gates']['seeds']['status']=='FAIL'
    assert result['release_decision']=='NOT_READY'


def test_nan_consistency_cannot_pass(stage):
    root,runs,reports,policy=stage
    value=json.loads((root/'consistency.json').read_text())
    value['metrics']['rotate_codes']['semantic_consistency']=float('nan')
    write(root/'consistency.json',value)
    result=readiness(root,policy=policy,seed_runs=runs,seed_reports=reports)
    assert result['gates']['consistency']['status']=='FAIL'


def test_unbound_review_receipt_is_not_release_clearance(stage):
    root,runs,reports,policy=stage
    identity=json.loads((root/'raw11.json').read_text())['scoring_identity']
    receipt=root/'review.json'
    write(receipt,{'kind':'license_clearance','approved':True,'reviewed_by':'test-reviewer',
                   'candidate_adapter_sha256':identity['adapter_sha256']})
    result=readiness(root,policy=policy,seed_runs=runs,seed_reports=reports,
                     release_evidence={'license_clearance':{'path':str(receipt),'sha256':fingerprint(receipt)}})
    assert result['gates']['license_clearance']['status']=='PENDING'


def test_primary_uses_strongest_declared_comparator(stage):
    root,runs,reports,policy=stage
    extra=root/'strong_baseline.json'
    extra.write_text((root/'candidate_metrics.json').read_text())
    policy=policy.model_copy(update={'required_baselines':['initial_adapter','extra']})
    result=readiness(root,policy=policy,seed_runs=runs,seed_reports=reports,baseline_reports={'extra':extra})
    assert result['gates']['baseline_registry']['strongest_primary_baseline']=='extra'
    assert result['gates']['primary']['status']=='FAIL'
    assert result['development_decision']=='NO_GO'


def test_missing_required_comparator_cannot_be_ignored(stage):
    root,runs,reports,policy=stage
    policy=policy.model_copy(update={'required_baselines':['initial_adapter','missing']})
    result=readiness(root,policy=policy,seed_runs=runs,seed_reports=reports)
    assert result['gates']['baseline_registry']['status']=='PENDING'
    assert result['development_decision']=='INCONCLUSIVE'
