import json

import pandas as pd
import pytest
from test_research_specs import assembly_factory as assembly_factory

from minimol.hub.core import digest, read_json, write_json
from minimol.research_data import export, read_lines, score, training_rows, verify, write_lines
from minimol.research_specs import build
from minimol.tracking import sha256_file


@pytest.fixture
def exported(assembly_factory, tmp_path):
    root = assembly_factory()
    contract = tmp_path/'artifacts/contract'
    build(root, contract)
    out = tmp_path/'artifacts/export'
    export(contract/'bundle.json', out)
    return out, tmp_path, root, contract


def test_export_preserves_measured_targets_context_and_separate_validation(exported):
    out, _, root, _ = exported
    assert verify(out)['rows'] == dict(train=6, validation=4)
    original = pd.read_parquet(root/'train.parquet').set_index('record_id')
    for row in training_rows(out):
        prompt = json.loads(row['messages'][1]['content'])
        target = json.loads(row['messages'][2]['content'])
        assert target == dict(prediction=original.loc[row['source_record_id'], 'value'])
        assert prompt['units'] == 'native' and prompt['measurement_context']['assay_id'] == 'test'
        assert 'target' not in prompt and 'prediction' not in prompt and 'value' not in prompt['measurement_context']
        assert row['provenance']['source_payload_sha256'] == '1'*64
    for row in read_lines(out/'validation_prompts.jsonl'):
        assert [m['role'] for m in row['messages']] == ['system', 'user']
        assert 'target' not in row and 'prediction' not in row
    assert read_json(out/'manifest.json')['rights'] == 'unit fixture only'


def test_training_loader_never_opens_private_targets(exported, monkeypatch):
    from minimol import research_data
    out, _, _, _ = exported
    original = research_data.read_lines
    def guarded(path):
        assert path.name != 'validation_answers.jsonl'
        return original(path)
    monkeypatch.setattr(research_data, 'read_lines', guarded)
    assert len(list(training_rows(out))) == 6
    with pytest.raises(ValueError, match='before private'):
        list(training_rows(out, split='validation'))


def test_limits_are_deterministic_without_rewriting_splits(exported):
    out, workspace, _, contract = exported
    for name in ['limited_a', 'limited_b']:
        export(contract/'bundle.json', workspace/f'artifacts/{name}', max_train=3, max_validation=2)
    a, b = [workspace/f'artifacts/{name}' for name in ['limited_a', 'limited_b']]
    assert (a/'train.jsonl').read_bytes() == (b/'train.jsonl').read_bytes()
    full_ids = [r['id'] for r in read_lines(out/'train.jsonl')]
    assert [r['id'] for r in read_lines(a/'train.jsonl')] == full_ids[:3]
    assert not read_json(a/'manifest.json')['splits']['train']['complete']
    assert verify(a)['rows'] == dict(train=3, validation=2)


def test_source_replay_detects_forged_target_even_if_local_hashes_recomputed(exported):
    out, _, _, _ = exported
    rows = list(read_lines(out/'train.jsonl'))
    value = json.loads(rows[0]['messages'][2]['content'])['prediction']
    rows[0]['messages'][2]['content'] = json.dumps(dict(prediction=1-value))
    write_lines(out/'train.jsonl', rows)
    with pytest.raises(ValueError, match='file changed'):
        verify(out)
    manifest = read_json(out/'manifest.json')
    manifest['files']['train.jsonl'] = sha256_file(out/'train.jsonl')
    manifest.pop('identity')
    manifest['identity'] = digest(manifest)
    write_json(out/'manifest.json', manifest)
    with pytest.raises(ValueError, match='differ from measured source'):
        verify(out)


def test_binary_scoring_is_id_aligned_and_rejects_partial_or_bad_answers(exported):
    out, workspace, _, _ = exported
    targets = list(read_lines(out/'validation_answers.jsonl'))
    predictions = workspace/'artifacts/predictions.jsonl'
    write_lines(predictions, [dict(id=r['id'], response=json.dumps(dict(prediction=r['target']))) for r in targets[::-1]])
    result = score(out, predictions, workspace/'artifacts/perfect.json')
    assert result['status'] == 'SCORED' and result['metrics']['auroc'] == 1 and result['metrics']['brier'] == 0
    write_lines(predictions, [dict(id=targets[0]['id'], prediction=True)])
    result = score(out, predictions, workspace/'artifacts/partial.json')
    assert result['status'] == 'NOT_SCORABLE' and result['metrics'] is None
    assert len(result['missing_ids']) == 3 and result['invalid_ids'] == [targets[0]['id']]
    write_lines(predictions, [dict(id=targets[0]['id'], prediction=0)]*2)
    with pytest.raises(ValueError, match='duplicate'):
        score(out, predictions, workspace/'artifacts/duplicate.json')
    write_lines(predictions, [dict(id='unknown', prediction=0)])
    with pytest.raises(ValueError, match='unknown'):
        score(out, predictions, workspace/'artifacts/unknown.json')


@pytest.mark.parametrize('bad', ['I think 1', '{"prediction":NaN}', '{"prediction":2}', '{"prediction":0,"reason":"x"}', '{"prediction":0,"prediction":1}'])
def test_strict_llm_response_contract(exported, bad):
    out, workspace, _, _ = exported
    targets = list(read_lines(out/'validation_answers.jsonl'))
    predictions = workspace/'artifacts/predictions.jsonl'
    write_lines(predictions, [dict(id=r['id'], response=bad) for r in targets])
    result = score(out, predictions, workspace/'artifacts/score.json')
    assert result['status'] == 'NOT_SCORABLE' and result['valid_coverage'] == 0


def test_rna_context_and_regression_scoring(assembly_factory, tmp_path):
    root = assembly_factory(rna=True)
    contract, out = tmp_path/'artifacts/rna_contract', tmp_path/'artifacts/rna_export'
    build(root, contract)
    export(contract/'bundle.json', out)
    row = next(training_rows(out))
    prompt = json.loads(row['messages'][1]['content'])
    assert prompt['input']['modality'] == 'rna' and len(prompt['input']['value']) == 50
    assert prompt['measurement_context']['chemistry'] == 'unmodified_U'
    targets = list(read_lines(out/'validation_answers.jsonl'))
    predictions = tmp_path/'artifacts/predictions.jsonl'
    write_lines(predictions, [dict(id=r['id'], prediction=r['target']+.25) for r in targets])
    result = score(out, predictions, tmp_path/'artifacts/score.json')
    assert result['metrics']['mae'] == pytest.approx(.25) and result['metrics']['rmse'] == pytest.approx(.25)
    write_lines(predictions, [dict(id=r['id'], prediction=1e308) for r in targets])
    result = score(out, predictions, tmp_path/'artifacts/huge_score.json')
    assert result['metrics']['mae'] == pytest.approx(1e308) and result['metrics']['spearman'] is None
