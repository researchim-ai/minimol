import copy

import pandas as pd
import pytest

from minimol.hub import core
from minimol.hub.core import Source, digest, read_json, write_json
from minimol.research_specs import (
    ArtifactManifest,
    DatasetSpec,
    TaskSpec,
    build,
    dataset_spec,
    preflight,
    validate_bundle,
    verify_artifact,
)
from minimol.tracking import sha256_file


@pytest.fixture
def assembly_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(core, 'WORKSPACE', tmp_path)
    def create(name='molecules', *, rna=False, defect=None):
        root = tmp_path/f'data/processed/{name}'
        root.mkdir(parents=True)
        source = Source(id='fixture.rna' if rna else 'fixture.molecule', domain='sequence' if rna else 'molecule',
                        title='Test fixture', url='https://example.org/fixture', citation='synthetic unit fixture only', version='v1',
                        license='unit-test fixture', license_evidence='test fixture', reviewed_on='2026-12-01', decision='LOCAL_USE',
                        adapter='geo_utr' if rna else 'tdc', kind='regression' if rna else 'binary', endpoint='test', assay_id='test')
        for split, indices in [('train', range(6)), ('validation', range(6, 10))]:
            rows = []
            for i in indices:
                row = dict(record_id=f'r{i}', entity_id=f'e{i}', group_id=f'g{i}', split=split,
                           smiles='C'*(i+1), sequence=f'{i:05b}'.translate(str.maketrans('01', 'AC'))+'A'*45,
                           value=float(i % 2), assay_id='test', target_id=None, endpoint='test', units='native',
                           relation='=', label_kind='experimental_fit' if rna else 'experimental_measurement',
                           source_id=source.id, source_version=source.version)
                if rna:
                    row.update(chemistry='unmodified_U', sequence_alphabet='directional ACGT RNA', cds_context='ATGGGCGAA', cell='HEK293')
                if defect and split == 'validation':
                    defect(row, i)
                rows.append(row)
            pd.DataFrame(rows).to_parquet(root/f'{split}.parquet', index=False)
        (root/'test.parquet').write_bytes(b'test must not be parsed')
        manifest = dict(schema='minimol_assembly_v1', source=source.model_dump(), source_payload_sha256='1'*64,
                        files={p.name: sha256_file(p) for p in root.iterdir()}, split_policy='fixture group split', rights='unit fixture only')
        if rna:
            manifest['biopolymer'] = 'RNA'
        manifest['identity'] = digest(manifest)
        write_json(root/'manifest.json', manifest)
        return root
    return create


def test_real_schema_linkage_and_no_test_label_reads(assembly_factory, tmp_path, monkeypatch):
    root = assembly_factory()
    original = pd.read_parquet
    def guarded(path, *args, **kwargs):
        assert path.name in {'train.parquet', 'validation.parquet'}
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', guarded)
    out = tmp_path/'artifacts/contract'
    result = build(root, out)
    assert result['backend'] == 'molecular_baseline' and not result['test_labels_read']
    bundle = read_json(out/'bundle.json')
    d, t, e = validate_bundle(bundle)
    assert t.dataset_identity == digest(d.model_dump()) and e.task_identity == digest(t.model_dump())
    checked = preflight(out/'bundle.json')
    assert checked['request']['operation'] == 'ml.baseline'
    assert checked['output_units'] == 'native'
    assert ArtifactManifest.model_validate(read_json(out/'artifact_manifest.json')).role == 'research_contract'
    assert verify_artifact(out)['role'] == 'research_contract'
    with pytest.raises(ValueError, match='preserve'):
        build(root, out)
    changed = copy.deepcopy(bundle)
    changed['task']['dataset_identity'] = '0'*64
    changed['identity'] = digest({k: v for k, v in changed.items() if k != 'identity'})
    with pytest.raises(ValueError, match='reference mismatch'):
        validate_bundle(changed)
    (root/'train.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError, match='assembly file changed'):
        preflight(out/'bundle.json')


@pytest.mark.parametrize('defect,match', [
    (lambda r, i: r.update(group_id='g0' if i == 6 else f'g{i}'), 'overlap'),
    (lambda r, i: r.update(smiles='C'), 'overlap'),
    (lambda r, i: r.update(units='other'), 'context mismatch'),
    (lambda r, i: r.update(relation='<'), 'context mismatch'),
    (lambda r, i: r.update(value=None), 'complete explicit'),
    (lambda r, i: r.update(value=2.), 'binary classes'),
    (lambda r, i: r.update(split='test'), 'split mismatch'),
])
def test_dataset_contract_rejects_leakage_and_implicit_pooling(assembly_factory, defect, match):
    with pytest.raises(ValueError, match=match):
        dataset_spec(assembly_factory(defect=defect))


def test_rna_directional_contract_and_backend_guard(assembly_factory, tmp_path):
    root = assembly_factory(rna=True)
    out = tmp_path/'artifacts/rna'
    build(root, out)
    checked = preflight(out/'bundle.json')
    assert checked['modality'] == 'rna' and checked['request']['operation'] == 'rna.baseline'
    assert read_json(out/'bundle.json')['dataset']['input_field'] == 'sequence'
    with pytest.raises(ValueError, match='molecular modality'):
        build(root, tmp_path/'artifacts/wrong', backend='molecular_baseline')
    with pytest.raises(ValueError, match='directional50nt'):
        dataset_spec(assembly_factory('bad_rna', rna=True, defect=lambda r, i: r.update(sequence='ACGU')))


def test_objective_and_artifact_paths_are_explicit():
    with pytest.raises(ValueError, match='metrics/direction'):
        TaskSpec(id='x', dataset_identity='0'*64, modality='molecule', target_kind='binary',
                 primary_metric='mae', direction='minimize', metrics=['mae'])
    with pytest.raises(ValueError, match='relative artifact'):
        ArtifactManifest(role='research_contract', dataset_identity='0'*64, task_identity='1'*64,
                         experiment_identity='2'*64, files={'../outside': '3'*64}, rights='fixture', code_sha256='4'*64)


@pytest.mark.parametrize('change,match', [
    (lambda d: d['source'].update(decision='REVIEW_REQUIRED'), 'requires review'),
    (lambda d: d['context'].update(relation=['<']), 'censored labels'),
    (lambda d: d['context'].update(label_kind=['teacher_prediction']), 'synthetic labels'),
    (lambda d: d.update(modality='vlm'), 'molecule'),
])
def test_context_and_source_rights_cannot_be_silently_overridden(assembly_factory, change, match):
    payload = dataset_spec(assembly_factory()).model_dump()
    change(payload)
    with pytest.raises(ValueError, match=match):
        DatasetSpec.model_validate(payload)


def test_successful_process_does_not_promote_incomplete_model(assembly_factory, tmp_path, monkeypatch):
    from minimol import research
    from minimol.research_specs import run
    root = assembly_factory()
    contract = tmp_path/'artifacts/contract'
    build(root, contract)
    frozen = read_json(contract/'bundle.json')
    out = tmp_path/'artifacts/incomplete'
    def incomplete(request, destination):
        destination.mkdir(parents=True)
        report = dict(status='SUCCEEDED', exit_code=0)
        write_json(destination/'report.json', report)
        write_json(destination/'model/report.json', dict(status='INCOMPLETE_NO_FULL_EPOCH',
                   assembly_identity=frozen['dataset']['assembly_identity'], files={}))
        return report
    monkeypatch.setattr(research, 'execute', incomplete)
    result = run(contract/'bundle.json', out)
    assert result['status'] == 'SUCCEEDED'
    assert result['experiment_result']['status'] == 'INCOMPLETE'
    assert verify_artifact(out)['role'] == 'experiment_run'
    (out/'model/report.json').write_text('{}')
    with pytest.raises(ValueError, match='artifact files changed'):
        verify_artifact(out)


def test_neural_experiment_pins_reference_before_training(assembly_factory, tmp_path):
    root = assembly_factory()
    reference = tmp_path/'artifacts/reference'
    reference.mkdir(parents=True)
    frame = pd.read_parquet(root/'validation.parquet')
    frame.to_parquet(reference/'validation_predictions.parquet', index=False)
    write_json(reference/'report.json', dict(schema='minimol_baseline_v1', assembly_identity=read_json(root/'manifest.json')['identity'],
               files={'validation_predictions.parquet': sha256_file(reference/'validation_predictions.parquet')}))
    out = tmp_path/'artifacts/contract'
    build(root, out, backend='molecular_mlp', reference=reference)
    assert preflight(out/'bundle.json')['request']['operation'] == 'ml.neural'
    (reference/'report.json').write_text('{}')
    with pytest.raises(ValueError, match='reference report changed'):
        preflight(out/'bundle.json')
