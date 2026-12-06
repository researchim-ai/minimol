"""One fixed assessment; save all predictions before decoding holdout labels."""

import argparse
import shutil

import joblib
import numpy as np
import pandas as pd

from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.solv_context_runtime import encode, predict
from minimol.tracking import sha256_file


def interval(y, a, b, groups, repetitions=10000):
    """Paired family-cluster percentile bootstrap of micro MAE difference."""
    _, ids = np.unique(groups, return_inverse=True)
    delta = np.bincount(ids, weights=np.abs(a-y)-np.abs(b-y))
    counts = np.bincount(ids)
    rng = np.random.default_rng(20261204)
    draws = rng.integers(len(counts), size=(repetitions, len(counts)))
    samples = delta[draws].sum(1)/counts[draws].sum(1)
    return np.quantile(samples, [.025, .975]).tolist()


def run(config, out):
    c = read_json(config)
    for path, digest in c['pins'].items():
        if sha256_file(WORKSPACE/path) != digest:
            raise ValueError('frozen assessment dependency changed')
    confirmation = WORKSPACE/c['confirmation']
    if not read_json(confirmation/'report.json')['holdout_eval_gate']:
        raise ValueError('three-seed validation gate required')
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    write_json(out/'assessment_protocol.json', c)
    bundle = out/'bundle'
    bundle.mkdir()
    screen, followup = WORKSPACE/c['screen'], WORKSPACE/c['followup']
    for seed in [11, 29, 47]:
        shutil.copy2((confirmation if seed == 47 else followup)/f'seed{seed}.pt', bundle/f'seed{seed}.pt')
    shutil.copy2(followup/'normalization.json', bundle/'normalization.json')
    shutil.copy2(WORKSPACE/'LICENSE-WEIGHTS', bundle/'LICENSE')
    shutil.copy2(WORKSPACE/'LICENSES/BigSolDB22_Source_Review_v1.md', bundle/'DATA_SOURCE_NOTICE.md')
    write_json(bundle/'manifest.json', dict(schema='minimol_solv_context_bundle_v1',
        weights_license='Apache-2.0', source_license='CC-BY-4.0', parameters_single=215170,
        parameters_ensemble=645510, single_seed=11, ensemble_seeds=[11,29,47],
        ensemble_aggregation='arithmetic mean of clipped log10 mole fraction predictions',
        scope='Stable equilibrium solid phase; identity of polymorph not encoded. 200..500K. No uncertainty guarantee.',
        code_pins={p: h for p,h in c['pins'].items() if p.startswith('src/')},
        files={p.name:sha256_file(p) for p in bundle.iterdir()}))
    root = WORKSPACE/c['data']
    report = read_json(root/'report.json')
    path = root/'holdout_inputs.parquet'
    if sha256_file(path) != report['files'][path.name]:
        raise ValueError('holdout inputs changed')
    inputs = pd.read_parquet(path)
    rows = inputs[['solute_smiles','solvent_smiles','temperature_K']].to_dict('records')
    single = np.array([r['log10_mole_fraction'] for r in predict(bundle, rows)])
    ensemble = np.array([r['log10_mole_fraction'] for r in predict(bundle, rows, True)])
    state = read_json(bundle/'normalization.json')
    x, part = encode(rows, state)
    # Only the locally fitted, hash-pinned control is deserialized.
    model = joblib.load(screen/'extra_trees.joblib')
    control = np.minimum(model.predict(base.control_features(x,part))*state['target_scale']+state['target_mean'],0.)
    predpath = out/'holdout_predictions.npz'
    np.savez(predpath, record_id=inputs.record_id.to_numpy(str), single=single, ensemble=ensemble, control=control)
    prediction_hash = sha256_file(predpath)
    # First outcome access in this assessment occurs after persisted predictions.
    path = root/'holdout_labels.parquet'
    if sha256_file(path) != report['files'][path.name]:
        raise ValueError('holdout labels changed')
    labels = pd.read_parquet(path)
    if not np.array_equal(inputs.record_id,labels.record_id):
        raise ValueError('holdout alignment changed')
    frame = inputs.assign(value=labels.value.to_numpy(float))
    y = frame.value.to_numpy(float)
    ci = interval(y,single,control,frame.family_id.to_numpy(str))
    result = dict(schema='minimol_solv_context_assessment_v1', holdout_consumed=True,
        rows=len(frame), families=frame.family_id.nunique(), solutes=frame.solute_smiles.nunique(),
        primary='fixed seed11 minus validation-selected ExtraTrees; micro MAE',
        single=base.scores(frame,single), ensemble=base.scores(frame,ensemble), control=base.scores(frame,control),
        paired_cluster_mae_delta_ci95=ci, primary_superiority_supported=ci[1]<0,
        ensemble_cluster_mae_delta_ci95=interval(y,ensemble,control,frame.family_id.to_numpy(str)),
        predictions_sha256=prediction_hash, predictions_saved_before_labels=True,
        study_independent=False, limitations=['solute-family holdout; shared publications across splits',
        'preparation QC read all outcomes; no earlier model scoring',
        'no claim of universal superiority or polymorph-specific predictions'],
        files={str(p.relative_to(out)):sha256_file(p) for p in out.rglob('*') if p.is_file()})
    write_json(out/'report.json', result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    run(args.config,args.out)


if __name__=='__main__':
    main()
