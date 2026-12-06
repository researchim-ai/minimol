"""Bounded TRAIN-only nested family development; no old validation/holdout reads."""

import argparse
import copy
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from torch import nn

from minimol import research_solv_context as base
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_bigsol_data import load
from minimol.tracking import sha256_file

RECIPES = ['pair_curve', 'pair_rows', 'concat_curve']
CURVE = ['solute_smiles', 'solvent_smiles', 'publication_id', 'solid_form_label']


class Model(base.ContextNet):
    def __init__(self, recipe):
        if recipe not in RECIPES:
            raise ValueError('predeclared recipe required')
        super().__init__('concat' if recipe == 'concat_curve' else 'pair_inverse_t', 128)
        self.fragment_dropout = nn.Dropout(.35)

    def forward(self, solute, solvent, temperature):
        solute = torch.cat([self.fragment_dropout(solute[:, :1024]), solute[:, 1024:]], 1)
        solvent = torch.cat([self.fragment_dropout(solvent[:, :1024]), solvent[:, 1024:]], 1)
        return super().forward(solute, solvent, temperature)


def split(frame, assignment, fold):
    if frame.record_id.duplicated().any() or assignment.record_id.duplicated().any():
        raise ValueError('duplicate records')
    if set(frame.record_id) != set(assignment.record_id):
        raise ValueError('fold coverage mismatch')
    assigned = assignment.set_index('record_id').loc[frame.record_id]
    if not np.array_equal(assigned.family_id, frame.family_id):
        raise ValueError('family identity mismatch')
    frame = frame.copy()
    frame['cv_fold'] = assigned.fold.to_numpy()
    if set(frame.cv_fold) != {0, 1, 2} or frame.groupby('family_id').cv_fold.nunique().max() != 1:
        raise ValueError('three grouped folds required')
    outer = frame.cv_fold == fold
    calibration = frame.family_id.map(lambda g: int(hashlib.sha256(
        (f'solv-context-calibration-v1:{fold}:'+g).encode()).hexdigest()[:16], 16) % 5 == 0)
    parts = dict(train=frame.loc[~outer & ~calibration].reset_index(drop=True),
                 calibration=frame.loc[~outer & calibration].reset_index(drop=True),
                 evaluation=frame.loc[outer].reset_index(drop=True))
    for role, part in parts.items():
        if part.empty:
            raise ValueError('empty nested partition')
        for other in parts:
            if role != other and (set(part.family_id) & set(parts[other].family_id) or
                                  set(part.solute_smiles) & set(parts[other].solute_smiles)):
                raise ValueError('nested family/solute leakage')
    return parts


def score(frame, values):
    result = base.scores(frame, values)
    errors = frame[CURVE].copy()
    errors['error'] = np.abs(frame.value.to_numpy(float)-values)
    result['curve_macro_mae'] = float(errors.groupby(CURVE, dropna=False).error.mean().mean())
    return result


def sample_indices(curves, length, recipe, rng):
    # Same number of samples and optimizer steps for all neural recipes.
    if recipe == 'pair_rows':
        selected = rng.choice(length, size=len(curves), replace=False)
    else:
        selected = np.array([rows[rng.integers(len(rows))] for rows in curves])
    rng.shuffle(selected)
    return selected


def fit(recipe, seed, parts, molecules, inputs, state, device, budget):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(recipe).to(device)
    x, ds = base.tensors(molecules, inputs, device)
    y = torch.from_numpy(((parts['train'].value.to_numpy(float)-state['target_mean']) /
                         state['target_scale']).astype(np.float32)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    curves = list(parts['train'].groupby(CURVE, sort=True, dropna=False).indices.values())
    best, best_score, best_epoch, history = None, float('inf'), 0, []
    start, stop, steps = time.monotonic(), 'epoch_cap', 0
    for epoch in range(1, budget['epochs']+1):
        model.train()
        selected = sample_indices(curves, len(y), recipe, rng)
        complete = True
        for offset in range(0, len(selected), budget['batch']):
            if time.monotonic()-start >= budget['fit_seconds']:
                complete = False
                break
            ids = torch.from_numpy(selected[offset:offset+budget['batch']]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.l1_loss(base.forward(model, x, ds['train'], ids), y[ids])
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        if not complete:
            stop = 'fit_time_cap'
            break
        # Evaluation fold is deliberately NOT used to select checkpoints.
        values = base.predict(model, x, ds['calibration'], state)
        mae = float(np.mean(np.abs(parts['calibration'].value.to_numpy(float)-values)))
        history.append(dict(epoch=epoch, calibration_mae=mae))
        if mae < best_score:
            best, best_score, best_epoch = copy.deepcopy(model.state_dict()), mae, epoch
        if epoch >= 20 and epoch-best_epoch >= 30:
            stop = 'calibration_patience'
            break
    if best is None:
        raise ValueError('no complete training epoch')
    model.load_state_dict(best)
    values = base.predict(model, x, ds['evaluation'], state)
    return dict(recipe=recipe, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
        completed_epochs=len(history), best_epoch=best_epoch, optimizer_steps=steps,
        samples_per_epoch=len(curves), calibration_mae=best_score, history=history,
        fit_seconds=time.monotonic()-start, stop=stop,
        status='FIT_COMPLETE' if len(history)>=5 else 'INSUFFICIENT_EPOCHS',
        evaluation=score(parts['evaluation'], values)), {k:v.cpu() for k,v in best.items()}, values


def summarize(frame, assignment, controls, candidates):
    control_folds = [score(frame.loc[assignment == fold], controls[assignment == fold]) for fold in range(3)]
    reference = dict(pooled=score(frame, controls), folds=control_folds,
                     mean_fold_mae=float(np.mean([r['mae'] for r in control_folds])))
    rows = {}
    for name, predictions in candidates.items():
        if len(predictions)!=2 or not all(np.isfinite(p).all() for p in predictions):
            raise ValueError('two complete finite seed predictions required')
        values = np.mean(predictions, axis=0)
        folds = [score(frame.loc[assignment == fold], values[assignment == fold]) for fold in range(3)]
        pooled = score(frame, values)
        relative = [1-a['mae']/b['mae'] for a,b in zip(folds, control_folds, strict=True)]
        mean = float(np.mean([r['mae'] for r in folds]))
        gain = 1-mean/reference['mean_fold_mae']
        passed = (gain >= .02 and min(relative) >= -.02 and pooled['mae'] < reference['pooled']['mae']
            and pooled['family_macro_mae'] <= reference['pooled']['family_macro_mae']
            and pooled['curve_macro_mae'] <= reference['pooled']['curve_macro_mae'])
        rows[name] = dict(pooled=pooled, folds=folds, mean_fold_mae=mean,
            mean_fold_relative_mae_gain=gain, fold_relative_mae_gains=relative, robustness_gate=bool(passed),
            aggregation='fixed arithmetic mean of seed11/29 clipped log predictions')
    return reference, rows


def run(config, out, device='cpu'):
    c = read_json(config)
    if c['schema']!='minimol_solv_context_cv_protocol_v1' or c['recipes']!=RECIPES or c['seeds']!=[11,29]:
        raise ValueError('fixed three-recipe/two-seed protocol required')
    if c['budget']!=dict(epochs=160, batch=1024, fit_seconds=90):
        raise ValueError('fixed compute bounds required')
    for path, digest in c['pins'].items():
        if sha256_file(WORKSPACE/path)!=digest:
            raise ValueError('frozen CV dependency changed')
    torch.set_num_threads(2)
    if device=='cuda:0':
        torch.cuda.set_per_process_memory_fraction(.15,0)
        torch.backends.cuda.matmul.allow_tf32=False
    elif device!='cpu':
        raise ValueError('CPU/GPU0 only')
    torch.use_deterministic_algorithms(True)
    _, loaded = load(c['data'], ('train',))
    frame = loaded['train']
    assignments = pd.read_parquet(WORKSPACE/c['folds'])
    # Enforce total, unique ID/family coverage before any fitting.
    parts_by_fold = [split(frame, assignments, fold) for fold in range(3)]
    outer_ids = assignments.set_index('record_id').loc[frame.record_id].fold.to_numpy()
    out = cache_destination(out, 'artifacts')
    out.mkdir(parents=True)
    write_json(out/'protocol.json', c)
    controls = np.full(len(frame), np.nan)
    candidates = {name:[np.full(len(frame),np.nan) for _ in c['seeds']] for name in RECIPES}
    all_rows, fold_metadata = [], []
    for fold, parts in enumerate(parts_by_fold):
        folder = out/f'fold{fold}'
        folder.mkdir()
        molecules, inputs, state = base.representation(parts)
        write_json(folder/'normalization.json', state)
        mask = outer_ids==fold
        if not np.array_equal(frame.loc[mask].record_id, parts['evaluation'].record_id):
            raise ValueError('evaluation ordering mismatch')
        fold_metadata.append(dict(fold=fold, partitions={r:dict(rows=len(f),families=f.family_id.nunique()) for r,f in parts.items()}))
        y = ((parts['train'].value.to_numpy(float)-state['target_mean'])/state['target_scale']).astype(np.float32)
        model = ExtraTreesRegressor(n_estimators=64,max_depth=16,min_samples_leaf=8,
            max_features=.25,n_jobs=2,random_state=11)
        start = time.monotonic()
        model.fit(base.control_features(molecules, inputs['train']),y)
        values = np.minimum(model.predict(base.control_features(molecules, inputs['evaluation']))*
                            state['target_scale']+state['target_mean'],0.)
        controls[mask] = values
        joblib.dump(model, folder/'extra_trees.joblib')
        control_row=dict(fold=fold,control='extra_trees',fit_seconds=time.monotonic()-start,evaluation=score(parts['evaluation'],values))
        write_json(folder/'control.json',control_row)
        print(json.dumps(control_row),flush=True)
        for name in RECIPES:
            for i, seed in enumerate(c['seeds']):
                row, weights, values = fit(name,seed,parts,molecules,inputs,state,device,c['budget'])
                row['fold'] = fold
                candidates[name][i][mask] = values
                torch.save(weights,folder/f'{name}_seed{seed}.pt')
                write_json(folder/f'{name}_seed{seed}.json',row)
                all_rows.append(row)
                print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
    if not np.isfinite(controls).all():
        raise ValueError('incomplete control coverage')
    reference, results = summarize(frame,outer_ids,controls,candidates)
    complete=all(row['status']=='FIT_COMPLETE' for row in all_rows)
    passing=[name for name,r in results.items() if r['robustness_gate'] and complete]
    selected=min(passing,key=lambda name:results[name]['mean_fold_mae']) if passing else None
    np.savez(out/'out_of_fold_predictions.npz',record_id=frame.record_id.to_numpy(str),fold=outer_ids,
        control=controls,**{f'{name}_seed{seed}':values for name,series in candidates.items()
                          for seed,values in zip(c['seeds'],series,strict=True)})
    report=dict(schema='minimol_solv_context_cv_v1',status='DEVELOPMENT_GATE_PASSED' if selected else 'NO_ROBUST_DEVELOPMENT_WIN',
        selected=selected,results=results,control=reference,fold_metadata=fold_metadata,neural_fits=len(all_rows),
        all_fits_eligible=complete,total_neural_fit_seconds=sum(row['fit_seconds'] for row in all_rows),
        outer_validation_read=False,old_holdout_read=False,study_independent=False,
        independent_quality_claim=False,automatic_publication=False,
        checkpoint_selection='separate family calibration within each fold training partition;never evaluation fold',
        limitations=['development selection across three recipes,not independent confirmation',
                     'shared publications;unequal folds and reduced fit set due to calibration',
                     'budget caps match;same samples per epoch;early stopping changes total optimizer steps'],
        files={str(p.relative_to(out)):sha256_file(p) for p in out.rglob('*') if p.is_file()})
    write_json(out/'report.json',report)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--out',required=True)
    parser.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    args=parser.parse_args(argv)
    run(args.config,args.out,args.device)


if __name__=='__main__':
    main()
