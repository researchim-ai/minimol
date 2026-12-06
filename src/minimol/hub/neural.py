"""One fixed CPU molecular pilot; development selection, no test or sweep."""
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

from minimol.hub.assembly import load_assembly, molecule
from minimol.hub.core import cache_destination, environment, read_json, write_json
from minimol.hub.learning import bootstrap_delta, encode
from minimol.tracking import sha256_file


def network(width):
    return nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(.2),
                         nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.2), nn.Linear(128, 1))


def probabilities(model, x):
    model.eval()
    with torch.no_grad():
        return model(x).squeeze(1).sigmoid().numpy()


def paired_auc(y, candidate, reference, groups, seed):
    unique, index = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(1000):
        weights = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[index]
        if len(np.unique(y[weights > 0])) != 2:
            continue
        samples.append(roc_auc_score(y, candidate, sample_weight=weights)-roc_auc_score(y, reference, sample_weight=weights))
    return dict(candidate_minus_reference=float(roc_auc_score(y,candidate)-roc_auc_score(y,reference)),
                descriptive_CI95=np.quantile(samples,[.025,.975]).tolist(), replicates=len(samples),
                groups=len(unique), scope='paired scaffold bootstrap; descriptive after validation epoch selection')


def train(assembly, out, *, reference, seed=11, max_epochs=40, seconds=120):
    if not 1 <= max_epochs <= 40 or not 0 < seconds <= 1200:
        raise ValueError('pilot allows 1..40 epochs and at most 1200 CPU seconds')
    started = time.monotonic()
    root, manifest = load_assembly(assembly)
    source = manifest['source']
    if source['domain'] != 'molecule' or source['kind'] != 'binary':
        raise ValueError('binary molecular assembly required')
    out = cache_destination(out, 'artifacts')
    train = pd.read_parquet(root/'train.parquet')
    val = pd.read_parquet(root/'validation.parquet')
    if set(train.entity_id) & set(val.entity_id) or set(train.group_id) & set(val.group_id):
        raise ValueError('development group leakage')
    if train.assay_id.nunique() != 1 or set(train.assay_id) != set(val.assay_id):
        raise ValueError('single matched assay required')
    for frame in (train, val):
        if set(frame.value) != {0., 1.}:
            raise ValueError('both binary classes required in development partitions')
    refroot = Path(reference)
    ref = read_json(refroot/'report.json')
    if ref['assembly_identity'] != manifest['identity']:
        raise ValueError('reference assembly mismatch')
    refpath = refroot/'validation_predictions.parquet'
    if sha256_file(refpath) != ref['files'][refpath.name]:
        raise ValueError('reference predictions changed')
    refpred = pd.read_parquet(refpath)
    if not np.array_equal(refpred.record_id, val.record_id) or not np.array_equal(refpred.target, val.value):
        raise ValueError('reference records/targets mismatch')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    x = torch.tensor(encode(train, 'molecule').toarray(), dtype=torch.float32)
    vx = torch.tensor(encode(val, 'molecule').toarray(), dtype=torch.float32)
    y = torch.tensor(train.value.to_numpy(), dtype=torch.float32)
    vy = val.value.to_numpy(float)
    model = network(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    initial = copy.deepcopy(model.state_dict())
    best, best_score, best_epoch, stale, history = None, (-1., -1.), 0, 0, []
    stop = 'max_epochs'
    for epoch in range(1, max_epochs+1):
        if time.monotonic()-started >= seconds:
            stop = 'walltime'
            break
        model.train()
        order = torch.randperm(len(x), generator=generator)
        total = 0.
        for ids in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[ids]).squeeze(1), y[ids])
            if not torch.isfinite(loss):
                raise ValueError('nonfinite pilot loss')
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(ids)
            if time.monotonic()-started >= seconds:
                break
        if time.monotonic()-started >= seconds:
            stop = 'walltime'
            break  # partial epoch never eligible for selection
        pred = probabilities(model, vx)
        auc, brier = float(roc_auc_score(vy, pred)), float(brier_score_loss(vy, pred))
        history.append(dict(epoch=epoch, train_bce=total/len(x), auroc=auc, brier=brier))
        score = (auc, -brier)
        if score > best_score:
            best, best_score, best_epoch, stale = copy.deepcopy(model.state_dict()), score, epoch, 0
        else:
            stale += 1
        if epoch >= 10 and stale >= 8:
            stop = 'patience'
            break
    out.mkdir(parents=True)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                    generator=generator.get_state(), completed_epochs=len(history), resumable=False,
                    note='inspection checkpoint; mid-epoch state is not resumable'), out/'last.pt')
    if best is None:
        write_json(out/'report.json', dict(schema='minimol_molecular_mlp_incomplete_v1', status='INCOMPLETE_NO_FULL_EPOCH',
                                          assembly_identity=manifest['identity'], seed=seed, stop=stop,
                                          code_sha256=sha256_file(__file__), test_labels_read=False,
                                          walltime_limit_seconds=seconds, max_epochs=max_epochs,
                                          files={'last.pt':sha256_file(out/'last.pt')},
                                          elapsed_seconds=time.monotonic()-started))
        return read_json(out/'report.json')
    changed = any(not torch.equal(initial[k], best[k]) for k in initial)
    if not changed:
        raise ValueError('no learned weight update')
    model.load_state_dict(best)
    pred = probabilities(model, vx)
    brier_comparison = bootstrap_delta((pred-vy)**2, (refpred.prediction.to_numpy()-vy)**2, val.group_id.to_numpy(), seed)
    brier_comparison['candidate_minus_reference'] = brier_comparison.pop('candidate_minus_constant')
    torch.save(dict(model=best, input_width=x.shape[1]), out/'model.pt')
    pd.DataFrame(dict(record_id=val.record_id, entity_id=val.entity_id, group_id=val.group_id,
                      target=vy, prediction=pred)).to_parquet(out/'validation_predictions.parquet', index=False)
    report = dict(schema='minimol_molecular_mlp_v1', status='INCOMPLETE_WALLTIME' if stop == 'walltime' else 'COMPLETED_DEVELOPMENT_PILOT',
                  source=source, assembly_identity=manifest['identity'], seed=seed, train_rows=len(train), validation_rows=len(val),
                  learned_parameters=sum(p.numel() for p in model.parameters()), input_width=x.shape[1],
                  architecture='2059-256-128-1, LayerNorm/SiLU/dropout0.2', feature_schema='frozen hub.learning.encode MorganR2_1024+padding11+assay1024',
                  feature_code_sha256=sha256_file(Path(__file__).with_name('learning.py')), code_sha256=sha256_file(__file__),
                  metrics=dict(auroc=float(roc_auc_score(vy,pred)), auprc=float(average_precision_score(vy,pred)), brier=float(brier_score_loss(vy,pred))),
                  reference_metrics=ref['metrics'], reference_report_sha256=sha256_file(refroot/'report.json'),
                  comparison_brier=brier_comparison,
                  comparison_auroc=paired_auc(vy,pred,refpred.prediction.to_numpy(),val.group_id.to_numpy(),seed),
                  best_epoch=best_epoch, history=history, stop=stop, max_epochs=max_epochs, walltime_limit_seconds=seconds,
                  elapsed_seconds=time.monotonic()-started, test_labels_read=False, device='cpu', threads=2,
                  model_selection='one fixed configuration; validation AUROC then Brier; patience8 after epoch10',
                  prediction_kind='uncalibrated_model_probability', units=manifest['units'],
                  environment=environment() | {'torch':str(torch.__version__)},
                  scope='LOCAL_USE development pilot; no clinical/leaderboard/release claim',
                  files={name:sha256_file(out/name) for name in ['model.pt','last.pt','validation_predictions.parquet']})
    write_json(out/'report.json', report)
    reloaded = predict(out, [{'smiles':s} for s in val.smiles])
    if not np.allclose(pred, [p['prediction'] for p in reloaded], atol=1e-7):
        raise ValueError('saved inference parity failed')
    return report


def predict(run, records):
    run = Path(run)
    report = read_json(run/'report.json')
    if report.get('schema') != 'minimol_molecular_mlp_v1':
        raise ValueError('unsupported neural model')
    if sha256_file(__file__) != report['code_sha256'] or sha256_file(Path(__file__).with_name('learning.py')) != report['feature_code_sha256']:
        raise ValueError('neural/feature code changed')
    if sha256_file(run/'model.pt') != report['files']['model.pt']:
        raise ValueError('model changed')
    if not records:
        raise ValueError('nonempty inputs required')
    assay = report['source']['assay_id'] or report['source']['endpoint']
    rows = []
    for r in records:
        if r.get('assay_id', assay) != assay:
            raise ValueError('unknown assay')
        rows.append(dict(smiles=molecule(r['smiles'])[0], assay_id=assay))
    blob = torch.load(run/'model.pt', map_location='cpu', weights_only=True)
    model = network(blob['input_width'])
    model.load_state_dict(blob['model'])
    x = torch.tensor(encode(pd.DataFrame(rows), 'molecule').toarray(), dtype=torch.float32)
    values = probabilities(model, x)
    return [dict(id=str(r.get('id',i)), prediction=float(v), kind='uncalibrated_model_probability', endpoint=report['source']['endpoint'])
            for i,(r,v) in enumerate(zip(records,values,strict=True))]
