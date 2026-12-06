"""Assay-separated functional warm-start training and cost admission.

Development only: no test loader or test-based promotion is available here.
"""
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from minimol.data.normalize import LabelScaler
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import load_checkpoint, save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_context_engine import context_loader
from minimol.training.reg_endtoend_finish import FullPointReg, measure, train
from minimol.training.reg_functional_transfer import guard, load_auxiliary
from minimol.training.reg_joint_functional import load_inputs
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_selective_finish import ci_delta


class AssayBank(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.requires_grad_(True)
        self.heads = nn.ModuleDict({name: nn.Sequential(nn.Linear(144, 128), nn.GELU(),
            nn.Linear(128, size)) for name, size in [('gosai', 3), ('sharpr', 4), ('lenti', 3)]})

    def forward(self, task, batch):
        value = self.heads[task](self.encoder(batch['x'], batch.get('pad_mask')))
        if task == 'lenti':
            return value.gather(1, batch['context'][:, None]).squeeze(1)
        return value


def assay_loss(prediction, batch, task):
    if task == 'lenti':
        return F.huber_loss(prediction, batch['target'])
    mask = batch['y_mask'].bool()
    if not bool(mask.any()) or not bool(torch.isfinite(batch['y'][mask]).all()):
        raise ValueError('finite observed targets required')
    target = torch.where(mask, batch['y'], torch.zeros_like(batch['y']))
    losses = F.huber_loss(prediction, target, reduction='none')
    counts = mask.sum(0)
    # Equal weight per observed context, not per count of available observations.
    return ((losses*mask).sum(0)/counts.clamp(min=1))[counts > 0].mean()


def repeated(loader):
    while True:
        yield from loader


def load_training(config, seed):
    _, arrays, lenti, audit = load_inputs(dict(config,
        auxiliary_cache=config['lenti_cache']))
    sharpr, sharpr_scaler, manifest = load_auxiliary(dict(config,
        auxiliary_cache=config['sharpr_cache']))
    if manifest['data_sha256'] != config['sharpr_data_sha256']:
        raise ValueError('unexpected SHARPR corpus')
    if audit['auxiliary_data_sha256'] != config['lenti_data_sha256']:
        raise ValueError('unexpected lentiMPRA corpus')
    scaler = LabelScaler().fit(arrays['train']['y'], arrays['train']['mask'])
    loaders = {'gosai': grouped_loader(arrays['train'], scaler, batch_size=128, shuffle=True, seed=seed),
        'sharpr': grouped_loader(sharpr, sharpr_scaler, batch_size=128, shuffle=True, seed=seed+1),
        'lenti': context_loader(lenti, batch_size=128, shuffle=True, seed=seed+2)}
    return arrays, loaders, {'lenti': audit, 'sharpr_sha256': manifest['data_sha256'],
        'normalization': {'gosai': scaler.state_dict(), 'sharpr': sharpr_scaler.state_dict()},
        'loader_lengths': {k: len(v) for k, v in loaders.items()},
        'lenti_sampling': 'inverse-context-frequency replacement; a traversal is draws, not unique coverage'}


def initialize(config, seed, device):
    set_seed(seed)
    model = FullPointReg()
    if sha256_file(config['initialization']) != config['initialization_sha256']:
        raise ValueError('source checkpoint changed')
    blob = load_checkpoint(config['initialization'], model)
    if blob['metadata']['test_labels_used'] is not False:
        raise ValueError('train-only initialization required')
    return model.to(device).eval(), LabelScaler().load_state_dict(blob['metadata']['scaler'])


def make_optimizer(bank, config):
    return torch.optim.AdamW([
        {'params': bank.encoder.parameters(), 'lr': config['encoder_lr']},
        {'params': bank.heads.parameters(), 'lr': config['auxiliary_head_lr']}], weight_decay=.01)


def update(bank, optimizer, batch, task):
    optimizer.zero_grad(set_to_none=True)
    loss = assay_loss(bank(task, batch), batch, task)
    if not bool(torch.isfinite(loss)):
        raise ValueError('nonfinite functional loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(bank.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def estimate(config, lengths, timings, validation_seconds, available):
    if config['pretrain_traversals'] < 1 or config['target_epochs'] < 1:
        raise ValueError('full positive training horizons required')
    cycles = max(lengths.values())*config['pretrain_traversals']
    target_updates = lengths['gosai']*config['target_epochs']
    target = target_updates*timings['target']+validation_seconds*(2*config['target_epochs']+3)
    costs = {
        'control': (cycles*3*timings['gosai']+target)*1.3+30,
        'multisource': (cycles*sum(timings[k] for k in lengths)+target)*1.3+30}
    total = sum(costs.values())+max(costs.values())+120
    return {'status': 'PASS' if total <= available else 'INSUFFICIENT_BUDGET',
        'pretrain_cycles': cycles, 'pretrain_updates_per_arm': 3*cycles,
        'target_epochs': config['target_epochs'], 'target_updates_per_arm': target_updates,
        'estimated_arm_seconds': costs, 'required_seconds_with_confirmation': total,
        'available_seconds_after_profile': max(0., available), 'seconds_per_update': timings,
        'validation_seconds': validation_seconds, 'test_opened': False,
        'horizon_reduced_to_fit': False}


def profile(config, root, available):
    tick = time.monotonic()
    arrays, loaders, audit = load_training(config, 11)
    device = torch.device('cuda:0')
    source, scaler = initialize(config, 11, device)
    bank = AssayBank(source.primary.encoder).to(device).eval()  # dropout-off in both arms
    optimizer = make_optimizer(bank, config)
    timings = {}
    for task, loader in loaders.items():
        samples = []
        iterator = repeated(loader)
        for i in range(25):
            batch = move_batch(next(iterator), device)
            torch.cuda.synchronize()
            begin = time.monotonic()
            update(bank, optimizer, batch, task)
            torch.cuda.synchronize()
            if i >= 5:
                samples.append(time.monotonic()-begin)
        timings[task] = float(np.mean(samples))
    del bank, optimizer, source
    source, scaler = initialize(config, 11, device)
    from minimol.training.reg_mae_refine import EMAReg
    from minimol.training.reg_selective_finish import step
    model = EMAReg(source, decay=.999)
    optimizer = torch.optim.AdamW([
        {'params': model.student.primary.encoder.parameters(), 'lr': 3e-6, 'initial_lr': 3e-6},
        {'params': [*model.student.primary.head.parameters(), *model.student.residual.parameters()],
         'lr': 3e-5, 'initial_lr': 3e-5}], weight_decay=.01)
    samples = []
    iterator = repeated(loaders['gosai'])
    for i in range(25):
        batch = move_batch(next(iterator), device)
        torch.cuda.synchronize()
        begin = time.monotonic()
        step(model, optimizer, batch, 0.)
        torch.cuda.synchronize()
        if i >= 5:
            samples.append(time.monotonic()-begin)
    timings['target'] = float(np.mean(samples))
    begin = time.monotonic()
    measure(model.average, arrays['validation'], scaler)
    validation_seconds = time.monotonic()-begin
    elapsed = time.monotonic()-tick
    result = estimate(config, audit['loader_lengths'], timings, validation_seconds, available-elapsed-10)
    result.update(audit=audit, profile_elapsed_seconds=elapsed,
        profile_updates_discarded=True, deploy_parameters=1819506)
    atomic_json(Path(root)/'admission.json', result)
    return result


def train_arm(config, admitted, arm, seed, root, deadline):
    """Complete pretraining + target phase; caller must admit pair and confirmation."""
    if admitted['status'] != 'PASS' or arm not in {'control', 'multisource'}:
        raise ValueError('admitted matched experiment required')
    root = Path(root)
    root.mkdir(exist_ok=False)
    arrays, loaders, audit = load_training(config, seed)
    model, scaler = initialize(config, seed, torch.device('cuda:0'))
    stem_before = model.primary.encoder.stem.conv.weight.detach().clone()
    original_heads = copy.deepcopy({k: v for k, v in model.state_dict().items()
                                    if not k.startswith('primary.encoder.')})
    bank = AssayBank(model.primary.encoder).to('cuda:0').eval()
    optimizer = make_optimizer(bank, config)
    streams = {k: repeated(v) for k, v in loaders.items()}
    counts = {k: 0 for k in streams}
    updates = 0
    for cycle in range(admitted['pretrain_cycles']):
        if time.monotonic() >= deadline:
            raise TimeoutError('multisource budget exhausted')
        schedule = ['gosai']*3 if arm == 'control' else ['gosai', 'sharpr', 'lenti']
        for task in schedule:
            fraction = updates/max(1, admitted['pretrain_updates_per_arm']-1)
            for group, lr in zip(optimizer.param_groups,
                                [config['encoder_lr'], config['auxiliary_head_lr']], strict=True):
                group['lr'] = lr*.5*(1+math.cos(math.pi*fraction))
            batch = move_batch(next(streams[task]), torch.device('cuda:0'))
            loss = update(bank, optimizer, batch, task)
            updates += 1
            counts[task] += len(batch['x'])
        if (cycle+1) % 500 == 0:
            atomic_json(root/'pretrain_progress.json', {'cycles': cycle+1, 'updates': updates,
                'presentations_by_source': counts, 'last_source_loss': loss})
    if any(not torch.equal(value, model.state_dict()[key]) for key, value in original_heads.items()):
        raise ValueError('target heads changed during auxiliary phase')
    if updates != admitted['pretrain_updates_per_arm'] or torch.equal(stem_before, model.primary.encoder.stem.conv.weight):
        raise ValueError('incomplete pretraining or unchanged encoder')
    initial, _ = measure(model, arrays['validation'], scaler)
    path = root/'pretrained.pt'
    save_checkpoint(path, model, None, {'test_labels_used': False, 'seed': seed,
        'mode': arm, 'scaler': scaler.state_dict(), 'validation': initial,
        'model_family': 'assay_separated_warmstart_v1',
        'source_checkpoint_sha256': config['initialization_sha256'],
        'learner_sha256': sha256_file(__file__), 'generic_fit_resume_supported': False})
    atomic_json(root/'pretrain_report.json', {'updates': updates, 'presentations_by_source': counts,
        'audit': audit, 'target_heads_unchanged': True, 'encoder_stem_changed': True, 'test_opened': False})
    del bank, optimizer, model, streams, loaders
    torch.cuda.empty_cache()
    target_config = {'sources': {arm: {'checkpoint': str(path), 'sha256': sha256_file(path),
        'validation_mae': initial['mae']}}}
    target_admission = {'epochs': config['target_epochs'], 'updates': admitted['target_updates_per_arm'],
        'validation_interval': math.ceil(admitted['target_updates_per_arm']/config['target_epochs']/2)}
    return train(target_config, arrays, target_admission, arm, seed, root/'target', deadline)


def run_development(config, root, admitted, deadline):
    if admitted['status'] != 'PASS':
        return {'status': 'NOT_RUN_BUDGET', 'test_opened': False}
    reports, predictions = {}, {}
    for arm in ['control', 'multisource']:
        reports[arm], predictions[arm] = train_arm(config, admitted, arm, 11, Path(root)/arm, deadline)
    old = np.load('artifacts/reg_readout_probe_v1/validation_predictions.npz')
    arrays, _, _ = load_training(config, 11)
    y = np.asarray(arrays['validation']['y'], dtype=np.float32)
    groups = arrays['validation']['locus_group']
    if not np.array_equal(y, old['y']) or not np.array_equal(groups, old['locus_group']):
        raise ValueError('baseline identity mismatch')
    from minimol.training.reg_activity_corrector import score
    original = score(torch.tensor(old['summary']), torch.tensor(y))
    chosen = None
    cis = {}
    for arm in reports:
        cis[arm] = ci_delta(predictions[arm]-y, old['summary']-y, groups)
    cis['multisource_control'] = ci_delta(predictions['multisource']-y, predictions['control']-y, groups)
    if (guard(reports['multisource']['best'], original)
            and reports['multisource']['best']['mae'] <= reports['control']['best']['mae']*.995
            and cis['multisource'][1] < 0 and cis['multisource_control'][1] < 0):
        chosen = 'multisource'
    elif guard(reports['control']['best'], original) and cis['control'][1] < 0:
        chosen = 'control'
    confirmation = None
    if chosen:
        confirmation, _ = train_arm(config, admitted, chosen, 23, Path(root)/'confirmation', deadline)
        if not guard(confirmation['best'], original):
            chosen = None
        elif chosen == 'multisource' and confirmation['best']['mae'] > reports['control']['best']['mae']*.995:
            chosen = None
    return {'status': 'VALIDATION_PASS' if chosen else 'NO_GO', 'winner': chosen,
        'arms': reports, 'confirmation': confirmation, 'original': original,
        'descriptive_group_delta_MAE_CI95': cis, 'test_opened': False,
        'scope': 'shared warm-start weights; no independent initialization claim; known validation only'}
