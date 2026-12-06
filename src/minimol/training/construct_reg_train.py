"""Full-length ConstructRegV2 training, mid-epoch replay, and bounded campaign."""
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from minimol.data.normalize import LabelScaler
from minimol.models.construct_reg_v2 import ConstructRegV2
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import save_checkpoint
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_activity_corrector import score
from minimol.training.reg_array_data import ArrayRegDataset
from minimol.training.reg_array_train import forward_batch, predict
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_multisource_resume import ReplayStream, restore, save_resume


class ActiveExposureDataset(ArrayRegDataset):
    """Every eligible row once, active (max raw activity >= .5) once more."""
    def __init__(self,arrays,scaler):
        super().__init__(arrays,scaler)
        active=np.flatnonzero(np.asarray(arrays['y']).max(1)>=.5)
        self.ids=np.concatenate([np.arange(len(arrays['y'])),active])

    def __len__(self):
        return len(self.ids)

    def collate(self,indices):
        batch=super().collate(self.ids[np.asarray(indices,dtype=np.int64)])
        batch['full_length_batch']=bool(batch['pad_mask'].all())
        return batch


def train_loader(config,arrays,scaler,seed):
    if not config.get('active_duplication',False):
        return grouped_loader(arrays,scaler,batch_size=config['batch_size'],shuffle=True,seed=seed)
    dataset=ActiveExposureDataset(arrays,scaler)
    return DataLoader(dataset,batch_size=config['batch_size'],shuffle=True,
        generator=torch.Generator().manual_seed(seed),collate_fn=dataset.collate)


def learning_rate(step,batches,epochs,maximum):
    if step<batches:
        return maximum*(step+1)/batches
    phase = (step-batches)/max(1,batches*epochs-batches-1)
    return maximum*.5*(1+math.cos(math.pi*min(1.,phase)))


def trial(config,arrays,recipe,seed,out,deadline,stop_after_epochs=None):
    if set(arrays)!={'train','validation'}:
        raise ValueError('only train and validation arrays accepted')
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    key_data = {k:v for k,v in config.items() if k not in {'budget','parent','authorization'}}
    identity = hashlib.sha256(json.dumps({'config':key_data,'recipe':recipe,'seed':seed,
        'learner':sha256_file(__file__),'model':sha256_file('src/minimol/models/construct_reg_v2.py')},sort_keys=True).encode()).hexdigest()
    report_path = out/'trial_report.json'
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report.get('full_training_completed'):
            if (report['identity']!=identity or sha256_file(out/'candidate.pt')!=report['candidate_sha256']
                    or sha256_file(out/'validation_predictions.npz')!=report['validation_predictions_sha256']):
                raise ValueError('completed trial identity changed')
            return report
    tick = time.monotonic()
    set_seed(seed)
    device = torch.device(config.get('device','cuda:0'))
    student = ConstructRegV2(recipe,config.get('flanks')).to(device)
    means = np.asarray(arrays['train']['y']).mean(0)
    with torch.no_grad():
        for head,value in zip(student.heads,means,strict=True):
            head[-1].bias.fill_(float(value))
    model = EMAReg(student,decay=config['ema_decay']).to(device)
    best_model = copy.deepcopy(model.average).eval()
    optimizer = torch.optim.AdamW(model.student.parameters(),lr=config['lr'],weight_decay=.01)
    bundle = nn.ModuleDict({'model':model,'best':best_model})
    scaler = LabelScaler().fit(arrays['train']['y'],arrays['train']['mask'])
    loader = train_loader(config,arrays['train'],scaler,seed)
    stream = ReplayStream(loader)
    batches = len(loader)
    state = {'step':0,'epoch':0,'best':None,'best_epoch':0,'bad_epochs':0,'history':[],
        'presentations':0,'terminal':False,'reason':None,'charged_trial_seconds':0.}
    latest = out/'resume.pt'
    if latest.exists():
        state = restore(latest,bundle,optimizer,identity,'construct_full',{'train':stream})
    prior_elapsed=state['charged_trial_seconds']
    start_step = state['step']
    probe_ids = np.argsort(np.asarray(arrays['train']['sequence_hash']),kind='stable')[:min(2048,len(arrays['train']['y']))]
    probe = {k:v[probe_ids] for k,v in arrays['train'].items()}
    while state['epoch']<config['epochs'] and not state['terminal']:
        if stop_after_epochs is not None and state['epoch']>=stop_after_epochs:
            break
        if time.monotonic()>=deadline:
            raise TimeoutError('construct campaign cumulative budget exhausted')
        batch = move_batch(next(stream),device)
        model.train()
        optimizer.param_groups[0]['lr'] = learning_rate(state['step'],batches,config['epochs'],config['lr'])
        optimizer.zero_grad(set_to_none=True)
        mu = forward_batch(model.student,batch)
        loss = ((mu-batch['y_raw']).abs()*batch['y_mask']).sum()/batch['y_mask'].sum().clamp(min=1)
        if not bool(torch.isfinite(loss)):
            raise ValueError('nonfinite construct training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.student.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        model.update()
        state['step']+=1
        state['presentations']+=len(batch['x'])
        end_epoch = state['step']%batches==0
        if end_epoch:
            state['epoch']+=1
            mu,_,y,_ = predict(model.average,arrays['validation'],scaler,device,config['batch_size'])
            metric = score(mu,y)
            train_mu,_,train_y,_ = predict(model.average,probe,scaler,device,config['batch_size'])
            improved = state['best'] is None or metric['mae']<state['best']['mae']
            if improved:
                state.update(best=metric,best_epoch=state['epoch'],bad_epochs=0)
                best_model.load_state_dict(model.average.state_dict())
            else:
                state['bad_epochs']+=1
            state['history'].append({'epoch':state['epoch'],'step':state['step'],
                'validation':metric,'train_probe':score(train_mu,train_y),'lr':optimizer.param_groups[0]['lr']})
            print(json.dumps({'recipe':recipe,'seed':seed,**state['history'][-1]}),flush=True)
            if state['epoch']>=config['epochs']:
                state.update(terminal=True,reason='max_epochs')
            elif state['epoch']>=config['minimum_epochs'] and state['bad_epochs']>=config['patience']:
                state.update(terminal=True,reason='fixed_patience')
        if state['step']%config['save_steps']==0 or end_epoch:
            state['streams'] = {'train':stream.state_dict()}
            state['charged_trial_seconds']=prior_elapsed+time.monotonic()-tick
            save_resume(latest,bundle,optimizer,identity,'construct_full',state)
            atomic_json(out/'progress.json',{'epoch':state['epoch'],'step':state['step'],
                'presentations':state['presentations'],'best':state['best'],'terminal':state['terminal']})
    metadata = {'model_family':'construct_reg_v2','recipe':recipe,'seed':seed,'identity':identity,
        'test_labels_used':False,'scaler':scaler.state_dict(),'full_training_completed':state['terminal'],
        'parameters':best_model.parameter_count,'inference_views':2,'initialization':'fresh, train means only'}
    save_checkpoint(out/'candidate.pt',best_model,None,metadata)
    mu,_,y,_ = predict(best_model,arrays['validation'],scaler,device,config['batch_size'])
    if abs(score(mu,y)['mae']-state['best']['mae'])>1e-6:
        raise ValueError('best export parity failed')
    np.savez_compressed(out/'validation_predictions.npz',mu=mu.numpy(),y=y.numpy(),
        sequence_hash=np.asarray(arrays['validation']['sequence_hash']),locus_group=np.asarray(arrays['validation']['locus_group']))
    report = {'identity':identity,'recipe':recipe,'seed':seed,'best':state['best'],'best_epoch':state['best_epoch'],
        'epoch':state['epoch'],'updates':state['step'],'presentations':state['presentations'],
        'unique_train_rows':len(arrays['train']['y']),'presentations_per_epoch':len(loader.dataset),
        'full_training_completed':state['terminal'],'reason':state['reason'],'parameters':best_model.parameter_count,
        'elapsed_this_attempt_seconds':time.monotonic()-tick,'updates_this_attempt':state['step']-start_step,
        'cumulative_trial_seconds':prior_elapsed+time.monotonic()-tick,
        'candidate_sha256':sha256_file(out/'candidate.pt'),
        'validation_predictions_sha256':sha256_file(out/'validation_predictions.npz'),'test_opened':False}
    atomic_json(report_path,report)
    return report


def campaign_admission(profile_times,available,epochs):
    # Profiles have already paid one full epoch at the SAME horizon and schedule.
    small,large = profile_times['construct_2m'],profile_times['construct_4m']
    options = [(['construct_2m','construct_4m'],((epochs-1)*(small+large)+2*epochs*max(small,large))*1.3+600),
               (['construct_2m'],((epochs-1)*small+2*epochs*small)*1.3+600)]
    for recipes,cost in options:
        if cost<available:
            return {'status':'PASS','recipes':recipes,'reserved_seconds':cost,
                'winner_encoder_seeds':[11,23,47],'horizon_epochs':epochs,'horizon_cut':False}
    return {'status':'INSUFFICIENT_BUDGET','horizon_cut':False,'required_for_small_three_seeds':options[-1][1]}


def reference_guard(metric,reference,target):
    return (metric['mae']<=target and all(a<=b*1.01 for a,b in zip(metric['per_cell_mae'],reference['per_cell_mae'],strict=True))
        and all(metric['strata_mae'][k]<=reference['strata_mae'][k]*1.005 for k in ['weak','moderate','strong']))
