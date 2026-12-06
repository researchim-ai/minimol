"""A train-only REINFORCE acquisition policy, evaluated on fixed measured pools."""
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from minimol.environments.bundles import load_bundle, write_bundle
from minimol.environments.selection import SelectionEnv
from minimol.environments.types import Candidate, SelectionTask, TaskContext
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.hub.multitask import fingerprints, runtime
from minimol.hub.studio_data import development
from minimol.tracking import sha256_file


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,features):
        return features[:,0]+self.net(features).squeeze(1)


def representatives(frame,seed):
    """One label-blind molecular representative per scaffold, disjoint eval pools."""
    if frame.entity_id.duplicated().any():
        raise ValueError('unique entity outcomes required for measured pool construction')
    frame = frame.copy()
    frame['choice'] = frame.entity_id.map(lambda s:hashlib.sha256(f'{seed}:{s}'.encode()).hexdigest())
    return frame.sort_values('choice').drop_duplicates('group_id').drop(columns='choice').reset_index(drop=True)


def task_from_rows(rows,source,assembly_identity,split,baseline,number,queries=4):
    task = SelectionTask(task_id=f"acq:{split}:{number}",split=split,domain='molecule',
                         context=TaskContext(assay_id=source['assay_id'],endpoint=source['endpoint']),
                         candidates=tuple(Candidate(id=r.entity_id,smiles=r.smiles) for r in rows.itertuples()),
                         outcome_kind='experimental_measurement',source=source['id'],source_sha256=assembly_identity,
                         license_status=source['decision'],units=source['units'],direction='maximize',public_baseline=float(baseline),
                         query_budget=queries,step_budget=queries+1,query_cost=.01)
    return task,{r.entity_id:float(r.value) for r in rows.itertuples()}


def state_features(obs,xmap,predmap,mean,scale):
    """Only public candidates, frozen predictions and ALREADY queried outcomes."""
    ids = obs['valid_actions']['query']
    x = np.array([xmap[i] for i in ids])
    prediction = np.array([(predmap[i]-mean)/scale for i in ids])
    observed = obs['observed']
    if observed:
        keys = list(observed)
        ox = np.array([xmap[i] for i in keys])
        overlap = x@ox.T
        similarity = overlap/np.maximum(x.sum(1)[:,None]+ox.sum(1)[None,:]-overlap,1.)
        y = np.array([(observed[i]-mean)/scale for i in keys])
        residual = y-np.array([(predmap[i]-mean)/scale for i in keys])
        weight = similarity**2
        correction = (weight@residual)/np.maximum(weight.sum(1),1e-6)
        maxsim = similarity.max(1)
        near = y[similarity.argmax(1)]
        observed_mean = np.full(len(ids),y.mean())
    else:
        correction,maxsim,near,observed_mean = [np.zeros(len(ids)) for _ in range(4)]
    values = np.column_stack([prediction,correction,maxsim,near,observed_mean,
                              np.full(len(ids),len(observed)/4),x.mean(1)])
    return ids,torch.tensor(values,dtype=torch.float32)


def episode(task,outcomes,policy,xmap,predmap,mean,scale,*,seed,actor=None,training=False):
    started = time.perf_counter()
    env = SelectionEnv(task,outcomes,mode='training' if training else 'evaluation')
    obs,_ = env.reset(seed)
    rng = np.random.default_rng(seed)
    logps,curve,query_ids = [],[],[]
    total = 0.
    for _ in range(task.query_budget):
        ids,features = state_features(obs,xmap,predmap,mean,scale)
        if policy=='random':
            index = int(rng.integers(len(ids)))
        elif policy=='greedy':
            index = int(features[:,0].argmax())
        elif policy=='diversity':
            index = int((features[:,0]+.25*(1-features[:,2])).argmax())
        elif policy=='learned':
            if actor is None:
                raise ValueError('learned policy requires actor')
            logits = actor(features)
            if training:
                distribution = torch.distributions.Categorical(logits=logits)
                choice = distribution.sample()
                logps.append(distribution.log_prob(choice))
                index = int(choice)
            else:
                with torch.no_grad():
                    index = int(logits.argmax())
        else:
            raise ValueError('unknown policy')
        query_ids.append(ids[index])
        obs,reward,terminated,truncated,info = env.step(dict(type='query',candidate_id=ids[index]))
        if info['error'] is not None:
            raise ValueError('policy generated an invalid query')
        total += reward
        curve.append(max(obs['observed'].values()))
        if terminated or truncated:
            break
    return dict(return_value=float(total),selected_value=float(obs['observed'][info['selected_id']]),
                decision_seconds=time.perf_counter()-started,
                queries=len(query_ids),query_ids=query_ids,curve=curve,invalid_actions=0,
                # Host-only evaluator; these values never enter the actor observation.
                regret=float(max(outcomes.values())-obs['observed'][info['selected_id']]),
                oracle=float(max(outcomes.values()))),logps,env.trajectory()


def bootstrap_difference(candidate,reference,seed):
    delta = np.asarray(candidate)-np.asarray(reference)
    rng = np.random.default_rng(seed)
    draws = np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(1000)])
    return dict(candidate_minus_reference=float(delta.mean()),descriptive_CI95=np.quantile(draws,[.025,.975]).tolist(),
                independent_scaffold_disjoint_pools=len(delta),scope='development, conditional on one fitted predictor/policy seed')


def train(assembly,predictor,out,*,source_id='tdc.solubility_aqsoldb',seed=11,episodes=600,seconds=60):
    if not 1<=episodes<=1000 or not 0<seconds<=120:
        raise ValueError('bounded policy pilot: up to1000episodes/120seconds')
    start = time.monotonic()
    t,v,manifest = development(assembly)
    model,model_report = runtime(predictor)
    if model_report['assembly_identity']!=manifest['identity']:
        raise ValueError('predictor was fitted on another assembly')
    sources = {s['id']:s for s in manifest['sources']}
    if source_id not in sources or sources[source_id]['kind']!='regression':
        raise ValueError('initial acquisition exercise requires a continuous known molecular endpoint')
    source = sources[source_id]
    j = source['task_index']
    train_rows,val_rows = t[t.task_index==j],v[v.task_index==j]
    tr,vr = representatives(train_rows,seed),representatives(val_rows,seed)
    if len(tr)<32 or len(vr)<32:
        raise ValueError('at least32 independent scaffolds in each partition required')
    baseline = float(train_rows.value.median())
    mean,scale = float(train_rows.value.mean()),max(float(train_rows.value.std(ddof=0)),1e-6)
    public = pd.concat([tr,vr],ignore_index=True)
    x = fingerprints(public)
    with torch.no_grad():
        predictions = model(torch.tensor(x))[:,j].numpy()*model_report['stats'][j]['scale']+model_report['stats'][j]['mean']
    xmap = dict(zip(public.entity_id,x,strict=True))
    predmap = dict(zip(public.entity_id,predictions,strict=True))
    out = cache_destination(out,'artifacts')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    actor = Actor()
    optimizer = torch.optim.Adam(actor.parameters(),lr=.001)
    rng = np.random.default_rng(seed)
    ema,history,traces = 0.,[],[]
    before = {k:p.clone() for k,p in actor.state_dict().items()}
    actor.train()
    stop='episodes'
    for i in range(episodes):
        if time.monotonic()-start>=seconds:
            stop='walltime'
            break
        rows = tr.iloc[rng.choice(len(tr),16,replace=False)]
        task,outcomes = task_from_rows(rows,source,manifest['identity'],'train',baseline,i)
        result,logps,trace = episode(task,outcomes,'learned',xmap,predmap,mean,scale,seed=seed+i,actor=actor,training=True)
        reward = result['return_value']/scale
        advantage = reward-ema
        optimizer.zero_grad(set_to_none=True)
        loss = -torch.stack(logps).sum()*float(advantage)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite policy gradient')
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(),1.)
        optimizer.step()
        ema = .95*ema+.05*reward
        history.append(dict(episode=i+1,reward=result['return_value'],regret=result['regret']))
        if i<4:
            traces.append(dict(expert_demonstration=False,split='train',trajectory=trace))
    if not history:
        raise ValueError('budget exhausted before first training episode')
    if all(torch.equal(before[k],p) for k,p in actor.state_dict().items()):
        raise ValueError('policy weights did not update')
    actor.eval()
    out.mkdir(parents=True)
    torch.save(dict(model=actor.state_dict()),out/'policy.pt')
    # Keep eval pools separate, no shared scaffolds across pools; no eval training.
    tasks,outcomes = [],{}
    for start_index in range(0,len(vr)-15,16):
        task,values = task_from_rows(vr.iloc[start_index:start_index+16],source,manifest['identity'],'validation',baseline,len(tasks))
        tasks.append(task)
        outcomes[task.task_id] = values
    write_bundle(out/'validation_pools',tasks,outcomes,dict(assembly_identity=manifest['identity'],split='validation',
                 source_id=source_id,selection='hash-chosen single entity/scaffold, disjoint16candidate pools; label-blind',
                 prediction_source_sha256=sha256_file(Path(predictor)/'report.json')))
    # Restore saved weights before evaluation; policy checkpoint parity is therefore exercised.
    restored = Actor()
    restored.load_state_dict(torch.load(out/'policy.pt',weights_only=True,map_location='cpu')['model'])
    restored.eval()
    frozen = {k:p.clone() for k,p in restored.state_dict().items()}
    by_policy = {name:[] for name in ['random','greedy','diversity','learned']}
    for i,task in enumerate(tasks):
        for name in by_policy:
            runs=[]
            for repeat in range(20 if name=='random' else 1):
                result,_,_ = episode(task,outcomes[task.task_id],name,xmap,predmap,mean,scale,seed=seed+10000+i*100+repeat,actor=restored)
                runs.append(result)
            by_policy[name].append(dict(task_id=task.task_id,selected_value=float(np.mean([r['selected_value'] for r in runs])),
                                        regret=float(np.mean([r['regret'] for r in runs])),return_value=float(np.mean([r['return_value'] for r in runs])),
                                        curve=np.mean([r['curve'] for r in runs],axis=0).tolist(),queries=4,invalid_actions=0,
                                        decision_seconds=float(np.mean([r['decision_seconds'] for r in runs])),
                                        random_repeats=len(runs)))
    assert all(torch.equal(frozen[k],p) for k,p in restored.state_dict().items())
    write_json(out/'episodes.json',by_policy)
    write_json(out/'training.json',dict(history=history,example_rollouts=traces))
    summaries = {name:dict(mean_selected=float(np.mean([r['selected_value'] for r in results])),
                           mean_regret=float(np.mean([r['regret'] for r in results])),
                           mean_return=float(np.mean([r['return_value'] for r in results])),
                           mean_decision_seconds=float(np.mean([r['decision_seconds'] for r in results])),
                           query_curve=np.mean([r['curve'] for r in results],axis=0).tolist(),queries_per_episode=4,invalid_rate=0.)
                 for name,results in by_policy.items()}
    comparisons = {name:bootstrap_difference([r['selected_value'] for r in by_policy['learned']],
                                            [r['selected_value'] for r in by_policy[name]],seed)
                   for name in ['random','greedy','diversity']}
    report = dict(schema='minimol_acquisition_policy_v1',status='INCOMPLETE_WALLTIME' if stop=='walltime' else 'COMPLETED_DEVELOPMENT_POLICY',
                  assembly_identity=manifest['identity'],predictor_report_sha256=sha256_file(Path(predictor)/'report.json'),
                  predictor=str(Path(predictor).resolve()),source_id=source_id,units=source['units'],direction='maximize',
                  objective='retrospective maximization of this native property; no drug-quality/clinical claim',
                  parameters=sum(p.numel() for p in actor.parameters()),algorithm='REINFORCE, EMA baseline, gradient clip1; frozen molecular predictor',
                  features='predicted_z, observed_kernel_residual, maxTanimoto, nearest_observed_z, mean_observed_z, count/4, fp_density',
                  training_episodes=len(history),requested_episodes=episodes,training_seed=seed,stop=stop,walltime_limit_seconds=seconds,
                  elapsed_seconds=time.monotonic()-start,train_scaffolds=len(tr),validation_scaffolds=len(vr),validation_pools=len(tasks),
                  excluded_validation_remainder=len(vr)%16,pool_size=16,query_budget=4,
                  validation_fit=False,test_labels_read=False,adaptive_to_observed_measurements=True,
                  early_stop_or_abstain_learned=False,training_rollouts_are_expert=False,
                  validation_scope='development; fixed episodes no policy selection; underlying predictor selected on this development split',
                  decision_latency_excludes_shared_predictor=True,
                  validation_bundle_manifest_sha256=sha256_file(out/'validation_pools/manifest.json'),
                  metrics=summaries,paired_comparisons=comparisons,code_sha256=sha256_file(__file__),
                  model_code_sha256=sha256_file(Path(__file__).with_name('multitask.py')),
                  rights='LOCAL_USE; no publication approval',
                  files={p.name:sha256_file(p) for p in out.iterdir() if p.is_file()})
    write_json(out/'report.json',report)
    return report


def evaluate_bundle(policy,predictor,bundle,*,seed=11):
    """Frozen replay of the exact pinned validation benchmark, no new split claims."""
    root = Path(policy)
    report = read_json(root/'report.json')
    if report.get('schema')!='minimol_acquisition_policy_v1' or report['code_sha256']!=sha256_file(__file__):
        raise ValueError('unsupported/changed acquisition runtime')
    if report['files']['policy.pt']!=sha256_file(root/'policy.pt') or sha256_file(Path(predictor)/'report.json')!=report['predictor_report_sha256']:
        raise ValueError('policy or predictor changed')
    if sha256_file(Path(bundle)/'manifest.json')!=report['validation_bundle_manifest_sha256']:
        raise ValueError('validation benchmark changed; evaluate the pinned measured bundle')
    tasks,outcomes,_ = load_bundle(bundle,mode='evaluation')
    if any(t.split!='validation' or t.source!=report['source_id'] or t.query_budget!=4 or len(t.candidates)!=16 or t.direction!='maximize' for t in tasks.values()):
        raise ValueError('compatible validation-only pools required; test evaluation is a separate gate')
    model,m = runtime(predictor)
    actor = Actor()
    actor.load_state_dict(torch.load(root/'policy.pt',weights_only=True,map_location='cpu')['model'])
    actor.eval()
    source = next(s for s in m['sources'] if s['id']==report['source_id'])
    j = source['task_index']
    # Derive normalization from the exact predictor train statistics only.
    mean,scale = m['stats'][j]['mean'],m['stats'][j]['scale']
    results = []
    for i,task in enumerate(tasks.values()):
        if task.units!=source['units'] or task.context.assay_id!=source['assay_id'] or task.source_sha256!=report['assembly_identity']:
            raise ValueError('pool context/provenance mismatch')
        frame = pd.DataFrame([dict(entity_id=c.id,smiles=c.smiles,assay_id=source['assay_id']) for c in task.candidates])
        x = fingerprints(frame)
        with torch.no_grad():
            pred = model(torch.tensor(x))[:,j].numpy()*scale+mean
        result,_,_ = episode(task,outcomes[task.task_id],'learned',dict(zip(frame.entity_id,x,strict=True)),
                             dict(zip(frame.entity_id,pred,strict=True)),mean,scale,seed=seed+10000+i*100,actor=actor)
        results.append(dict(task_id=task.task_id,**result))
    return results
