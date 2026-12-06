"""Paired measured-panel benchmark; no labels passed to action selectors."""
import time
from pathlib import Path

import numpy as np

from minimol.hub.acquisition import representatives
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.hub.panel_data import ASSAYS, TRIAGE_ASSAYS, development
from minimol.hub.panel_env import PanelEnv, choose
from minimol.hub.panel_model import probabilities
from minimol.tracking import sha256_file

STRATEGIES=['random','fixed_order','assay_uncertainty','frozen_information','profile_information','greedy_certification']


def write_pools(out,public,private,assembly_identity,predictor_sha):
    out.mkdir(parents=True)
    write_json(out/'public.json',public)
    write_json(out/'private.json',private)
    manifest=dict(schema='minimol_panel_pools_v1',split='validation',tasks=len(public),assembly_identity=assembly_identity,
                  predictor_report_sha256=predictor_sha,private_outcomes_host_only=True,
                  files={name:sha256_file(out/name) for name in ['public.json','private.json']})
    write_json(out/'manifest.json',manifest)
    return manifest


def load_pools(path,mode='evaluation'):
    root=Path(path).resolve()
    m=read_json(root/'manifest.json')
    if m.get('schema')!='minimol_panel_pools_v1' or mode not in {'training','evaluation'}:
        raise ValueError('unsupported panel bundle or mode')
    if mode=='training' and m['split']!='train':
        raise ValueError('training rejects panel evaluation before private outcome access')
    if set(m['files'])!={'public.json','private.json'}:
        raise ValueError('panel bundle must pin public and private files')
    for name,sha in m['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha256_file(p)!=sha:
            raise ValueError('panel bundle file changed or escaped')
    public=read_json(root/'public.json')
    private=read_json(root/'private.json')
    if len(public)!=m['tasks'] or set(private)!={p['task_id'] for p in public} or any(p['split']!=m['split'] for p in public):
        raise ValueError('panel bundle task/split identity mismatch')
    return public,private,m


def replay(task,truth,strategy,seed):
    env=PanelEnv(task['candidate_ids'],task['assays'],task['probabilities'],truth,budget=task['budget'])
    obs=env.reset()
    curve=[env._host_metrics()]
    actions=[]
    rng=np.random.default_rng(seed)
    start=time.perf_counter()
    while not obs['done']:
        action=choose(obs,strategy,rng)
        obs=env.step(action)
        actions.append(action)
        curve.append(env._host_metrics())
    elapsed=time.perf_counter()-start
    # Unit-cost curves; finished episodes retain final result at remaining budgets.
    curve.extend([curve[-1]]*(task['budget']+1-len(curve)))
    return dict(curve=curve,actions=actions,decision_seconds=elapsed,final=curve[-1])


def paired(candidate,reference,seed):
    delta=np.asarray(candidate)-np.asarray(reference)
    rng=np.random.default_rng(seed)
    samples=[float(delta[rng.integers(0,len(delta),len(delta))].mean()) for _ in range(1000)]
    return dict(candidate_minus_reference=float(delta.mean()),descriptive_CI95=np.quantile(samples,[.025,.975]).tolist(),
                scaffold_disjoint_pools=len(delta),scope='conditional on this one development-selected fitted predictor and fixed pools')


def benchmark(assembly,predictor,out,*,seed=11,budget=12):
    if type(budget) is not int or not 1<=budget<=24:
        raise ValueError('panel pilot budget must be1..24 simulated units')
    parts,manifest=development(assembly)
    frame=parts['validation']
    complete=frame[TRIAGE_ASSAYS].notna().all(axis=1)
    eligible=frame[complete].copy()
    chosen=representatives(eligible,seed)
    if len(chosen)<80:
        raise ValueError('at least80 complete-panel validation scaffolds required; no synthetic fallback')
    # Model input is structures only; outcomes are passed only into the trusted host env.
    predictions,model=probabilities(predictor,chosen[['smiles']])
    if model['assembly_identity']!=manifest['identity']:
        raise ValueError('panel predictor/assembly mismatch')
    out=cache_destination(out,'artifacts')
    columns=[ASSAYS.index(a) for a in TRIAGE_ASSAYS]
    public=[]
    private={}
    for start in range(0,len(chosen)-7,8):
        pool=chosen.iloc[start:start+8]
        task_id=f'panel-validation-{start//8}'
        public.append(dict(task_id=task_id,split='validation',candidate_ids=pool.entity_id.tolist(),
                           group_ids=pool.group_id.tolist(),smiles=pool.smiles.tolist(),assays=TRIAGE_ASSAYS,
                           probabilities=predictions[start:start+8][:,columns].tolist(),budget=budget,
                           source='nih.tox21_training2014',profile='any active in three named stress-response assays',
                           measurement_context='distinct in-vitro assay contexts, not a simultaneous experiment or human safety panel'))
        private[task_id]=pool[TRIAGE_ASSAYS].astype(int).values.tolist()
    write_pools(out/'validation_pools',public,private,manifest['identity'],sha256_file(Path(predictor)/'report.json'))
    public,private,bundle=load_pools(out/'validation_pools')
    results={name:[] for name in STRATEGIES}
    for i,task in enumerate(public):
        for name in STRATEGIES:
            runs=[replay(task,private[task['task_id']],name,seed+i*100+repeat) for repeat in range(20 if name=='random' else 1)]
            curves=[]
            for k in range(budget+1):
                keys=['accuracy','brier','certified_coverage','spent','queries','false_active','false_inactive','profile_positive_rate','deferred_candidates']
                curves.append({key:float(np.mean([r['curve'][k][key] for r in runs])) for key in keys})
            results[name].append(dict(task_id=task['task_id'],curve=curves,random_repeats=len(runs),
                                      mean_decision_seconds=float(np.mean([r['decision_seconds'] for r in runs])),
                                      example_actions=runs[0]['actions']))
    summaries={name:dict(curve=[{key:float(np.mean([r['curve'][k][key] for r in rows])) for key in rows[0]['curve'][0]}
                                for k in range(budget+1)],mean_decision_seconds=float(np.mean([r['mean_decision_seconds'] for r in rows])))
               for name,rows in results.items()}
    t=parts['train']
    tc=t[t[TRIAGE_ASSAYS].notna().all(axis=1)]
    prior=float(tc[TRIAGE_ASSAYS].max(axis=1).mean())
    truths=np.concatenate([np.max(private[t['task_id']],axis=1) for t in public])
    constant=dict(probability=prior,accuracy=float(((prior>=.5)==truths).mean()),brier=float(((prior-truths)**2).mean()),
                  source='complete-panel TRAIN prevalence; no measurements/no validation fitting')
    comparison={reference:{key:paired([r['curve'][-1][key] for r in results['profile_information']],
                                      [r['curve'][-1][key] for r in results[reference]],seed)
                           for key in ['accuracy','brier','certified_coverage']}
                for reference in ['random','assay_uncertainty','frozen_information','greedy_certification']}
    write_json(out/'episodes.json',results)
    report=dict(schema='minimol_panel_benchmark_v1',status='COMPLETED_MEASURED_DEVELOPMENT_BENCHMARK',
                assembly_identity=manifest['identity'],predictor_report_sha256=sha256_file(Path(predictor)/'report.json'),
                seed=seed,pool_size=8,budget=budget,assays=TRIAGE_ASSAYS,validation_molecules=len(frame),
                complete_panel_rows=len(eligible),complete_panel_scaffolds=len(chosen),pools=len(public),
                evaluated_candidates=len(public)*8,excluded_scaffold_remainder=len(chosen)%8,
                metrics=summaries,paired_profile_information=comparison,constant_profile_baseline=constant,
                test_labels_read=False,source_official_test_downloaded=False,validation_policy_fit=False,learned_acquisition_policy=False,
                surrogate_outcomes_used=False,split='validation only; predictor selected on same development split',
                certificate_semantics='logical any-positive/all-measured-zero under recorded labels; NOT statistical joint calibration or clinical safety',
                profile_probability_semantics='independent-assay heuristic after queries; calibrated single heads do not imply calibrated joint probabilities',
                costs='one simulated unit per assay, not real laboratory cost',
                cohort_selection='complete three-assay subset, label-availability selection bias; no generalization claim to all missing panels',
                pool_sampling='one hash-chosen entity per scaffold, then disjoint pools; no label-value selection',
                files={name:sha256_file(out/name) for name in ['episodes.json','validation_pools/manifest.json']},
                code_hashes={name:sha256_file(Path(__file__).with_name(name)) for name in ['panel_benchmark.py','panel_env.py','panel_model.py']},
                rights='LOCAL_USE, no publication or official leaderboard claim')
    write_json(out/'report.json',report)
    return report


def evaluate(run):
    root=Path(run)
    r=read_json(root/'report.json')
    if r.get('schema')!='minimol_panel_benchmark_v1':
        raise ValueError('unsupported benchmark')
    for name,sha in r['code_hashes'].items():
        if sha256_file(Path(__file__).with_name(name))!=sha:
            raise ValueError('panel benchmark runtime changed')
    for name,sha in r['files'].items():
        file=(root/name).resolve()
        if not file.is_relative_to(root.resolve()) or sha256_file(file)!=sha:
            raise ValueError('panel benchmark file changed')
    public,private,_=load_pools(root/'validation_pools')
    rows=[replay(task,private[task['task_id']],'profile_information',r['seed']+i*100) for i,task in enumerate(public)]
    for metric in ['accuracy','brier','certified_coverage']:
        if not np.isclose(np.mean([row['final'][metric] for row in rows]),r['metrics']['profile_information']['curve'][-1][metric]):
            raise ValueError('panel saved replay mismatch')
    return dict(status='VERIFIED_FROZEN_PANEL_REPLAY',pools=len(rows),outcome_kind='measured_assay_activity')
