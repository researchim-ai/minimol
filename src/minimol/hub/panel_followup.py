"""Fixed-seed followup and matched, frozen-pool calibration/ensemble comparisons."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimol.hub.core import cache_destination, read_json, write_json
from minimol.hub.panel_benchmark import (
    STRATEGIES,
    evaluate,
    load_pools,
    paired,
    replay,
    write_pools,
)
from minimol.hub.panel_calibration_v2 import fit_wrapper, probabilities
from minimol.hub.panel_data import ASSAYS, load
from minimol.hub.panel_model import train
from minimol.tracking import sha256_file


def benchmark_wrapper(wrapper,reference,out):
    out=cache_destination(out,'artifacts')
    evaluate(reference)  # pin old code, exact public/private files and reference replay
    baseline=read_json(Path(reference)/'report.json')
    tasks,private,m=load_pools(Path(reference)/'validation_pools')
    structures=pd.DataFrame([dict(smiles=s) for t in tasks for s in t['smiles']])
    values,model=probabilities(wrapper,structures)
    if model['assembly_identity']!=m['assembly_identity']:
        raise ValueError('wrapper and frozen evaluation pools belong to different assemblies')
    public=copy.deepcopy(tasks)
    columns=[ASSAYS.index(a) for a in tasks[0]['assays']]
    offset=0
    for task in public:
        n=len(task['candidate_ids'])
        task['probabilities']=values[offset:offset+n][:,columns].tolist()
        offset+=n
    write_pools(out/'validation_pools',public,private,m['assembly_identity'],sha256_file(Path(wrapper)/'report.json'))
    results={name:[] for name in STRATEGIES}
    for i,task in enumerate(public):
        for name in STRATEGIES:
            runs=[replay(task,private[task['task_id']],name,baseline['seed']+i*100+repeat) for repeat in range(20 if name=='random' else 1)]
            curves=[]
            for k in range(task['budget']+1):
                curves.append({metric:float(np.mean([r['curve'][k][metric] for r in runs]))
                               for metric in ['accuracy','brier','certified_coverage','spent','queries','false_active','false_inactive']})
            results[name].append(dict(task_id=task['task_id'],curve=curves,example_actions=runs[0]['actions']))
    summaries={name:dict(curve=[{key:float(np.mean([row['curve'][k][key] for row in rows])) for key in rows[0]['curve'][0]}
                                for k in range(len(rows[0]['curve']))]) for name,rows in results.items()}
    old=read_json(Path(reference)/'episodes.json')
    comparison={name:{metric:paired([row['curve'][-1][metric] for row in results[name]],
                                    [row['curve'][-1][metric] for row in old[name]],baseline['seed'])
                       for metric in ['accuracy','brier','certified_coverage']} for name in STRATEGIES}
    write_json(out/'episodes.json',results)
    report=dict(schema='minimol_panel_followup_benchmark_v2',status='COMPLETED_FIXED_POOL_DEVELOPMENT_COMPARISON',
                wrapper=str(Path(wrapper).resolve()),wrapper_report_sha256=sha256_file(Path(wrapper)/'report.json'),
                reference=str(Path(reference).resolve()),reference_report_sha256=sha256_file(Path(reference)/'report.json'),
                assembly_identity=model['assembly_identity'],pools=len(public),budget=tasks[0]['budget'],
                model_count=model['model_count'],parameters_total=model['parameters_total'],metrics=summaries,
                paired_against_seed11_platt_same_strategy=comparison,learned_acquisition_policy=False,
                validation_used_for_calibration_selection=False,test_labels_read=False,
                scope='same fixed measured development pools; conditional paired intervals, no independent test/SOTA claim',
                code_sha256=sha256_file(__file__),dependency_hashes=bench_dependencies(),
                files={name:sha256_file(out/name) for name in ['episodes.json','validation_pools/manifest.json']})
    write_json(out/'report.json',report)
    return report


def bench_dependencies():
    return {name:sha256_file(Path(__file__).with_name(name)) for name in ['panel_benchmark.py','panel_env.py','panel_calibration_v2.py']}


def verify(run):
    root=Path(run)
    report=read_json(root/'report.json')
    if report.get('schema')!='minimol_panel_followup_benchmark_v2' or report['code_sha256']!=sha256_file(__file__) or report['dependency_hashes']!=bench_dependencies():
        raise ValueError('followup benchmark runtime changed')
    for name,sha in report['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or sha256_file(path)!=sha:
            raise ValueError('followup benchmark files changed')
    if sha256_file(Path(report['wrapper'])/'report.json')!=report['wrapper_report_sha256']:
        raise ValueError('followup wrapper metadata changed')
    tasks,private,_=load_pools(root/'validation_pools')
    rows=[replay(task,private[task['task_id']],'assay_uncertainty',11+i*100) for i,task in enumerate(tasks)]
    for key in ['accuracy','brier','certified_coverage']:
        if not np.isclose(np.mean([r['final'][key] for r in rows]),report['metrics']['assay_uncertainty']['curve'][-1][key]):
            raise ValueError('followup replay mismatch')
    return dict(status='VERIFIED_FOLLOWUP_REPLAY',pools=len(tasks))


def run(assembly,base11,reference,out):
    out=cache_destination(out,'artifacts')
    _,manifest=load(assembly)
    baseline=read_json(Path(base11)/'report.json')
    if baseline['seed']!=11 or baseline['assembly_identity']!=manifest['identity']:
        raise ValueError('original seed11 must belong to this assembly')
    out.mkdir(parents=True)
    runs=[str(Path(base11).resolve())]
    for seed in [29,47]:
        path=out/f'seed{seed}'
        train(assembly,path,seed=seed,epochs=30,seconds=120)
        runs.append(str(path.resolve()))
    calibrated=[]
    for seed,base in zip([11,29,47],runs,strict=True):
        path=out/f'calibration_seed{seed}'
        fit_wrapper(assembly,[base],path)
        calibrated.append(path)
    ensemble=out/'ensemble3'
    fit_wrapper(assembly,runs,ensemble)
    benchmarks=[]
    for label,wrapper in zip(['seed11','seed29','seed47','ensemble3'],[*calibrated,ensemble],strict=True):
        benchmark_wrapper(wrapper,reference,out/f'benchmark_{label}')
        benchmarks.append(out/f'benchmark_{label}/report.json')
    seed_reports=[read_json(Path(r)/'report.json') for r in runs]
    selected=[read_json(p/'report.json') for p in calibrated]
    statistics={}
    for metric in ['auroc','brier']:
        raw=np.array([np.mean([m['raw'][metric] for m in r['metrics'].values()]) for r in seed_reports])
        guard=np.array([r['macro']['selected'][metric] for r in selected])
        statistics[metric]=dict(raw=dict(values=raw.tolist(),mean=float(raw.mean()),std_across_seeds=float(raw.std(ddof=1))),
                                calibration_selected=dict(values=guard.tolist(),mean=float(guard.mean()),std_across_seeds=float(guard.std(ddof=1))))
    report=dict(schema='minimol_panel_followup_v2',status='COMPLETED_FIXED_SEED_CALIBRATION_FOLLOWUP',seeds=[11,29,47],
                base_runs=runs,seed11_refit=False,new_network_fits=2,ensemble_is_independent_fourth_seed=False,
                assembly_identity=manifest['identity'],seed_statistics=statistics,
                ensemble=read_json(ensemble/'report.json')['macro'],
                ensemble_parameters=read_json(ensemble/'report.json')['parameters_total'],
                calibration_selection='GroupKFold3/scaffold on calibration only; identity/temperature/platt; predeclared OOF guard',
                benchmark_reports=[str(p.relative_to(out)) for p in benchmarks],test_labels_read=False,gpu_used=False,
                code_sha256=sha256_file(__file__),dependency_hashes=bench_dependencies(),
                files={str(p.relative_to(out)):sha256_file(p) for p in [*[x/'report.json' for x in calibrated],ensemble/'report.json',*benchmarks]},
                scope='three training seeds, same development data; no model/seed/ensemble-weight selection from validation; no test/SOTA claim')
    write_json(out/'report.json',report)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    stage=sub.add_parser('run')
    stage.add_argument('assembly')
    stage.add_argument('--base11',required=True)
    stage.add_argument('--reference',required=True)
    stage.add_argument('--out',required=True)
    check=sub.add_parser('verify')
    check.add_argument('run')
    args=p.parse_args(argv)
    try:
        result=run(args.assembly,args.base11,args.reference,args.out) if args.command=='run' else verify(args.run)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,KeyError,OSError) as e:
        p.exit(2,f'followup: {e}\n')


if __name__=='__main__':
    main()
