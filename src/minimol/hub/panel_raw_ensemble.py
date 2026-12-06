"""Operational uniform raw ensemble, an explicit fixed comparator without calibration."""
from pathlib import Path

import pandas as pd
from scipy.special import expit

from minimol.hub.core import cache_destination, read_json, write_json
from minimol.hub.panel_calibration_v2 import raw_logits
from minimol.hub.panel_calibration_v2 import runtime as calibrated_runtime
from minimol.hub.panel_data import ASSAYS
from minimol.tracking import sha256_file


def export(wrapper,out):
    report=calibrated_runtime(wrapper)
    if report['seeds']!=[11,29,47] or report['model_count']!=3:
        raise ValueError('raw comparator requires all fixed seeds11/29/47')
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    result=dict(schema='minimol_panel_raw_ensemble_v1',status='DEVELOPMENT_FIXED_UNIFORM_ENSEMBLE',
                parent_wrapper=str(Path(wrapper).resolve()),parent_sha256=sha256_file(Path(wrapper)/'report.json'),
                assembly_identity=report['assembly_identity'],base_runs=report['base_runs'],seeds=report['seeds'],
                model_count=3,parameters_total=report['base_parameters'],calibration_parameters=0,
                combination='uniform mean of three raw sigmoid probabilities; no selected seed/weights/calibrator',
                metrics=report['macro']['raw'],validation_checkpoint_selection_in_bases=True,test_labels_read=False,
                code_sha256=sha256_file(__file__),dependency_sha256=sha256_file(Path(__file__).with_name('panel_calibration_v2.py')),
                scope='raw comparator predeclared in followup_v2; development result, not independent test/SOTA',rights='LOCAL_USE; no publication')
    write_json(out/'report.json',result)
    return result


def probabilities(run,frame):
    root=Path(run)
    report=read_json(root/'report.json')
    if report.get('schema')!='minimol_panel_raw_ensemble_v1' or report['code_sha256']!=sha256_file(__file__):
        raise ValueError('raw ensemble runtime changed/unsupported')
    if report['dependency_sha256']!=sha256_file(Path(__file__).with_name('panel_calibration_v2.py')):
        raise ValueError('raw ensemble dependency changed')
    if sha256_file(Path(report['parent_wrapper'])/'report.json')!=report['parent_sha256']:
        raise ValueError('raw ensemble parent metadata changed')
    calibrated_runtime(report['parent_wrapper'])  # base report and file pins still apply
    z,_=raw_logits([r['path'] for r in report['base_runs']],frame)
    return expit(z),report


def predict(run,records):
    from minimol.hub.assembly import molecule

    if not records:
        raise ValueError('nonempty structures required')
    values,report=probabilities(run,pd.DataFrame([dict(smiles=molecule(r['smiles'])[0]) for r in records]))
    return [dict(id=str(r.get('id',i)),probabilities={a:float(values[i,j]) for j,a in enumerate(ASSAYS)},
                 model_count=3,parameters_total=report['parameters_total'],kind='raw_seed_ensemble_assay_probabilities_not_clinical_risk')
            for i,r in enumerate(records)]
