"""Recipe bridge without altering frozen panel preparation/model modules."""
from pathlib import Path

from minimol.hub.core import load_lock, read_json
from minimol.tracking import sha256_file


def pin():
    root=Path(__file__).parent
    return {name:sha256_file(root/name) for name in ['panel_data.py','assembly.py']}|{
        'standardizer':sha256_file(root.parent/'data/standardize.py')}


def assemble(lock_path,out,*,include_test=False,seed=11):
    from minimol.hub.panel_data import SOURCE_ID, build

    recipe=read_json(lock_path)
    if include_test:
        raise ValueError('panel stage does not materialize any heldout or original test')
    if recipe.get('schema')=='minimol_recipe_v1' and (
        recipe['seed']!=seed or recipe['include_test'] or recipe.get('preprocessing')!=pin()
        or recipe['builder']!='minimol.hub.panel_data:v1'
    ):
        raise ValueError('panel recipe flags/code pin changed')
    source,payload,_=load_lock(lock_path)
    if source.id!=SOURCE_ID or source.adapter!='tox21_panel':
        raise ValueError('reviewed original training panel source required')
    return build(payload,out,seed=seed)


def profile(assembly,out):
    from minimol.hub.core import cache_destination, write_json
    from minimol.hub.panel_data import load

    root,m=load(assembly)
    out=cache_destination(out,'artifacts')
    result=dict(schema='minimol_panel_profile_v1',assembly_identity=m['identity'],
                splits={s:m['counts'][s] for s in ['train','calibration','validation']},
                source_qc=read_json(root/'audit.json'),test_labels_read=False,
                heldout_materialized=False,scope='development-only counts; raw ingestion inspected source labels for QC')
    write_json(out,result)
    return result
