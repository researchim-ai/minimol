"""Strict public-task boundary for the separate Minimol-Retro research track."""
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


class RetroConstraints(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    excluded_stock: list[str]
    forbidden_classes: list[str]


class RetroTask(BaseModel):
    model_config = ConfigDict(extra='forbid',strict=True)
    constraints: RetroConstraints
    max_depth: StrictInt = Field(ge=1,le=32)
    max_routes: StrictInt = Field(ge=1,le=100)
    min_routes: StrictInt = Field(ge=1,le=100)
    parent_id: str = Field(min_length=1)
    schema_version: Literal['retro-task-v2']
    split: Literal['train','validation','test','heldout']
    stock_id: Literal['paroutes-archive-leaves']
    target_smiles: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    variant: Literal['standard','max_depth','restricted_stock','forbidden_class','diversity']

    @model_validator(mode='after')
    def route_bounds(self):
        if self.min_routes>self.max_routes:
            raise ValueError('min_routes must not exceed max_routes')
        return self


def load_public_tasks(root, split):
    if split not in {'train','validation','test','heldout'}:
        raise ValueError('unknown public split')
    rows = []
    seen = set()
    with (Path(root)/'tasks-public'/f'{split}.jsonl').open() as source:
        for number,line in enumerate(source,1):
            task = RetroTask.model_validate_json(line)
            if task.split!=split or task.task_id in seen:
                raise ValueError(f'wrong split or duplicate task at line{number}')
            seen.add(task.task_id)
            rows.append(task)
    if not rows:
        raise ValueError('empty split')
    return rows


def audit_public(root, config):
    """Audit public target identity only; never claim private-route leakage is checked."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    tables = {split:load_public_tasks(root,split) for split in ['train','validation','test','heldout']}
    failures, warnings = [], []
    owners = {key:{} for key in ['task_id','parent_id','canonical_target']}
    scaffolds = {}
    targets = {}
    summaries = {}
    for split,tasks in tables.items():
        if len(tasks)!=config['split_counts'][split] or len(tasks)!=manifest['splits'][split]['tasks']:
            failures.append({'kind':'row_count','split':split,'actual':len(tasks)})
        for task in tasks:
            mol = Chem.MolFromSmiles(task.target_smiles)
            if mol is None:
                failures.append({'kind':'invalid_smiles','task_id':task.task_id})
                continue
            canonical = Chem.MolToSmiles(mol,isomericSmiles=True)
            for key,value in [('task_id',task.task_id),('parent_id',task.parent_id),('canonical_target',canonical)]:
                owners[key].setdefault(value,set()).add(split)
            targets.setdefault(canonical,{'mol':mol,'splits':set()})['splits'].add(split)
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False)
            if scaffold and scaffold not in manifest['leakage']['generic_scaffolds']:
                scaffolds.setdefault(scaffold,set()).add(split)
        summaries[split] = {'tasks':len(tasks),'parents':len({t.parent_id for t in tasks}),
            'variants':dict(Counter(t.variant for t in tasks))}
    for key,values in owners.items():
        for value,splits in values.items():
            if len(splits)>1:
                failures.append({'kind':'cross_split_'+key,'value':value,'splits':sorted(splits)})
    shared_scaffolds = [{'scaffold':s,'splits':sorted(v)} for s,v in scaffolds.items() if len(v)>1]
    if shared_scaffolds:
        warnings.append('Shared non-generic target Murcko scaffolds; upstream scaffold-group equivalence is not reproduced.')
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    train = [generator.GetFingerprint(v['mol']) for v in targets.values() if 'train' in v['splits']]
    held = [(key,v,generator.GetFingerprint(v['mol'])) for key,v in targets.items() if v['splits']!={'train'}]
    near = []
    for index,(canonical,value,fp) in enumerate(held):
        train_max = max(DataStructs.BulkTanimotoSimilarity(fp,train),default=0.)
        if train_max>=.9:
            near.append({'kind':'train_to_evaluation_target','target':canonical,'max_similarity':train_max,
                         'splits':sorted(value['splits'])})
        # Include different targets within the same evaluation split, as the card claims.
        others = held[index+1:]
        similarity = DataStructs.BulkTanimotoSimilarity(fp,[v[2] for v in others])
        for other,score in zip(others,similarity,strict=True):
            if score>=.9:
                near.append({'kind':'evaluation_target_pair','targets':[canonical,other[0]],
                             'max_similarity':score,'splits':[sorted(value['splits']),sorted(other[1]['splits'])]})
    if near:
        failures.append({'kind':'morgan_r2_2048_near_duplicate','count':len(near)})
    return {'status':'PUBLIC_TARGET_AUDIT_FAIL' if failures else 'PUBLIC_TARGET_AUDIT_PASS',
        'revision':config['revision'],'splits':summaries,'failures':failures,'warnings':warnings,
        'shared_non_generic_target_scaffolds':shared_scaffolds,'near_duplicate_pairs':near,
        'similarity_definition':'RDKit Morgan radius2/2048bits, Tanimoto>=0.90; upstream fingerprint settings unverified',
        'private_routes_read':False,'heldout_answers_opened':False,'training_ready':False,
        'pending':['private train-route label preparation','patent/intermediate/reaction leakage audit',
                   'verifier and task-specific library visibility audit','independent strict-solution metric'],
        'scope':'public task/parent/canonical target audit; not a complete reaction-route leakage audit'}
