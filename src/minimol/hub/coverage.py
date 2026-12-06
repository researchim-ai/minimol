"""Measured-label overlap audit; never invent missing biological outcomes."""
import itertools

from minimol.hub.core import cache_destination, write_json
from minimol.hub.studio_data import development
from minimol.tracking import sha256_file


def summarize(frame,sources):
    required={'entity_id','group_id','task_index','value'}
    if not required<=set(frame):
        raise ValueError('measured identity/group/task/value columns required')
    if frame[['entity_id','task_index']].duplicated().any():
        raise ValueError('duplicate entity/endpoint measurements need a separate repeated-measurement adapter')
    indices={s['task_index']:s['id'] for s in sources}
    if not set(frame.task_index)<=set(indices):
        raise ValueError('unknown endpoint in measured panel')
    panels=frame.groupby('entity_id').task_index.agg(lambda values:tuple(sorted(values)))
    memberships={j:set(frame[frame.task_index==j].entity_id) for j in indices}
    pairs=[]
    for a,b in itertools.combinations(indices,2):
        paired=memberships[a]&memberships[b]
        pairs.append(dict(endpoints=[indices[a],indices[b]],entities=len(paired),
                          groups=int(frame[frame.entity_id.isin(paired)].group_id.nunique())))
    counts=panels.value_counts()
    return dict(rows=len(frame),unique_molecules=len(panels),measured_labels=len(frame),
                possible_labels=len(panels)*len(indices),missing_labels=len(panels)*len(indices)-len(frame),
                complete_panel_molecules=int(panels.map(len).eq(len(indices)).sum()),
                multi_endpoint_molecules=int(panels.map(len).ge(2).sum()),
                observed_patterns=[dict(endpoints=[indices[j] for j in pattern],molecules=int(n))
                                   for pattern,n in sorted(counts.items(),key=lambda item:(-item[1],item[0]))],
                pairs=pairs,
                scope='co-measured source endpoints, not necessarily a matched experiment/cell/condition or a complete drug profile')


def audit(assembly,out):
    train,val,manifest=development(assembly)
    # development() opens only the train/validation tables, never source test.
    out=cache_destination(out,'artifacts')
    reports={split:summarize(frame,manifest['sources']) for split,frame in [('train',train),('validation',val)]}
    report=dict(schema='minimol_measured_panel_coverage_v1',assembly_identity=manifest['identity'],
                sources=[dict(id=s['id'],kind=s['kind'],units=s['units'],assay_id=s['assay_id']) for s in manifest['sources']],
                splits=reports,test_labels_read=False,imputed_values_used_as_measurements=False,
                code_sha256=sha256_file(__file__),
                interpretation='absence of a label means unmeasured, not inactive/negative; co-measured endpoints do not establish matched biological conditions',
                rights='same LOCAL_USE as underlying assembly; no new permission or publication')
    write_json(out,report)
    return report
