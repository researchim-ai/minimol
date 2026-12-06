import pandas as pd
import pytest

from minimol.hub.coverage import summarize


def test_coverage_counts_measured_pairs_and_absence_without_imputation():
    sources=[dict(id='first',task_index=0),dict(id='second',task_index=1),dict(id='third',task_index=2)]
    frame=pd.DataFrame([dict(entity_id=e,task_index=j,value=v,group_id=g)
                        for e,j,v,g in [('a',0,0.,'g1'),('a',1,1.,'g1'),('b',0,1.,'g2'),
                                        ('c',0,0.,'g3'),('c',1,0.,'g3'),('c',2,1.,'g3')]])
    r=summarize(frame,sources)
    assert r['unique_molecules']==3 and r['measured_labels']==6
    assert r['missing_labels']==3 and r['complete_panel_molecules']==1
    assert r['multi_endpoint_molecules']==2
    assert r['pairs'][0]['entities']==2 and r['pairs'][0]['groups']==2
    assert r['pairs'][1]['entities']==1
    with pytest.raises(ValueError,match='duplicate'):
        summarize(pd.concat([frame,frame.iloc[:1]]),sources)


def test_single_task_observations_do_not_create_a_fully_measured_panel():
    frame=pd.DataFrame([dict(entity_id='a',task_index=0,value=0.,group_id='g1'),
                        dict(entity_id='b',task_index=1,value=0.,group_id='g2')])
    r=summarize(frame,[dict(id='first',task_index=0),dict(id='second',task_index=1)])
    assert r['complete_panel_molecules']==0 and r['pairs'][0]['entities']==0
    assert r['missing_labels']==2  # measured zeros remain observed labels
    with pytest.raises(ValueError,match='unknown endpoint'):
        summarize(frame,[dict(id='first',task_index=0)])


def test_new_panel_sources_remain_metadata_only_and_block_training():
    from minimol.hub.core import catalog, require_usable

    entries=catalog()
    for id in ['nih.tox21_panel','epa.toxcast_panel']:
        source=entries[id]
        assert source.decision=='REVIEW_REQUIRED' and source.adapter=='metadata_only'
        with pytest.raises(ValueError,match='review'):
            require_usable(source)
