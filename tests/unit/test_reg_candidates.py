import pandas as pd
import pytest

from minimol.data.reg_candidates import generate_candidates


def test_candidates_only_from_train_and_have_no_fabricated_labels():
    rows = pd.DataFrame([{'split': s, 'canonical_hash': s, 'sequence': 'ACGT'*50,
        'context_id': 0, 'context': 'study:assay:cell', 'object_id': s,
        'group_id': s, 'activity': 123.} for s in ['train', 'validation', 'test']])
    candidates = generate_candidates(rows, seeds=1, variants_per_seed=7)
    assert len(candidates) == 7
    assert len({c['candidate_id'] for c in candidates}) == 7
    for c in candidates:
        assert c['parent_object_id'] == 'train'
        assert c['experimental_activity'] is None and c['label_kind'] == 'unmeasured_candidate'
        assert 'activity' not in c
        assert sum(a != b for a, b in zip(c['sequence'], c['reference_sequence'], strict=True)) == 1
    assert candidates == generate_candidates(rows, seeds=1, variants_per_seed=7)
    with pytest.raises(ValueError, match='budget'):
        generate_candidates(rows, seeds=100, variants_per_seed=1000)
