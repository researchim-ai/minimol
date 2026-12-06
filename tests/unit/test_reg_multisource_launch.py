import pytest

from minimol.tracking import sha256_file
from minimol.training.reg_multisource_launch import budget_ledger, seal_outputs


def test_new_allocation_does_not_relabel_or_spend_previous_remaining_budget():
    ledger = budget_ledger('parent', 758.0129837789984, 10800, 'user approved proposed 3h run')
    assert ledger['study_cap_seconds'] == ledger['new_allocation_seconds'] == 10800
    assert ledger['prior_budget_reserved_seconds'] == 758.0129837789984
    assert ledger['prior_budget_carried_into_this_study_seconds'] == 0
    assert not ledger['budget_reset']
    with pytest.raises(ValueError):
        budget_ledger('parent', 758., 10800, '')
    with pytest.raises(ValueError):
        budget_ledger('parent', 758., 20000, 'approved only 3h')


def test_receipt_manifest_covers_checkpoints_in_both_arms_and_confirmation(tmp_path):
    import json
    paths = []
    for folder in ['control', 'multisource', 'confirmation']:
        p = tmp_path/folder/'target/candidate.pt'
        p.parent.mkdir(parents=True)
        p.write_bytes(folder.encode())
        paths.append(p)
    seal_outputs(tmp_path)
    actual = json.loads((tmp_path/'outputs_manifest.json').read_text())['output_hashes']
    assert actual == {str(p): sha256_file(p) for p in paths}
