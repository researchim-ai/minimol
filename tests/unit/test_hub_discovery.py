import pytest

from minimol.hub.discovery import eligible_assay, rank_assays


def row(i, assay, **kw):
    return dict(activity_id=i, assay_chembl_id=assay, data_validity_comment=None,
                potential_duplicate=0) | kw


def test_metadata_ranking_ignores_quality_flags_and_is_stable_on_ties():
    ranked, rejected = rank_assays([
        row(1,"B"), row(2,"A"), row(3,"B"), row(4,"A"),
        row(5,"C",potential_duplicate=1), row(6,"C",data_validity_comment="flag"),
    ], minimum=2)
    assert ranked == [dict(assay_id="A",eligible_activity_count=2), dict(assay_id="B",eligible_activity_count=2)]
    assert rejected == 2


def test_measurements_and_duplicate_pages_cannot_enter_selection():
    with pytest.raises(ValueError, match="measurements"):
        rank_assays([row(1,"A") | dict(standard_value=100)], minimum=1)
    with pytest.raises(ValueError, match="duplicate"):
        rank_assays([row(1,"A"),row(1,"A")], minimum=1)


def test_variant_or_low_confidence_assay_is_not_eligible():
    good = dict(target_chembl_id="CHEMBL203", assay_type="B", confidence_score=9, variant_sequence=None)
    assert eligible_assay(good,"CHEMBL203")
    assert not eligible_assay(good | dict(confidence_score=8),"CHEMBL203")
    assert not eligible_assay(good | dict(variant_sequence={"mutation":"L858R"}),"CHEMBL203")


def test_partial_scan_cannot_select_assay(tmp_path, monkeypatch):
    from minimol.hub import core, discovery

    monkeypatch.setattr(core,"WORKSPACE",tmp_path)

    def fake(resource, params=None):
        if resource == "status.json":
            return dict(chembl_db_version="ChEMBL_37"),"url"
        if resource.startswith("target/"):
            return dict(target_type="SINGLE PROTEIN",pref_name="fixture"),"url"
        if resource == "activity.json":
            return dict(page_meta=dict(total_count=101),activities=[row(i,"CHEMBL1") for i in range(100)]),"url"
        raise AssertionError("partial scan attempted assay selection")

    monkeypatch.setattr(discovery,"get_json",fake)
    result=discovery.discover("CHEMBL203",tmp_path/"artifacts/partial",minimum=20,max_rows=100)
    assert result["full_scan"] is False and result["selected"] is None


def test_release_drift_after_scan_blocks_source_selection(tmp_path, monkeypatch):
    from minimol.hub import core, discovery

    monkeypatch.setattr(core,"WORKSPACE",tmp_path)
    statuses=iter(["ChEMBL_37","ChEMBL_38"])

    def fake(resource,params=None):
        if resource == "status.json":
            return dict(chembl_db_version=next(statuses)),"url"
        if resource.startswith("target/"):
            return dict(target_type="SINGLE PROTEIN"),"url"
        if resource.startswith("assay/"):
            return dict(target_chembl_id="CHEMBL203",assay_type="B",confidence_score=9,variant_sequence=None),"url"
        return dict(page_meta=dict(total_count=20),activities=[row(i,"CHEMBL1") for i in range(20)]),"url"

    monkeypatch.setattr(discovery,"get_json",fake)
    with pytest.raises(ValueError,match="release changed"):
        discovery.discover("CHEMBL203",tmp_path/"artifacts/drift",minimum=20,max_rows=100)
    assert not (tmp_path/"artifacts/drift").exists()
