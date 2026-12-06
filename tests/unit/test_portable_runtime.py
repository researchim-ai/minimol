import json
from pathlib import Path

import pytest
import torch

from minimol import gb1_rank_inference as native
from minimol.research_gb1_rank import RankNet
from minimol.runtime import code_file, load_bundle
from minimol.tracking import sha256_file


def test_portable_runtime_uses_installed_code_not_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(native,"WORKSPACE",Path('/unavailable-original-checkout'))
    torch.manual_seed(11)
    model=RankNet('mlp_log_rank').eval()
    torch.save(model.state_dict(),tmp_path/'seed11.pt')
    report=dict(schema="minimol_gb1_rank_bundle_v1",assay_id="SPG1_STRSG_Wu_2016",recipe="mlp_log_rank",
        reference="MVDGVA",sites_zero_based=[1,2,3,4],aggregation="equal_value_mean",parameters=19073,
        members=[dict(seed=11,file="seed11.pt",parameters=19073)],code_pins={},
        inference_code_sha256=sha256_file(native.__file__),files={"seed11.pt":sha256_file(tmp_path/'seed11.pt')})
    (tmp_path/'report.json').write_text(json.dumps(report))
    loaded=load_bundle(tmp_path)
    rows=[dict(assay_id="SPG1_STRSG_Wu_2016",amino_acids="VDGV"),dict(assay_id="SPG1_STRSG_Wu_2016",sequence="MVDGVA")]
    values=loaded.predict(rows)
    assert values[0]['prediction']==pytest.approx(values[1]['prediction'],abs=1e-6)
    (tmp_path/'seed11.pt').write_bytes(b'tamper')
    with pytest.raises(ValueError,match="payload changed"):
        load_bundle(tmp_path)


@pytest.mark.parametrize("value",["src/minimol/../outside.py","/etc/passwd","configs/secret.py"])
def test_code_pin_paths_cannot_escape_installed_package(value):
    with pytest.raises(ValueError):
        code_file(value)
