import hashlib
import json

import pytest

from minimol import research_bigsol_source as source
from minimol.hub import core
from minimol.tracking import sha256_file


def test_fetch_checks_exact_bytes_and_never_fetches_derived_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(core,"WORKSPACE",tmp_path)
    monkeypatch.setattr(source,"WORKSPACE",tmp_path)
    payload=b"reviewed measured/protocol file\n"
    files=[dict(key=name,size=len(payload),checksum='md5:'+hashlib.md5(payload).hexdigest(),
                links=dict(self=f'https://zenodo.org/api/records/22648301/files/{name}/content')) for name in source.FILES]
    metadata=tmp_path/'metadata.json'
    metadata.write_text(json.dumps(dict(id=22648301,metadata=dict(license=dict(id='cc-by-4.0')),files=files)))
    config=tmp_path/'config.json'
    config.write_text(json.dumps(dict(schema='minimol_bigsol_source_config_v1',record=22648301,files=source.FILES,
                                     metadata=str(metadata),metadata_sha256=sha256_file(metadata))))
    calls=[]

    class Response:
        def raise_for_status(self):
            pass

        def iter_content(self,size):
            yield payload

    def get(url,**kwargs):
        assert 'gamma' not in url and 'densities' not in url
        calls.append(url)
        return Response()

    monkeypatch.setattr(source.requests,'get',get)
    out=tmp_path/'data/raw/source'
    result=source.fetch(config,out)
    assert len(calls)==3 and result['derived_gamma_acquired'] is False
    assert source.verify(out)[1]['license']=='CC-BY-4.0'
    (out/source.FILES[0]).write_bytes(b'tamper')
    with pytest.raises(ValueError,match='payload changed'):
        source.verify(out)
