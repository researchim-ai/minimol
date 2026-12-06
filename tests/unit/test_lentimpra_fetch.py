import hashlib
import runpy

import pytest


def test_pinned_size_git_blob_and_encode_hashes(tmp_path):
    verify = runpy.run_path('scripts/fetch_lentimpra.py')['verify']
    path = tmp_path / 'table.tsv'
    body = b'sequence\tactivity\nACGT\t1.25\n'
    path.write_bytes(body)
    spec = {'path': path.name, 'size': len(body),
            'git_blob_sha1': hashlib.sha1(f'blob {len(body)}\0'.encode() + body).hexdigest(),
            'md5': hashlib.md5(body).hexdigest()}
    assert verify(path, spec) == hashlib.sha256(body).hexdigest()
    path.write_bytes(body.replace(b'1.25', b'9.99'))
    with pytest.raises(ValueError, match='blob mismatch'):
        verify(path, spec)
