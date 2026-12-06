#!/usr/bin/env python3
"""Fetch only pinned author lentiMPRA tables/coordinates into an ignored local cache."""
import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from minimol.data.fetch_public import _registry_row, assert_local_cache
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json


def verify(path, spec):
    if path.stat().st_size != spec['size']:
        raise ValueError('size mismatch: ' + spec['path'])
    if 'git_blob_sha1' in spec:
        digest = hashlib.sha1(f"blob {spec['size']}\0".encode())
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != spec['git_blob_sha1']:
            raise ValueError('author Git blob mismatch: ' + spec['path'])
    if 'md5' in spec:
        digest = hashlib.md5()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != spec['md5']:
            raise ValueError('ENCODE checksum mismatch: ' + spec['path'])
    return sha256_file(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/data/lentimpra_agarwal2025.json')
    p.add_argument('--registry', default='LICENSES/data_registry.csv')
    p.add_argument('--out', default='data/raw/lentimpra_agarwal2025')
    a = p.parse_args()
    config = json.loads(Path(a.config).read_text())
    row = _registry_row(Path(a.registry), config['source'])
    if row['version'] != config['revision'] or config['decision'] != 'LOCAL_USE':
        raise ValueError('registry/config identity differs')
    if sum(f['size'] for f in config['files']) > config['max_bytes']:
        raise ValueError('download exceeds fixed byte budget')
    root = assert_local_cache(Path(a.out))
    started = time.monotonic()

    def fetch(spec):
        path = (root / spec['path']).resolve()
        if path.parent != root.resolve():
            raise ValueError('flat safe cache filenames required')
        if not path.exists():
            partial = path.with_suffix(path.suffix + '.partial')
            try:
                request = urllib.request.Request(spec['url'], headers={'User-Agent': 'Minimol research data importer'})
                with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as handle:
                    received = 0
                    while chunk := response.read(256 * 1024):
                        received += len(chunk)
                        if received > spec['size']:
                            raise ValueError('download exceeded expected size')
                        handle.write(chunk)
                verify(partial, spec)
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        digest = verify(path, spec)
        print(json.dumps({'verified': spec['path'], 'bytes': spec['size']}), flush=True)
        return spec['path'], digest

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        hashes = dict(pool.map(fetch, config['files']))
    atomic_json(root / 'provenance.json', {**config, 'file_sha256': hashes,
        'config_sha256': sha256_file(a.config), 'license_registry_sha256': sha256_file(a.registry),
        'elapsed_seconds': time.monotonic() - started, 'redistribution': 'no',
        'note': 'Local research cache only; source copyright/license retained. No downloaded code executed.'})


if __name__ == '__main__':
    main()
