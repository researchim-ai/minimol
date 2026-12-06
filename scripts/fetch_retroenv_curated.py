#!/usr/bin/env python3
"""Fetch a pinned public-only RetroEnv snapshot; never fetch private answers."""
import argparse
import json
import urllib.request
from pathlib import Path

from minimol.tracking import sha256_file

CONFIG = Path('configs/data/retroenv_curated_v1.json')


def fetch(config, root):
    root = Path(root)
    for name, info in config['files'].items():
        path = Path(name)
        if (path.is_absolute() or '..' in path.parts or
                not (name in {'README.md','manifest.json','checksums.json'} or
                     name.startswith('tasks-public/') and path.suffix=='.jsonl')):
            raise ValueError('public metadata/tasks only: '+name)
        destination = root/path
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():
            temporary = destination.with_suffix(destination.suffix+'.download')
            if temporary.exists():
                raise ValueError('partial download requires inspection: '+str(temporary))
            url = f"https://huggingface.co/datasets/{config['repository']}/resolve/{config['revision']}/{name}"
            with urllib.request.urlopen(url,timeout=40) as response, temporary.open('xb') as output:
                size = 0
                while block := response.read(1048576):
                    size += len(block)
                    if size > info['bytes']:
                        raise ValueError('size limit exceeded: '+name)
                    output.write(block)
            if temporary.stat().st_size!=info['bytes'] or sha256_file(temporary)!=info['sha256']:
                raise ValueError('source integrity mismatch: '+name)
            temporary.replace(destination)
        if destination.stat().st_size!=info['bytes'] or sha256_file(destination)!=info['sha256']:
            raise ValueError('existing source integrity mismatch: '+name)
    return {'status':'VERIFIED_PUBLIC_SNAPSHOT','revision':config['revision'],
            'files':len(config['files']), 'bytes':sum(v['bytes'] for v in config['files'].values()),
            'private_answers_downloaded':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='data/raw/retroenv_curated_v1')
    args = parser.parse_args()
    print(json.dumps(fetch(json.loads(CONFIG.read_text()),args.root)))


if __name__ == '__main__':
    main()
