#!/usr/bin/env python3
"""Fetch only the26MB author counts/design archive; never software or model weights."""
import json
import urllib.request
from pathlib import Path

from minimol.tracking import sha256_file


def main():
    lock = json.loads(Path('configs/data/sharpr_ernst2016.json').read_text())
    root = Path('data/raw/sharpr_ernst2016')
    root.mkdir(parents=True, exist_ok=True)
    destination = root/'Scaleup_counts_sequences.zip'
    if not destination.exists():
        temporary = destination.with_suffix('.download')
        if temporary.exists():
            raise ValueError('partial source exists; inspect before retry')
        with urllib.request.urlopen(lock['url'], timeout=40) as response, temporary.open('xb') as output:
            count = 0
            while chunk := response.read(1048576):
                count += len(chunk)
                if count > lock['bytes']:
                    raise ValueError('download exceeded pinned size')
                output.write(chunk)
        if temporary.stat().st_size != lock['bytes'] or sha256_file(temporary) != lock['sha256']:
            raise ValueError('download integrity mismatch')
        temporary.replace(destination)
    if destination.stat().st_size != lock['bytes'] or sha256_file(destination) != lock['sha256']:
        raise ValueError('existing source integrity mismatch')
    print(json.dumps({'status': 'verified', 'path': str(destination), 'sha256': lock['sha256']}))


if __name__ == '__main__':
    main()
