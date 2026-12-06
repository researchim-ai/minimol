#!/usr/bin/env python3
import json

from minimol.data.sharpr import prepare

if __name__ == '__main__':
    print(json.dumps(prepare('data/raw/sharpr_ernst2016/Scaleup_counts_sequences.zip',
                            'data/processed/sharpr_v1'), indent=2))
