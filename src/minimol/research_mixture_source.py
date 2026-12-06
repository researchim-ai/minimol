"""Pinned MixtureSolDB measured table acquisition; ignored cache and publisher checks."""

import argparse
import hashlib

import requests

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file

RECORD = 18660057
FILE = 'MixtureSolDB.csv'


def config(path):
    c=read_json(path)
    if c['schema']!='minimol_mixture_source_config_v1' or c['record']!=RECORD or c['files']!=[FILE]:
        raise ValueError('exact measured MixtureSolDB file required')
    metadata=WORKSPACE/c['metadata']
    if sha256_file(metadata)!=c['metadata_sha256']:
        raise ValueError('publisher metadata changed')
    value=read_json(metadata)
    if int(value['id'])!=RECORD or value['metadata']['license']['id']!='cc-by-4.0':
        raise ValueError('reviewed publisher CC-BY4 declaration required')
    row=next(r for r in value['files'] if r['key']==FILE)
    url=f'https://zenodo.org/api/records/{RECORD}/files/{FILE}/content'
    if row['size']>42_000_000 or row['links']['self']!=url or not row['checksum'].startswith('md5:'):
        raise ValueError('bounded publisher file required')
    return c,row,url


def verify(run):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'data/raw').resolve()):
        raise ValueError('raw cache required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_mixture_source_v1' or r['file']!=FILE or r['record']!=RECORD:
        raise ValueError('measured mixture source required')
    if sha256_file(root/FILE)!=r['sha256'] or (root/FILE).stat().st_size!=r['size']:
        raise ValueError('source payload changed')
    return root,r


def fetch(path,out):
    c,row,url=config(path)
    raw=(WORKSPACE/c['raw']).resolve()
    if not raw.is_relative_to((WORKSPACE/'data/raw').resolve()):
        raise ValueError('configured raw cache required')
    reused=raw.exists()
    if reused:
        _,r=verify(raw)
        if r['config']!=c or r['code_sha256']!=sha256_file(__file__):
            raise ValueError('existing cache has a different acquisition contract')
    else:
        raw=cache_destination(raw,'data/raw')
        raw.mkdir(parents=True)
        response=requests.get(url,stream=True,timeout=45)
        response.raise_for_status()
        size,digest=0,hashlib.md5()
        part=raw/(FILE+'.part')
        with part.open('xb') as handle:
            for block in response.iter_content(65536):
                size+=len(block)
                if size>row['size']:
                    raise ValueError('publisher byte bound exceeded')
                digest.update(block)
                handle.write(block)
        if size!=row['size'] or 'md5:'+digest.hexdigest()!=row['checksum']:
            raise ValueError('publisher size/checksum mismatch')
        part.rename(raw/FILE)
        r=dict(schema='minimol_mixture_source_v1',record=RECORD,file=FILE,size=size,
            md5=digest.hexdigest(),sha256=sha256_file(raw/FILE),url=url,license='CC-BY-4.0',
            config=c,code_sha256=sha256_file(__file__),target='reported solute mole fraction;composition basis explicit',
            extra_tables_acquired=False,author_code_or_weights_acquired=False,automatic_training=False,automatic_publication=False)
        write_json(raw/'report.json',r)
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    result=dict(schema='minimol_mixture_fetch_receipt_v1',status='VERIFIED_RAW_CACHE',raw=str(raw.relative_to(WORKSPACE)),
        raw_report_sha256=sha256_file(raw/'report.json'),payload_sha256=r['sha256'],publisher_checksum_verified=True,
        cache_reused=reused,automatic_training=False,automatic_publication=False)
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='operation',required=True)
    f=sub.add_parser('fetch')
    f.add_argument('config')
    f.add_argument('--out',required=True)
    v=sub.add_parser('verify')
    v.add_argument('run')
    args=p.parse_args(argv)
    if args.operation=='fetch':
        fetch(args.config,args.out)
    else:
        verify(args.run)


if __name__=='__main__':
    main()
