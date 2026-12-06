"""Bounded HTTP-range acquisition of author-licensed RNA source-data members only."""

import argparse
import io
import stat
import zipfile
from pathlib import PurePosixPath

import requests

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file

RECORD=11398662
ARCHIVE='Source Data.zip'
MEMBERS=['Source Data/Fig S13.csv','Source Data/Fig S14.csv']


class RangeReader(io.RawIOBase):
    def __init__(self,url,size,budget,session=None):
        self.url,self.size,self.budget=url,size,budget
        self.position,self.transferred=0,0
        self.receipts=[]
        self.session=session or requests.Session()
        self.etag=None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self,offset,whence=0):
        target=offset if whence==0 else self.position+offset if whence==1 else self.size+offset if whence==2 else -1
        if not 0<=target<=self.size:
            raise ValueError('bounded archive seek required')
        self.position=target
        return target

    def read(self,n=-1):
        n=min(self.size-self.position,self.size-self.position if n is None or n<0 else n)
        if self.transferred+n>self.budget:
            raise ValueError('archive transfer budget exceeded')
        pieces=[]
        while n:
            length=min(n,1_048_576)
            start,end=self.position,self.position+length-1
            response=self.session.get(self.url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=30)
            try:
                expected=f'bytes {start}-{end}/{self.size}'
                if response.status_code!=206 or response.headers.get('Content-Range')!=expected:
                    raise ValueError('exact HTTP206 range required;full download refused')
                if response.headers.get('Content-Encoding','identity')!='identity':
                    raise ValueError('encoded HTTP range refused')
                etag=response.headers.get('ETag')
                if self.etag is not None and etag!=self.etag:
                    raise ValueError('remote object ETag changed')
                if etag is not None:
                    self.etag=etag
                block=response.raw.read(length+1)
                if len(block)!=length:
                    raise ValueError('truncated/oversized range')
                pieces.append(block)
                self.receipts.append(dict(start=start,end=end,bytes=length))
                self.position+=length
                self.transferred+=length
                n-=length
            finally:
                response.close()
        return b''.join(pieces)


def config(path):
    c=read_json(path)
    if c['schema']!='minimol_rna_castillo_source_config_v1' or c['record']!=RECORD or c['archive']!=ARCHIVE:
        raise ValueError('exact author source-data record required')
    if c['members']!=MEMBERS or c['transfer_budget']!=38_000_000:
        raise ValueError('fixed two-library member allowlist and byte budget required')
    metadata=WORKSPACE/c['metadata']
    if sha256_file(metadata)!=c['metadata_sha256']:
        raise ValueError('publisher metadata changed')
    m=read_json(metadata)
    if int(m['id'])!=RECORD or m['metadata']['license']['id']!='cc-by-4.0':
        raise ValueError('explicit author data CC-BY4 required')
    f=next(row for row in m['files'] if row['key']==ARCHIVE)
    url=f'https://zenodo.org/api/records/{RECORD}/files/Source%20Data.zip/content'
    if f['links']['self']!=url or f['size']!=76616847 or f['checksum']!='md5:53b4291602b7bc0f4d04a7c017e1ab95':
        raise ValueError('pinned publisher archive identity required')
    return c,f,url


def entries(z):
    infos=z.infolist()
    if len(infos)>100 or len({i.filename for i in infos})!=len(infos):
        raise ValueError('bounded unambiguous archive directory required')
    for i in infos:
        path=PurePosixPath(i.filename)
        if path.is_absolute() or '..' in path.parts or '\\' in i.filename or stat.S_ISLNK(i.external_attr>>16):
            raise ValueError('unsafe archive member')
    return infos


def verify(run):
    root=(WORKSPACE/run).resolve()
    if not root.is_relative_to((WORKSPACE/'data/raw').resolve()):
        raise ValueError('raw source cache required')
    r=read_json(root/'report.json')
    if r['schema']!='minimol_rna_castillo_source_v1' or [i['member'] for i in r['files']]!=MEMBERS:
        raise ValueError('exact reviewed RNA members required')
    for row in r['files']:
        path=(root/row['file']).resolve()
        if not path.is_relative_to(root) or path.stat().st_size!=row['size'] or sha256_file(path)!=row['sha256']:
            raise ValueError('RNA source member changed')
    return root,r


def fetch(path,out):
    c,f,url=config(path)
    raw=(WORKSPACE/c['raw']).resolve()
    if not raw.is_relative_to((WORKSPACE/'data/raw').resolve()):
        raise ValueError('configured raw cache required')
    reused=raw.exists()
    if reused:
        _,r=verify(raw)
        if r['config']!=c or r['code_sha256']!=sha256_file(__file__):
            raise ValueError('incompatible existing RNA cache')
    else:
        raw=cache_destination(raw,'data/raw')
        raw.mkdir(parents=True)
        reader=RangeReader(url,f['size'],c['transfer_budget'])
        files=[]
        with zipfile.ZipFile(reader) as z:
            infos=entries(z)
            for name in MEMBERS:
                info=z.getinfo(name)
                if info.file_size>51_000_000 or info.compress_size>18_000_000 or info.flag_bits&1 or info.compress_type not in {zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED}:
                    raise ValueError('bounded plain source CSV member required')
                dest=raw/PurePosixPath(name).name.replace(' ','_')
                with z.open(info) as source,dest.open('xb') as handle:
                    size=0
                    while True:
                        block=source.read(1_048_576)
                        if not block:
                            break
                        size+=len(block)
                        if size>info.file_size:
                            raise ValueError('uncompressed member bound exceeded')
                        handle.write(block)
                if size!=info.file_size:
                    raise ValueError('member length mismatch')
                files.append(dict(member=name,file=dest.name,size=size,compressed_size=info.compress_size,
                    crc32=f'{info.CRC:08x}',crc32_verified=True,sha256=sha256_file(dest)))
        r=dict(schema='minimol_rna_castillo_source_v1',record=RECORD,license='CC-BY-4.0',config=c,
            files=files,archive_size=f['size'],archive_md5_declared=f['checksum'],archive_md5_verified=False,
            integrity_scope='HTTPS exact ranges+ZIP member CRC32+localSHA256;full publisher archive MD5 NOT verified',
            transfer_bytes=reader.transferred,ranges=reader.receipts,archive_member_count=len(infos),
            full_archive_saved=False,author_code_or_weights_acquired=False,other_figure_members_acquired=False,
            outcomes_numerically_decoded=False,automatic_training=False,automatic_publication=False,code_sha256=sha256_file(__file__))
        write_json(raw/'report.json',r)
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    result=dict(schema='minimol_rna_castillo_fetch_receipt_v1',status='VERIFIED_SELECTED_MEMBERS',
        raw=str(raw.relative_to(WORKSPACE)),raw_report_sha256=sha256_file(raw/'report.json'),cache_reused=reused,
        archive_full_md5_verified=False,member_crc32_verified=True,automatic_training=False,automatic_publication=False)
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
