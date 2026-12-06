"""Local installable research-model kit: reviewed own weights, wheel, licenses and examples."""

import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_release_license import verify as verify_license
from minimol.runtime import load_bundle
from minimol.tracking import sha256_file


def build(config_path, out):
    c=read_json(config_path)
    if c.get("schema") != "minimol_research_kit_config_v1":
        raise ValueError("pinned local kit configuration required")
    for name in ["preview_manifest","wheel","installed_check"]:
        if sha256_file(WORKSPACE/c[name]) != c[name+'_sha256']:
            raise ValueError("reviewed kit input changed")
    source=(WORKSPACE/c['preview_manifest']).parent
    verify_license(source)
    check=read_json(WORKSPACE/c['installed_check'])
    if check['status']!='PASS' or check['runtime_wheel_sha256']!=c['wheel_sha256']:
        raise ValueError("exact wheel must pass installed workflow check")
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    root=out/'kit'
    shutil.copytree(source,root)
    (root/'manifest.json').rename(root/'preview-manifest.json')
    wheel=WORKSPACE/c['wheel']
    (root/'runtime').mkdir()
    shutil.copyfile(wheel,root/'runtime'/wheel.name)
    shutil.copyfile(WORKSPACE/c['installed_check'],root/'install_verification.json')
    (root/'examples').mkdir()
    write_json(root/'examples/molecule.json',[dict(smiles='CCO'),dict(smiles='c1ccccc1')])
    write_json(root/'examples/gb1.json',[dict(assay_id='SPG1_STRSG_Wu_2016',amino_acids='VDGV')])
    preview=read_json(root/'preview-manifest.json')
    instructions=f'''# Minimol local research release candidate

Install from this directory: `pip install './runtime/{wheel.name}[chem]'`.
Dependencies are resolved separately;they are not bundled. Recorded installation
verification used shared preinstalled dependencies,not a fresh resolver test.

Predict: `minimol-predict models/solv-single --input examples/molecule.json`.
GB1: `minimol-predict models/gb1-single --input examples/gb1.json`.
Also available:solv-ensemble,gb1-ensemble,bbb-single.
Python API:`from minimol.runtime import load_bundle`;then
`model=load_bundle("models/solv-single")`;`model.predict([{{"smiles":"CCO"}}])`.

Own tensor weights:Apache-2.0;fullLICENSE and sourceNOTICES are atroot and ineach
model folder. Source dataset terms remain separate. No TRAIN rows/raw tables,
optimizer checkpoints or control pickle are included. Runtime wheel contains
code only;see install_verification.json and kit_manifest.json hashes.

Solv andGB1 have scoped gains against strong local controls on consumed archives.
BBB primarygain is unconfirmed. Not independent-study/SOTA orclinicalclaims.
GB1 onlysupports the reviewed Wu2016 four-site assay;WTVDGV wasnot inTRAIN.
Seed disagreement isnot calibrated uncertainty. See model/source cards.

This is a local review kit;no public upload has been performed.
'''
    (root/'INSTALL.md').write_text(instructions)
    manifest=dict(schema='minimol_research_kit_v1',status='LOCAL_RELEASE_CANDIDATE_NOT_UPLOADED',
        configurations=preview['entries'],weight_license='Apache-2.0',raw_training_data_included=False,
        runtime_wheel_sha256=c['wheel_sha256'],installed_check_sha256=c['installed_check_sha256'],
        source_preview_sha256=c['preview_manifest_sha256'],automatic_publication=False,
        builder_sha256=sha256_file(__file__),files={str(p.relative_to(root)):sha256_file(p) for p in root.rglob('*') if p.is_file()})
    write_json(root/'kit_manifest.json',manifest)
    archive=out/'minimol-research-kit-v1.tar.gz'
    with archive.open('xb') as handle, gzip.GzipFile(fileobj=handle,mode='wb',mtime=0,filename='') as gz, tarfile.open(fileobj=gz,mode='w') as tar:
        for path in sorted(p for p in root.rglob('*') if p.is_file()):
            info=tar.gettarinfo(str(path),arcname='minimol-research-kit-v1/'+str(path.relative_to(root)))
            info.uid=info.gid=0
            info.uname=info.gname=''
            info.mtime=0
            with path.open('rb') as payload:
                tar.addfile(info,payload)
    result=dict(schema='minimol_research_kit_receipt_v1',archive=archive.name,archive_sha256=sha256_file(archive),
                archive_bytes=archive.stat().st_size,manifest_sha256=sha256_file(root/'kit_manifest.json'),
                public_upload=False,tensor_bytes_changed=False)
    write_json(out/'report.json',result)
    verify(out)
    return result


def verify(run):
    out=Path(run).resolve()
    root=out/'kit'
    receipt=read_json(out/'report.json')
    manifest=read_json(root/'kit_manifest.json')
    if manifest.get('schema')!='minimol_research_kit_v1' or manifest['builder_sha256']!=sha256_file(__file__):
        raise ValueError("kit identity changed")
    if sha256_file(root/'kit_manifest.json')!=receipt['manifest_sha256']:
        raise ValueError("kit manifest changed")
    files={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    if files!=set(manifest['files'])|{'kit_manifest.json'} or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError("unexpected kit files or symlinks")
    for name,digest in manifest['files'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or sha256_file(root/path)!=digest:
            raise ValueError("kit payload changed")
    for model in manifest['configurations']:
        loaded=load_bundle(root/model['directory'])
        if loaded.report['parameters']!=model['parameters']:
            raise ValueError("kit model identity changed")
    if receipt['archive']!='minimol-research-kit-v1.tar.gz':
        raise ValueError("fixed archive filename required")
    archive=out/receipt['archive']
    if sha256_file(archive)!=receipt['archive_sha256']:
        raise ValueError("archive checksum changed")
    expected=manifest['files']|{'kit_manifest.json':receipt['manifest_sha256']}
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers()
        if {m.name for m in members}!={'minimol-research-kit-v1/'+n for n in expected} or len(members)!=len(expected):
            raise ValueError("archive members differ from kit")
        for member in members:
            if not member.isfile():
                raise ValueError("archive must contain ordinary files only")
            payload=tar.extractfile(member)
            if hashlib.sha256(payload.read()).hexdigest()!=expected[member.name.removeprefix('minimol-research-kit-v1/')]:
                raise ValueError("archive content differs from verified kit")
    return dict(status='VERIFIED_LOCAL_RESEARCH_KIT',models=len(manifest['configurations']),
                files=len(expected),weight_license='Apache-2.0',public_upload=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('build')
    p.add_argument('config')
    p.add_argument('--out',required=True)
    p=commands.add_parser('verify')
    p.add_argument('run')
    args=parser.parse_args(argv)
    print(json.dumps(build(args.config,args.out) if args.command=='build' else verify(args.run),indent=2))


if __name__=='__main__':
    main()
