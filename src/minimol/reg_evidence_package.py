"""Immutable local research packages with recorded family-level holdout evidence.

Verification/import needs only the standard library. Building also uses the local
training environment; no holdout arrays or raw data are opened or packaged here.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import shutil
import tempfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def validate_result(result, protocol):
    if (result.get('evaluation_decision') != 'PASS_ON_THIS_HOLDOUT'
            or result.get('evaluation_split') != 'test'
            or result.get('selected_recipe') != protocol['selected_recipe']
            or result.get('test_labels_opened') is not True
            or result.get('probability_map_refit') is not False
            or result.get('model_selection_on_test') is not False):
        raise ValueError('passing frozen one-shot holdout evidence required')
    c, b, delta, relative = [result[k] for k in ['candidate_brier', 'baseline_brier', 'mean_brier_delta', 'relative_brier_gain']]
    low, high = result['paired_group_ci95']
    seeds = result['seed_deltas']
    numbers = [c, b, delta, relative, low, high, result['assay_choice_accuracy_delta']]+seeds
    if (len(seeds) != len(protocol['seeds']) or not all(type(v) in (int, float) and math.isfinite(v) for v in numbers)
            or not 0 <= c <= 1 or not 0 < b <= 1 or not low <= delta <= high < 0
            or relative < .02 or any(v >= 0 for v in seeds)
            or not math.isclose(delta, c-b, abs_tol=1e-6)
            or not math.isclose(relative, (b-c)/b, abs_tol=1e-6)
            or not math.isclose(delta, sum(seeds)/len(seeds), abs_tol=1e-6)
            or result['assay_choice_accuracy_delta'] < -.01
            or not 30 <= result['groups'] <= result['objects']):
        raise ValueError('holdout summary violates the frozen scientific gates')


def verified_evidence(followup):
    from minimol.evaluation.decision_repair import verify_receipts

    followup = Path(followup)
    protocol_path, result_path = followup/'protocol.json', followup/'evaluation/result.json'
    protocol, result = read(protocol_path), read(result_path)
    marker, final, config = read(protocol_path.with_suffix('.opened.json')), read(followup/'status.json'), read(followup/'config.json')
    if (protocol['version'] != 'reg_independent_v1' or final['status'] != 'completed'
            or marker['status'] != 'completed' or marker['test_labels_opened'] is not True
            or marker['protocol_sha256'] != sha(protocol_path) or result['protocol_sha256'] != sha(protocol_path)
            or marker['result_sha256'] != sha(result_path)):
        raise ValueError('independent evaluation receipts do not match')
    stage = Path(protocol['source_stage'])
    if config['stage'] != str(stage) or config['input_hashes'].get(str(stage/'execution_plan.json')) != sha(stage/'execution_plan.json'):
        raise ValueError('confirmation plan was not frozen by the follower')
    _, status = verify_receipts(stage)
    if status['status'] != 'completed':
        raise ValueError('completed confirmation required')
    for path, expected in protocol['input_hashes'].items():
        if sha(path) != expected:
            raise ValueError('frozen evaluation input changed: '+path)
    confirmation = read(stage/'confirmation.json')
    if (confirmation['development_decision'] != 'PASS_FOR_INDEPENDENT_EVALUATION'
            or confirmation['selected_recipe'] != protocol['selected_recipe']
            or protocol['seeds'] != [11, 23, 47]):
        raise ValueError('selection/seed protocol differs')
    selected = protocol['selected_recipe']
    expected_models = {(s, r) for s in protocol['seeds'] for r in ['huber', selected]}
    if len(protocol['models']) != 6 or {(m['seed'], m['recipe']) for m in protocol['models']} != expected_models:
        raise ValueError('matched frozen candidate/control models required')
    audit = read(followup/'evaluation/leakage_audit.json')
    if (audit['status'] != 'PASS' or audit['exact_or_rc_training_overlap'] != 0
            or set(audit['training_chromosomes']) & set(audit['holdout_chromosomes'])):
        raise ValueError('recorded leakage audit failed')
    validate_result(result, protocol)
    return protocol, result, stage


def package_files(root):
    root = Path(root)
    files = {}
    for file in root.rglob('*'):
        if file.is_symlink():
            raise ValueError('symlinks are not permitted in research packages')
        if file.is_file() and file != root/'package.json':
            files[file.relative_to(root).as_posix()] = sha(file)
    return dict(sorted(files.items()))


def verify_package(root):
    root = Path(root).resolve()
    manifest = read(root/'package.json')
    if (manifest.get('format') != 'minimol.reg.research_package.v1'
            or manifest.get('release_decision') != 'NOT_READY' or manifest.get('license_status') != 'LOCAL_USE'):
        raise ValueError('unsupported package or unsupported release/rights claim')
    declared = manifest['file_hashes']
    if package_files(root) != declared:
        raise ValueError('package file inventory or checksum changed')
    for name in declared:
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or path.suffix in {'.npz', '.npy', '.parquet', '.jsonl', '.pt', '.pth'}:
            raise ValueError('raw data/predictions/training checkpoints do not belong in this package')
    protocol = read(root/'evidence/protocol.json')
    result = read(root/'evidence/result.json')
    validate_result(result, protocol)
    if (manifest['default_seed'] != protocol['seeds'][0]
            or manifest['selected_recipe'] != protocol['selected_recipe']
            or manifest['seeds'] != protocol['seeds'] or manifest['family_evidence'] != result):
        raise ValueError('package claim differs from recorded family evidence')
    expected = {str(s) for s in protocol['seeds']}
    if set(manifest['models']) != expected:
        raise ValueError('all predeclared candidate seeds required')
    frozen = {(m['seed'], m['recipe']): m for m in protocol['models']}
    for seed, name in manifest['models'].items():
        folder = (root/name).resolve()
        if not folder.is_relative_to(root) or folder != root/'models'/f'seed{seed}':
            raise ValueError('invalid candidate bundle path')
        model = read(folder/'manifest.json')
        source = frozen[(int(seed), protocol['selected_recipe'])]
        checkpoint = str(Path(source['run'])/'checkpoint_best.pt')
        if (model['seed'] != int(seed) or model['recipe'] != protocol['selected_recipe']
                or model['source_checkpoint_sha256'] != protocol['input_hashes'][checkpoint]
                or model['temperature'] != source['temperature'] or model['constant_scale'] != source['constant_scale']
                or sha(folder/'model.safetensors') != model['weights_sha256']):
            raise ValueError('packaged model differs from its frozen evaluated checkpoint/calibration')
    return {'status': 'PASS', 'package': str(root), 'selected_recipe': manifest['selected_recipe'],
        'default_seed': manifest['default_seed'], 'seeds': manifest['seeds'],
        'family_holdout_result': result['evaluation_decision'], 'family_relative_brier_gain': result['relative_brier_gain'],
        'evidence_scope': 'Mean paired scores across3seeds, not the default model alone or an ensemble.',
        'release_decision': 'NOT_READY', 'license_status': 'LOCAL_USE'}


def build_package(followup, cache, out):
    from minimol.reg_tiny_bundle import export_tiny_reg

    followup, cache, out = map(Path, [followup, cache, out])
    if out.exists():
        raise ValueError('immutable research package already exists')
    protocol, result, stage = verified_evidence(followup)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.'+out.name+'.', dir=out.parent))
    try:
        selected = protocol['selected_recipe']
        sources = {m['seed']: m for m in protocol['models'] if m['recipe'] == selected}
        models = {}
        for seed in protocol['seeds']:
            name = f'models/seed{seed}'
            export_tiny_reg(stage, sources[seed]['run'], cache, temporary/name)
            models[str(seed)] = name
        evidence = temporary/'evidence'
        evidence.mkdir()
        for src, dest in [(followup/'protocol.json', 'protocol.json'),
                          (followup/'protocol.opened.json', 'access_receipt.json'),
                          (followup/'evaluation/result.json', 'result.json'),
                          (followup/'evaluation/leakage_audit.json', 'leakage_audit.json'),
                          (stage/'confirmation.json', 'development_confirmation.json')]:
            shutil.copy2(src, evidence/dest)
        root = Path(__file__).parent
        paths = ['__init__.py', 'reg_tiny_runtime.py', 'reg_evidence_package.py', 'models/__init__.py',
                 'models/tiny_screen.py', 'models/blocks.py', 'data/__init__.py', 'data/sequences.py']
        for name in paths:
            target = temporary/'runtime/minimol'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/name, target)
        versions = {n: importlib.metadata.version(n) for n in ['torch', 'numpy', 'pydantic', 'safetensors']}
        (temporary/'runtime_versions.json').write_text(json.dumps(versions, indent=2)+'\n')
        (temporary/'requirements.txt').write_text('numpy>=1.26,<3\ntorch>=2.2,<3\npydantic>=2,<3\nsafetensors>=0.4,<1\n')
        (temporary/'verify.py').write_text(
            'import sys, json\nfrom pathlib import Path\nsys.dont_write_bytecode = True\n'
            'root = Path(__file__).resolve().parent\nsys.path.insert(0, str(root / "runtime"))\n'
            'from minimol.reg_evidence_package import verify_package\nprint(json.dumps(verify_package(root), indent=2))\n')
        (temporary/'predict.py').write_text(
            'import sys, json, argparse\nfrom pathlib import Path\nsys.dont_write_bytecode = True\n'
            'root = Path(__file__).resolve().parent\nsys.path.insert(0, str(root / "runtime"))\n'
            'from minimol.reg_evidence_package import verify_package\nfrom minimol.reg_tiny_runtime import TinyRegPredictor\n'
            'p=argparse.ArgumentParser(); p.add_argument("--input",required=True); p.add_argument("--out",required=True); p.add_argument("--device",default="cpu"); a=p.parse_args()\n'
            'evidence=verify_package(root)\nrequest=json.loads(Path(a.input).read_text())\n'
            'if not isinstance(request,dict) or set(request)-{"candidates","thresholds_log2fc"}: raise ValueError("unsupported request fields")\n'
            f'model=TinyRegPredictor.load(root/"models/seed{protocol["seeds"][0]}",device=a.device)\n'
            'result=model.predict(request["candidates"],thresholds=request.get("thresholds_log2fc",[.25,.75,1.25,1.75]))\n'
            'result["recorded_family_evidence"]={k:evidence[k] for k in ["family_holdout_result","family_relative_brier_gain","evidence_scope"]}\noutput=Path(a.out).resolve()\nif output.is_relative_to(root): raise ValueError("write predictions outside immutable package")\n'
            'with output.open("x") as f: json.dump(result,f,indent=2,allow_nan=False); f.write("\\n")\n')
        first_model = read(temporary/models[str(protocol['seeds'][0])]/'manifest.json')
        card = (
            f'# Minimol Reg {selected} — local research package\n\n'
            f'DNA regulatory activity in {first_model["assays"]};{first_model["param_count"]}parameters per model.\n'
            f'Predeclared seeds: {protocol["seeds"]}. Default: first predeclared seed, not the best test seed.\n\n'
            '**Evidence scope:** the following scores average paired errors across all3seeds; '
            'they do not describe the default seed alone and are not ensemble scores.\n\n'
            f'Official chromosome holdout: Brier {result["candidate_brier"]:.8f} vs '
            f'{result["baseline_brier"]:.8f} Huber;relative gain {100*result["relative_brier_gain"]:.2f}%.\n'
            f'Paired interval-group CI95% delta: {result["paired_group_ci95"]}; '
            f'assay-choice delta {100*result["assay_choice_accuracy_delta"]:.2f}percentage points.\n'
            f'{result["objects"]}valid objects, {result["groups"]}groups. Model/calibration selected before test.\n\n'
            'Comparison covers one compact Huber baseline on the same study; not external study transfer or SOTA. '
            'Some individual seed/assay MAEs regress: see complete copied evidence/result.json.\n\n'
            'Frozen calibration was evaluated on CUDA float32. CPU transport is available but cross-device '
            'calibration equivalence has not been established; output reports device mismatch. '
            'These packages have not been recalibrated.\n\n'
            'Research use, LOCAL_USE weights, release NOT_READY. No redistribution/commercial-use grant. '
            'No raw DNA, labels, test predictions, optimizer state or dataset cache is included.\n')
        (temporary/'MODEL_CARD.md').write_text(card)
        (temporary/'README.md').write_text(
            '# Local Reg research package\n\nSee MODEL_CARD.md for measured evidence and limits.\n\n'
            'Run `python verify.py` to verify all files. With dependencies installed, run '
            '`python predict.py --input /path/request.json --out /path/new_predictions.json`. '
            'Run from any directory; original training repo/data are not required.\n\n'
            'Input JSON: candidates[{id,sequence}] and optional thresholds_log2fc. '
            'Predictions must be written outside this immutable package. '
            'requirements.txt lists compatible dependencies; runtime_versions.json records the build environment. '
            'For exact scientific receipt reproduction, the original evaluation used OMP_NUM_THREADS=2.\n')
        license_file = Path('LICENSE')
        if license_file.exists():
            shutil.copy2(license_file, temporary/'CODE_LICENSE.txt')
        manifest = {'format': 'minimol.reg.research_package.v1', 'selected_recipe': selected,
            'seeds': protocol['seeds'], 'default_seed': protocol['seeds'][0], 'models': models,
            'family_evidence': result, 'release_decision': 'NOT_READY', 'license_status': 'LOCAL_USE',
            'file_hashes': package_files(temporary)}
        (temporary/'package.json').write_text(json.dumps(manifest, indent=2)+'\n')
        verify_package(temporary)
        temporary.rename(out)
        return verify_package(out)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
