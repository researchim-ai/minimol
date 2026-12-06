import json
import shutil
import subprocess
import sys

import pytest
import torch

from minimol import rna_inference as portable


def bundle(tmp_path, count=1):
    root = tmp_path / "bundle"
    root.mkdir()
    shutil.copyfile(portable.__file__, root / "inference.py")
    (root / "normalization.json").write_text(
        json.dumps(dict(mean=2.0, scale=0.5, fit_split="train"))
    )
    models = []
    for i in range(count):
        torch.manual_seed(i)
        model = portable.Gated63k().eval()
        models.append(model)
        torch.save(model.state_dict(), root / f"member_{i}.pt")
    manifest = dict(
        schema="minimol_rna_inference_bundle_v1",
        family="gated63k",
        assay_id=portable.ASSAY,
        parameters=62753 * count,
        weights=[1 / count] * count,
        members=[dict(seed=s) for s in ([11] if count == 1 else [11, 29, 47])],
        files={p.name: portable.sha256(p) for p in root.iterdir()},
        rights="LOCAL_USE",
    )
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root, models


def records():
    return [dict(sequence=("ACGT" * 25)[:n], assay_id=portable.ASSAY) for n in [25, 50, 73, 100]]


def test_original_architecture_encoder_and_normalization_parity(tmp_path):
    from minimol.research_rna_pretrained import FullGated
    from minimol.research_rna_variable import encode

    torch.set_num_threads(2)
    root, models = bundle(tmp_path)
    original = FullGated().eval()
    original.load_state_dict(models[0].state_dict())
    seq = [r["sequence"] for r in records()]
    x, mask = portable.encode(seq)
    ox, om = encode(seq)
    assert torch.equal(x, torch.from_numpy(ox)) and torch.equal(mask, torch.from_numpy(om))
    with torch.no_grad():
        expected = original(x, mask).double() * 0.5 + 2
    actual = torch.tensor(
        [r["prediction"] for r in portable.predict(root, records())], dtype=torch.float64
    )
    assert sum(p.numel() for p in models[0].parameters()) == 62753
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


def test_three_member_mean_matches_and_needs_no_training_paths(tmp_path):
    torch.set_num_threads(2)
    root, models = bundle(tmp_path, 3)
    x, mask = portable.encode([r["sequence"] for r in records()])
    with torch.no_grad():
        expected = torch.stack([m(x, mask).double() * 0.5 + 2 for m in models]).mean(0)
    actual = torch.tensor(
        [r["prediction"] for r in portable.predict(root, records())], dtype=torch.float64
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "bad", ["A" * 24, "A" * 101, "A" * 24 + "N", "A" * 24 + "U", "a" * 25, None]
)
def test_invalid_inputs_are_not_repaired(bad):
    with pytest.raises(ValueError, match="ACGT"):
        portable.encode([bad])


def test_corruption_and_training_payload_are_rejected(tmp_path):
    root, _ = bundle(tmp_path)
    (root / "optimizer.pt").write_bytes(b"extra")
    with pytest.raises(ValueError, match="unexpected"):
        portable.load(root)
    (root / "optimizer.pt").unlink()
    (root / "member_0.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        portable.load(root)


def test_assay_and_invalid_normalization_rejected(tmp_path):
    torch.set_num_threads(2)
    root, _ = bundle(tmp_path)
    with pytest.raises(ValueError, match="assay_id"):
        portable.predict(root, [dict(sequence="A" * 25)])
    manifest = json.loads((root / "manifest.json").read_text())
    (root / "normalization.json").write_text(json.dumps(dict(mean=2, scale=-1, fit_split="train")))
    manifest["files"]["normalization.json"] = portable.sha256(root / "normalization.json")
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="normalization"):
        portable.load(root)


def test_script_runs_outside_repo_without_minimol_and_preserves_output(tmp_path):
    root, _ = bundle(tmp_path)
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(records()))
    output = tmp_path / "output.json"
    args = [
        sys.executable,
        "-I",
        str(root / "inference.py"),
        str(root),
        "--input",
        str(input_path),
        "--out",
        str(output),
    ]
    run = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    original = output.read_bytes()
    assert len(json.loads(original)) == 4
    assert subprocess.run(args, cwd=tmp_path, capture_output=True, timeout=30).returncode == 2
    assert output.read_bytes() == original
