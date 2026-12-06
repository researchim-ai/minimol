import json

import pytest
import torch

from minimol import rna_castillo_inference as rna
from minimol import rna_castillo_storage as storage
from minimol import runtime_v2 as runtime
from minimol.research_release_kit_v2 import local


def bundle(root, compressed=False):
    root.mkdir(parents=True)
    state = rna.Network().state_dict()
    for seed in [11, 29, 47]:
        torch.save(storage.pack(state, "fp16") if compressed else state, root / f"seed{seed}.pt")
    (root / "normalization.json").write_text(
        json.dumps(dict(mean=5.0, scale=1.2, fit_split="train"))
    )
    for name in ["LICENSE-WEIGHTS", "SOURCE_NOTICE.md", "MODEL_CARD.md"]:
        (root / name).write_text("unit fixture,not a scientific artifact")
    m = dict(
        schema="minimol_rna_castillo_storage_bundle_v1"
        if compressed
        else "minimol_rna_castillo_portable_v1",
        seeds=[11, 29, 47],
        context=rna.CONTEXT,
        single_parameters=37153,
        ensemble_parameters=111459,
        files={p.name: rna.sha(p) for p in root.iterdir()},
        runtime_sha256=rna.sha(rna.__file__),
    )
    if compressed:
        m.update(
            recipe="fp16",
            compute_dtype="float32",
            validation_gate_status="PASS",
            runtime_sha256=dict(
                storage=rna.sha(storage.__file__),
                q8=rna.sha(storage.q8.__file__),
                native=rna.sha(rna.__file__),
            ),
        )
    (root / "manifest.json").write_text(json.dumps(m))
    return root


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_unified_rna_preserves_exact_native_outputs_and_active_counts(tmp_path, compressed, single):
    torch.set_num_threads(1)
    path = bundle(tmp_path / "model", compressed)
    loaded = runtime.load_bundle(path, single=single)
    backend = storage if compressed else rna
    payload = dict(context=rna.CONTEXT, sequences=["A" * 25, "CG" * 25])
    assert loaded.predict(payload) == backend.predict(path, payload, single)
    assert loaded.report["parameters"] == (37153 if single else 111459)
    assert loaded.report["stored_parameters"] == 111459
    with pytest.raises(ValueError, match="context"):
        loaded.predict(dict(context={**rna.CONTEXT, "cell": "HepG2"}, sequences=["A" * 25]))
    (path / "seed11.pt").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="integrity"):
        runtime.load_bundle(path, single=single)


def test_profile_binding_and_parameter_guard(tmp_path):
    kit = tmp_path / "kit"
    path = bundle(kit / "models/rna")
    digest = rna.sha(path / "manifest.json")
    e = dict(
        id="rna-single",
        directory="models/rna",
        manifest_file="manifest.json",
        bundle_manifest_sha256=digest,
        single=True,
        parameters=37153,
    )
    m = dict(
        schema="minimol_research_kit_v2",
        configurations=[e],
        files={"models/rna/manifest.json": digest},
    )
    p = kit / "kit_manifest.json"
    p.write_text(json.dumps(m))
    assert runtime.load_profile(kit, "rna-single").report["parameters"] == 37153
    with pytest.raises(ValueError, match="unknown"):
        runtime.load_profile(kit, "missing")
    e["parameters"] = 1
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="parameter"):
        runtime.load_profile(kit, "rna-single")
    e["directory"] = "models/../../outside"
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="local"):
        runtime.load_profile(kit, "rna-single")


def test_unknown_manifest_and_implicit_single_are_rejected(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(dict(schema="arbitrary_pickle")))
    with pytest.raises(ValueError, match="unknown"):
        runtime.load_bundle(tmp_path)
    with pytest.raises(ValueError, match="boolean"):
        runtime.load_bundle(tmp_path, single="false")
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(ValueError, match="only supported for RNA"):
        runtime.load_bundle(tmp_path, single=True)


def test_unified_runtime_rejects_mixed_precision_and_symlinked_tensors(tmp_path):
    path = bundle(tmp_path / "mixed", True)
    p = path / "manifest.json"
    m = json.loads(p.read_text())
    m["recipe"] = "q8conv_fp16head"
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="only accepted FP16"):
        runtime.load_bundle(path)
    path = bundle(tmp_path / "native")
    (path / "seed11.pt").rename(path / "original.pt")
    (path / "seed11.pt").symlink_to("original.pt")
    with pytest.raises(ValueError, match="integrity"):
        runtime.load_bundle(path)


@pytest.mark.parametrize("name", ["../outside", "/etc/passwd", "models/../../outside"])
def test_kit_paths_cannot_escape(tmp_path, name):
    with pytest.raises(ValueError, match="local"):
        local(tmp_path, name)
