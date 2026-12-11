import importlib.util
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from minimol import release_demo

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def script(name):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.pop(0)


def snapshot(root, source_member="source/README.md", kind=None, collision=False):
    v = script("verify_release_v2")
    root.mkdir()
    assets = {}
    for role, prefix in v.ARCHIVES.items():
        p = root / (role + ".tar.gz")
        with tarfile.open(p, "w:gz") as tar:
            item = tarfile.TarInfo(source_member if role == "source" else prefix + "/README.md")
            if kind and role == "source":
                item.type = kind
                item.linkname = "/tmp/escape"
                tar.addfile(item)
            else:
                item.size = 4
                tar.addfile(item, io.BytesIO(b"test"))
            if collision and role == "source":
                item = tarfile.TarInfo(source_member + "/nested")
                item.size = 4
                tar.addfile(item, io.BytesIO(b"test"))
        assets[p.name] = dict(
            role=role, archive_root=prefix, sha256=v.sha(p), bytes=p.stat().st_size
        )
    for role in v.FILES:
        name = v.NAMES.get(role, "minimol-test.whl")
        p = root / name
        p.write_text("unit-only asset")
        assets[name] = dict(role=role, sha256=v.sha(p), bytes=p.stat().st_size)
    (root / "release.json").write_text(
        json.dumps(
            dict(
                schema="minimol_release_candidate_v2",
                assets=assets,
                profiles=dict(kit=9, cyp=12, mrna=2, stability=4),
            )
        )
    )
    sums = {k: x["sha256"] for k, x in assets.items()} | {
        "release.json": v.sha(root / "release.json")
    }
    (root / "SHA256SUMS").write_text("".join(sums[k] + "  " + k + "\n" for k in sorted(sums)))
    return v


def test_complete_stdlib_unpack_has_unique_roots_and_exact_receipt(tmp_path):
    root = tmp_path / "release"
    v = snapshot(root)
    target = tmp_path / "unpacked"
    result = v.unpack(root, target)
    assert result["assets"] == 13
    receipt = json.loads((target / "unpacked.json").read_text())
    assert (target / "mrna/README.md").is_file() and (target / "stability/README.md").is_file()
    assert all(v.sha(target / k) == digest for k, digest in receipt["files"].items())
    with pytest.raises(FileExistsError):
        v.unpack(root, target)


@pytest.mark.parametrize(
    "member,kind,collision",
    [
        ("source/../../escape", None, False),
        ("/source/absolute", None, False),
        ("source//alias", None, False),
        ("source/link", tarfile.SYMTYPE, False),
        ("source/link", tarfile.LNKTYPE, False),
        ("source/.git/config", None, False),
        ("source/:memory:.ses", None, False),
        ("source/file", None, True),
    ],
)
def test_unsafe_archives_are_rejected_before_output_creation(tmp_path, member, kind, collision):
    root = tmp_path / "release"
    v = snapshot(root, member, kind, collision)
    with pytest.raises(ValueError):
        v.unpack(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_checksum_and_unlisted_files_fail_before_unpack(tmp_path):
    root = tmp_path / "release"
    v = snapshot(root)
    (root / "extra.txt").write_text("extra")
    with pytest.raises(ValueError, match="exactly"):
        v.verify(root)
    (root / "extra.txt").unlink()
    (root / "source.tar.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        v.unpack(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_wheel_must_match_source_code_and_console_entrypoints(tmp_path):
    b = script("build_release_candidate_v2")
    source = tmp_path / "source"
    (source / "src/minimol").mkdir(parents=True)
    (source / "src/minimol/__init__.py").write_text("# exact code\n")
    (source / "pyproject.toml").write_text(
        '[project.scripts]\nminimol-release-demo = "minimol.release_demo:main"\n'
    )

    def wheel(path, body, entry="minimol.release_demo:main"):
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("minimol/__init__.py", body)
            z.writestr(
                "minimol-0.1.0.dist-info/entry_points.txt",
                "[console_scripts]\nminimol-release-demo = " + entry + "\n",
            )

    wheel(tmp_path / "ok.whl", "# exact code\n")
    assert b.wheel_matches(tmp_path / "ok.whl", source) == 1
    wheel(tmp_path / "wrong.whl", "# old code\n")
    with pytest.raises(ValueError, match="modules differ"):
        b.wheel_matches(tmp_path / "wrong.whl", source)
    wheel(tmp_path / "entry.whl", "# exact code\n", "minimol.old:main")
    with pytest.raises(ValueError, match="entry points"):
        b.wheel_matches(tmp_path / "entry.whl", source)


def demo_fixture(root):
    root.mkdir()
    examples = root / "examples"
    examples.mkdir()
    cases = []
    for name, (family, single) in release_demo.CASES.items():
        payload = examples / (name + ".json")
        payload.write_text("{}")
        reference = examples / (name + "_reference.json")
        reference.write_text(json.dumps([dict(prediction=1.0, units="fixture")]))
        cases.append(
            dict(
                id=name, family=family, single=single, input=payload.name, reference=reference.name
            )
        )
    em = dict(
        schema="minimol_release_examples_v2",
        cases=cases,
        files={p.name: release_demo.sha(p) for p in examples.iterdir()},
    )
    (examples / "manifest.json").write_text(json.dumps(em))
    receipt = dict(
        schema="minimol_unpacked_release_v2",
        profiles=dict(kit=9, cyp=12, mrna=2, stability=4),
        release_manifest_sha256="unitfixture",
        files={
            str(p.relative_to(root)): release_demo.sha(p) for p in root.rglob("*") if p.is_file()
        },
    )
    (root / "unpacked.json").write_text(json.dumps(receipt))


def test_demo_checks_payload_before_loading_models(tmp_path):
    root = tmp_path / "unpacked"
    demo_fixture(root)
    (root / "examples/mrna-single.json").write_text("changed")
    with pytest.raises(ValueError, match="checksum/path"):
        release_demo.run(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_demo_runs_all_cases_preserves_old_outputs_and_reports_partial_failure(
    tmp_path, monkeypatch
):
    root = tmp_path / "unpacked"
    demo_fixture(root)
    fail = [False]

    class Process:
        returncode = 0
        stdout = ""
        stderr = ""

    def run(argv, **kwargs):
        destination = Path(argv[argv.index("--out") + 1])
        if argv[2] == "minimol.quickstart":
            destination.mkdir()
            (destination / "report.json").write_text(
                json.dumps(
                    dict(status="PASS", jobs={str(i): dict(status="PASS") for i in range(21)})
                )
            )
        else:
            value = 2.0 if fail[0] else 1.0
            destination.write_text(json.dumps([dict(prediction=value, units="fixture")]))
        return Process()

    monkeypatch.setattr(release_demo.subprocess, "run", run)
    assert release_demo.run(root, tmp_path / "ok")["status"] == "PASS"
    with pytest.raises(FileExistsError):
        release_demo.run(root, tmp_path / "ok")
    fail[0] = True
    result = release_demo.run(root, tmp_path / "fail")
    assert result["status"] == "FAIL" and len(result["jobs"]) == 27
    assert (tmp_path / "fail/report.json").exists()
