import importlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest


@pytest.fixture
def installer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    old = sys.dont_write_bytecode
    module = importlib.import_module("install_own_release_v1")
    yield module
    sys.dont_write_bytecode = old


def fixture_release(root, mod, member="payload/file", link=False):
    root.mkdir()
    archive = root / "model.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo(member)
        if link:
            info.type = tarfile.SYMTYPE
            info.linkname = "/tmp/outside"
            tar.addfile(info)
        else:
            info.size = 4
            tar.addfile(info, io.BytesIO(b"test"))
    assets = {}
    for role in ["series", "megascale", "installer", "verifier", "wheel", "requirements", "guide"]:
        path = root / (role + ".bin")
        path.write_bytes(archive.read_bytes() if role in {"series", "megascale"} else b"fixture")
        if role == "installer":
            path.write_bytes(Path(mod.__file__).read_bytes())
        assets[role] = dict(name=path.name, bytes=path.stat().st_size, sha256=mod.sha(path))
        if role in {"series", "megascale"}:
            assets[role]["archive_root"] = "payload"
    archive.unlink()
    (root / "release.json").write_text(
        json.dumps(dict(schema="minimol_own_install_release_v1", assets=assets))
    )


def test_verify_before_install_and_no_overwrite(tmp_path, installer):
    root = tmp_path / "release"
    fixture_release(root, installer)
    assert installer.verify(root)[1]["schema"] == "minimol_own_install_release_v1"
    out = tmp_path / "existing"
    out.mkdir()
    with pytest.raises(FileExistsError):
        installer.install(root, out)
    assert list(out.iterdir()) == []


@pytest.mark.parametrize(
    "member,link",
    [("payload/../../escape", False), ("/payload/file", False), ("payload/link", True)],
)
def test_unsafe_archive_refused_before_output(tmp_path, installer, member, link):
    root, out = tmp_path / "release", tmp_path / "out"
    fixture_release(root, installer, member, link)
    with pytest.raises(ValueError):
        installer.install(root, out)
    assert not out.exists()


@pytest.mark.parametrize("change", ["corrupt", "symlink", "extra"])
def test_changed_release_refused_before_output(tmp_path, installer, change):
    root, out = tmp_path / "release", tmp_path / "out"
    fixture_release(root, installer)
    if change == "corrupt":
        (root / "wheel.bin").write_bytes(b"corrupt")
    elif change == "symlink":
        (root / "wheel.bin").unlink()
        (root / "wheel.bin").symlink_to(root / "guide.bin")
    else:
        (root / "unexpected").write_text("no")
    with pytest.raises(ValueError):
        installer.install(root, out)
    assert not out.exists()
