import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest


def verifier():
    path = Path(__file__).resolve().parents[2] / "scripts/verify_release_v1.py"
    spec = importlib.util.spec_from_file_location("release_bootstrap_fixture", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def release(root, member="source/README.md", symlink=False):
    mod = verifier()
    root.mkdir()
    archive = root / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        item = tarfile.TarInfo(member)
        if symlink:
            item.type = tarfile.SYMTYPE
            item.linkname = "/tmp/escape"
            tar.addfile(item)
        else:
            body = b"fixture code description"
            item.size = len(body)
            tar.addfile(item, io.BytesIO(body))
    assets = {
        "source.tar.gz": dict(
            role="source",
            archive_root="source",
            bytes=archive.stat().st_size,
            sha256=mod.sha(archive),
        )
    }
    manifest = dict(schema="minimol_release_candidate_v1", assets=assets)
    (root / "release.json").write_text(json.dumps(manifest))
    checks = {"source.tar.gz": mod.sha(archive), "release.json": mod.sha(root / "release.json")}
    (root / "SHA256SUMS").write_text("\n".join(checks[k] + "  " + k for k in sorted(checks)) + "\n")
    return mod


def test_stdlib_verifies_and_unpacks_without_overwriting(tmp_path):
    folder = tmp_path / "release"
    mod = release(folder)
    assert mod.verify(folder)[1]["assets"]
    target = tmp_path / "unpacked"
    assert mod.unpack(folder, target)["status"] == "PASS_VERIFIED_AND_UNPACKED"
    assert (target / "source/README.md").read_bytes() == b"fixture code description"
    with pytest.raises(FileExistsError):
        mod.unpack(folder, target)


def test_checksum_change_blocks_all_extraction(tmp_path):
    folder = tmp_path / "release"
    mod = release(folder)
    (folder / "source.tar.gz").write_bytes(b"corrupt")
    target = tmp_path / "unpacked"
    with pytest.raises(ValueError, match="checksum"):
        mod.unpack(folder, target)
    assert not target.exists()


@pytest.mark.parametrize(
    "member,link",
    [
        ("source/../../escape", False),
        ("/source/escape", False),
        ("source/link", True),
        ("source/.git/config", False),
        ("source/:memory:.ses", False),
    ],
)
def test_archive_traversal_links_and_history_are_refused(tmp_path, member, link):
    folder = tmp_path / "release"
    mod = release(folder, member, link)
    with pytest.raises(ValueError):
        mod.unpack(folder, tmp_path / "unpacked")
    assert not (tmp_path / "unpacked").exists()


def test_unlisted_files_and_altered_sum_list_fail(tmp_path):
    folder = tmp_path / "release"
    mod = release(folder)
    (folder / "unexpected.txt").write_text("local state")
    with pytest.raises(ValueError, match="exactly"):
        mod.verify(folder)
    (folder / "unexpected.txt").unlink()
    (folder / "SHA256SUMS").write_text("incorrect")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        mod.verify(folder)
