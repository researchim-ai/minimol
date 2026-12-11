import importlib
import zipfile
from pathlib import Path

import pytest


@pytest.fixture
def locker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("lock_clean_wheels_v1")


def wheel(root, filename="example-1.0-py3-none-any.whl", version="1.0"):
    path = root / filename
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("example-1.0.dist-info/METADATA", f"Name: Example\nVersion: {version}\n")
        z.writestr("example/_vendor/other-2.0.dist-info/METADATA", "Name: other\nVersion: 2.0\n")
    return path


def test_hash_lock_covers_exact_resolved_set(tmp_path, locker):
    house = tmp_path / "wheels"
    house.mkdir()
    wheel(house)
    resolved = tmp_path / "resolved.txt"
    resolved.write_text("Example==1.0\n")
    out = tmp_path / "lock"
    locker.lock(resolved, house, out)
    line = (out / "requirements-hashed.txt").read_text()
    assert line.startswith("example==1.0 --hash=sha256:")
    assert len(line.strip().rsplit(":", 1)[1]) == 64
    with pytest.raises(FileExistsError):
        locker.lock(resolved, house, out)


@pytest.mark.parametrize("problem", ["missing", "wrong-version", "duplicate", "symlink"])
def test_incomplete_or_unexpected_wheels_do_not_create_lock(tmp_path, locker, problem):
    house = tmp_path / "wheels"
    house.mkdir()
    p = wheel(house, version="2.0" if problem == "wrong-version" else "1.0")
    if problem == "missing":
        p.unlink()
    elif problem == "duplicate":
        wheel(house, filename="other.whl")
    elif problem == "symlink":
        (house / "extra.whl").symlink_to(p)
    resolved = tmp_path / "resolved.txt"
    resolved.write_text("Example==1.0\n")
    out = tmp_path / "lock"
    with pytest.raises(ValueError):
        locker.lock(resolved, house, out)
    assert not out.exists()
