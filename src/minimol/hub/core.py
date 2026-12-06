"""Small manifests, explicit source terms, pinned local inputs, no data in Git."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from minimol.tracking import sha256_file

CATALOG = Path("configs/hub/sources_v5.json")
WORKSPACE = Path(__file__).resolve().parents[3]


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]+$")
    domain: Literal["molecule", "sequence", "molecule_target", "protein", "reaction", "image_text"]
    title: str
    url: str
    citation: str
    version: str
    license: str
    decision: Literal["LOCAL_USE", "REVIEW_REQUIRED", "APPROVED"]
    license_evidence: str
    reviewed_on: str | None = None
    adapter: Literal["tdc", "satmut", "chembl", "geo_utr", "tox21_panel", "metadata_only"]
    local_path: str | None = None
    endpoint: str | None = None
    kind: Literal["regression", "binary", "multiclass"] = "regression"
    metric: str = "mae"
    target_id: str | None = None
    assay_id: str | None = None
    notes: str = ""

    @model_validator(mode="after")
    def explicit_terms(self):
        if not self.url.startswith("https://"):
            raise ValueError("primary HTTPS source URL required")
        if self.decision != "REVIEW_REQUIRED" and (
            self.license.lower() in {"unknown", "unverified", ""} or not self.license_evidence
        ):
            raise ValueError("named source terms and evidence required")
        if self.adapter == "chembl" and (not self.target_id or not self.assay_id):
            raise ValueError("single explicit target and assay required")
        if self.adapter == "chembl" and any(not re.fullmatch(r"CHEMBL\d+", v) for v in [self.target_id, self.assay_id]):
            raise ValueError("canonical ChEMBL identifiers required")
        return self


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def environment():
    import platform
    from importlib.metadata import PackageNotFoundError, version

    result = {"python": platform.python_version()}
    for name in ["numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "rdkit"]:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def preprocessing_pin():
    return {
        "assembly_sha256": sha256_file(Path(__file__).with_name("assembly.py")),
        "standardizer_sha256": sha256_file(Path(__file__).parent.parent/"data/standardize.py"),
    }


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def catalog(path=CATALOG):
    data = read_json(path)
    if data["schema"] != "minimol_sources_v1":
        raise ValueError("unsupported catalog")
    entries = [Source.model_validate(row) for row in data["sources"]]
    if len({s.id for s in entries}) != len(entries):
        raise ValueError("duplicate source IDs")
    return {s.id: s for s in entries}


def require_usable(source):
    if source.decision == "REVIEW_REQUIRED" or source.adapter == "metadata_only":
        raise ValueError("source requires review or a task-specific adapter; not training-ready")
    if re.search(r"unpinned|unknown|latest", source.version, flags=re.I):
        raise ValueError("explicit source version required")


def cache_destination(path, area):
    """Resolve symlinks and enforce repository-local ignored cache roots."""
    path = Path(path).resolve()
    base = (WORKSPACE / area).resolve()
    if path == base or not path.is_relative_to(base):
        raise ValueError(f"destination must be below {base}")
    if path.exists():
        raise ValueError("preserve existing cache/run; select a new destination")
    return path


def make_lock(source, source_path, out):
    require_usable(source)
    source_path = Path(source_path).resolve()
    if not source_path.is_file():
        raise ValueError("local source missing; fetch or supply its reviewed snapshot first")
    if not source_path.is_relative_to((WORKSPACE / "data").resolve()):
        raise ValueError("source payload must be in local data cache")
    out = cache_destination(out, "data/raw")
    lock = dict(schema="minimol_source_lock_v1", source=source.model_dump(),
                payload=str(source_path.relative_to(WORKSPACE)), sha256=sha256_file(source_path),
                redistribution="not granted by this tool; preserve upstream terms")
    lock["identity"] = digest(lock)
    write_json(out, lock)
    return lock


def load_lock(path):
    lock = read_json(path)
    if lock.get("schema") == "minimol_recipe_v1":
        expected_recipe = lock.pop("identity")
        if digest(lock) != expected_recipe:
            raise ValueError("recipe identity mismatch")
        lock = lock["source_lock"]
    if lock.get("schema") != "minimol_source_lock_v1":
        raise ValueError("unsupported source lock")
    expected = lock.pop("identity")
    if digest(lock) != expected:
        raise ValueError("source lock identity mismatch")
    lock["identity"] = expected
    source = Source.model_validate(lock["source"])
    require_usable(source)
    payload = (WORKSPACE / lock["payload"]).resolve()
    if not payload.is_relative_to((WORKSPACE / "data").resolve()) or sha256_file(payload) != lock["sha256"]:
        raise ValueError("source payload changed or escaped cache")
    return source, payload, lock


def export_recipe(lock_path, out, *, seed=11):
    source, _, lock = load_lock(lock_path)
    out = Path(out).resolve()
    base = (WORKSPACE/"configs/hub/recipes").resolve()
    if not out.is_relative_to(base) or out.exists():
        raise ValueError("new recipe must be below configs/hub/recipes")
    recipe = dict(schema="minimol_recipe_v1", source_lock=lock, seed=seed,
                  include_test=False, builder="minimol.hub.assembly:v1",
                  preprocessing=preprocessing_pin(),
                  acquisition="fetch exact source version, then verify payload SHA; fail if upstream changed")
    if source.adapter == "geo_utr":
        from minimol.hub.rna import pin

        recipe.update(builder="minimol.hub.rna:v1", preprocessing=pin())
    elif source.adapter == "tox21_panel":
        from minimol.hub.panel_recipe import pin

        recipe.update(builder="minimol.hub.panel_data:v1", preprocessing=pin())
    recipe["identity"] = digest(recipe)
    write_json(out, recipe)
    return recipe


def snapshot_local(source, out):
    """Preserve an existing reviewed cache; does not claim fresh upstream access."""
    import shutil

    require_usable(source)
    payload = (WORKSPACE/(source.local_path or "")).resolve()
    if not payload.is_relative_to((WORKSPACE/"data").resolve()) or not payload.is_file():
        raise ValueError("source cache absent; use its upstream-specific acquisition recipe first")
    out = cache_destination(out, "data/raw")
    before = sha256_file(payload)
    out.mkdir(parents=True)
    target = out/("payload"+payload.suffix)
    shutil.copyfile(payload, target)
    if sha256_file(target) != before or sha256_file(payload) != before:
        raise ValueError("source changed while snapshotting")
    report = dict(status="SNAPSHOT_FROM_EXISTING_CACHE", source=source.model_dump(),
                  input=str(payload.relative_to(WORKSPACE)), output=str(target.relative_to(WORKSPACE)),
                  sha256=before, fresh_upstream_download=False, upstream_release_rechecked=False)
    write_json(out/"provenance.json", report)
    return report
