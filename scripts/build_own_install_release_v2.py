"""Assemble current own-series/MegaScale assets; preserve previous releases."""

import json
import shutil
import zipfile
from pathlib import Path

from verify_release_v2 import members, sha


def build():
    out = Path("artifacts/own_install_release_v2/release")
    series = Path("artifacts/own_series_v2/minimol-own-extended-v2.tar.gz")
    mega_receipt = json.loads(
        Path("artifacts/megascale_evaluated_v1/package_receipt.json").read_text()
    )
    mega = Path(mega_receipt["archive"])
    series_receipt = json.loads(Path("artifacts/own_series_v2/archive.json").read_text())
    if sha(series) != series_receipt["sha256"] or sha(mega) != mega_receipt["archive_sha256"]:
        raise ValueError("frozen archive changed")
    wheel = Path("artifacts/megascale_installed_v1/dist/minimol-0.1.0-py3-none-any.whl")
    checked = json.loads(Path("artifacts/megascale_installed_v1/verification.json").read_text())
    if checked["status"] != "PASS" or sha(wheel) != checked["wheel_sha256"]:
        raise ValueError("verified current wheel required")
    with zipfile.ZipFile(wheel) as z:
        for path in Path("src/minimol").rglob("*.py"):
            if z.read(str(path.relative_to("src"))) != path.read_bytes():
                raise ValueError("wheel/source mismatch: " + str(path))
    assets = {
        "series": (series, "minimol-own-extended-v2"),
        "megascale": (mega, "minimol-megascale-residual-42k-evaluated-v1"),
        "wheel": (wheel, None),
        "installer": (Path("scripts/install_own_release_v1.py"), None),
        "verifier": (Path("scripts/verify_release_v2.py"), None),
        "guide": (Path("docs/Own_Release_Install_v1.md"), None),
    }
    for path, prefix in assets.values():
        if prefix:
            members(path, prefix)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        schema="minimol_own_install_release_v1",
        public_upload=False,
        scientific_quality_changed=False,
        own_weights_license="Apache-2.0",
        upstream_terms="Retained in each unchanged model package; not relicensed",
        profiles=25,
        optional_bbb_gain_confirmed=False,
        assets={},
    )
    for role, (source, prefix) in assets.items():
        dest = out / source.name
        shutil.copyfile(source, dest)
        a = dict(name=dest.name, sha256=sha(dest), bytes=dest.stat().st_size)
        if prefix:
            a["archive_root"] = prefix
        manifest["assets"][role] = a
    # Direct constraints, not a fully resolved transitive/hash dependency lock.
    requirements = out / "requirements-cpu.txt"
    requirements.write_text(
        "\n".join(
            [
                "numpy>=1.26,<2",
                "pandas>=2.0,<3",
                "pyarrow==23.0.0",
                "scikit-learn>=1.5",
                "scipy>=1.11",
                "pydantic>=2,<3",
                "pyyaml>=6",
                "tqdm>=4",
                "requests>=2.31",
                "torch==2.7.0+cpu",
                "rdkit",
                "threadpoolctl>=3",
                "",
            ]
        )
    )
    manifest["assets"]["requirements"] = dict(
        name=requirements.name, sha256=sha(requirements), bytes=requirements.stat().st_size
    )
    (out / "release.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                status="BUILT_LOCAL_ONLY",
                assets=len(manifest["assets"]),
                release_sha256=sha(out / "release.json"),
                profiles=25,
            )
        )
    )


if __name__ == "__main__":
    build()
