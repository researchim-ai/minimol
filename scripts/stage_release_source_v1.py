"""Create Git-free code and separately licensed CYP-data snapshots;never publish remotely."""

import argparse
import gzip
import json
import shutil
import tarfile
from pathlib import Path

from minimol import cyp_inference as cyp
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def archive(root, path):
    with (
        path.open("xb") as handle,
        gzip.GzipFile(fileobj=handle, mode="wb", mtime=0, filename="") as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for file in sorted(p for p in root.rglob("*") if p.is_file()):
            info = tar.gettarinfo(str(file), arcname=root.name + "/" + str(file.relative_to(root)))
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            with file.open("rb") as stream:
                tar.addfile(info, stream)


def verify_tree(root, m):
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("snapshot symlink refused")
    if {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} != set(m["files"]) | {
        "manifest.json"
    }:
        raise ValueError("snapshot file list mismatch")
    for name, digest in m["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != digest:
            raise ValueError("snapshot checksum mismatch")


def build(out):
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    source = out / "source"
    source.mkdir()
    top = {
        "README.md",
        "README.ru.md",
        "DATASETS.md",
        "pyproject.toml",
        "LICENSE",
        "LICENSE-WEIGHTS",
        "WEIGHTS_NOTICE.md",
        ".gitignore",
        "Makefile",
        "AGENT_TASK.md",
    }
    areas = {
        "src": {".py"},
        "scripts": {".py"},
        "tests": {".py"},
        "configs": {".json", ".yaml", ".yml"},
        "docs": {".md"},
        "LICENSES": {".md"},
    }
    candidates = [WORKSPACE / name for name in top]
    candidates += [p for area in areas for p in (WORKSPACE / area).rglob("*") if p.is_file()]
    for file in candidates:
        if not file.is_file() or file.is_symlink():
            continue
        rel = file.relative_to(WORKSPACE)
        # Never copy ignored data/model/state roots,Git metadata or historical database blobs.
        if str(rel) in top or (rel.parts[0] in areas and file.suffix in areas[rel.parts[0]]):
            dest = source / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
    shutil.copyfile(WORKSPACE / "LICENSES/data_registry.csv", source / "LICENSES/data_registry.csv")
    dep = read_json(WORKSPACE / "artifacts/clean_runtime_v1/dependency_install_report.json")
    lock = sorted(
        row["metadata"]["name"] + "==" + row["metadata"]["version"] for row in dep["install"]
    )
    (source / "requirements-cpu-lock.txt").write_text("\n".join(lock) + "\n")
    data = out / "cyp-data"
    data.mkdir()
    rows = {}
    for endpoint in cyp.ENDPOINTS:
        rel = Path("artifacts/admet_canonical_v1/prepare_agent_run/data") / endpoint
        original = WORKSPACE / rel
        r = read_json(original / "report.json")
        if r["endpoint"] != endpoint:
            raise ValueError("endpoint source mismatch")
        for name in [
            "report.json",
            "train.csv",
            "validation.csv",
            "quarantine.csv",
            "test_inputs.csv",
            "test_reference.csv",
        ]:
            file = original / name
            if name != "report.json" and sha256_file(file) != r["files"][name]:
                raise ValueError("reviewed source table changed")
            dest = data / rel / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
        rows[endpoint] = dict(
            train=r["counts"]["train"],
            validation=r["counts"]["validation"],
            test=r["source_test_rows"],
        )
    policy = read_json(WORKSPACE / "configs/rights/tdc_admet_v1.json")
    for evidence in policy["evidence"]:
        file = WORKSPACE / evidence["path"]
        if sha256_file(file) != evidence["sha256"]:
            raise ValueError("rights snapshot changed")
        dest = data / evidence["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, dest)
    # Public,already-consumed benchmark rows/predictions permit metric replay without fitting.
    benchmark = data / "benchmark"
    benchmark.mkdir()
    assessment = WORKSPACE / "artifacts/cyp_canonical_v1/test_assess_agent_run/assessment"
    predictions = WORKSPACE / "artifacts/cyp_canonical_v1/test_predict_agent_run/predictions"
    shutil.copyfile(assessment / "report.json", benchmark / "assessment.json")
    for endpoint in cyp.ENDPOINTS:
        dest = benchmark / endpoint
        dest.mkdir()
        shutil.copyfile(assessment / f"{endpoint}_labels.parquet", dest / "labels.parquet")
        for name in ["inputs.parquet", "predictions.npz"]:
            shutil.copyfile(predictions / endpoint / name, dest / name)
    shutil.copyfile(
        WORKSPACE / "LICENSES/TDC_CYP_Fresh_Model_Review_v1.md", data / "SOURCE_NOTICE.md"
    )
    (data / "DATA_LICENSE.md").write_text(
        "SelectedCYPdataset tables:publisherCC-BY-4.0 declarations,https://creativecommons.org/licenses/by/4.0/ . Attribution:TDC,Huangetal.and endpointstudies linked inSOURCE_NOTICE.md. Curatedscaffold/identityrepair and inner split byMinimol. DataareNOTApache2. Includespublicpreviouslyconsumedtestlabels,not a newblindcohort. Other15endpoints notincluded;theirrightsholds unchanged. Code andweights distributedseparately.\n"
    )
    (data / "README.md").write_text(
        "Reproductionasset for sixreviewedCYPendpoints only. Restore fromsourcecheckout with `python scripts/restore_cyp_data_v1.py DATA_DIR --workspace .`. OriginalpreparedCSVbytes and source/rightsmetadata retained,withoutfingerprintcaches or anyother endpointtable. Then use configs/research/cyp_data_v1.json. TRAIN/VAL/testrolesareexplicit;trainingloader refuses test. Publictestwasalreadyconsumed;do notcall repeatedanalysis independent confirmation.\n"
    )
    dm = dict(
        schema="minimol_cyp_reproduction_data_v1",
        endpoints=cyp.ENDPOINTS,
        rows=rows,
        data_license="CC-BY-4.0 publisher declarations",
        other_endpoint_tables_included=False,
        test_previously_consumed=True,
        files={str(p.relative_to(data)): sha256_file(p) for p in data.rglob("*") if p.is_file()},
        automatic_publication=False,
    )
    write_json(data / "manifest.json", dm)
    verify_tree(data, dm)
    sm = dict(
        schema="minimol_release_source_snapshot_v1",
        git_history_included=False,
        raw_data_or_weights_included=False,
        files={
            str(p.relative_to(source)): sha256_file(p) for p in source.rglob("*") if p.is_file()
        },
        automatic_publication=False,
    )
    write_json(source / "manifest.json", sm)
    verify_tree(source, sm)
    archive(source, out / "minimol-source-v1.tar.gz")
    archive(data, out / "minimol-cyp-data-v1.tar.gz")
    result = dict(
        schema="minimol_release_staging_v1",
        status="STAGED_CODE_WITHOUT_GIT_AND_SEPARATE_CCBY_CYP_DATA",
        source_files=len(sm["files"]),
        data_files=len(dm["files"]),
        original_repository_or_history_changed=False,
        source_archive_sha256=sha256_file(out / "minimol-source-v1.tar.gz"),
        data_archive_sha256=sha256_file(out / "minimol-cyp-data-v1.tar.gz"),
        source_manifest_sha256=sha256_file(source / "manifest.json"),
        data_manifest_sha256=sha256_file(data / "manifest.json"),
        source_archive_bytes=(out / "minimol-source-v1.tar.gz").stat().st_size,
        data_archive_bytes=(out / "minimol-cyp-data-v1.tar.gz").stat().st_size,
        automatic_publication=False,
    )
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    print(json.dumps(build(a.out), indent=2))


if __name__ == "__main__":
    main()
