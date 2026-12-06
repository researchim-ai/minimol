"""Nine explicit profiles/four tasks;reuse seven reviewed payloads without changing weights."""

import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from minimol import research_release_kit as parent
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.runtime_v2 import load_profile
from minimol.tracking import sha256_file

OLD_IDS = ["solv-single", "solv-ensemble", "bbb-single", "gb1-single", "gb1-ensemble"]
RNA_POLICIES = {
    "rna-fp32": "rna-castillo37k-fresh-single-and-ensemble",
    "rna-fp16": "rna-castillo37k-fp16-storage-single-and-ensemble",
}


def local(root, name):
    rel = Path(name)
    path = (root / rel).resolve()
    if rel.is_absolute() or ".." in rel.parts or not path.is_relative_to(root):
        raise ValueError("kit payload must stay local")
    return path


def protocol(config):
    c = read_json(config)
    if c["schema"] != "minimol_research_kit_config_v2" or set(c["rna_bundles"]) != set(
        RNA_POLICIES
    ):
        raise ValueError("fixed two-format RNA extension of five-profile kit required")
    for path in [c["parent_run"], c["wheel"], *c["rna_bundles"].values()]:
        if not (WORKSPACE / path).resolve().is_relative_to((WORKSPACE / "artifacts").resolve()):
            raise ValueError("reviewed artifact inputs required")
    if (
        not (WORKSPACE / c["weight_policy"])
        .resolve()
        .is_relative_to((WORKSPACE / "configs/rights").resolve())
    ):
        raise ValueError("reviewed weight policy required")
    for path in [c["rna_notice"], *c["documentation"]]:
        target = (WORKSPACE / path).resolve()
        if target.suffix != ".md" or not any(
            target.is_relative_to((WORKSPACE / area).resolve()) for area in ["docs", "LICENSES"]
        ):
            raise ValueError("only reviewed documentation/notices may enter kit")
    required = {
        c["wheel"],
        c["weight_policy"],
        c["rna_notice"],
        *c["documentation"],
        c["parent_run"] + "/report.json",
        c["parent_run"] + "/kit/kit_manifest.json",
        *[path + "/manifest.json" for path in c["rna_bundles"].values()],
    }
    if not required <= set(c["pins"]):
        raise ValueError("every kit source must be pinned")
    for path, digest in c["pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("reviewed kit dependency changed")
    return c


def licenses(root, bindings):
    if len(bindings) != 7 or len({b["directory"] for b in bindings}) != 7:
        raise ValueError("exact seven payload license bindings required")
    for b in bindings:
        policy = read_json(local(root, b["policy_file"]))
        if (
            policy["default_license"] != "Apache-2.0"
            or sha256_file(root / "LICENSE") != policy["license_sha256"]
        ):
            raise ValueError("explicit owner license and unchanged Apache text required")
        matches = [v for v in policy["bundles"] if v["id"] == b["policy_id"]]
        if len(matches) != 1:
            raise ValueError("exact source policy entry required")
        item = matches[0]
        folder = local(root, b["directory"])
        identity = local(folder, b["manifest_file"])
        m = read_json(identity)
        if item["source_manifest_sha256"] != sha256_file(identity):
            raise ValueError("licensed source manifest identity mismatch")
        tensors = {n: h for n, h in m["files"].items() if n.endswith(".pt")}
        if tensors != item["tensors"]:
            raise ValueError("only exact licensed own tensors may enter kit")
        for name, digest in tensors.items():
            if Path(name).name != name or sha256_file(folder / name) != digest:
                raise ValueError("licensed tensor bytes changed")


def archive(root, dest):
    with (
        dest.open("xb") as handle,
        gzip.GzipFile(fileobj=handle, mode="wb", mtime=0, filename="") as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            info = tar.gettarinfo(
                str(path), arcname="minimol-research-kit-v2/" + str(path.relative_to(root))
            )
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            with path.open("rb") as payload:
                tar.addfile(info, payload)


def build(config, out):
    c = protocol(config)
    base = WORKSPACE / c["parent_run"]
    parent.verify(base)
    original = base / "kit"
    old = read_json(original / "kit_manifest.json")
    if [v["id"] for v in old["configurations"]] != OLD_IDS:
        raise ValueError("exact five original configurations required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    root = out / "kit"
    root.mkdir()
    shutil.copytree(original / "models", root / "models")
    shutil.copytree(original / "documentation", root / "documentation")
    shutil.copytree(original / "examples", root / "examples")
    for name in [
        "LICENSE",
        "NOTICE.md",
        "SOURCE_NOTICES.md",
        "MODEL_WEIGHT_LICENSE_POLICY.json",
        "scientific_evidence.json",
    ]:
        shutil.copyfile(original / name, root / name)
    (root / "provenance").mkdir()
    shutil.copyfile(original / "kit_manifest.json", root / "provenance/parent-kit-manifest.json")
    shutil.copyfile(WORKSPACE / c["weight_policy"], root / "provenance/own-weight-policy-v8.json")
    shutil.copyfile(WORKSPACE / c["rna_notice"], root / "RNA_SOURCE_NOTICES.md")
    (root / "runtime").mkdir()
    wheel = WORKSPACE / c["wheel"]
    shutil.copyfile(wheel, root / "runtime" / wheel.name)
    entries = []
    bindings = []
    for e in old["configurations"]:
        directory = e["directory"]
        file = root / directory / "report.json"
        entries.append(
            dict(
                id=e["id"],
                directory=directory,
                manifest_file="report.json",
                bundle_manifest_sha256=sha256_file(file),
                parameters=e["parameters"],
                single=False,
                input_example="examples/gb1.json"
                if e["expert"] == "gb1"
                else "examples/molecule.json",
                scientific_status=e["scientific_status"],
                weight_license="Apache-2.0",
            )
        )
        bindings.append(
            dict(
                directory=directory,
                manifest_file="report.json",
                policy_file="MODEL_WEIGHT_LICENSE_POLICY.json",
                policy_id=e["id"],
            )
        )
    for name, policy_id in RNA_POLICIES.items():
        source = WORKSPACE / c["rna_bundles"][name]
        allowed = {
            "manifest.json",
            "seed11.pt",
            "seed29.pt",
            "seed47.pt",
            "normalization.json",
            "LICENSE-WEIGHTS",
            "SOURCE_NOTICE.md",
            "MODEL_CARD.md",
        }
        if {str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()} != allowed or any(
            p.is_symlink() for p in source.rglob("*")
        ):
            raise ValueError("RNA source must contain only reviewed inference files")
        dest = root / "models" / name
        shutil.copytree(source, dest)
        identity = dest / "manifest.json"
        for single in [True, False]:
            entries.append(
                dict(
                    id=name + ("-single" if single else "-ensemble"),
                    directory="models/" + name,
                    manifest_file="manifest.json",
                    bundle_manifest_sha256=sha256_file(identity),
                    parameters=37153 if single else 111459,
                    stored_parameters=111459,
                    single=single,
                    input_example="examples/rna.json",
                    weight_license="Apache-2.0",
                    scientific_status="RESERVED_N50_FP32_GAIN_N25_TIE"
                    if name == "rna-fp32"
                    else "VALIDATION_PRECISION_ACCEPTED_NOT_NEW_TEST_EVALUATION",
                )
            )
        bindings.append(
            dict(
                directory="models/" + name,
                manifest_file="manifest.json",
                policy_file="provenance/own-weight-policy-v8.json",
                policy_id=policy_id,
            )
        )
    from minimol.rna_castillo_inference import CONTEXT

    write_json(
        root / "examples/rna.json",
        dict(context=CONTEXT, sequences=["ACGTA" * 5, "ACGT" * 12 + "AC"]),
    )
    for name in c["documentation"]:
        shutil.copyfile(WORKSPACE / name, root / "documentation" / Path(name).name)
    write_json(
        root / "KIT_WEIGHT_LICENSES.json",
        dict(
            own_weights_license="Apache-2.0",
            bindings=bindings,
            source_terms_unchanged=True,
            automatic_publication=False,
        ),
    )
    (root / "INSTALL.md").write_text(
        "# Minimol research kit v2\n\n"
        f"Install: `pip install './runtime/{wheel.name}[chem]'`. Dependencies are separate;"
        "recorded checks reuse existing dependencies,not a fresh resolver test.\n\n"
        "`minimol-predict-v2 . --profile solv-single --input examples/molecule.json`\n\n"
        "`minimol-predict-v2 . --profile gb1-single --input examples/gb1.json`\n\n"
        "`minimol-predict-v2 . --profile rna-fp32-single --input examples/rna.json`\n\n"
        "`minimol-predict-v2 . --profile rna-fp16-ensemble --input examples/rna.json`\n\n"
        "Nine profiles,four tasks,seven payload folders. RNA singles and ensembles share "
        "the same three-member payload;single activates onlyfixed11(37153parameters), "
        "ensemble activates11/29/47(111459). No averaging across tasks or dtype formats. "
        "Examples are illustrative inputs,not measurements or experimentally optimized designs.\n\n"
        "Solv/GB1 have scoped archived-cohort gains,BBB gain unconfirmed. RNAFP32 "
        "has reservedN50gain against our localreference,notauthorweights/independentlab; "
        "N25tie. RNAFP16has validation precision evidence,not newly measured test metrics. "
        "All RNAcomputationFP32CPU;FP16changesstorage,notarchitecture/latencyguarantee. "
        "RNArequires exactHEK293T/eGFP/unmodified_U/random-end25/50nt context; "
        "GB1requires its exactfour-site assay. Other schemas are not inferred.\n\n"
        "OwnweightsApache2,source/data terms separate. Rootlegacy notices and "
        "RNA_SOURCE_NOTICES plus per-model cards retained. No raw/train/validation "
        "tables,optimizerstates or authorweights. Licenses bind exact tensors in "
        "KIT_WEIGHT_LICENSES.json. Runtimewheel code only.\n\n"
        "Local research candidate,no upload. kit_manifest.json and archive hashes "
        "verify payload integrity;installed acceptance is a separate receipt,not "
        "proof of biological superiority or fresh dependency compatibility.\n"
    )
    licenses(root, bindings)
    m = dict(
        schema="minimol_research_kit_v2",
        status="LOCAL_RESEARCH_CANDIDATE_NOT_UPLOADED",
        configurations=entries,
        configuration_count=9,
        task_count=4,
        payload_directories=7,
        parent_kit_manifest_sha256=sha256_file(original / "kit_manifest.json"),
        runtime_wheel_sha256=sha256_file(wheel),
        raw_training_data_included=False,
        new_training=False,
        weights_changed=False,
        automatic_publication=False,
        builder_sha256=sha256_file(__file__),
        runtime_v2_sha256=sha256_file(WORKSPACE / "src/minimol/runtime_v2.py"),
        files={str(p.relative_to(root)): sha256_file(p) for p in root.rglob("*") if p.is_file()},
    )
    write_json(root / "kit_manifest.json", m)
    compressed = out / "minimol-research-kit-v2.tar.gz"
    archive(root, compressed)
    result = dict(
        schema="minimol_research_kit_receipt_v2",
        archive=compressed.name,
        archive_sha256=sha256_file(compressed),
        archive_bytes=compressed.stat().st_size,
        manifest_sha256=sha256_file(root / "kit_manifest.json"),
        profiles=9,
        tasks=4,
        payload_directories=7,
        automatic_publication=False,
        source_weight_bytes_unchanged=True,
    )
    write_json(out / "report.json", result)
    verify(out)
    return result


def verify(run, out=None):
    base = Path(run).resolve()
    root = base / "kit"
    r = read_json(base / "report.json")
    m = read_json(root / "kit_manifest.json")
    if (
        m["schema"] != "minimol_research_kit_v2"
        or m["builder_sha256"] != sha256_file(__file__)
        or sha256_file(root / "kit_manifest.json") != r["manifest_sha256"]
    ):
        raise ValueError("fixed kit identity required")
    expected_ids = set(OLD_IDS) | {
        name + suffix for name in RNA_POLICIES for suffix in ["-single", "-ensemble"]
    }
    if len(m["configurations"]) != 9 or {e["id"] for e in m["configurations"]} != expected_ids:
        raise ValueError("all nine fixed profiles required")
    files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if files != set(m["files"]) | {"kit_manifest.json"} or any(
        p.is_symlink() for p in root.rglob("*")
    ):
        raise ValueError("unexpected kit files or symlinks")
    for name, digest in m["files"].items():
        if sha256_file(local(root, name)) != digest:
            raise ValueError("kit payload changed")
    bindings = read_json(root / "KIT_WEIGHT_LICENSES.json")["bindings"]
    licenses(root, bindings)
    active = {}
    for e in m["configurations"]:
        model = load_profile(root, e["id"])
        predictions = model.predict(read_json(local(root, e["input_example"])))
        active[e["id"]] = dict(parameters=model.report["parameters"], example_rows=len(predictions))
    if (
        r["archive"] != "minimol-research-kit-v2.tar.gz"
        or sha256_file(base / r["archive"]) != r["archive_sha256"]
    ):
        raise ValueError("archive identity changed")
    expected = m["files"] | {"kit_manifest.json": r["manifest_sha256"]}
    with tarfile.open(base / r["archive"], "r:gz") as tar:
        members = tar.getmembers()
        prefix = "minimol-research-kit-v2/"
        if len(members) != len(expected) or {v.name for v in members} != {
            prefix + name for name in expected
        }:
            raise ValueError("archive members differ from kit")
        for member in members:
            if (
                not member.isfile()
                or hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                != expected[member.name.removeprefix(prefix)]
            ):
                raise ValueError("archive content differs from verified kit")
    result = dict(
        schema="minimol_research_kit_verified_v2",
        status="PASS_NINE_PROFILE_KIT_AND_ARCHIVE",
        profiles=active,
        tasks=4,
        payload_directories=7,
        archive_sha256=r["archive_sha256"],
        own_tensor_licenses_verified=True,
        new_training=False,
        new_quality_claim=False,
        automatic_publication=False,
    )
    if out is not None:
        out = cache_destination(out, "artifacts")
        out.mkdir(parents=True)
        write_json(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["build", "verify"])
    p.add_argument("input")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    result = (
        build(args.input, args.out) if args.command == "build" else verify(args.input, args.out)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
