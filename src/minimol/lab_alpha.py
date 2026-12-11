"""One starter interface for three existing, bounded molecule/RNA/DNA research sessions."""

import argparse
import json
from pathlib import Path

from minimol import research_sessions as sessions
from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.hub.core import WORKSPACE, cache_destination, digest

DEFAULT_CATALOG = WORKSPACE / "configs/lab/alpha_v1.json"


def catalog(path=DEFAULT_CATALOG):
    value = json.loads(Path(path).read_text())
    if value["schema"] != "minimol_lab_alpha_catalog_v1" or set(value["studies"]) != {
        "molecules",
        "rna",
        "dna",
    }:
        raise ValueError("three-domain Lab Alpha catalog required")
    return value


def asset_identity(path):
    path = Path(path)
    if not path.exists() or path.is_symlink():
        raise ValueError("missing or symlinked study asset")
    if path.is_file():
        return sha(path)
    files = {}
    for item in sorted(path.rglob("*")):
        if item.is_symlink():
            raise ValueError("study asset symlink refused")
        if item.is_file():
            files[str(item.relative_to(path))] = sha(item)
    if not files:
        raise ValueError("empty study asset directory")
    return digest(files)


def doctor(study, catalog_path=DEFAULT_CATALOG):
    entry = catalog(catalog_path)["studies"][study]
    checks = []
    for name in entry["assets"]:
        path = WORKSPACE / name
        try:
            identity = asset_identity(path)
            if name in entry["file_pins"] and identity != entry["file_pins"][name]:
                raise ValueError("pinned asset changed")
            checks.append(dict(path=str(path), status="PASS", identity=identity))
        except (OSError, ValueError) as error:
            checks.append(dict(path=str(path), status="MISSING_OR_CHANGED", reason=str(error)))
    plan = WORKSPACE / entry["plan"]
    try:
        sessions.validate_plan(json.loads(plan.read_text()))
        checks.append(dict(path=str(plan), status="PASS", identity=sha(plan)))
    except (OSError, ValueError) as error:
        checks.append(dict(path=str(plan), status="INVALID_PLAN", reason=str(error)))
    # Model lives outside the repository. Execution verifies its full pinned snapshot.
    if study == "dna":
        try:
            snapshot = json.loads((WORKSPACE / "configs/lab/carbon_a_local_v1.json").read_text())
            model = Path(snapshot["model_path"])
            present = all((model / name).is_file() for name in snapshot["files"])
            checks.append(
                dict(
                    path=str(model),
                    status="PASS" if present else "MISSING_OR_CHANGED",
                    note="existence only here; full weight/custom-code SHA checked by native execution",
                )
            )
        except (OSError, KeyError, ValueError):
            checks.append(dict(path="Carbon-A snapshot", status="MISSING_OR_CHANGED"))
    return dict(
        schema="minimol_lab_alpha_doctor_v1",
        study=study,
        status="READY_INPUTS" if all(c["status"] == "PASS" for c in checks) else "INCOMPLETE",
        device=entry["device"],
        scope=entry["scope"],
        checks=checks,
        execution_validated=False,
        independent_agent_evaluated=False,
    )


def create(study, out, catalog_path=DEFAULT_CATALOG):
    health = doctor(study, catalog_path)
    if health["status"] != "READY_INPUTS":
        raise ValueError(
            "study assets incomplete; run alpha doctor and use the recorded source paths"
        )
    entry = catalog(catalog_path)["studies"][study]
    root = cache_destination(out, "artifacts")
    root.mkdir(parents=True, exist_ok=False)
    write(
        root / "study.json",
        dict(
            schema="minimol_lab_alpha_study_v1",
            study=study,
            catalog_sha256=sha(catalog_path),
            plan_identity=digest(
                sessions.validate_plan(
                    json.loads((WORKSPACE / entry["plan"]).read_text())
                ).model_dump()
            ),
            plan_sha256=sha(WORKSPACE / entry["plan"]),
            scope=entry["scope"],
            device=entry["device"],
            independent_agent_evaluated=False,
        ),
    )
    write(root / "assets.json", health)
    sessions.create(WORKSPACE / entry["plan"], root / "session")
    write(
        root / "identity.json",
        dict(files={name: sha(root / name) for name in ["study.json", "assets.json"]}),
    )
    return dict(status="CREATED", study=study, run=str(root), session=str(root / "session"))


def checked(root):
    root = Path(root).resolve()
    identity = json.loads((root / "identity.json").read_text())
    if set(identity["files"]) != {"study.json", "assets.json"}:
        raise ValueError("complete study identity receipt required")
    if any(
        (root / name).is_symlink() or sha(root / name) != digest
        for name, digest in identity["files"].items()
    ):
        raise ValueError("study metadata changed")
    entry = json.loads((root / "study.json").read_text())
    if entry["schema"] != "minimol_lab_alpha_study_v1":
        raise ValueError("Lab Alpha study receipt required")
    health = json.loads((root / "assets.json").read_text())
    if health["study"] != entry["study"]:
        raise ValueError("study/asset identity mismatch")
    for item in health["checks"]:
        if "identity" in item and asset_identity(item["path"]) != item["identity"]:
            raise ValueError("study input changed; create a new study")
    _, plan, _ = sessions.checked(root / "session")
    if digest(plan.model_dump()) != entry["plan_identity"]:
        raise ValueError("study/session plan binding changed")
    return root, entry


def run(root, *, resume=False):
    root, _ = checked(root)
    return sessions.run(root / "session", resume=resume)


def verify(root):
    root, entry = checked(root)
    _, plan, state = sessions.checked(root / "session")
    if state["status"] != "SUCCEEDED":
        raise ValueError("all study jobs must succeed before acceptance")
    for job in plan.jobs:
        current = state["jobs"][job.id]
        if current["status"] != "SUCCEEDED" or not sessions._receipt_valid(current["attempts"][-1]):
            raise ValueError("successful step payload changed or missing")
    return dict(
        schema="minimol_lab_alpha_acceptance_v1",
        status="PASS",
        study=entry["study"],
        jobs=len(plan.jobs),
        scope=entry["scope"],
        state_sha256=sha(root / "session/state.json"),
        execution_and_replay_verified=True,
        independent_agent_evaluated=False,
        new_biological_quality_claim=False,
        public_release=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    check = sub.add_parser("doctor")
    check.add_argument("study", choices=["molecules", "rna", "dna", "all"])
    check.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    new = sub.add_parser("create")
    new.add_argument("study", choices=["molecules", "rna", "dna"])
    new.add_argument("--out", required=True)
    new.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    for command in ["run", "resume", "verify", "status", "cancel"]:
        cmd = sub.add_parser(command)
        cmd.add_argument("run")
    args = p.parse_args(argv)
    if args.command == "list":
        result = catalog(args.catalog)
    elif args.command == "doctor":
        names = ["molecules", "rna", "dna"] if args.study == "all" else [args.study]
        result = {name: doctor(name, args.catalog) for name in names}
    elif args.command == "create":
        result = create(args.study, args.out, args.catalog)
    elif args.command in {"run", "resume"}:
        result = run(args.run, resume=args.command == "resume")
    elif args.command == "verify":
        result = verify(args.run)
    elif args.command == "cancel":
        root, _ = checked(args.run)
        result = sessions.cancel(root / "session")
    else:
        root, _ = checked(args.run)
        result = sessions.inspect(root / "session")
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command == "doctor":
        return 0 if all(v["status"] == "READY_INPUTS" for v in result.values()) else 1
    if args.command in {"run", "resume"}:
        return 0 if result["status"] == "SUCCEEDED" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
