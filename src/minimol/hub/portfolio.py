"""Offline model-series coverage audit; never loads weights or evaluation labels."""

import hashlib
import json
from pathlib import Path

LEVELS = {
    "trained_local", "historical_pilot", "baseline_only", "synthetic_only",
    "prototype_only", "planned", "interface_only",
}


def _read(path):
    return json.loads(path.read_text())


def _local(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("portfolio paths must be workspace-relative")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("portfolio path escapes workspace")
    return resolved


def _pin(root, relative, expected):
    path = _local(root, relative)
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("SHA256 pin required")
    state = "missing"
    if path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        state = "verified" if digest == expected else "mismatch"
    return {"path": relative, "state": state}


def audit(root, coverage_path="configs/hub/model_coverage_v1.json"):
    root = Path(root).resolve()
    coverage = _read(_local(root, coverage_path))
    if coverage["schema"] != "minimol_model_coverage_v1":
        raise ValueError("unsupported coverage schema")
    registry_pin = _pin(root, coverage["registry"], coverage["registry_sha256"])
    registry = _read(_local(root, coverage["registry"]))
    if registry["schema"] != "minimol_model_series_v1":
        raise ValueError("unsupported model registry")
    entries = registry["models"]
    models = {entry["id"]: entry for entry in entries}
    if len(models) != len(entries):
        raise ValueError("duplicate model id")
    model_checks = {}
    for model in entries:
        pins = []
        if model.get("manifest"):
            pins.append(_pin(root, model["manifest"], model["manifest_sha256"]))
        for key in ("stability", "transfer", "comparison", "portable_inference"):
            if model.get(key):
                pin = model[key]
                pins.append(_pin(root, pin["path"], pin["sha256"]))
        model_checks[model["id"]] = {
            "id": model["id"], "status": model["status"], "pins": pins,
            "state": "not_materialized" if not pins else
            "verified" if all(pin["state"] == "verified" for pin in pins) else "unverified",
        }
    domains = []
    ids = set()
    for domain in coverage["domains"]:
        if domain["id"] in ids or domain["level"] not in LEVELS:
            raise ValueError("duplicate domain or unsupported evidence level")
        ids.add(domain["id"])
        linked = domain["model_ids"]
        if not set(linked) <= models.keys():
            raise ValueError("unknown model id in coverage")
        evidence = [_pin(root, pin["path"], pin["sha256"])
                    for pin in domain["evidence"]]
        if domain["level"] in {"trained_local", "historical_pilot"} and not (linked or evidence):
            raise ValueError("trained domain needs evidence")
        if domain["level"] == "trained_local" and linked and not any(
            models[mid].get("manifest") and models[mid]["status"] != "PLANNED"
            and "BASELINE" not in models[mid]["status"]
            and "REFERENCE" not in models[mid]["status"] for mid in linked
        ):
            raise ValueError("planned/reference/baseline entry cannot establish own trained coverage")
        verified = registry_pin["state"] == "verified"
        verified = verified and all(pin["state"] == "verified" for pin in evidence)
        verified = verified and all(model_checks[mid]["state"] == "verified" for mid in linked)
        domains.append(dict(domain, evidence=evidence, evidence_verified=verified,
                            effective_level=domain["level"] if verified else "unverified"))
    checks = [registry_pin]
    checks += [pin for entry in model_checks.values() for pin in entry["pins"]]
    checks += [pin for domain in domains for pin in domain["evidence"]]
    failures = [pin for pin in checks if pin["state"] != "verified"]
    return {
        "schema": "minimol_model_coverage_report_v1",
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "registry": coverage["registry"], "registry_pin": registry_pin,
        "coverage_sha256": hashlib.sha256(_local(root, coverage_path).read_bytes()).hexdigest(),
        "audit_status": "PASS" if not failures else "EVIDENCE_UNVERIFIED",
        "counts": {"registry_entries": len(entries),
                   "verified_manifest_entries": sum(bool(m.get("manifest")) and
                       model_checks[m["id"]]["state"] == "verified" for m in entries),
                   "planned_registry_entries": sum(m["status"] == "PLANNED" for m in entries),
                   "domains": len(domains), "pin_failures": len(failures)},
        "models": list(model_checks.values()), "domains": domains,
        "scope": "Pinned documents only; not weight loading, numerical replay, rights clearance or source discovery.",
        "all_planned_models_completed": all(
            domain["effective_level"] == "trained_local" and not domain["open_requirements"]
            for domain in domains
        ) if domains else False,
        "completion_scope": "Open requirements are explicit per domain; registry entry count is not product coverage.",
        "public_release_verified": False, "weights_loaded": False,
        "evaluation_labels_read": False, "training_started": False,
    }
