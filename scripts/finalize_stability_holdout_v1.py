"""Append-only receipt for a stdout log completed after scientific manifest creation.

No fitting, prediction regeneration, label query or scientific payload mutation.
Only the initially empty stdout digest may differ; its JSON must exactly match
the already saved assessment. Original manifest and stdout are both preserved.
"""

import hashlib
import json
from pathlib import Path

from minimol.agent_rna import sha
from minimol.carbon_lab import write


def run():
    root = Path("artifacts/stability_holdout_v1")
    manifest = json.loads((root / "manifest.json").read_text())
    differences = []
    for name, digest in manifest["files"].items():
        if Path(name).name != name or (root / name).is_symlink():
            raise ValueError("unsafe manifest payload")
        if sha(root / name) != digest:
            differences.append(name)
    if (
        differences != ["assess.stdout.log"]
        or manifest["files"]["assess.stdout.log"] != hashlib.sha256(b"").hexdigest()
    ):
        raise ValueError("only the initially empty final stdout may change")
    assessment = json.loads((root / "assessment.json").read_text())
    expected = dict(
        gate=assessment["observed_primary_gate_passed"],
        macro={k: [v["macro_mae"], v["macro_spearman"]] for k, v in assessment["reports"].items()},
    )
    if json.loads((root / "assess.stdout.log").read_text()) != expected:
        raise ValueError("final stdout must exactly echo saved assessment")
    write(
        root / "finalization.json",
        dict(
            reason="Assessment printed final JSON after original scientific manifest snapshot; exclusive original manifest retained",
            only_changed_payload="assess.stdout.log",
            initial_stdout_empty=True,
            original_manifest_sha256=sha(root / "manifest.json"),
            final_stdout_sha256=sha(root / "assess.stdout.log"),
            scientific_payloads_unchanged=True,
            training_fits=0,
            new_label_queries=0,
            finalizer_sha256=sha(__file__),
        ),
    )
    write(
        root / "manifest_finalized.json",
        dict(files={p.name: sha(p) for p in root.iterdir() if p.is_file()}),
    )


if __name__ == "__main__":
    run()
