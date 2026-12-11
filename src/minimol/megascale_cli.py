"""Run the evaluated short-protein stability profiles without training data."""

import argparse
import json
from pathlib import Path

from minimol import megascale_evaluated as evaluated

DEFAULT_PACKAGE = "artifacts/megascale_evaluated_v1/package"


def examples():
    # Synthetic input demonstration only; no experimental labels or quality claim.
    reference = "ACDEFGHIKLMNPQRSTVWY" * 2
    return [dict(id="synthetic-A1C", reference=reference, variant="C" + reference[1:])]


def inspect(package):
    from minimol.megascale_candidate import load

    root, metadata, quality = evaluated.checked(package)
    _, model, _ = load(root / "model")
    return dict(
        model=metadata,
        input_contract=dict(
            fields=["id", "reference", "variant"],
            reference_length_range=model["reference_length_range"],
            substitution_counts=model["substitution_counts"],
            max_records=4096,
            wild_type_supported=False,
        ),
        units=model["units"],
        test_results=quality["reports"],
        limitations=metadata["quality_scope"],
    )


def verify(package):
    result = inspect(package)
    replay = {
        profile: evaluated.predict(package, examples(), profile)
        for profile in result["model"]["profiles"]
    }
    return dict(
        status="PASS",
        model_id=result["model"]["id"],
        profiles={key: rows[0]["parameters"] for key, rows in replay.items()},
        payload_and_runtime_hashes_checked=True,
        synthetic_smoke_only=True,
        test_reassessment=False,
        new_training_fits=0,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inspect", "verify", "examples", "predict"])
    parser.add_argument("--package", default=DEFAULT_PACKAGE)
    parser.add_argument("--profile", choices=["candidate", "ridge"], default="candidate")
    parser.add_argument("--input")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.action == "examples":
        result = examples()
    elif args.action == "inspect":
        result = inspect(args.package)
    elif args.action == "verify":
        result = verify(args.package)
    else:
        if not args.input:
            parser.error("--input required")
        result = evaluated.predict(
            args.package, json.loads(Path(args.input).read_text()), args.profile
        )
    if args.out:
        evaluated.write(args.out, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
