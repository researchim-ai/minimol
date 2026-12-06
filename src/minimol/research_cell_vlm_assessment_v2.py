"""Current assessment entry point:preserve legacy scores and always emit corrected NLL."""

import argparse
import json

from minimol import research_cell_vlm_checks as checks
from minimol import research_cell_vlm_eval as legacy
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def assess(config, out):
    root = cache_destination(out, "artifacts")
    report = legacy.assess(config, root / "legacy")
    if report["status"] == "ASSESSED_FROZEN_MODELS":
        report = checks.correct(root / "legacy", read_json(config)["protocol"], root / "corrected")
        report["pipeline"] = dict(
            canonical="corrected/report.json",
            original="legacy/report.json",
            predictions="legacy/predictions_before_labels.npz",
            code_sha256=sha256_file(__file__),
            correction_is_mandatory=True,
            weights_changed=False,
        )
    write_json(root / "report.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    r = assess(a.config, a.out)
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
