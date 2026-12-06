"""Installed research workflow with explicit workspace and fixed BigSol actions."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["source-fetch", "source-verify", "prepare", "train", "predict"])
    parser.add_argument("input")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out")
    parser.add_argument("--records")
    args = parser.parse_args(argv)
    # One workspace per CLI process, before importing task modules. No numerical code mutation.
    from minimol.hub import core
    core.WORKSPACE = Path(args.workspace).resolve()
    if not core.WORKSPACE.is_dir():
        parser.error("existing workspace directory required")
    from minimol import research_bigsol_baseline as baseline
    from minimol import research_bigsol_data as data
    from minimol import research_bigsol_source as source
    if args.command == "source-fetch":
        if not args.out:
            parser.error("source-fetch requires --out")
        result = source.fetch(args.input, args.out)
    elif args.command == "source-verify":
        result = source.verify(args.input)[1]
    elif args.command == "predict":
        if not args.records:
            parser.error("predict requires --records")
        result = dict(records=baseline.predict(args.input, json.loads(Path(args.records).read_text())))
        if args.out:
            with Path(args.out).open('x') as handle:
                json.dump(result, handle, indent=2)
    else:
        if not args.out:
            parser.error("prepare/train require --out")
        if args.command == "train":
            from minimol.runtime import code_file
            from minimol.tracking import sha256_file
            config = json.loads(Path(args.input).read_text())
            # Verification snapshots come from the installed wheel,not an original checkout.
            for relative, digest in config["code_pins"].items():
                installed = code_file(relative)
                if sha256_file(installed) != digest:
                    raise ValueError("installed context code differs from protocol")
                destination = core.WORKSPACE / relative
                if destination.exists():
                    if sha256_file(destination) != digest:
                        raise ValueError("preserve existing different workspace source")
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(installed.read_bytes())
        result = (data.prepare if args.command == "prepare" else baseline.train)(args.input, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
