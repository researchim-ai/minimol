"""Reproducible bounded GFP source fetch from the checked-in URL/hash/size manifest."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch_fluoro_v1 import ROOT, acquire

from minimol.agent_rna import sha


def main():
    manifest = Path("configs/data/fluoro_transfer_v1.json")
    assets = json.loads(manifest.read_text())["sources"][0]["assets"]
    if len(assets) != 5 or sum(a["bytes"] for a in assets) > 120_000_000:
        raise ValueError("fixed five-source byte budget required")
    protocol = sha("configs/research/fluoro_transfer_v1.json")
    receipt = ROOT / "downloads.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        expected = {a["path"]: a["sha256"] for a in assets}
        if (
            previous["protocol_sha256"] != protocol
            or {r["path"]: r["sha256"] for r in previous["files"]} != expected
        ):
            raise ValueError("existing receipt/protocol differs")
        if any(sha(p) != digest for p, digest in expected.items()):
            raise ValueError("existing source payload changed")
        print(
            json.dumps(
                dict(status="VERIFIED_EXISTING_SOURCES", files=5, receipt_sha256=sha(receipt)),
                indent=2,
            )
        )
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "parts").mkdir(exist_ok=True)
    entries = [
        dict(
            path="DMS_substitutions/" + Path(a["path"]).name,
            size=a["bytes"],
            lfs=dict(oid=a["sha256"]),
            url=a["download_url"],
        )
        for a in assets
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(acquire, entries))
    receipt.write_text(
        json.dumps(
            dict(
                files=results,
                protocol_sha256=protocol,
                manifest_sha256=sha(manifest),
                runner_sha256=sha(__file__),
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(dict(status="ACQUIRED_PINNED_SOURCES", files=5), indent=2))


if __name__ == "__main__":
    main()
