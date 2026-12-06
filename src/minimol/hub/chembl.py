"""Bounded release-checked ChEMBL API snapshots of one assay and one endpoint."""

import json
import urllib.parse
import urllib.request

from minimol.hub.core import cache_destination, require_usable, write_json
from minimol.tracking import sha256_file

BASE = "https://www.ebi.ac.uk/chembl/api/data/"


def get_json(resource, params=None):
    url = BASE + resource
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "Minimol-DataHub/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=45) as response:
        if not response.geturl().startswith(BASE):
            raise ValueError("unexpected API redirect")
        raw = response.read(25_000_001)
        if len(raw) > 25_000_000:
            raise ValueError("API response exceeds bounded snapshot size")
        return json.loads(raw), url


def fetch(source, out, limit=1000):
    require_usable(source)
    if source.adapter != "chembl" or not 20 <= limit <= 5000:
        raise ValueError("one reviewed ChEMBL assay, limit20..5000 required")
    out = cache_destination(out, "data/raw")
    before, _ = get_json("status.json")
    if before["chembl_db_version"] != source.version:
        raise ValueError("API release differs from source version; review a new catalog entry")
    target, target_url = get_json(f"target/{source.target_id}.json")
    assay, assay_url = get_json(f"assay/{source.assay_id}.json")
    if assay["target_chembl_id"] != source.target_id or assay["assay_type"] != "B":
        raise ValueError("assay/target binding contract mismatch")
    if target["target_type"] != "SINGLE PROTEIN":
        raise ValueError("first binding adapter supports single-protein targets only")
    activities, urls = [], [target_url, assay_url]
    total = None
    while len(activities) < limit:
        page, url = get_json("activity.json", dict(
            assay_chembl_id=source.assay_id, target_chembl_id=source.target_id,
            standard_type=source.endpoint, standard_units="nM", standard_relation="=",
            assay_type="B", order_by="activity_id", offset=len(activities), limit=min(1000, limit-len(activities)),
        ))
        urls.append(url)
        total = page["page_meta"]["total_count"]
        rows = page["activities"]
        activities.extend(rows)
        if not rows or len(activities) >= total:
            break
    after, _ = get_json("status.json")
    if after["chembl_db_version"] != before["chembl_db_version"]:
        raise ValueError("release changed during snapshot")
    # ChEMBL target metadata identifies the protein. Sequence is kept optional;
    # never replace a missing sequence with invented residues or a dummy protein.
    result = dict(schema="minimol_chembl_snapshot_v1", source_id=source.id,
                  release=source.version, source_urls=urls, target=target, assay=assay,
                  activities=activities, upstream_count=total, truncated=len(activities) < total,
                  license=source.license, license_evidence=source.license_evidence,
                  target_sequence=None, scope="measured ligand activity at one known target; no novel-target generalization claim")
    out.mkdir(parents=True)
    write_json(out / "snapshot.json", result)
    write_json(out / "provenance.json", dict(
        source=source.model_dump(), snapshot_sha256=sha256_file(out / "snapshot.json"),
        release_before=before, release_after=after, source_urls=urls,
    ))
    return result
