"""Build the explicit data-path index from recorded source metadata; no label decoding."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text())


def build():
    sources = read("configs/hub/sources_v25.json")["sources"]
    rows = []
    for s in sources:
        row = dict(
            id=s["id"],
            title=s["title"],
            domain=s["domain"],
            version=s["version"],
            source_url=s["url"],
            citation=s["citation"],
            terms=dict(
                license=s["license"], recorded_status=s["decision"], evidence=s["license_evidence"]
            ),
            assets=[],
        )

        def add(path, role, url=None, digest=None):
            if any(a["path"] == path for a in row["assets"]):
                return
            p = ROOT / path
            asset = dict(key=f"file{len(row['assets']) + 1}", path=path, role=role)
            if p.is_file():
                h = hashlib.sha256()
                with p.open("rb") as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(block)
                asset.update(sha256=h.hexdigest(), bytes=p.stat().st_size)
                if digest and digest != asset["sha256"]:
                    raise ValueError("recorded source digest differs")
            elif digest:
                asset["sha256"] = digest
            if url:
                asset["download_url"] = url
            row["assets"].append(asset)

        local = s.get("local_path")
        if local:
            metadata = Path(local).name in {
                "report.json",
                "source.json",
                "15094979.json",
                "5970538.json",
            }
            add(local, "metadata" if metadata else "data")
        if s["id"].startswith("tdc."):
            endpoint = s["endpoint"]
            for name in ["train.csv", "validation.csv", "test_inputs.csv", "test_reference.csv"]:
                add(
                    f"artifacts/admet_canonical_v1/prepare_agent_run/data/{endpoint}/{name}",
                    name[:-4],
                )
        if s["id"] == "rna.castillohair2024":
            for name in ["Fig_S13.csv", "Fig_S14.csv"]:
                add("data/raw/rna_castillo2024_v1/" + name, "raw")
            for name in [
                "train_inputs.parquet",
                "train_labels.parquet",
                "validation_inputs.parquet",
                "validation_labels.parquet",
                "future_test_inputs.parquet",
            ]:
                add("artifacts/rna_castillo_training_v1/prepare_agent_run/data/" + name, name[:-8])
        if s["id"] == "proteingym.gb1_wu2016":
            report = read("data/raw/gb1_proteingym_v1/report.json")
            add(
                "data/raw/gb1_proteingym_v1/source_shard.parquet",
                "raw_mixed_assay_shard",
                report["source_url"],
                report["source_sha256"],
            )
        if s["id"].startswith("refseq.cds_"):
            add(local.replace(".fna.gz", ".gff.gz"), "annotation")
        if s["id"] == "davis.bind_precision_pilot":
            for name in [
                "ligands_iso.txt",
                "proteins.txt",
                "drug-target_interaction_affinities_Kd__Davis_et_al.2011v1.txt",
            ]:
                add("data/raw/davis_pilot_v1/" + name, "raw")
        if s["id"] == "b3db.author_v1":
            report = read(local)
            for name, info in report["files"].items():
                if name.endswith(".tsv"):
                    add(
                        "data/raw/b3db_release_v1/" + name,
                        "raw",
                        "https://raw.githubusercontent.com/theochem/B3DB/"
                        + report["config"]["revision"]
                        + "/"
                        + name,
                        info["sha256"],
                    )
        if s["id"] == "bigsolv22.metadata":
            report = read(local)
            for info in report["files"]:
                add("data/raw/bigsolv22_v1/" + info["file"], "raw", info["url"], info["sha256"])
        if s["id"] == "mixturesoldb.metadata":
            report = read(local)
            add("data/raw/mixturesol_v1/" + report["file"], "raw", report["url"], report["sha256"])
        if s["id"] == "medmnist.blood28":
            report = read("data/raw/bloodmnist_v1/report.json")
            row["assets"][0].update(download_url=report["url"])
            assert row["assets"][0]["sha256"] == report["sha256"]
        if s["id"] == "retroenv.corpus_train_witness_v2":
            report = read(local)
            for name, info in report["files"].items():
                add("data/raw/retroenv_runtime_v2/" + name, "raw", info["url"], info["sha256"])
        # Direct GEO files already have exact upstream file URLs and local hashes.
        if s["url"].startswith("https://ftp.ncbi.nlm.nih.gov/") and local:
            row["assets"][0]["download_url"] = s["url"]
        rows.append(row)
    result = dict(
        schema="minimol_data_access_v1", source_catalog="configs/hub/sources_v25.json", sources=rows
    )
    (ROOT / "configs/data/access_v1.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print("Indexed sources:", len(build()["sources"]))
