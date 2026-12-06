"""Run with python -m minimol.hub; existing frozen CLI stays unchanged."""

import argparse
import json
from pathlib import Path

from minimol.hub.core import (
    WORKSPACE,
    cache_destination,
    catalog,
    make_lock,
    write_json,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default=str(WORKSPACE/"configs/hub/sources_v25.json"))
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--domain")
    listing.add_argument("--query", default="")
    show = sub.add_parser("show")
    show.add_argument("source")
    models = sub.add_parser("models")
    models.add_argument("--registry",default=str(WORKSPACE/"configs/hub/model_series_v44.json"))
    portfolio = sub.add_parser("model-coverage")
    portfolio.add_argument("--coverage", default="configs/hub/model_coverage_v27.json")
    portfolio.add_argument("--out", required=True)
    discovery = sub.add_parser("discover-chembl")
    discovery.add_argument("--target", required=True)
    discovery.add_argument("--version", default="ChEMBL_37")
    discovery.add_argument("--minimum", type=int, default=300)
    discovery.add_argument("--max-rows", type=int, default=20000)
    discovery.add_argument("--out", required=True)
    check = sub.add_parser("check")
    check.add_argument("source")
    check.add_argument("--out", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("source")
    fetch.add_argument("--out", required=True)
    fetch.add_argument("--limit", type=int, default=1000)
    lock = sub.add_parser("lock")
    lock.add_argument("source")
    lock.add_argument("--payload")
    lock.add_argument("--out", required=True)
    recipe = sub.add_parser("recipe")
    recipe.add_argument("--lock", required=True)
    recipe.add_argument("--out", required=True)
    recipe.add_argument("--seed", type=int, default=11)
    build = sub.add_parser("build")
    build.add_argument("--lock", "--recipe", dest="lock", required=True)
    build.add_argument("--out", required=True)
    build.add_argument("--include-test", action="store_true")
    build.add_argument("--seed", type=int, default=11)
    verify = sub.add_parser("verify")
    verify.add_argument("assembly")
    profiling = sub.add_parser("profile")
    profiling.add_argument("assembly")
    profiling.add_argument("--out", required=True)
    baseline = sub.add_parser("baseline")
    baseline.add_argument("assembly")
    baseline.add_argument("--out", required=True)
    baseline.add_argument("--seed", type=int, default=11)
    baseline.add_argument("--pactivity", action="store_true")
    neural = sub.add_parser("neural")
    neural.add_argument("assembly")
    neural.add_argument("--out", required=True)
    neural.add_argument("--reference", required=True)
    neural.add_argument("--seed", type=int, default=11)
    neural.add_argument("--max-epochs", type=int, default=40)
    neural.add_argument("--seconds", type=float, default=120)
    rna_baseline = sub.add_parser("rna-baseline")
    rna_baseline.add_argument("assembly")
    rna_baseline.add_argument("--out", required=True)
    comparison = sub.add_parser("compare")
    comparison.add_argument("assembly")
    comparison.add_argument("--out", required=True)
    comparison.add_argument("--seed", type=int, default=11)
    comparison.add_argument("--pactivity", action="store_true")
    prediction = sub.add_parser("predict")
    prediction.add_argument("run")
    prediction.add_argument("--input", required=True)
    prediction.add_argument("--out", required=True)
    env = sub.add_parser("env")
    env.add_argument("assembly")
    env.add_argument("--out", required=True)
    env.add_argument("--direction", choices=["maximize", "minimize"], required=True)
    env.add_argument("--split", choices=["train", "validation"], default="train")
    env.add_argument("--pool-size", type=int, default=16)
    env.add_argument("--queries", type=int, default=4)
    env.add_argument("--tasks", type=int, default=32)
    args = parser.parse_args(argv)
    try:
        if args.command in {"baseline", "neural", "compare"}:
            from minimol.research_rights import check as check_training_rights
            check_training_rights({"assembly": args.assembly})
        if args.command == "model-coverage":
            from minimol.hub.portfolio import audit

            result = audit(WORKSPACE, args.coverage)
            write_json(cache_destination(args.out, "artifacts"), result)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["audit_status"] == "PASS" else 2
        elif args.command == "discover-chembl":
            from minimol.hub.discovery import discover

            report = discover(args.target, args.out, version=args.version,
                              minimum=args.minimum, max_rows=args.max_rows)
            result = {k:v for k,v in report.items() if k not in {"source_urls", "inspected_assay_metadata", "ranked_eligible_counts"}}
        elif args.command == "models":
            from minimol.hub.core import read_json
            from minimol.tracking import sha256_file

            registry = read_json(args.registry)
            if registry["schema"] != "minimol_model_series_v1":
                raise ValueError("unsupported model registry")
            result = []
            for model in registry["models"]:
                path = WORKSPACE/model["manifest"] if model["manifest"] else None
                stability = model.get('stability')
                evidence = WORKSPACE/stability['path'] if stability else None
                transfer = model.get('transfer')
                transfer_evidence = WORKSPACE/transfer['path'] if transfer else None
                result.append(dict(model, local_manifest_available=bool(path and path.is_file()),
                                   local_manifest_verified=bool(path and path.is_file() and sha256_file(path) == model["manifest_sha256"]),
                                   local_stability_verified=bool(evidence and evidence.is_file() and sha256_file(evidence) == stability['sha256']),
                                   local_transfer_verified=bool(transfer_evidence and transfer_evidence.is_file() and sha256_file(transfer_evidence) == transfer['sha256'])))
        elif args.command == "recipe":
            from minimol.hub.core import export_recipe

            result = export_recipe(args.lock, args.out, seed=args.seed)
        elif args.command == "build":
            from minimol.hub.core import load_lock

            source, _, _ = load_lock(args.lock)
            if source.adapter == "geo_utr":
                from minimol.hub.rna import assemble
            elif source.adapter == "tox21_panel":
                from minimol.hub.panel_recipe import assemble
            else:
                from minimol.hub.assembly import assemble

            result = assemble(args.lock, args.out, include_test=args.include_test, seed=args.seed)
        elif args.command == "profile":
            from minimol.hub.core import read_json

            if read_json(Path(args.assembly)/"manifest.json").get("schema") == "minimol_tox21_panel_v1":
                from minimol.hub.panel_recipe import profile
            else:
                from minimol.hub.profiling import profile

            result = profile(args.assembly,args.out)
        elif args.command == "verify":
            from minimol.hub.core import read_json

            if read_json(Path(args.assembly)/"manifest.json").get("schema") == "minimol_tox21_panel_v1":
                from minimol.hub.panel_data import load

                _, result = load(args.assembly)
                result = dict(status="VERIFIED", identity=result["identity"],
                              split_counts={k:v["molecules"] for k,v in result["counts"].items()},heldout_materialized=False)
            else:
                from minimol.hub.assembly import load_assembly

                _, result = load_assembly(args.assembly)
                result = dict(status="VERIFIED", identity=result["identity"], split_counts=result["split_counts"])
        elif args.command == "compare":
            from minimol.hub.assembly import load_assembly
            from minimol.hub.comparison import compare

            if load_assembly(args.assembly)[1].get("biopolymer") == "RNA":
                raise ValueError("RNA uses rna-baseline; molecular/DNA-edit comparison runtime is not supported")
            result = compare(args.assembly,args.out,seed=args.seed,pactivity=args.pactivity)
        elif args.command == "baseline":
            from minimol.hub.assembly import load_assembly

            _, manifest = load_assembly(args.assembly)
            if manifest["source"]["adapter"] == "geo_utr":
                if args.pactivity:
                    raise ValueError("RNA MRL is not a molecular concentration")
                from minimol.hub.rna import baseline as rna_train

                result = rna_train(args.assembly, args.out)
            else:
                from minimol.hub.learning import train_baseline

                result = train_baseline(args.assembly, args.out, seed=args.seed, pactivity=args.pactivity)
        elif args.command == "rna-baseline":
            from minimol.hub.rna import baseline as rna_train

            result = rna_train(args.assembly, args.out)
        elif args.command == "neural":
            from minimol.hub.neural import train

            result = train(args.assembly, args.out, reference=args.reference, seed=args.seed,
                           max_epochs=args.max_epochs, seconds=args.seconds)
        elif args.command == "env":
            from minimol.hub.assembly import load_assembly
            from minimol.hub.environments import export_environment

            if load_assembly(args.assembly)[1].get("biopolymer") == "RNA":
                raise ValueError("RNA selection environment requires a directional RNA task adapter; DNA-edit export is not supported")
            result = export_environment(args.assembly, args.out, direction=args.direction, split=args.split,
                                        pool_size=args.pool_size, queries=args.queries, tasks=args.tasks)
        elif args.command == "predict":
            from minimol.hub.core import read_json

            run = Path(args.run)
            descriptor = run / "report.json" if (run / "report.json").is_file() else run / "manifest.json"
            schema = read_json(descriptor).get("schema")
            if schema == "minimol_admet_rank_bundle_v1":
                from minimol.admet_rank_inference import predict as predict_baseline
            elif schema == "minimol_admet_rank_model_v1":
                from minimol.research_admet_rank import predict as predict_baseline
            elif schema == "minimol_admet_continuous_bundle_v1":
                from minimol.admet_continuous_inference import predict as predict_baseline
            elif schema == "minimol_admet_continuous_model_v1":
                from minimol.research_admet_continuous import predict as predict_baseline
            elif schema == "minimol_lipo_bundle_v1":
                from minimol.lipo_inference import predict as predict_baseline
            elif schema == "minimol_lipo_model_v1":
                from minimol.research_lipo import predict as predict_baseline
            elif schema == "minimol_bbb_linear_bundle_v1":
                from minimol.bbb_linear_inference import predict as predict_baseline
            elif schema == "minimol_bbb_bundle_v1":
                from minimol.bbb_inference import predict as predict_baseline
            elif schema in {"minimol_bbb_model_v1", "minimol_bbb_ensemble_v1"}:
                from minimol.research_bbb import predict as predict_baseline
            elif schema == "minimol_rna_inference_bundle_v1":
                from minimol.rna_inference import predict as predict_baseline
            elif schema == "minimol_retro_rank_model_v1":
                from minimol.research_retro_train import predict as predict_baseline
            elif schema == "minimol_retro_rank_ensemble_v1":
                from minimol.research_retro_eval import predict as predict_baseline
            elif schema == "minimol_cell_vlm_model_v1":
                from minimol.research_cell_vlm import predict as predict_baseline
            elif schema == "minimol_cell_vlm_ensemble_v1":
                from minimol.research_cell_vlm_eval import predict as predict_baseline
            elif schema == "minimol_assay_rank_model_v1":
                from minimol.research_assay_rank import predict as predict_baseline
            elif schema == "minimol_assay_rank_ensemble_v1":
                from minimol.research_assay_rank_eval import predict as predict_baseline
            elif schema == "minimol_assay_rank_linear_v1":
                from minimol.research_rank_linear import predict as predict_baseline
            elif schema == "minimol_davis_model_v1":
                from minimol.research_davis_models import predict as predict_baseline
            elif schema == "minimol_davis_ensemble_v1":
                from minimol.research_davis_ensemble import predict as predict_baseline
            elif schema == "minimol_gb1_model_v1":
                from minimol.research_gb1 import predict as predict_baseline
            elif schema == "minimol_gb1_ensemble_v1":
                from minimol.research_gb1_ensemble import predict as predict_baseline
            elif schema == "minimol_cds_reference_model_v1":
                from minimol.research_cds_reference import predict as predict_baseline
            elif schema == "minimol_cds_reference_ensemble_v1":
                from minimol.research_cds_ensemble import predict as predict_baseline
            elif schema == "minimol_recovered_own_model_v1":
                from minimol.research_model_recovery import predict as predict_baseline
            elif schema == "minimol_rna_ridge_v1":
                from minimol.hub.rna import predict as predict_baseline
            elif schema == "minimol_molecular_mlp_v1":
                from minimol.hub.neural import predict as predict_baseline
            elif schema == "minimol_neural_regression_v1":
                from minimol.research_regression import predict as predict_baseline
            elif schema == "minimol_neural_regression_seed_v2":
                from minimol.research_series import predict as predict_baseline
            elif schema == "minimol_rna_compact_ensemble_v1":
                from minimol.research_rna_compact_ensemble import predict as predict_baseline
            elif schema == "minimol_rna_pretrained_model_v1":
                from minimol.research_rna_pretrained import predict as predict_baseline
            elif schema == "minimol_rna_convergence_model_v1":
                from minimol.research_rna_convergence import predict as predict_baseline
            elif schema == "minimol_rna_grouped_model_v1":
                from minimol.research_rna_grouped import predict as predict_baseline
            elif schema == "minimol_rna_readout_model_v1":
                from minimol.research_rna_readout import predict as predict_baseline
            elif schema == "minimol_rna_masked_model_v1":
                from minimol.research_rna_masked import predict as predict_baseline
            elif schema == "minimol_rna_confirmation_model_v1":
                from minimol.research_rna_confirmation import predict as predict_baseline
            elif schema == "minimol_rna_development_model_v1":
                from minimol.research_rna_development import predict as predict_baseline
            elif schema == "minimol_rna_rank_model_v1":
                from minimol.research_rna_rank import predict as predict_baseline
            elif schema == "minimol_rna_long_recipe_model_v1":
                from minimol.research_rna_recipe import predict as predict_baseline
            elif schema == "minimol_rna_sequence_encoder_seed_v2":
                from minimol.research_rna_series import predict as predict_baseline
            elif schema == "minimol_rna_sequence_encoder_v1":
                from minimol.research_rna_encoder import predict as predict_baseline
            elif schema == "minimol_studio_multitask_v1":
                from minimol.hub.multitask import predict as predict_baseline
            elif schema == "minimol_tox21_model_v1":
                from minimol.hub.panel_model import predict as predict_baseline
            elif schema == "minimol_panel_calibration_v2":
                from minimol.hub.panel_calibration_v2 import predict as predict_baseline
            elif schema == "minimol_panel_raw_ensemble_v1":
                from minimol.hub.panel_raw_ensemble import predict as predict_baseline
            elif schema == "minimol_panel_group_calibration_v3":
                from minimol.hub.panel_group_runtime import predict as predict_baseline
            elif schema == "minimol_panel_acquisition_v1":
                raise ValueError("panel actor selects measurements: use minimol.hub.panel_acquisition act with a public observation")
            elif schema == "minimol_acquisition_policy_v1":
                raise ValueError("acquisition policy selects experiments: use minimol.hub.studio evaluate-policy with its measured bundle")
            else:
                from minimol.hub.learning import predict_baseline

            out = cache_destination(args.out, "artifacts")
            records = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
            result = predict_baseline(args.run, records)
            write_json(out, result)
        else:
            sources = catalog(args.catalog)
            if args.command == "list":
                result = [dict(id=s.id, domain=s.domain, decision=s.decision, adapter=s.adapter,
                               local_payload_available=bool(s.local_path and (WORKSPACE/s.local_path).is_file()),
                               version=s.version) for s in sources.values()
                          if (not args.domain or s.domain == args.domain)
                          and args.query.lower() in (s.id+" "+s.title+" "+(s.endpoint or "")).lower()]
            else:
                source = sources[args.source]
                if args.command == "show":
                    result = source.model_dump()
                elif args.command == "fetch":
                    if source.adapter == "chembl":
                        from minimol.hub.chembl import fetch

                        result = fetch(source, args.out, args.limit)
                        result = {k:v for k,v in result.items() if k not in {"activities", "target", "assay"}}
                    elif source.adapter == "geo_utr":
                        if source.id == "geo.sample2019_egfp_unmod_rep1":
                            from minimol.hub.core import require_usable
                            from minimol.research_rna_transfer import URL, fetch

                            require_usable(source)
                            if source.url != URL:
                                raise ValueError("reviewed replicate URL changed")
                            result = fetch(args.out)
                        else:
                            from minimol.hub.rna import fetch as fetch_rna

                            result = fetch_rna(source, args.out)
                    elif source.adapter == "tox21_panel":
                        from minimol.hub.core import require_usable
                        from minimol.hub.panel_data import fetch as fetch_panel

                        require_usable(source)
                        result = fetch_panel(args.out)
                    else:
                        from minimol.hub.core import snapshot_local

                        result = snapshot_local(source, args.out)
                elif args.command == "lock":
                    payload = args.payload or source.local_path
                    if not payload:
                        raise ValueError("supply --payload from a fetched/reviewed local snapshot")
                    result = make_lock(source, WORKSPACE/payload, args.out)
                else:
                    # Availability checks do not download source tables or change approvals.
                    import datetime
                    import urllib.request

                    out = cache_destination(args.out, "artifacts")
                    try:
                        request = urllib.request.Request(source.url, method="HEAD", headers={"User-Agent":"Minimol-DataHub/1.0"})
                        with urllib.request.urlopen(request, timeout=20) as response:
                            result = dict(status="REACHABLE", http_status=response.status, final_url=response.geturl())
                    except Exception as error:
                        result = dict(status="CHECK_FAILED_NOT_PROOF_OF_UNAVAILABILITY", error=str(error))
                    result.update(source_id=source.id, checked_utc=datetime.datetime.now(datetime.UTC).isoformat(),
                                  policy_changed=False, freshness_scope="URL availability only; no dataset revision/quality inference")
                    write_json(out, result)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, FileNotFoundError, OSError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
