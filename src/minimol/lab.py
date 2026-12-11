"""Bring a CSV, compare fixed CPU models, save portable predictions and a run journal."""

import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from minimol import lab_runtime as runtime


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def environment(c):
    names = ["numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"]
    if c["input"]["mode"] == "molecule":
        names.append("rdkit")
    return dict(
        python=platform.python_version(),
        **{name: importlib.metadata.version(name) for name in names},
    )


def contract(args):
    names = args.features or []
    excluded = {args.target, args.group, args.split}
    if len(set(names)) != len(names) or set(names) & excluded or args.smiles in excluded - {None}:
        raise ValueError("input columns must be distinct from target, group and split columns")
    if args.group and args.group == args.split:
        raise ValueError("group and split columns must differ")
    if args.target in {args.group, args.split}:
        raise ValueError("target must differ from group and split columns")
    metric = args.metric or ("average_precision" if args.task == "binary" else "mae")
    if metric not in (
        {"auroc", "average_precision", "brier"} if args.task == "binary" else {"mae", "rmse"}
    ):
        raise ValueError("primary metric incompatible with task")
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return dict(
        task=args.task,
        target=args.target,
        units=args.units,
        endpoint=args.endpoint or args.target,
        input=dict(mode="molecule", smiles=args.smiles)
        if args.smiles
        else dict(mode="numeric", features=names),
        group_column=args.group,
        split_column=args.split,
        primary_metric=metric,
        direction="maximize" if metric in {"auroc", "average_precision"} else "minimize",
        split_seed=11,
        model_seed=args.seed,
        validation_fraction=0.2,
    )


def split_rows(frame, identities, scaffolds, c):
    # Union identity, scaffold and user groups so none can cross a partition.
    parent = list(range(len(frame)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dimensions = [identities, scaffolds]
    if c["group_column"]:
        values = frame[c["group_column"]].astype(str).tolist()
        if any(not v.strip() for v in values):
            raise ValueError("group IDs must be nonempty")
        dimensions.append(values)
    for dimension in dimensions:
        seen = {}
        for i, value in enumerate(dimension):
            if value in seen:
                a, b = find(i), find(seen[value])
                parent[max(a, b)] = min(a, b)
            else:
                seen[value] = i
    groups = np.array([find(i) for i in range(len(frame))])
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError("at least two independent groups are required")
    if c["split_column"]:
        roles = frame[c["split_column"]].astype(str).to_numpy()
        if set(roles) != {"train", "validation"}:
            raise ValueError("split column must contain exactly train and validation; no test rows")
        for group in unique:
            if len(set(roles[groups == group])) != 1:
                raise ValueError("identity/scaffold/user group leakage across explicit splits")
    else:
        # Label-independent group hashing, fixed split seed. No retry until metrics improve.
        import hashlib

        def group_key(g):
            members = sorted(set(identities[i] for i in np.flatnonzero(groups == g)))
            return hashlib.sha256(json.dumps([c["split_seed"], members]).encode()).hexdigest()

        ordered = sorted(unique, key=group_key)
        validation = set(ordered[: max(1, int(np.ceil(0.2 * len(ordered))))])
        roles = np.array(["validation" if g in validation else "train" for g in groups])
    if any(np.sum(roles == role) < 2 for role in ["train", "validation"]):
        raise ValueError(
            "each split needs at least two rows; provide more groups or an explicit split"
        )
    return roles, groups


def prepare(csv_path, c):
    frame, digest = runtime.read_csv(csv_path)
    x, identities, scaffolds = runtime.features(frame, c["input"])
    y = pd.to_numeric(frame[c["target"]], errors="raise").to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError("target values must be finite; no silent row dropping")
    roles, groups = split_rows(frame, identities, scaffolds, c)
    if c["task"] == "binary":
        if set(np.unique(y)) != {0.0, 1.0} or any(
            len(np.unique(y[roles == role])) != 2 for role in ["train", "validation"]
        ):
            raise ValueError(
                "binary labels must be 0/1 with both classes in train and validation; provide an explicit split if needed"
            )
        observed = {}
        for identity, value in zip(identities, y, strict=True):
            if identity in observed and observed[identity] != value:
                raise ValueError("contradictory binary labels for an identical input")
            observed[identity] = value
    audit = dict(
        source_sha256=digest,
        rows=len(frame),
        features=x.shape[1],
        splits={
            role: dict(rows=int(sum(roles == role)), groups=len(set(groups[roles == role])))
            for role in ["train", "validation"]
        },
        split_policy="connected identity/scaffold/user groups; explicit split or fixed label-independent hash",
        dropped_rows=0,
        low_validation_power=len(set(groups[roles == "validation"])) < 20,
        evaluation_scope="development selection only; no independent test or release claim",
    )
    return x, y, roles, groups, audit


def metrics(y, p, binary):
    if binary:
        return dict(
            auroc=float(roc_auc_score(y, p)),
            average_precision=float(average_precision_score(y, p)),
            brier=float(brier_score_loss(y, p)),
        )
    return dict(mae=float(mean_absolute_error(y, p)), rmse=float(np.sqrt(np.mean((y - p) ** 2))))


@threadpool_limits.wrap(limits=2)
def train(csv_path, out, c, *, reproduced_from=None):
    x, y, roles, groups, audit = prepare(csv_path, c)
    root = Path(out)
    if root.resolve().is_relative_to(Path(csv_path).resolve()):
        raise ValueError("output must differ from source CSV")
    root.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = root / "status.json"
    write(status, dict(status="RUNNING"))
    try:
        mask = roles == "train"
        tx, vx, ty, vy = x[mask], x[~mask], y[mask], y[~mask]
        mean, scale = tx.mean(0), tx.std(0)
        scale[scale < 1e-8] = 1.0
        normalized = (tx - mean) / scale
        binary = c["task"] == "binary"
        linear = (
            LogisticRegression(
                C=1.0, solver="liblinear", max_iter=2000, random_state=c["model_seed"]
            )
            if binary
            else Ridge(alpha=1.0)
        )
        forest_cls = ExtraTreesClassifier if binary else ExtraTreesRegressor
        forest = forest_cls(
            n_estimators=64,
            min_samples_leaf=2,
            max_depth=16,
            max_features="sqrt",
            n_jobs=2,
            random_state=c["model_seed"],
        )
        linear.fit(normalized, ty)
        forest.fit(normalized, ty)
        models = {
            "constant": dict(constant=np.array(ty.mean() if binary else np.median(ty))),
            "linear": dict(
                coefficient=linear.coef_.reshape(-1),
                intercept=np.array(linear.intercept_).reshape(()),
            ),
            "extra_trees": runtime.forest_arrays(forest, binary),
        }
        validation = pd.DataFrame(dict(row_id=np.flatnonzero(~mask), target=vy))
        result = {}
        for kind, a in models.items():
            a.update(mean=mean, scale=scale)
            folder = root / kind
            folder.mkdir()
            np.savez_compressed(folder / "model.npz", **a)
            m = dict(
                schema="minimol_csv_lab_model_v1",
                kind=kind,
                task=c["task"],
                input=c["input"],
                units=c["units"],
                endpoint=c["endpoint"],
                feature_count=x.shape[1],
                arrays_sha256=runtime.sha(folder / "model.npz"),
                runtime_sha256=runtime.sha(runtime.__file__),
                feature_recipe="numeric_columns_or_MorganR2_1024_chiral_plus8descriptors_v1",
                normalization_fit_split="train",
            )
            write(folder / "model.json", m)
            # Reload actual saved arrays and compare to the fitted implementation.
            loaded, arrays = runtime.load_bundle(folder)
            p = runtime.numeric_predict(arrays, vx, kind, binary)
            if kind != "constant":
                estimator = linear if kind == "linear" else forest
                expected = (
                    estimator.predict_proba((vx - mean) / scale)[:, 1]
                    if binary
                    else estimator.predict((vx - mean) / scale)
                )
                error = float(np.max(np.abs(p - expected)))
                if error > 1e-10:
                    raise ValueError("numeric export prediction parity failed")
            else:
                error = 0.0
            validation[kind] = p
            result[kind] = dict(
                metrics=metrics(vy, p, binary),
                export_max_absolute_error=error,
                learned_parameters=int(a["coefficient"].size + 1) if kind == "linear" else None,
                forest_nodes=int(len(a["left"])) if kind == "extra_trees" else None,
            )
        reverse = c["direction"] == "maximize"
        selected = sorted(
            models, key=lambda k: (-1 if reverse else 1) * result[k]["metrics"][c["primary_metric"]]
        )[0]
        write(
            root / "split.json",
            dict(row_ids=list(range(len(x))), group_ids=groups.tolist(), roles=roles.tolist()),
        )
        validation.to_csv(root / "validation_predictions.csv", index=False)
        report = dict(
            schema="minimol_csv_lab_run_v1",
            status="COMPLETED_DEVELOPMENT_COMPARISON",
            contract=c,
            audit=audit,
            split_identity=runtime.sha(root / "split.json"),
            models=result,
            selected_model=selected,
            selection="validation primary only; ties constant then linear then extra_trees; no test evaluation",
            recipe=dict(extra_trees=forest.get_params(), linear=linear.get_params()),
            device="cpu",
            cpu_threads=2,
            source_path=str(Path(csv_path).resolve()),
            test_labels_read=False,
            automatic_publication=False,
            source_code_sha256=runtime.sha(__file__),
            environment=environment(c),
            reproduced_from_report_sha256=reproduced_from,
            elapsed_seconds=time.perf_counter() - start,
        )
        # Estimator params here are fixed JSON-compatible scalars, no estimator or raw data objects.
        write(root / "report.json", report)
        status.unlink()
        write(status, dict(status="COMPLETED_DEVELOPMENT_COMPARISON"))
        write(
            root / "manifest.json",
            dict(
                schema="minimol_csv_lab_run_integrity_v1",
                files={
                    str(p.relative_to(root)): runtime.sha(p) for p in root.rglob("*") if p.is_file()
                },
            ),
        )
        return report
    except Exception as error:
        status.unlink(missing_ok=True)
        write(status, dict(status="FAILED", error_type=type(error).__name__))
        raise


def read_run(run):
    root = Path(run).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != "minimol_csv_lab_run_integrity_v1":
        raise ValueError("completed CSV lab run required")
    expected = {"report.json", "status.json", "split.json", "validation_predictions.csv"}
    expected.update(
        f"{kind}/{name}"
        for kind in ["constant", "linear", "extra_trees"]
        for name in ["model.json", "model.npz"]
    )
    if set(manifest["files"]) != expected:
        raise ValueError("complete checksummed run payload required")
    for name, digest in manifest["files"].items():
        relative = Path(name)
        p = root / relative
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not p.resolve().is_relative_to(root)
            or p.is_symlink()
            or runtime.sha(p) != digest
        ):
            raise ValueError("run integrity mismatch")
    r = json.loads((root / "report.json").read_text())
    if r["status"] != "COMPLETED_DEVELOPMENT_COMPARISON" or r["selected_model"] not in {
        "constant",
        "linear",
        "extra_trees",
    }:
        raise ValueError("invalid completed run")
    return root, r


def compare(first, second):
    _, a = read_run(first)
    _, b = read_run(second)
    reasons = []
    for key in ["task", "target", "units", "endpoint", "input", "primary_metric"]:
        if a["contract"][key] != b["contract"][key]:
            reasons.append("contract." + key)
    if a["audit"]["source_sha256"] != b["audit"]["source_sha256"]:
        reasons.append("source_bytes")
    if a["split_identity"] != b["split_identity"]:
        reasons.append("split_assignments")
    return dict(
        comparable=not reasons,
        differences=reasons,
        scope="development only",
        runs=[
            dict(
                run=str(Path(p).resolve()),
                selected_model=r["selected_model"],
                primary=r["contract"]["primary_metric"],
                value=r["models"][r["selected_model"]]["metrics"][r["contract"]["primary_metric"]],
            )
            for p, r in [(first, a), (second, b)]
        ],
    )


def reproduce(run, csv_path, out):
    root, report = read_run(run)
    if report["source_code_sha256"] != runtime.sha(__file__) or report[
        "environment"
    ] != environment(report["contract"]):
        raise ValueError(
            "exact training code and recorded dependency versions required for reproduction"
        )
    source = csv_path or report["source_path"]
    if runtime.sha(source) != report["audit"]["source_sha256"]:
        raise ValueError("reproduction CSV differs from recorded source bytes")
    return train(source, out, report["contract"], reproduced_from=runtime.sha(root / "report.json"))


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "megascale":
        from minimol.megascale_cli import main as megascale_main

        return megascale_main(argv[1:])
    if argv and argv[0] == "stability":
        from minimol.stability_runtime import main as stability_main

        return stability_main(argv[1:])
    if argv and argv[0] == "fluoro-external":
        from minimol.fluoro_external import main as external_main

        return external_main(argv[1:])
    if argv and argv[0] == "fluoro":
        from minimol.fluoro_cli import main as fluoro_main

        return fluoro_main(argv[1:])
    if argv and argv[0] == "series":
        from minimol.own_series_v2 import main as series_main

        return series_main(argv[1:])
    if argv and argv[0] == "alpha":
        from minimol.lab_alpha import main as alpha_main

        return alpha_main(argv[1:])
    if argv and argv[0] == "carbon":
        from minimol.carbon_lab import main as carbon_main

        return carbon_main(argv[1:])
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Own models: minimol-lab series --help; stability --help; megascale --help; studies: alpha --help; DNA tools: carbon --help",
    )
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["inspect", "train"]:
        command = sub.add_parser(name)
        command.add_argument("csv")
        command.add_argument("--target", required=True)
        command.add_argument("--task", choices=["binary", "regression"], required=True)
        inputs = command.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--smiles")
        inputs.add_argument("--features", nargs="+")
        command.add_argument("--group")
        command.add_argument("--split")
        command.add_argument("--metric")
        command.add_argument("--units", default="as_provided")
        command.add_argument("--endpoint")
        command.add_argument("--seed", type=int, default=11)
        if name == "train":
            command.add_argument("--out", required=True)
    inference = sub.add_parser("predict")
    inference.add_argument("run")
    inference.add_argument("--csv", required=True)
    inference.add_argument("--out", required=True)
    journal = sub.add_parser("runs")
    journal.add_argument("--root", default="artifacts/lab")
    comparison = sub.add_parser("compare")
    comparison.add_argument("first")
    comparison.add_argument("second")
    replay = sub.add_parser("reproduce")
    replay.add_argument("run")
    replay.add_argument("--csv", help="relocated copy of the exact original CSV")
    replay.add_argument("--out", required=True)
    args = p.parse_args(argv)
    try:
        if args.command in {"inspect", "train"}:
            c = contract(args)
            result = (
                prepare(args.csv, c)[-1]
                if args.command == "inspect"
                else train(args.csv, args.out, c)
            )
        elif args.command == "predict":
            root, report = read_run(args.run)
            frame, digest = runtime.read_csv(args.csv)
            result = dict(
                source_sha256=digest,
                selected_model=report["selected_model"],
                units=report["contract"]["units"],
                predictions=runtime.predict(root / report["selected_model"], frame).tolist(),
            )
            write(args.out, result)
        elif args.command == "compare":
            result = compare(args.first, args.second)
        elif args.command == "reproduce":
            result = reproduce(args.run, args.csv, args.out)
        else:
            result = []
            for path in sorted(Path(args.root).glob("*/status.json")):
                entry = dict(run=str(path.parent), **json.loads(path.read_text()))
                if (path.parent / "manifest.json").exists():
                    try:
                        _, report = read_run(path.parent)
                        entry.update(
                            selected_model=report["selected_model"],
                            primary_metric=report["contract"]["primary_metric"],
                            metrics=report["models"][report["selected_model"]]["metrics"],
                        )
                    except (OSError, ValueError, KeyError):
                        entry["status"] = "INTEGRITY_FAILED"
                elif entry["status"] == "COMPLETED_DEVELOPMENT_COMPARISON":
                    entry["status"] = "INCOMPLETE_NO_MANIFEST"
                result.append(entry)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 1 if args.command == "compare" and not result["comparable"] else 0
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
