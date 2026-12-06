"""Conservative achiral exact-corpus route verifier;no reference-route matching."""

import argparse
import collections
import gzip
import json
from functools import lru_cache

from rdkit import Chem

from minimol.data.retroenv import RetroTask
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


@lru_cache(maxsize=200000)
def canonical(smiles):
    if (
        not isinstance(smiles, str)
        or not smiles
        or len(smiles) > 10000
        or any(c in smiles for c in ["@", "/", "\\"])
    ):
        raise ValueError("achiral explicit single-molecule SMILES required;stereo unsupported")
    mol = Chem.MolFromSmiles(smiles)
    if (
        mol is None
        or len(Chem.GetMolFrags(mol)) != 1
        or any(a.GetAtomMapNum() for a in mol.GetAtoms())
    ):
        raise ValueError("valid unmapped single molecule required")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


class Evidence:
    """Trusted evidence is private to the verifier,not a planner/tool option list."""

    def __init__(self, stock, corpus):
        self.stock = frozenset(stock)
        self.corpus = corpus

    @classmethod
    def load(cls, source):
        root = workspace_path(source, "data/raw")
        r = read_json(root / "report.json")
        expected = {
            "library/reactions.jsonl.gz",
            "stocks/paroutes-archive-leaves.smi",
            "tasks-private/train.jsonl",
        }
        if (
            r.get("schema") != "minimol_retro_runtime_source_v2"
            or set(r["files"]) != expected
            or r["private_evaluation_acquired"]
        ):
            raise ValueError("reviewed corpus/stock/TRAIN-only source required")
        for name, pin in r["files"].items():
            if sha256_file(root / name) != pin["sha256"]:
                raise ValueError("retro source identity changed")
        # Stock/corpus already contain source canonical keys;canonicalize incoming submissions.
        stock = {
            line.split()[0]
            for line in (root / "stocks/paroutes-archive-leaves.smi").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
        corpus = collections.defaultdict(set)
        n = 0
        visible = 0
        with gzip.open(root / "library/reactions.jsonl.gz", "rt") as handle:
            for line in handle:
                row = json.loads(line)
                n += 1
                visible += int(row["visible"])
                key = (row["product"], tuple(sorted(row["reactants"])))
                corpus[key].add(row["reaction_class"])
        evidence = cls(stock, dict(corpus))
        evidence.metadata = dict(
            reactions=n,
            visible_reactions=visible,
            stock=len(stock),
            source_report_sha256=sha256_file(root / "report.json"),
        )
        return evidence


def route(task, submission, evidence):
    if (
        not isinstance(submission, dict)
        or set(submission) != {"steps"}
        or not isinstance(submission["steps"], list)
        or not 1 <= len(submission["steps"]) <= 128
    ):
        return dict(valid=False, reasons=["nonempty bounded steps-only route required"])
    errors = []
    by_product = {}
    signature = []
    try:
        target = canonical(task.target_smiles)
        excluded = {canonical(s) for s in task.constraints.excluded_stock}
        effective = evidence.stock - excluded
        forbidden = set(task.constraints.forbidden_classes)
        for step in submission["steps"]:
            if (
                not isinstance(step, dict)
                or set(step) != {"product", "reactants"}
                or not isinstance(step["reactants"], list)
                or not 1 <= len(step["reactants"]) <= 16
            ):
                raise ValueError("each step requires product and explicit1..16reactants only")
            product = canonical(step["product"])
            reactants = tuple(sorted(canonical(s) for s in step["reactants"]))
            if product in by_product:
                raise ValueError("duplicate/alternative expansions for one product")
            by_product[product] = reactants
            key = (product, reactants)
            signature.append(key)
            classes = evidence.corpus.get(key)
            if not classes:
                errors.append("step unsupported by exact corpus;templates not implemented")
            elif classes & forbidden:
                errors.append("forbidden/ambiguous corpus reaction class")
        if target not in by_product:
            errors.append("route does not expand the exact task target")
        visited = set()
        leaves = set()

        memo = {}

        def walk(product, ancestors):
            if product in ancestors:
                raise ValueError("cyclic route")
            if product in memo:
                return memo[product]
            if product not in by_product:
                leaves.add(product)
                if product not in effective:
                    errors.append("unclosed or excluded stock leaf")
                return 0
            visited.add(product)
            depth = 1 + max(walk(s, ancestors | {product}) for s in by_product[product])
            if depth > task.max_depth:
                raise ValueError("maximum reaction depth exceeded")
            memo[product] = depth
            return depth

        depth = walk(target, set())
        if visited != set(by_product):
            errors.append("unreachable extra steps")
        if not leaves:
            errors.append("route has no stock leaves")
        return dict(
            valid=not errors,
            reasons=sorted(set(errors)),
            reaction_depth=depth,
            steps=len(by_product),
            leaves=len(leaves),
            signature=sorted((p, list(r)) for p, r in signature),
            first_cut=list(by_product.get(target, ())),
        )
    except (ValueError, TypeError, KeyError, RecursionError) as error:
        return dict(valid=False, reasons=[str(error)])


def verify(public_task, submission, evidence):
    task = RetroTask.model_validate(public_task)
    if (
        not isinstance(submission, dict)
        or set(submission) != {"routes"}
        or not isinstance(submission["routes"], list)
    ):
        return dict(
            solved=False,
            reasons=["routes-only submission object required"],
            reference_answers_used=False,
        )
    if not task.min_routes <= len(submission["routes"]) <= min(task.max_routes, 100):
        return dict(
            solved=False, reasons=["route count constraints violated"], reference_answers_used=False
        )
    routes = [route(task, r, evidence) for r in submission["routes"]]
    signatures = [json.dumps(r["signature"], sort_keys=True) for r in routes if r["valid"]]
    reasons = []
    if len(set(signatures)) != len(signatures):
        reasons.append("duplicate route")
    if (
        task.variant == "diversity"
        and len({tuple(r.get("first_cut", [])) for r in routes if r["valid"]}) < task.min_routes
    ):
        reasons.append("insufficient distinct first cuts")
    solved = all(r["valid"] for r in routes) and not reasons
    # Do not expose private evidence,stock leaf identities,or internal corpus reaction metadata.
    visible = [{k: v for k, v in r.items() if k not in ["signature", "first_cut"]} for r in routes]
    return dict(
        schema="minimol_retro_corpus_verdict_v1",
        solved=solved,
        reasons=reasons,
        routes=visible,
        reference_answers_used=False,
        scope="strict achiral exact-corpus subset verifier;not upstream full verifier,search score or lab synthesis feasibility",
    )


def audit_train(source, public_source, out, *, limit=32):
    if type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("bounded TRAIN-only witness audit required")
    source = workspace_path(source, "data/raw")
    public_source = workspace_path(public_source, "data/raw")
    # Only public TRAIN and explicitly allowed private TRAIN are parsed.
    publics = {}
    for line in (public_source / "tasks-public/train.jsonl").read_text().splitlines():
        t = RetroTask.model_validate_json(line)
        publics[t.task_id] = t.model_dump()
    evidence = Evidence.load(source)
    results = []
    skipped = collections.Counter()
    processed = 0
    with (source / "tasks-private/train.jsonl").open() as handle:
        for line in handle:
            private = json.loads(line)
            if private["split"] != "train":
                raise ValueError("private evaluation row rejected")
            public = {
                k: v for k, v in private.items() if k not in ["reference_routes", "difficulty"]
            }
            if public != publics.get(private["task_id"]):
                raise ValueError("private/public TRAIN task identity mismatch")
            if public["min_routes"] != 1:
                skipped["multiple_route_constraints"] += 1
                continue
            # Audit fixed source order;exclude stereo contexts rather than silently dropping stereochemistry.
            reference = private["reference_routes"][0]
            steps = [{k: s[k] for k in ["product", "reactants"]} for s in reference["steps"]]
            try:
                canonical(public["target_smiles"])
                for s in steps:
                    canonical(s["product"])
                    for smiles in s["reactants"]:
                        canonical(smiles)
            except ValueError:
                skipped["unsupported_stereo_or_structure"] += 1
                continue
            verdict = verify(public, dict(routes=[dict(steps=steps)]), evidence)
            processed += 1
            # Mutation control:make a reachable leaf unavailable;must reject a stock-closure false claim.
            products = {canonical(s["product"]) for s in steps}
            leaves = {canonical(s) for step in steps for s in step["reactants"]} - products
            if verdict["solved"] and leaves:
                altered = dict(
                    public,
                    constraints=dict(
                        public["constraints"],
                        excluded_stock=sorted(
                            set(public["constraints"]["excluded_stock"]) | {sorted(leaves)[0]}
                        ),
                    ),
                )
                if verify(altered, dict(routes=[dict(steps=steps)]), evidence)["solved"]:
                    raise ValueError("excluded stock false-positive")
            results.append(
                dict(
                    task_id=private["task_id"],
                    witness_verified=verdict["solved"],
                    reasons=verdict["reasons"],
                    route_reasons=[r["reasons"] for r in verdict["routes"]],
                )
            )
            if processed >= limit:
                break
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    r = dict(
        schema="minimol_retro_corpus_train_acceptance_v1",
        status="COMPLETED_SUBSET_VERIFIER_AUDIT",
        processed=processed,
        verified=sum(r["witness_verified"] for r in results),
        skipped=dict(skipped),
        tasks=results,
        evidence=evidence.metadata,
        private_evaluation_read=False,
        train_witnesses_read=True,
        search_run=False,
        training_ready=False,
        code_sha256=sha256_file(__file__),
        rights="LOCAL_USE",
        publication=False,
        scope="TRAIN-witness implementation acceptance only;not heldout solved rate or new trained RetroRank",
    )
    write_json(out / "report.json", r)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("audit-train")
    q.add_argument("source")
    q.add_argument("--public-source", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--limit", type=int, default=32)
    q = sub.add_parser("verify")
    q.add_argument("source")
    q.add_argument("--task", required=True)
    q.add_argument("--submission", required=True)
    q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.command == "audit-train":
        r = audit_train(a.source, a.public_source, a.out, limit=a.limit)
    else:
        r = verify(
            read_json(workspace_path(a.task, "artifacts")),
            read_json(workspace_path(a.submission, "artifacts")),
            Evidence.load(a.source),
        )
        write_json(cache_destination(a.out, "artifacts"), r)
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
