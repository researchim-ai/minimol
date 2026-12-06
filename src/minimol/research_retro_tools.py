"""Visible-template-only achiral Retro tools;no reaction or private-route retrieval."""

import argparse
import collections
import json
from functools import lru_cache

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, rdChemReactions, rdFingerprintGenerator

from minimol import research_retro_verify as core
from minimol.data.retroenv import RetroTask
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file

TEMPLATE_SHA = "3c64d9caa44bed8fe02575da65d7dbf35c2046954528969f29a7def40d6f6c81"
STOCK_SHA = "fef3c876efa32c2584b171bfd95d3f8d40ec7195d379b2b782d667423d84b1c7"
CALLS = 24
OPTIONS = 16
OUTCOMES = 16
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def public_task(value):
    t = RetroTask.model_validate(value)
    if t.variant != "standard" or t.min_routes != 1 or t.constraints.forbidden_classes:
        raise ValueError("initial visible-template pilot supports standard single-route tasks only")
    core.canonical(t.target_smiles)
    return t


@lru_cache(maxsize=50000)
def fingerprint(smiles):
    mol = Chem.MolFromSmiles(core.canonical(smiles))
    a = np.zeros(2048, np.uint8)
    DataStructs.ConvertToNumpyArray(FP.GetFingerprint(mol), a)
    return a


def output_key(outcome):
    smiles = []
    for value in outcome:
        mol = Chem.Mol(value)
        for a in mol.GetAtoms():
            a.SetAtomMapNum(0)
        Chem.SanitizeMol(mol)
        for part in Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True):
            smiles.append(core.canonical(Chem.MolToSmiles(part, isomericSmiles=True)))
    if not 1 <= len(smiles) <= 8:
        raise ValueError("bounded precursor count required")
    return tuple(sorted(smiles))


class Proposer:
    """The constructor receives only visible SMARTS counts and stock,never precedents."""

    def __init__(self, templates, stock):
        self.stock = frozenset(stock)
        self.entries = []
        patterns = []
        rejected = collections.Counter()
        for smarts, count in sorted(templates.items(), key=lambda x: (-x[1], x[0])):
            if type(count) is not int or count < 5:
                continue
            if any(c in smarts for c in ["@", "/", "\\"]):
                rejected["stereo_template"] += 1
                continue
            try:
                with rdBase.BlockLogs():
                    reaction = rdChemReactions.ReactionFromSmarts(smarts)
                if reaction is None or reaction.GetNumReactantTemplates() != 1:
                    raise ValueError("one product pattern required")
                query = reaction.GetReactantTemplate(0)
                bits = np.zeros(2048, np.uint8)
                DataStructs.ConvertToNumpyArray(Chem.PatternFingerprint(query, fpSize=2048), bits)
                self.entries.append((smarts, count, reaction, query))
                patterns.append(np.packbits(bits))
            except (ValueError, RuntimeError):
                rejected["invalid_template"] += 1
        if not self.entries:
            raise ValueError("nonempty visible achiral template library required")
        self.patterns = np.stack(patterns)
        self.rejected = dict(rejected)

    @classmethod
    def load(cls, templates, source):
        templates = workspace_path(templates, "data/raw")
        source = workspace_path(source, "data/raw")
        r = read_json(templates / "report.json")
        if (
            r.get("schema") != "minimol_retro_visible_templates_v1"
            or r["sha256"] != TEMPLATE_SHA
            or sha256_file(templates / "templates-visible.json") != TEMPLATE_SHA
        ):
            raise ValueError("only pinned visible templates admitted")
        stock = source / "stocks/paroutes-archive-leaves.smi"
        if sha256_file(stock) != STOCK_SHA:
            raise ValueError("stock identity changed")
        # Do not parse/read reaction corpus or any private task file here.
        values = {
            line.split()[0]
            for line in stock.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
        p = cls(read_json(templates / "templates-visible.json"), values)
        p.pins = dict(
            templates=TEMPLATE_SHA,
            stock=STOCK_SHA,
            rdkit=rdBase.rdkitVersion,
            code=sha256_file(__file__),
        )
        return p

    @lru_cache(maxsize=20000)
    def propose(self, product, max_calls=CALLS, max_options=OPTIONS):
        if not 1 <= max_calls <= CALLS or not 1 <= max_options <= OPTIONS:
            raise ValueError("bounded fixed template calls/options required")
        product = core.canonical(product)
        mol = Chem.MolFromSmiles(product)
        if mol.GetNumHeavyAtoms() > 80:
            raise ValueError("product atom budget exceeded")
        bits = np.zeros(2048, np.uint8)
        DataStructs.ConvertToNumpyArray(Chem.PatternFingerprint(mol, fpSize=2048), bits)
        allowed = np.flatnonzero(~np.any(self.patterns & ~np.packbits(bits), axis=1))
        proposals = {}
        calls = 0
        for i in allowed:
            smarts, count, reaction, query = self.entries[int(i)]
            if not mol.HasSubstructMatch(query):
                continue
            if calls >= max_calls:
                break
            calls += 1
            try:
                with rdBase.BlockLogs():
                    outcomes = reaction.RunReactants((mol,), maxProducts=OUTCOMES)
            except (ValueError, RuntimeError):
                continue
            for outcome in outcomes:
                try:
                    with rdBase.BlockLogs():
                        reactants = output_key(outcome)
                    if product in reactants or any(
                        Chem.MolFromSmiles(s).GetNumHeavyAtoms() > 80 for s in reactants
                    ):
                        continue
                except (ValueError, RuntimeError):
                    continue
                proposals.setdefault(
                    reactants, dict(reactants=list(reactants), template_id=int(i), frequency=count)
                )
                if len(proposals) >= max_options:
                    break
            if len(proposals) >= max_options:
                break
        return dict(
            product=product,
            options=list(proposals.values()),
            template_calls=calls,
            screened_templates=len(allowed),
            retrieval="disabled:no corpus,patents,near-neighbor or private-route lookup",
        )

    def confirms(self, product, reactants, template_id):
        if type(template_id) is not int or not 0 <= template_id < len(self.entries):
            return False
        product = core.canonical(product)
        target = tuple(sorted(core.canonical(s) for s in reactants))
        reaction = self.entries[template_id][2]
        try:
            with rdBase.BlockLogs():
                outcomes = reaction.RunReactants(
                    (Chem.MolFromSmiles(product),), maxProducts=OUTCOMES
                )
            for outcome in outcomes:
                try:
                    with rdBase.BlockLogs():
                        key = output_key(outcome)
                    if key == target:
                        return True
                except (ValueError, RuntimeError):
                    continue
        except (ValueError, RuntimeError):
            return False
        return False


def state_features(proposer, task, product, options, depth=0, frontier_size=1):
    t = public_task(task)
    stock = proposer.stock - {core.canonical(s) for s in t.constraints.excluded_stock}
    if type(depth) is not int or not 0 <= depth <= t.max_depth:
        raise ValueError("valid public expansion depth required")
    product = core.canonical(product)
    target = fingerprint(product).astype(np.float32)
    context = np.zeros(16, np.float32)
    context[:5] = [
        t.max_depth / 16,
        (t.max_depth - depth) / 16,
        frontier_size / 16,
        t.min_routes / 5,
        t.max_routes / 5,
    ]
    fps = np.zeros((OPTIONS, 2048), np.float32)
    features = np.zeros((OPTIONS, 16), np.float32)
    valid = np.zeros(OPTIONS, bool)
    for i, option in enumerate(options):
        if i >= OPTIONS:
            raise ValueError("too many options")
        reactants = option["reactants"]
        mols = [Chem.MolFromSmiles(s) for s in reactants]
        fps[i] = np.maximum.reduce([fingerprint(s) for s in reactants])
        heavy = [m.GetNumHeavyAtoms() for m in mols]
        closed = [s in stock for s in reactants]
        features[i, :10] = [
            len(reactants) / 8,
            np.mean(heavy) / 80,
            max(heavy) / 80,
            sum(heavy) / 160,
            np.mean(closed),
            float(all(closed)),
            np.log1p(option["frequency"]) / 12,
            np.mean([Descriptors.MolWt(m) for m in mols]) / 1000,
            np.mean([m.GetRingInfo().NumRings() for m in mols]) / 8,
            len(set(reactants)) / 8,
        ]
        valid[i] = depth < t.max_depth and (depth + 1 < t.max_depth or all(closed))
    return target, fps, context, features, valid


def verify_route(proposer, task, steps):
    t = public_task(task)
    evidence = {}
    flat = []
    if not isinstance(steps, list) or not 1 <= len(steps) <= 128:
        return dict(solved=False, reason="bounded nonempty route required")
    for step in steps:
        if set(step) != {"product", "reactants", "template_id"} or not proposer.confirms(
            step["product"], step["reactants"], step["template_id"]
        ):
            return dict(solved=False, reason="step not revalidated by visible template")
        product = core.canonical(step["product"])
        reactants = tuple(sorted(core.canonical(s) for s in step["reactants"]))
        evidence[(product, reactants)] = {"visible_template"}
        flat.append(dict(product=product, reactants=list(reactants)))
    r = core.verify(
        t.model_dump(), dict(routes=[dict(steps=flat)]), core.Evidence(proposer.stock, evidence)
    )
    return dict(
        solved=r["solved"],
        reasons=r["reasons"],
        routes=r.get("routes", []),
        reference_answers_used=False,
        scope="achiral visible-template closed-route computational subset,not official upstream score or lab feasibility",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = read_json(a.config)
    tool = Proposer.load(cfg["templates"], cfg["source"])
    task = public_task(cfg["task"])
    result = tool.propose(task.target_smiles)
    write_json(cache_destination(a.out, "artifacts"), result)
    print(json.dumps(dict(options=len(result["options"]), calls=result["template_calls"])))


if __name__ == "__main__":
    main()
