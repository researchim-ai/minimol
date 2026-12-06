"""Compact endpoint-specific CYP classifier primitives;no training/data-cache imports."""

import numpy as np
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from torch import nn

ENDPOINTS = [
    "cyp2c9_substrate_carbonmangels",
    "cyp2c9_veith",
    "cyp2d6_substrate_carbonmangels",
    "cyp2d6_veith",
    "cyp3a4_substrate_carbonmangels",
    "cyp3a4_veith",
]
SEEDS = [11, 29, 47]


def features(smiles):
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    x = np.zeros((len(smiles), 2056), np.float32)
    valid = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        if not isinstance(s, str) or not 1 <= len(s) <= 8192:
            continue
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        DataStructs.ConvertToNumpyArray(fp.GetFingerprint(mol), x[i, :2048])
        x[i, 2048:] = [
            Descriptors.MolWt(mol),
            Crippen.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol),
            Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol),
            Lipinski.NumRotatableBonds(mol),
            rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcFractionCSP3(mol),
        ]
        valid[i] = np.isfinite(x[i]).all()
        if not valid[i]:
            x[i] = 0
    return x, valid


def normalization(x, y):
    return dict(
        descriptor_mean=x[:, 2048:].mean(0).tolist(),
        descriptor_scale=np.maximum(x[:, 2048:].std(0), 1e-6).tolist(),
        train_positive_prior=float(np.mean(y)),
        fit_split="train",
    )


def normalize(x, state):
    result = x.copy()
    result[:, 2048:] = (
        result[:, 2048:] - np.array(state["descriptor_mean"], np.float32)
    ) / np.array(state["descriptor_scale"], np.float32)
    return result


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(2056, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.2))
        self.branch = nn.Sequential(
            nn.Linear(96, 48), nn.SiLU(), nn.Dropout(0.2), nn.Linear(48, 96)
        )
        self.gate = nn.Parameter(torch.zeros(96))
        self.head = nn.Linear(96, 1)

    def forward(self, x):
        z = self.stem(x)
        return self.head(z + torch.sigmoid(self.gate) * self.branch(z)).squeeze(-1)


def probabilities(net, x, state, valid=None, batch=1024, device="cpu"):
    net.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            values.extend(
                net(torch.as_tensor(x[start : start + batch], device=device))
                .sigmoid()
                .cpu()
                .numpy()
                .astype(float)
            )
    result = np.array(values, float)
    if valid is not None:
        result[~valid] = state["train_positive_prior"]
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError("finite bounded CYP predictions required")
    return result


def forest_arrays(forest):
    fields = {key: [] for key in ["left", "right", "feature", "threshold", "value"]}
    roots = []
    offset = 0
    if not np.array_equal(forest.classes_, [0, 1]):
        raise ValueError("binary forest required")
    for estimator in forest.estimators_:
        t = estimator.tree_
        roots.append(offset)
        for name, value in [("left", t.children_left), ("right", t.children_right)]:
            fields[name].append(np.where(value < 0, -1, value + offset).astype(np.int32))
        fields["feature"].append(t.feature.astype(np.int32))
        fields["threshold"].append(t.threshold)
        counts = t.value[:, 0, :]
        fields["value"].append(counts[:, 1] / counts.sum(1))
        offset += t.node_count
    return {"forest_" + key: np.concatenate(value) for key, value in fields.items()} | {
        "forest_roots": np.array(roots, np.int32)
    }


def forest_predict(arrays, x):
    output = np.zeros(len(x), float)
    for root in arrays["forest_roots"]:
        index = np.full(len(x), root, np.int32)
        while True:
            active = np.flatnonzero(arrays["forest_left"][index] >= 0)
            if not len(active):
                break
            nodes = index[active]
            left = x[active, arrays["forest_feature"][nodes]] <= arrays["forest_threshold"][nodes]
            index[active] = np.where(
                left, arrays["forest_left"][nodes], arrays["forest_right"][nodes]
            )
        output += arrays["forest_value"][index]
    return output / len(arrays["forest_roots"])


def control_predictions(arrays, x):
    z = np.clip(x @ arrays["coefficient"] + arrays["intercept"], -700, 700)
    return dict(logistic=1 / (1 + np.exp(-z)), extra_trees=forest_predict(arrays, x))
