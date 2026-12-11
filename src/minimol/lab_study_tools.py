"""Research tool registrations for Lab Alpha; no alternate scheduler."""


def tool(command, required, output, optional=None):
    return dict(
        command=["minimol.lab_study_tasks", command],
        required={k: "--" + k for k in required},
        optional=optional or {},
        output=output,
    )


TOOLS = {
    "lab.molecule.train": tool("molecule-train", ["input", "config"], "training"),
    "lab.molecule.reproduce": tool("molecule-reproduce", ["run", "input"], "training"),
    "lab.molecule.compare": tool("molecule-compare", ["run", "reference"], "comparison.json"),
    "lab.rna.training.replay": tool("rna-training-replay", ["run", "reference"], "replay.json"),
    "lab.dna.input": tool("dna-input", ["config"], "input.json"),
    "lab.carbon.reference": tool("carbon-reference", ["config", "input"], "reference"),
    "lab.carbon.inspect": tool("carbon-inspect", ["config"], "model.json"),
    "lab.carbon.run": tool(
        "carbon-run",
        ["config", "input", "scenario", "device"],
        "native",
        {"reference": "--reference"},
    ),
    "lab.carbon.verify": tool("carbon-verify", ["run"], "verification.json"),
}
