import json

import pytest

from minimol import megascale_cli as cli


def test_examples_need_no_local_model(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(["examples"])
    rows = json.loads(capsys.readouterr().out)
    assert 37 <= len(rows[0]["reference"]) <= 72
    assert sum(a != b for a, b in zip(rows[0]["reference"], rows[0]["variant"])) == 1
    assert "target" not in rows[0]


def test_cli_preserves_input_and_explicit_profile(tmp_path, monkeypatch):
    records = cli.examples() * 2
    source = tmp_path / "input.json"
    source.write_text(json.dumps(records))
    out = tmp_path / "out.json"

    def predict(package, rows, profile):
        assert package == "relocated-model"
        assert rows == records
        assert profile == "ridge"
        return [{"id": row["id"], "stability_score": 1.25} for row in rows]

    monkeypatch.setattr(cli.evaluated, "predict", predict)
    args = [
        "predict",
        "--package",
        "relocated-model",
        "--input",
        str(source),
        "--out",
        str(out),
        "--profile",
        "ridge",
    ]
    cli.main(args)
    assert len(json.loads(out.read_text())) == 2
    with pytest.raises(FileExistsError):
        cli.main(args)
    assert json.loads(source.read_text()) == records


def test_lab_dispatch_passes_arguments(monkeypatch):
    from minimol import lab

    monkeypatch.setattr(cli, "main", lambda argv: argv)
    assert lab.main(["megascale", "verify", "--package", "relocated"]) == [
        "verify",
        "--package",
        "relocated",
    ]
