import json
from io import StringIO

from vdbench.cli import main


def test_cli_run_json(capsys):
    rc = main(["run", "--dataset", "data/samples.json", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["k"] == 2
    assert len(out["results"]) == 4


def test_cli_run_table(capsys):
    rc = main(["run", "--dataset", "data/samples.json", "--backends", "chroma"])
    captured = capsys.readouterr().out
    assert rc == 0
    assert "chroma" in captured
