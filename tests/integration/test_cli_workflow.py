from __future__ import annotations

import json
from pathlib import Path

from codeleak_ast.cli import main


def test_cli_sarif_and_json_output_generation(tmp_path: Path, capsys) -> None:
    script = tmp_path / "leaky_train.py"
    script.write_text(
        """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_s = StandardScaler().fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X_s, y, random_state=0)
""",
        encoding="utf-8",
    )

    sarif_path = tmp_path / "out" / "results.sarif"
    exit_code = main([str(script), "--format", "sarif", "--output", str(sarif_path)])
    assert exit_code == 1
    assert sarif_path.is_file()

    sarif_data = json.loads(sarif_path.read_text(encoding="utf-8"))
    assert sarif_data["version"] == "2.1.0"
    assert sarif_data["runs"][0]["results"][0]["ruleId"] == "CL001"

    json_exit = main([str(script), "--format", "json"])
    assert json_exit == 1
    captured = capsys.readouterr()
    json_data = json.loads(captured.out)
    assert json_data["summary"]["errors"] == 1