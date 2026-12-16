from __future__ import annotations

from pathlib import Path

from codeleak_ast import analyze_source
from codeleak_ast.config import CodeLeakConfig


def test_inline_ignore_specific_and_wildcard() -> None:
    code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_s = StandardScaler().fit_transform(X)  # codeleak: ignore[CL001]
X_train, X_test, y_train, y_test = train_test_split(X_s, y)  # codeleak: ignore
"""
    diagnostics = analyze_source(code)
    assert diagnostics == []


def test_pyproject_toml_config_loading(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        """
[tool.codeleak]
ignore = ["CL006"]
exclude = ["legacy_scripts"]
fail_on_warning = false

[tool.codeleak.severity]
CL003 = "ERROR"
""",
        encoding="utf-8",
    )
    cfg = CodeLeakConfig.load(root=tmp_path)
    assert "CL006" in cfg.ignore_rules
    assert "legacy_scripts" in cfg.exclude_dirs
    assert cfg.fail_on_warning is False
    assert cfg.severity_overrides["CL003"] == "ERROR"