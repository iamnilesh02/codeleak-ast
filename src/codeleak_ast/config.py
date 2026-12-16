from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib


DEFAULT_EXCLUDES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
}


@dataclass
class CodeLeakConfig:
    ignore_rules: set[str] = field(default_factory=set)
    exclude_dirs: set[str] = field(default_factory=lambda: set(DEFAULT_EXCLUDES))
    severity_overrides: dict[str, str] = field(default_factory=dict)
    fail_on_warning: bool = True

    @classmethod
    def load(cls, root: Path | None = None) -> CodeLeakConfig:
        search_root = (root or Path.cwd()).resolve()
        config_data: dict = {}

        for directory in [search_root, *search_root.parents]:
            standalone = directory / ".codeleak.toml"
            if standalone.is_file():
                with standalone.open("rb") as fh:
                    config_data = tomllib.load(fh)
                break

            pyproject = directory / "pyproject.toml"
            if pyproject.is_file():
                with pyproject.open("rb") as fh:
                    parsed = tomllib.load(fh)
                tool_section = parsed.get("tool", {}).get("codeleak")
                if isinstance(tool_section, dict):
                    config_data = tool_section
                break

        ignore_rules = {str(r).upper() for r in config_data.get("ignore", [])}
        custom_excludes = {str(d) for d in config_data.get("exclude", [])}
        severity_overrides = {
            str(k).upper(): str(v).upper()
            for k, v in config_data.get("severity", {}).items()
        }
        fail_on_warning = bool(config_data.get("fail_on_warning", True))

        return cls(
            ignore_rules=ignore_rules,
            exclude_dirs=set(DEFAULT_EXCLUDES) | custom_excludes,
            severity_overrides=severity_overrides,
            fail_on_warning=fail_on_warning,
        )