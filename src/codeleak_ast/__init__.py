from __future__ import annotations

from pathlib import Path

from .config import CodeLeakConfig
from .core.ast_parser import parse_file, parse_source
from .core.dfg_taint import analyze_modules
from .core.models import Diagnostic, Severity, TaintTag
from .rules.registry import Rule, RuleEngine, get_default_rules


def analyze_source(
    source: str,
    filepath: str = "<string>",
    config: CodeLeakConfig | None = None,
    rules: list[Rule] | None = None,
) -> list[Diagnostic]:
    parsed = parse_source(source, filepath=filepath)
    ctx = analyze_modules([parsed])
    engine = RuleEngine(rules=rules, config=config)
    return engine.run(ctx)


def analyze_file(
    path: str | Path,
    root: Path | None = None,
    config: CodeLeakConfig | None = None,
    rules: list[Rule] | None = None,
) -> list[Diagnostic]:
    parsed = parse_file(path, root=root)
    ctx = analyze_modules([parsed])
    engine = RuleEngine(rules=rules, config=config)
    return engine.run(ctx)


def analyze_files(
    paths: list[Path],
    root: Path | None = None,
    config: CodeLeakConfig | None = None,
    rules: list[Rule] | None = None,
) -> list[Diagnostic]:
    parsed_modules = [parse_file(p, root=root) for p in paths]
    ctx = analyze_modules(parsed_modules)
    engine = RuleEngine(rules=rules, config=config)
    return engine.run(ctx)


__all__ = [
    "CodeLeakConfig",
    "Diagnostic",
    "Rule",
    "RuleEngine",
    "Severity",
    "TaintTag",
    "analyze_file",
    "analyze_files",
    "analyze_source",
    "get_default_rules",
]