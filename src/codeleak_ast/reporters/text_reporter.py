from __future__ import annotations

from ..core.models import Diagnostic


def format_text(diagnostics: list[Diagnostic]) -> str:
    if not diagnostics:
        return "CodeLeak-AST: No data leakage or ML anti-patterns detected."

    lines = [
        f"{d.filepath}:{d.line}:{d.col}: [{d.severity.value}] {d.rule_id} {d.message}"
        for d in diagnostics
    ]
    return "\n".join(lines)