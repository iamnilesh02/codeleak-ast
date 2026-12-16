from __future__ import annotations

import json

from ..core.models import Diagnostic, Severity


def format_json(diagnostics: list[Diagnostic]) -> str:
    error_count = sum(1 for d in diagnostics if d.severity == Severity.ERROR)
    warning_count = sum(1 for d in diagnostics if d.severity == Severity.WARNING)

    payload = {
        "tool": "codeleak-ast",
        "version": "0.1.0",
        "summary": {
            "total": len(diagnostics),
            "errors": error_count,
            "warnings": warning_count,
        },
        "diagnostics": [
            {
                "rule_id": d.rule_id,
                "severity": d.severity.value,
                "filepath": d.filepath,
                "line": d.line,
                "col": d.col,
                "message": d.message,
            }
            for d in diagnostics
        ],
    }
    return json.dumps(payload, indent=2)