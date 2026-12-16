from __future__ import annotations

import json
from pathlib import Path

from ..core.models import Diagnostic, Severity

SARIF_SCHEMA = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/"
    "Schemata/sarif-schema-2.1.0.json"
)

RULE_METADATA: dict[str, dict[str, str]] = {
    "CL001": {
        "name": "PreSplitPreprocessingLeakage",
        "shortDescription": "Preprocessor fitted on unsplit dataset prior to train/test split.",
        "helpUri": "https://github.com/iamnilesh02/codeleak-ast#cl001",
    },
    "CL002": {
        "name": "PreSplitTargetLeakage",
        "shortDescription": "Target variable passed into feature transformation or selection prior to split.",
        "helpUri": "https://github.com/iamnilesh02/codeleak-ast#cl002",
    },
    "CL003": {
        "name": "MissingEvalOrNoGrad",
        "shortDescription": "PyTorch model forward pass inside evaluation context without .eval() or torch.no_grad().",
        "helpUri": "https://github.com/iamnilesh02/codeleak-ast#cl003",
    },
    "CL004": {
        "name": "ActivationLossMismatch",
        "shortDescription": "Sigmoid or Softmax probabilities passed into a loss function expecting raw logits.",
        "helpUri": "https://github.com/iamnilesh02/codeleak-ast#cl004",
    },
    "CL005": {
        "name": "TimeSeriesTemporalLeakage",
        "shortDescription": "Lookahead shift or full-series rolling window leaks future observations across split boundaries.",
        "helpUri": "https://github.com/iamnilesh02/codeleak-ast#cl005",
    },
    "CL006": {
        "name": "UnseededStochasticSplit",
        "shortDescription": "Stochastic data splitter invoked without explicit random_state.",
        "helpUri": "https://github.com/iamnilesh02/codeleak-ast#cl006",
    },
}


def _to_sarif_level(severity: Severity) -> str:
    return "error" if severity == Severity.ERROR else "warning"


def _normalize_uri(filepath: str) -> str:
    if filepath == "<string>":
        return "inline.py"
    try:
        rel = Path(filepath).resolve().relative_to(Path.cwd().resolve())
        return rel.as_posix()
    except ValueError:
        return Path(filepath).as_posix()


def format_sarif(diagnostics: list[Diagnostic], tool_version: str = "0.1.0") -> str:
    rules_list = [
        {
            "id": rule_id,
            "name": meta["name"],
            "shortDescription": {"text": meta["shortDescription"]},
            "helpUri": meta["helpUri"],
        }
        for rule_id, meta in sorted(RULE_METADATA.items())
    ]

    results = [
        {
            "ruleId": d.rule_id,
            "level": _to_sarif_level(d.severity),
            "message": {"text": d.message},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": _normalize_uri(d.filepath)},
                        "region": {
                            "startLine": max(1, d.line),
                            "startColumn": max(1, d.col + 1),
                        },
                    }
                }
            ],
        }
        for d in diagnostics
    ]

    sarif_doc = {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "CodeLeak-AST",
                        "version": tool_version,
                        "informationUri": "https://github.com/iamnilesh02/codeleak-ast",
                        "rules": rules_list,
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif_doc, indent=2)