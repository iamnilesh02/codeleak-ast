from __future__ import annotations

from codeleak_ast.core.ast_parser import parse_source


def test_resolves_module_and_from_import_aliases() -> None:
    code = """
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler as SS
from sklearn.model_selection import train_test_split as tts

scaler = SS()
probs = F.softmax(logits, dim=-1)
X_tr, X_te, y_tr, y_te = tts(X, y)
"""
    parsed = parse_source(code)
    assert parsed.import_aliases["F"] == "torch.nn.functional"
    assert parsed.import_aliases["SS"] == "sklearn.preprocessing.StandardScaler"
    assert parsed.import_aliases["tts"] == "sklearn.model_selection.train_test_split"

    callees = {ev.resolved_callee for ev in parsed.events}
    assert "sklearn.preprocessing.StandardScaler" in callees
    assert "torch.nn.functional.softmax" in callees
    assert "sklearn.model_selection.train_test_split" in callees