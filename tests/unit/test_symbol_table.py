from __future__ import annotations

from codeleak_ast.core.models import TaintTag
from codeleak_ast.core.symbol_table import SymbolTable


def test_lexical_scope_lookup_and_shadowing() -> None:
    module_scope = SymbolTable(scope_name="module")
    module_scope.set("X", tags={TaintTag.UNSPLIT_DATA}, line=1)
    module_scope.set("model", tags={TaintTag.TORCH_MODEL, TaintTag.EVAL_MODE}, line=2)

    fn_scope = SymbolTable(scope_name="train_step", parent=module_scope)
    assert TaintTag.UNSPLIT_DATA in fn_scope.get_tags("X")
    assert "model" in fn_scope.models_in_eval()

    fn_scope.set("X", tags={TaintTag.SPLIT_TRAIN_DATA}, line=10, replace_tags=True)
    assert fn_scope.get_tags("X") == {TaintTag.SPLIT_TRAIN_DATA}
    assert module_scope.get_tags("X") == {TaintTag.UNSPLIT_DATA}


def test_tag_mutation_and_snapshot() -> None:
    scope = SymbolTable()
    scope.add_tags("net", {TaintTag.TORCH_MODEL, TaintTag.EVAL_MODE}, line=5)
    assert scope.models_in_eval() == {"net"}

    scope.remove_tag("net", TaintTag.EVAL_MODE)
    assert scope.models_in_eval() == set()
    assert scope.snapshot() == {"net": {TaintTag.TORCH_MODEL}}