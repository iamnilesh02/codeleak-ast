from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"


class TaintTag(str, Enum):
    UNSPLIT_DATA = "UNSPLIT_DATA"
    SPLIT_TRAIN_DATA = "SPLIT_TRAIN_DATA"
    SPLIT_TEST_DATA = "SPLIT_TEST_DATA"
    TARGET_VARIABLE = "TARGET_VARIABLE"
    PREPROCESSOR_FITTED_UNSPLIT = "PREPROCESSOR_FITTED_UNSPLIT"
    TEMPORAL_LEAKED = "TEMPORAL_LEAKED"
    ACTIVATION_SIGMOID = "ACTIVATION_SIGMOID"
    ACTIVATION_SOFTMAX = "ACTIVATION_SOFTMAX"
    LOSS_LOGITS_BCE = "LOSS_LOGITS_BCE"
    LOSS_CROSS_ENTROPY = "LOSS_CROSS_ENTROPY"
    TORCH_MODEL = "TORCH_MODEL"
    EVAL_MODE = "EVAL_MODE"
    NO_GRAD_CONTEXT = "NO_GRAD_CONTEXT"


@dataclass(frozen=True)
class Diagnostic:
    rule_id: str
    message: str
    filepath: str
    line: int
    col: int
    severity: Severity = Severity.ERROR


@dataclass
class SymbolInfo:
    name: str
    tags: set[TaintTag] = field(default_factory=set)
    defined_line: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CallEvent:
    line: int
    col: int
    func_name: str
    resolved_callee: str
    base_obj: str | None
    method_name: str | None
    arg_names: list[str]
    arg_tags: list[set[TaintTag]]
    kwarg_names: dict[str, str]
    kwarg_tags: dict[str, set[TaintTag]]
    assigned_targets: list[str]
    in_no_grad: bool
    in_val_loop: bool
    active_eval_models: set[str]
    function_qualname: str


@dataclass
class FunctionSummary:
    qualname: str
    filepath: str
    line: int
    param_names: list[str]
    param_sink_tags: dict[int, set[TaintTag]] = field(default_factory=dict)
    return_tags: set[TaintTag] = field(default_factory=set)
    propagated_param_to_return: set[int] = field(default_factory=set)
    calls: list[str] = field(default_factory=list)
    performs_split: bool = False
    is_validation_context: bool = False


@dataclass
class ParsedModule:
    filepath: str
    module_name: str
    source_lines: list[str]
    events: list[CallEvent]
    functions: dict[str, FunctionSummary]
    import_aliases: dict[str, str]
    ignored_lines: dict[int, set[str]]