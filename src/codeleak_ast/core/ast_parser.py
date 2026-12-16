from __future__ import annotations

import ast
from pathlib import Path
import re

from .models import CallEvent, FunctionSummary, ParsedModule, TaintTag
from .notebook import CellLineMapping, extract_notebook_file
from .symbol_table import SymbolTable

DATA_LOADERS = {
    "read_csv",
    "read_parquet",
    "read_excel",
    "read_json",
    "read_feather",
    "read_sql",
    "load_iris",
    "load_wine",
    "load_breast_cancer",
    "load_diabetes",
    "fetch_california_housing",
    "make_classification",
    "make_regression",
}

PREPROCESSORS = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "QuantileTransformer",
    "PowerTransformer",
    "Normalizer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "LabelEncoder",
    "TargetEncoder",
    "TfidfVectorizer",
    "CountVectorizer",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "PCA",
    "TruncatedSVD",
    "SelectKBest",
    "SelectPercentile",
}

SPLIT_FUNCS = {
    "train_test_split",
    "KFold",
    "StratifiedKFold",
    "GroupKFold",
    "TimeSeriesSplit",
}

SIGMOID_FUNCS = {"sigmoid", "Sigmoid"}
SOFTMAX_FUNCS = {"softmax", "Softmax", "log_softmax", "LogSoftmax"}
LOGITS_BCE_CLASSES = {"BCEWithLogitsLoss"}
CROSS_ENTROPY_CLASSES = {"CrossEntropyLoss"}
NO_GRAD_CONTEXTS = {"no_grad", "inference_mode"}
TEMPORAL_FUTURE_OPS = {"rolling", "ewm", "expanding", "pct_change", "diff"}
VAL_KEYWORDS = ("val", "valid", "validation", "test", "eval", "inference", "predict")
TARGET_NAMES = {"y", "target", "targets", "label", "labels", "y_true"}
FEATURE_NAMES = {"X", "df", "data", "dataset", "features"}

IGNORE_PATTERN = re.compile(r"#\s*codeleak:\s*ignore(?:\[([A-Za-z0-9_,\s]+)\])?", re.IGNORECASE)


def parse_inline_ignores(source: str) -> dict[int, set[str]]:
    ignored: dict[int, set[str]] = {}
    for lineno, line in enumerate(source.splitlines(), start=1):
        match = IGNORE_PATTERN.search(line)
        if match:
            raw_rules = match.group(1)
            if raw_rules:
                rules = {r.strip().upper() for r in raw_rules.split(",") if r.strip()}
                ignored[lineno] = rules
            else:
                ignored[lineno] = {"*"}
    return ignored


def resolve_dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = resolve_dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Subscript):
        return resolve_dotted_name(node.value)
    if isinstance(node, ast.Call):
        return resolve_dotted_name(node.func)
    return ""


def extract_target_names(targets: list[ast.expr]) -> list[str]:
    names: list[str] = []
    for target in targets:
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            names.extend(extract_target_names(target.elts))
    return names


def derive_module_name(filepath: str, root: Path | None = None) -> str:
    path = Path(filepath)
    if filepath == "<string>":
        return "__main__"
    try:
        rel = path.resolve().relative_to((root or Path.cwd()).resolve())
    except ValueError:
        rel = Path(path.name)
    parts = list(rel.with_suffix("").parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else path.stem


class ModuleASTVisitor(ast.NodeVisitor):
    def __init__(
        self,
        filepath: str,
        module_name: str,
        symbols: SymbolTable | None = None,
        import_aliases: dict[str, str] | None = None,
        current_function: str = "<module>",
    ) -> None:
        self.filepath = filepath
        self.module_name = module_name
        self.symbols = symbols or SymbolTable(scope_name=module_name)
        self.import_aliases: dict[str, str] = import_aliases if import_aliases is not None else {}
        self.current_function = current_function
        self.events: list[CallEvent] = []
        self.functions: dict[str, FunctionSummary] = {}
        self._no_grad_depth = 0
        self._val_loop_depth = 0
        self._current_summary: FunctionSummary | None = None
        self._param_index_map: dict[str, int] = {}

    def _expand_alias(self, dotted: str) -> str:
        if not dotted:
            return ""
        parts = dotted.split(".")
        head = parts[0]
        if head in self.import_aliases:
            resolved_head = self.import_aliases[head]
            return ".".join([resolved_head, *parts[1:]]) if len(parts) > 1 else resolved_head
        return dotted

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound_name = alias.asname or alias.name.split(".")[0]
            self.import_aliases[bound_name] = alias.name if alias.asname else bound_name

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        for alias in node.names:
            if alias.name == "*":
                continue
            bound_name = alias.asname or alias.name
            full_target = f"{module}.{alias.name}" if module else alias.name
            self.import_aliases[bound_name] = full_target

    def _infer_expr_tags(self, node: ast.AST) -> set[TaintTag]:
        tags: set[TaintTag] = set()

        if isinstance(node, ast.Name):
            tags.update(self.symbols.get_tags(node.id))
            if node.id in TARGET_NAMES:
                tags.add(TaintTag.TARGET_VARIABLE)
            if node.id in FEATURE_NAMES and TaintTag.SPLIT_TRAIN_DATA not in tags and TaintTag.SPLIT_TEST_DATA not in tags:
                tags.add(TaintTag.UNSPLIT_DATA)
            return tags

        if isinstance(node, ast.Subscript):
            tags.update(self._infer_expr_tags(node.value))
            slice_str = ast.unparse(node.slice).lower()
            if any(k in slice_str for k in ("target", "label", "'y'", '"y"')):
                tags.add(TaintTag.TARGET_VARIABLE)
            return tags

        if isinstance(node, ast.Attribute):
            if node.attr in TARGET_NAMES:
                tags.add(TaintTag.TARGET_VARIABLE)
            tags.update(self._infer_expr_tags(node.value))
            return tags

        if isinstance(node, ast.BinOp):
            tags.update(self._infer_expr_tags(node.left))
            tags.update(self._infer_expr_tags(node.right))
            return tags

        if isinstance(node, ast.Call):
            dotted = resolve_dotted_name(node.func)
            expanded = self._expand_alias(dotted)
            leaf = expanded.split(".")[-1] if expanded else ""
            base = dotted.rsplit(".", 1)[0] if "." in dotted else None

            if leaf in DATA_LOADERS:
                tags.add(TaintTag.UNSPLIT_DATA)
            if leaf in SIGMOID_FUNCS:
                tags.add(TaintTag.ACTIVATION_SIGMOID)
            if leaf in SOFTMAX_FUNCS:
                tags.add(TaintTag.ACTIVATION_SOFTMAX)
            if leaf in LOGITS_BCE_CLASSES:
                tags.add(TaintTag.LOSS_LOGITS_BCE)
            if leaf in CROSS_ENTROPY_CLASSES:
                tags.add(TaintTag.LOSS_CROSS_ENTROPY)

            if leaf == "shift" and node.args:
                first_arg = node.args[0]
                if isinstance(first_arg, ast.UnaryOp) and isinstance(first_arg.op, ast.USub):
                    tags.add(TaintTag.TEMPORAL_LEAKED)

            if leaf in TEMPORAL_FUTURE_OPS:
                for kw in node.keywords:
                    if kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        tags.add(TaintTag.TEMPORAL_LEAKED)

            if base:
                base_tags = self.symbols.get_tags(base)
                if TaintTag.ACTIVATION_SIGMOID in base_tags:
                    tags.add(TaintTag.ACTIVATION_SIGMOID)
                if TaintTag.ACTIVATION_SOFTMAX in base_tags:
                    tags.add(TaintTag.ACTIVATION_SOFTMAX)
                if TaintTag.UNSPLIT_DATA in base_tags:
                    tags.add(TaintTag.UNSPLIT_DATA)
                if TaintTag.TEMPORAL_LEAKED in base_tags:
                    tags.add(TaintTag.TEMPORAL_LEAKED)

            for arg in node.args:
                arg_tags = self._infer_expr_tags(arg)
                if TaintTag.ACTIVATION_SIGMOID in arg_tags:
                    tags.add(TaintTag.ACTIVATION_SIGMOID)
                if TaintTag.ACTIVATION_SOFTMAX in arg_tags:
                    tags.add(TaintTag.ACTIVATION_SOFTMAX)
                if TaintTag.TEMPORAL_LEAKED in arg_tags:
                    tags.add(TaintTag.TEMPORAL_LEAKED)

        return tags

    def _record_call(self, call_node: ast.Call, assigned_targets: list[str]) -> None:
        dotted = resolve_dotted_name(call_node.func)
        expanded = self._expand_alias(dotted)
        parts = dotted.split(".") if dotted else []
        func_name = parts[-1] if parts else ""
        base_obj = ".".join(parts[:-1]) if len(parts) > 1 else None
        method_name = func_name if base_obj else None

        arg_names: list[str] = []
        arg_tags: list[set[TaintTag]] = []
        for arg in call_node.args:
            arg_names.append(resolve_dotted_name(arg) or ast.unparse(arg))
            arg_tags.append(self._infer_expr_tags(arg))

        kwarg_names: dict[str, str] = {}
        kwarg_tags: dict[str, set[TaintTag]] = {}
        for kw in call_node.keywords:
            if kw.arg:
                kwarg_names[kw.arg] = resolve_dotted_name(kw.value) or ast.unparse(kw.value)
                kwarg_tags[kw.arg] = self._infer_expr_tags(kw.value)

        if base_obj and method_name == "eval":
            self.symbols.add_tags(base_obj, {TaintTag.EVAL_MODE, TaintTag.TORCH_MODEL}, call_node.lineno)
        elif base_obj and method_name == "train":
            is_false = (
                len(call_node.args) == 1
                and isinstance(call_node.args[0], ast.Constant)
                and call_node.args[0].value is False
            )
            if is_false:
                self.symbols.add_tags(base_obj, {TaintTag.EVAL_MODE, TaintTag.TORCH_MODEL}, call_node.lineno)
            else:
                self.symbols.remove_tag(base_obj, TaintTag.EVAL_MODE)

        if func_name in SPLIT_FUNCS or method_name == "split":
            if self._current_summary is not None:
                self._current_summary.performs_split = True
            for target in assigned_targets:
                self.symbols.remove_tag(target, TaintTag.UNSPLIT_DATA)
                if "train" in target.lower():
                    self.symbols.add_tags(target, {TaintTag.SPLIT_TRAIN_DATA}, call_node.lineno)
                elif "test" in target.lower() or "val" in target.lower():
                    self.symbols.add_tags(target, {TaintTag.SPLIT_TEST_DATA}, call_node.lineno)
                if target.startswith("y"):
                    self.symbols.add_tags(target, {TaintTag.TARGET_VARIABLE}, call_node.lineno)

        if self._current_summary is not None and expanded:
            self._current_summary.calls.append(expanded)

        event = CallEvent(
            line=call_node.lineno,
            col=call_node.col_offset,
            func_name=func_name,
            resolved_callee=expanded,
            base_obj=base_obj,
            method_name=method_name,
            arg_names=arg_names,
            arg_tags=arg_tags,
            kwarg_names=kwarg_names,
            kwarg_tags=kwarg_tags,
            assigned_targets=assigned_targets,
            in_no_grad=self._no_grad_depth > 0,
            in_val_loop=self._val_loop_depth > 0,
            active_eval_models=self.symbols.models_in_eval(),
            function_qualname=self.current_function,
        )
        self.events.append(event)

    def _detect_model_definition(self, name: str, rhs: ast.AST, line: int) -> None:
        lower_name = name.lower()
        if lower_name in {"model", "net", "network", "classifier", "regressor", "encoder", "decoder"}:
            self.symbols.add_tags(name, {TaintTag.TORCH_MODEL}, line)

        if isinstance(rhs, ast.Call):
            dotted = resolve_dotted_name(rhs.func)
            expanded = self._expand_alias(dotted)
            leaf = expanded.split(".")[-1] if expanded else ""
            if any(k in leaf.lower() for k in ("net", "model", "resnet", "bert", "transformer", "mlp", "cnn", "rnn", "lstm", "sequential")):
                self.symbols.add_tags(name, {TaintTag.TORCH_MODEL}, line)
            if leaf in SIGMOID_FUNCS:
                self.symbols.add_tags(name, {TaintTag.ACTIVATION_SIGMOID}, line)
            if leaf in SOFTMAX_FUNCS:
                self.symbols.add_tags(name, {TaintTag.ACTIVATION_SOFTMAX}, line)
            if leaf in LOGITS_BCE_CLASSES:
                self.symbols.add_tags(name, {TaintTag.LOSS_LOGITS_BCE}, line)
            if leaf in CROSS_ENTROPY_CLASSES:
                self.symbols.add_tags(name, {TaintTag.LOSS_CROSS_ENTROPY}, line)
            if leaf in PREPROCESSORS:
                self.symbols.set(name, metadata={"preprocessor": leaf}, line=line)

    def _handle_assignment(self, targets: list[ast.expr], value: ast.AST, line: int) -> None:
        target_names = extract_target_names(targets)
        inferred_tags = self._infer_expr_tags(value)

        if isinstance(value, ast.Call):
            dotted = resolve_dotted_name(value.func)
            expanded = self._expand_alias(dotted)
            leaf = expanded.split(".")[-1] if expanded else ""

            if leaf in SPLIT_FUNCS and len(target_names) >= 2:
                for idx, tname in enumerate(target_names):
                    tags: set[TaintTag] = set()
                    if idx >= len(target_names) // 2 or tname.startswith("y"):
                        tags.add(TaintTag.TARGET_VARIABLE)
                    if "train" in tname.lower() or idx % 2 == 0:
                        tags.add(TaintTag.SPLIT_TRAIN_DATA)
                    else:
                        tags.add(TaintTag.SPLIT_TEST_DATA)
                    self.symbols.set(tname, tags=tags, line=line, replace_tags=True)
                return

        for tname in target_names:
            tags = set(inferred_tags)
            if tname in TARGET_NAMES:
                tags.add(TaintTag.TARGET_VARIABLE)
            if tname in FEATURE_NAMES and TaintTag.SPLIT_TRAIN_DATA not in tags and TaintTag.SPLIT_TEST_DATA not in tags:
                tags.add(TaintTag.UNSPLIT_DATA)
            self.symbols.set(tname, tags=tags, line=line)
            self._detect_model_definition(tname, value, line)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._handle_assignment(node.targets, node.value, node.lineno)
        target_names = extract_target_names(node.targets)
        for child in ast.walk(node.value):
            if isinstance(child, ast.Call):
                self._record_call(child, target_names if child is node.value else [])

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._handle_assignment([node.target], node.value, node.lineno)
            target_names = extract_target_names([node.target])
            for child in ast.walk(node.value):
                if isinstance(child, ast.Call):
                    self._record_call(child, target_names if child is node.value else [])

    def visit_Expr(self, node: ast.Expr) -> None:
        for child in ast.walk(node.value):
            if isinstance(child, ast.Call):
                self._record_call(child, [])

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is None:
            return
        for child in ast.walk(node.value):
            if isinstance(child, ast.Call):
                self._record_call(child, [])
        if self._current_summary is not None:
            ret_tags = self._infer_expr_tags(node.value)
            self._current_summary.return_tags.update(ret_tags)
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Name) and sub.id in self._param_index_map:
                    self._current_summary.propagated_param_to_return.add(self._param_index_map[sub.id])

    def visit_With(self, node: ast.With) -> None:
        entered_no_grad = False
        for item in node.items:
            if isinstance(item.context_expr, ast.Call):
                dotted = resolve_dotted_name(item.context_expr.func)
                expanded = self._expand_alias(dotted)
                leaf = expanded.split(".")[-1] if expanded else ""
                if leaf in NO_GRAD_CONTEXTS:
                    entered_no_grad = True
                self._record_call(item.context_expr, [])

        if entered_no_grad:
            self._no_grad_depth += 1
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            if entered_no_grad:
                self._no_grad_depth -= 1

    def visit_For(self, node: ast.For) -> None:
        iter_repr = ast.unparse(node.iter).lower()
        target_repr = ast.unparse(node.target).lower()
        is_val = any(k in iter_repr or k in target_repr for k in VAL_KEYWORDS)

        if is_val:
            self._val_loop_depth += 1
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            if is_val:
                self._val_loop_depth -= 1

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = [self._expand_alias(resolve_dotted_name(b)) for b in node.bases]
        if any("Module" in b for b in bases):
            self.symbols.set(node.name, tags={TaintTag.TORCH_MODEL}, line=node.lineno)
        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef):
                self._visit_function(stmt, class_name=node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, class_name=None)

    def _visit_function(self, node: ast.FunctionDef, class_name: str | None) -> None:
        qualname = (
            f"{self.module_name}.{class_name}.{node.name}"
            if class_name
            else f"{self.module_name}.{node.name}"
        )
        fn_symbols = SymbolTable(scope_name=qualname, parent=self.symbols)
        func_lower = node.name.lower()
        is_val_func = any(k in func_lower for k in VAL_KEYWORDS)

        param_names: list[str] = []
        param_index_map: dict[str, int] = {}

        for idx, arg in enumerate(node.args.args):
            arg_name = arg.arg
            param_names.append(arg_name)
            param_index_map[arg_name] = idx
            ann_str = ast.unparse(arg.annotation).lower() if arg.annotation else ""
            if arg_name.lower() in {"model", "net", "network"} or "module" in ann_str:
                fn_symbols.set(arg_name, tags={TaintTag.TORCH_MODEL}, line=node.lineno)
            elif arg_name in TARGET_NAMES:
                fn_symbols.set(arg_name, tags={TaintTag.TARGET_VARIABLE}, line=node.lineno)
            elif arg_name in FEATURE_NAMES:
                fn_symbols.set(arg_name, tags={TaintTag.UNSPLIT_DATA}, line=node.lineno)

        summary = FunctionSummary(
            qualname=qualname,
            filepath=self.filepath,
            line=node.lineno,
            param_names=param_names,
            is_validation_context=is_val_func,
        )

        sub_visitor = ModuleASTVisitor(
            filepath=self.filepath,
            module_name=self.module_name,
            symbols=fn_symbols,
            import_aliases=dict(self.import_aliases),
            current_function=qualname,
        )
        sub_visitor._current_summary = summary
        sub_visitor._param_index_map = param_index_map
        if is_val_func:
            sub_visitor._val_loop_depth += 1

        for stmt in node.body:
            sub_visitor.visit(stmt)

        self.events.extend(sub_visitor.events)
        self.functions[qualname] = summary
        self.functions.update(sub_visitor.functions)


def parse_source(
    source: str,
    filepath: str = "<string>",
    root: Path | None = None,
    cell_line_map: dict[int, CellLineMapping] | None = None,
) -> ParsedModule:
    tree = ast.parse(source, filename=filepath)
    module_name = derive_module_name(filepath, root=root)
    visitor = ModuleASTVisitor(filepath=filepath, module_name=module_name)
    visitor.visit(tree)

    if cell_line_map:
        for ev in visitor.events:
            mapping = cell_line_map.get(ev.line)
            if mapping is not None:
                ev.line = mapping.cell_line

    return ParsedModule(
        filepath=filepath,
        module_name=module_name,
        source_lines=source.splitlines(),
        events=visitor.events,
        functions=visitor.functions,
        import_aliases=visitor.import_aliases,
        ignored_lines=parse_inline_ignores(source),
    )


def parse_file(path: str | Path, root: Path | None = None) -> ParsedModule:
    file_path = Path(path)
    if file_path.suffix.lower() == ".ipynb":
        extracted = extract_notebook_file(file_path)
        parsed = parse_source(
            extracted.merged_source,
            filepath=str(file_path),
            root=root,
        )
        for ev in parsed.events:
            mapping = extracted.line_map.get(ev.line)
            if mapping is not None:
                ev.line = mapping.cell_line
        return parsed

    source = file_path.read_text(encoding="utf-8")
    return parse_source(source, filepath=str(file_path), root=root)