from __future__ import annotations

from dataclasses import dataclass, field

from .call_graph import CallGraph
from .models import CallEvent, FunctionSummary, ParsedModule, TaintTag

SINK_METHOD_PROPAGATION: dict[str, TaintTag] = {
    "fit": TaintTag.PREPROCESSOR_FITTED_UNSPLIT,
    "fit_transform": TaintTag.PREPROCESSOR_FITTED_UNSPLIT,
}

TEMPORAL_SINK_METHODS = {"rolling", "ewm", "expanding", "pct_change", "diff"}


@dataclass
class EnrichedCallEvent:
    event: CallEvent
    filepath: str
    resolved_function: FunctionSummary | None
    effective_arg_tags: list[set[TaintTag]]
    effective_kwarg_tags: dict[str, set[TaintTag]]
    effective_in_val_loop: bool
    effective_in_no_grad: bool
    split_occurred_before: bool


@dataclass
class ProjectAnalysisContext:
    modules: list[ParsedModule]
    call_graph: CallGraph
    enriched_events: list[EnrichedCallEvent] = field(default_factory=list)
    module_split_lines: dict[str, int] = field(default_factory=dict)
    function_split_lines: dict[str, int] = field(default_factory=dict)


class InterproceduralDFGEngine:
    def __init__(self, parsed_modules: list[ParsedModule]) -> None:
        self.modules = parsed_modules
        self.call_graph = CallGraph.build(parsed_modules)
        self._func_events: dict[str, list[tuple[ParsedModule, CallEvent]]] = {}
        for mod in parsed_modules:
            for ev in mod.events:
                self._func_events.setdefault(ev.function_qualname, []).append((mod, ev))

    def run(self) -> ProjectAnalysisContext:
        order = self.call_graph.bottom_up_order()
        for _ in range(3):
            changed = False
            for qualname in order:
                if self._summarize_function(qualname):
                    changed = True
            if not changed:
                break

        self._propagate_top_down()
        return self._build_context()

    def _summarize_function(self, qualname: str) -> bool:
        summary = self.call_graph.functions.get(qualname)
        if summary is None:
            return False

        before_ret = set(summary.return_tags)
        before_sinks = {k: set(v) for k, v in summary.param_sink_tags.items()}
        before_split = summary.performs_split

        var_taints: dict[str, set[TaintTag]] = {}
        for idx, pname in enumerate(summary.param_names):
            var_taints[pname] = set()
            if idx in summary.param_sink_tags:
                var_taints[pname].update(summary.param_sink_tags[idx])

        events = self._func_events.get(qualname, [])
        for mod, ev in events:
            if ev.func_name in {"train_test_split", "KFold", "StratifiedKFold", "GroupKFold", "TimeSeriesSplit"} or ev.method_name == "split":
                summary.performs_split = True

            callee_qual = self.call_graph.resolve_callee(ev, mod)
            callee_summary = self.call_graph.functions.get(callee_qual) if callee_qual else None

            if callee_summary is not None:
                if callee_summary.performs_split:
                    summary.performs_split = True

                for arg_idx, arg_name in enumerate(ev.arg_names):
                    incoming_tags = set(ev.arg_tags[arg_idx]) | var_taints.get(arg_name, set())
                    if arg_idx < len(callee_summary.param_names):
                        sink_tags = callee_summary.param_sink_tags.get(arg_idx, set())
                        if sink_tags and arg_name in var_taints:
                            param_idx = summary.param_names.index(arg_name) if arg_name in summary.param_names else -1
                            if param_idx >= 0:
                                summary.param_sink_tags.setdefault(param_idx, set()).update(sink_tags)

                    if arg_idx in callee_summary.propagated_param_to_return:
                        for target in ev.assigned_targets:
                            var_taints.setdefault(target, set()).update(incoming_tags)
                            if target in summary.param_names:
                                idx = summary.param_names.index(target)
                                summary.propagated_param_to_return.add(idx)

                if callee_summary.return_tags:
                    for target in ev.assigned_targets:
                        var_taints.setdefault(target, set()).update(callee_summary.return_tags)
                    summary.return_tags.update(callee_summary.return_tags)

            if ev.method_name in SINK_METHOD_PROPAGATION and ev.arg_names:
                first_arg = ev.arg_names[0]
                if first_arg in summary.param_names:
                    p_idx = summary.param_names.index(first_arg)
                    summary.param_sink_tags.setdefault(p_idx, set()).add(SINK_METHOD_PROPAGATION[ev.method_name])

            if ev.method_name in TEMPORAL_SINK_METHODS and ev.base_obj:
                if ev.base_obj in summary.param_names:
                    p_idx = summary.param_names.index(ev.base_obj)
                    summary.param_sink_tags.setdefault(p_idx, set()).add(TaintTag.TEMPORAL_LEAKED)

            for arg_idx, arg_name in enumerate(ev.arg_names):
                merged = set(ev.arg_tags[arg_idx]) | var_taints.get(arg_name, set())
                for target in ev.assigned_targets:
                    if merged:
                        var_taints.setdefault(target, set()).update(merged)

        after_sinks = {k: set(v) for k, v in summary.param_sink_tags.items()}
        return (
            before_ret != summary.return_tags
            or before_sinks != after_sinks
            or before_split != summary.performs_split
        )

    def _propagate_top_down(self) -> None:
        order = list(reversed(self.call_graph.bottom_up_order()))
        for qualname in order:
            summary = self.call_graph.functions.get(qualname)
            if summary is None:
                continue
            events = self._func_events.get(qualname, [])
            for mod, ev in events:
                callee_qual = self.call_graph.resolve_callee(ev, mod)
                callee_summary = self.call_graph.functions.get(callee_qual) if callee_qual else None
                if callee_summary is None:
                    continue
                if ev.in_val_loop or summary.is_validation_context:
                    callee_summary.is_validation_context = True
                for arg_idx, arg_tags in enumerate(ev.arg_tags):
                    if arg_idx < len(callee_summary.param_names) and arg_tags:
                        callee_summary.param_sink_tags.setdefault(arg_idx, set()).update(arg_tags)

    def _build_context(self) -> ProjectAnalysisContext:
        ctx = ProjectAnalysisContext(
            modules=self.modules,
            call_graph=self.call_graph,
        )

        for mod in self.modules:
            var_env: dict[str, set[TaintTag]] = {}
            module_split_line: int | None = None
            func_split_lines: dict[str, int] = {}

            for ev in mod.events:
                callee_qual = self.call_graph.resolve_callee(ev, mod)
                callee_summary = self.call_graph.functions.get(callee_qual) if callee_qual else None
                enclosing_summary = self.call_graph.functions.get(ev.function_qualname)

                is_split_call = (
                    ev.func_name in {"train_test_split", "KFold", "StratifiedKFold", "GroupKFold", "TimeSeriesSplit"}
                    or ev.method_name == "split"
                    or (callee_summary is not None and callee_summary.performs_split)
                )

                if is_split_call:
                    if ev.function_qualname == "<module>" or ev.function_qualname.endswith(".<module>"):
                        if module_split_line is None:
                            module_split_line = ev.line
                    else:
                        if ev.function_qualname not in func_split_lines:
                            func_split_lines[ev.function_qualname] = ev.line

                    for target in ev.assigned_targets:
                        tags = set(var_env.get(target, set()))
                        tags.discard(TaintTag.UNSPLIT_DATA)
                        if "train" in target.lower():
                            tags.add(TaintTag.SPLIT_TRAIN_DATA)
                        elif "test" in target.lower() or "val" in target.lower():
                            tags.add(TaintTag.SPLIT_TEST_DATA)
                        var_env[target] = tags

                effective_arg_tags: list[set[TaintTag]] = []
                for idx, base_tags in enumerate(ev.arg_tags):
                    merged = set(base_tags)
                    arg_name = ev.arg_names[idx] if idx < len(ev.arg_names) else ""
                    if arg_name in var_env:
                        merged.update(var_env[arg_name])
                    if enclosing_summary and arg_name in enclosing_summary.param_names:
                        p_idx = enclosing_summary.param_names.index(arg_name)
                        merged.update(enclosing_summary.param_sink_tags.get(p_idx, set()))
                    effective_arg_tags.append(merged)

                effective_kwarg_tags: dict[str, set[TaintTag]] = {}
                for kw_name, base_tags in ev.kwarg_tags.items():
                    merged = set(base_tags)
                    kw_val = ev.kwarg_names.get(kw_name, "")
                    if kw_val in var_env:
                        merged.update(var_env[kw_val])
                    effective_kwarg_tags[kw_name] = merged

                if callee_summary is not None:
                    propagated_tags: set[TaintTag] = set(callee_summary.return_tags)
                    for p_idx in callee_summary.propagated_param_to_return:
                        if p_idx < len(effective_arg_tags):
                            propagated_tags.update(effective_arg_tags[p_idx])
                    if propagated_tags:
                        for target in ev.assigned_targets:
                            var_env.setdefault(target, set()).update(propagated_tags)
                else:
                    for target in ev.assigned_targets:
                        for tags in effective_arg_tags:
                            if TaintTag.UNSPLIT_DATA in tags and not is_split_call:
                                var_env.setdefault(target, set()).add(TaintTag.UNSPLIT_DATA)
                            if TaintTag.TEMPORAL_LEAKED in tags:
                                var_env.setdefault(target, set()).add(TaintTag.TEMPORAL_LEAKED)
                            if TaintTag.ACTIVATION_SIGMOID in tags:
                                var_env.setdefault(target, set()).add(TaintTag.ACTIVATION_SIGMOID)
                            if TaintTag.ACTIVATION_SOFTMAX in tags:
                                var_env.setdefault(target, set()).add(TaintTag.ACTIVATION_SOFTMAX)

                split_before = False
                if ev.function_qualname in func_split_lines:
                    split_before = ev.line > func_split_lines[ev.function_qualname]
                elif module_split_line is not None:
                    split_before = ev.line > module_split_line

                effective_val = ev.in_val_loop or (
                    enclosing_summary.is_validation_context if enclosing_summary else False
                )

                ctx.enriched_events.append(
                    EnrichedCallEvent(
                        event=ev,
                        filepath=mod.filepath,
                        resolved_function=callee_summary,
                        effective_arg_tags=effective_arg_tags,
                        effective_kwarg_tags=effective_kwarg_tags,
                        effective_in_val_loop=effective_val,
                        effective_in_no_grad=ev.in_no_grad,
                        split_occurred_before=split_before,
                    )
                )

            if module_split_line is not None:
                ctx.module_split_lines[mod.filepath] = module_split_line
            ctx.function_split_lines.update(func_split_lines)

        return ctx


def analyze_modules(parsed_modules: list[ParsedModule]) -> ProjectAnalysisContext:
    engine = InterproceduralDFGEngine(parsed_modules)
    return engine.run()