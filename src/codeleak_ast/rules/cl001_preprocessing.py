from __future__ import annotations

from dataclasses import dataclass

from ..core.dfg_taint import ProjectAnalysisContext
from ..core.models import Diagnostic, Severity, TaintTag


@dataclass
class CL001PreprocessingLeakageRule:
    rule_id: str = "CL001"
    name: str = "pre-split-preprocessing-leakage"
    default_severity: Severity = Severity.ERROR

    FIT_METHODS = {"fit", "fit_transform"}
    SPLIT_FUNCTIONS = {
        "train_test_split",
        "KFold",
        "StratifiedKFold",
        "GroupKFold",
        "TimeSeriesSplit",
    }

    def evaluate(self, ctx: ProjectAnalysisContext) -> list[Diagnostic]:
        diagnostics: list[Diagnostic] = []

        for enriched in ctx.enriched_events:
            ev = enriched.event
            is_direct_fit = ev.method_name in self.FIT_METHODS
            callee_fits_unsplit = (
                enriched.resolved_function is not None
                and TaintTag.PREPROCESSOR_FITTED_UNSPLIT
                in enriched.resolved_function.param_sink_tags.get(0, set())
            )

            if not is_direct_fit and not callee_fits_unsplit:
                continue

            first_arg_tags = enriched.effective_arg_tags[0] if enriched.effective_arg_tags else set()
            if TaintTag.SPLIT_TRAIN_DATA in first_arg_tags:
                continue

            has_unsplit_tag = TaintTag.UNSPLIT_DATA in first_arg_tags
            module_split = ctx.module_split_lines.get(enriched.filepath)
            func_split = ctx.function_split_lines.get(ev.function_qualname)
            active_split = func_split if func_split is not None else module_split
            before_split = active_split is not None and ev.line < active_split

            if has_unsplit_tag or before_split:
                target_label = (
                    f"{ev.base_obj}.{ev.method_name}()"
                    if is_direct_fit and ev.base_obj
                    else f"{ev.func_name}()"
                )
                diagnostics.append(
                    Diagnostic(
                        rule_id=self.rule_id,
                        message=(
                            f"Train/test preprocessing leakage: '{target_label}' "
                            f"fitted on unsplit dataset prior to train/test split."
                        ),
                        filepath=enriched.filepath,
                        line=ev.line,
                        col=ev.col,
                        severity=self.default_severity,
                    )
                )

        return diagnostics