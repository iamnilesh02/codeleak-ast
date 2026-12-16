from __future__ import annotations

from dataclasses import dataclass

from ..core.dfg_taint import ProjectAnalysisContext
from ..core.models import Diagnostic, Severity, TaintTag


@dataclass
class CL002TargetLeakageRule:
    rule_id: str = "CL002"
    name: str = "pre-split-target-leakage"
    default_severity: Severity = Severity.ERROR

    LEAK_SINKS = {
        "fit",
        "fit_transform",
        "transform",
        "corr",
        "corrwith",
        "mutual_info_classif",
        "mutual_info_regression",
        "f_classif",
        "f_regression",
        "chi2",
        "SelectKBest",
        "SelectPercentile",
        "RFE",
        "RFECV",
    }
    ALLOWED_SINKS = {
        "train_test_split",
        "split",
        "KFold",
        "StratifiedKFold",
        "GroupKFold",
        "TimeSeriesSplit",
    }

    def evaluate(self, ctx: ProjectAnalysisContext) -> list[Diagnostic]:
        diagnostics: list[Diagnostic] = []

        for enriched in ctx.enriched_events:
            ev = enriched.event
            if ev.func_name in self.ALLOWED_SINKS or ev.method_name in self.ALLOWED_SINKS:
                continue

            is_sink = ev.method_name in self.LEAK_SINKS or ev.func_name in self.LEAK_SINKS
            if not is_sink:
                continue

            all_tags = list(enriched.effective_arg_tags) + list(enriched.effective_kwarg_tags.values())
            y_present = any(TaintTag.TARGET_VARIABLE in tags for tags in all_tags)
            any_split_data = any(
                TaintTag.SPLIT_TRAIN_DATA in tags or TaintTag.SPLIT_TEST_DATA in tags
                for tags in all_tags
            )

            if y_present and not any_split_data and not enriched.split_occurred_before:
                op_name = ev.method_name or ev.func_name
                diagnostics.append(
                    Diagnostic(
                        rule_id=self.rule_id,
                        message=(
                            f"Target leakage: target variable passed into '{op_name}()' "
                            f"before train/test split."
                        ),
                        filepath=enriched.filepath,
                        line=ev.line,
                        col=ev.col,
                        severity=self.default_severity,
                    )
                )

        return diagnostics