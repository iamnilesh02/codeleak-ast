from __future__ import annotations

from dataclasses import dataclass

from ..core.dfg_taint import ProjectAnalysisContext
from ..core.models import Diagnostic, Severity, TaintTag


@dataclass
class CL005TemporalLeakageRule:
    rule_id: str = "CL005"
    name: str = "time-series-temporal-leakage"
    default_severity: Severity = Severity.ERROR

    WINDOW_METHODS = {"rolling", "ewm", "expanding", "pct_change", "diff"}

    def evaluate(self, ctx: ProjectAnalysisContext) -> list[Diagnostic]:
        diagnostics: list[Diagnostic] = []

        for enriched in ctx.enriched_events:
            ev = enriched.event

            if ev.method_name == "shift" and ev.arg_names:
                first_arg = ev.arg_names[0].strip()
                if first_arg.startswith("-"):
                    diagnostics.append(
                        Diagnostic(
                            rule_id=self.rule_id,
                            message=(
                                f"Temporal lookahead leakage: negative shift '{ev.base_obj}.shift({first_arg})' "
                                f"pulls future observations into current feature rows."
                            ),
                            filepath=enriched.filepath,
                            line=ev.line,
                            col=ev.col,
                            severity=self.default_severity,
                        )
                    )
                    continue

            if ev.method_name in self.WINDOW_METHODS:
                center_val = ev.kwarg_names.get("center", "")
                if center_val == "True":
                    diagnostics.append(
                        Diagnostic(
                            rule_id=self.rule_id,
                            message=(
                                f"Temporal lookahead leakage: '{ev.method_name}(center=True)' "
                                f"incorporates future window values into current timestamps."
                            ),
                            filepath=enriched.filepath,
                            line=ev.line,
                            col=ev.col,
                            severity=self.default_severity,
                        )
                    )
                    continue

                module_split = ctx.module_split_lines.get(enriched.filepath)
                func_split = ctx.function_split_lines.get(ev.function_qualname)
                active_split = func_split if func_split is not None else module_split
                if active_split is not None and ev.line < active_split:
                    diagnostics.append(
                        Diagnostic(
                            rule_id=self.rule_id,
                            message=(
                                f"Temporal boundary leakage: '{ev.method_name}()' computed on full "
                                f"dataset prior to train/test split, leaking boundary statistics."
                            ),
                            filepath=enriched.filepath,
                            line=ev.line,
                            col=ev.col,
                            severity=self.default_severity,
                        )
                    )
                    continue

            if any(TaintTag.TEMPORAL_LEAKED in tags for tags in enriched.effective_arg_tags):
                if ev.func_name in {"train_test_split", "TimeSeriesSplit", "fit", "fit_transform"}:
                    diagnostics.append(
                        Diagnostic(
                            rule_id=self.rule_id,
                            message=(
                                f"Temporal leakage: feature set containing lookahead-shifted values "
                                f"passed into '{ev.func_name}()'."
                            ),
                            filepath=enriched.filepath,
                            line=ev.line,
                            col=ev.col,
                            severity=self.default_severity,
                        )
                    )

        return diagnostics