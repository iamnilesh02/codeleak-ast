from __future__ import annotations

from dataclasses import dataclass

from ..core.dfg_taint import ProjectAnalysisContext
from ..core.models import Diagnostic, Severity


@dataclass
class CL006SeedDeterminismRule:
    rule_id: str = "CL006"
    name: str = "unseeded-stochastic-split"
    default_severity: Severity = Severity.WARNING

    SEEDED_SPLITTERS = {
        "train_test_split",
        "KFold",
        "StratifiedKFold",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
    }

    def evaluate(self, ctx: ProjectAnalysisContext) -> list[Diagnostic]:
        diagnostics: list[Diagnostic] = []

        for enriched in ctx.enriched_events:
            ev = enriched.event
            if ev.func_name not in self.SEEDED_SPLITTERS:
                continue

            shuffle_val = ev.kwarg_names.get("shuffle", "True")
            if ev.func_name in {"KFold", "StratifiedKFold"} and "shuffle" not in ev.kwarg_names:
                continue
            if shuffle_val == "False":
                continue

            has_seed = (
                "random_state" in ev.kwarg_names
                and ev.kwarg_names["random_state"] != "None"
            )
            if not has_seed:
                diagnostics.append(
                    Diagnostic(
                        rule_id=self.rule_id,
                        message=(
                            f"Reproducibility warning: '{ev.func_name}()' called without an explicit "
                            f"'random_state', producing non-deterministic train/test partitions."
                        ),
                        filepath=enriched.filepath,
                        line=ev.line,
                        col=ev.col,
                        severity=self.default_severity,
                    )
                )

        return diagnostics