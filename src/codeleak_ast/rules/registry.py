from __future__ import annotations

from typing import Protocol

from ..config import CodeLeakConfig
from ..core.dfg_taint import ProjectAnalysisContext
from ..core.models import Diagnostic, Severity
from .cl001_preprocessing import CL001PreprocessingLeakageRule
from .cl002_target_leak import CL002TargetLeakageRule
from .cl003_eval_nograd import CL003MissingEvalOrNoGradRule
from .cl004_loss_mismatch import CL004LossInputMismatchRule
from .cl005_temporal_leak import CL005TemporalLeakageRule
from .cl006_seed_determinism import CL006SeedDeterminismRule


class Rule(Protocol):
    rule_id: str
    name: str
    default_severity: Severity

    def evaluate(self, ctx: ProjectAnalysisContext) -> list[Diagnostic]:
        ...


def get_default_rules() -> list[Rule]:
    return [
        CL001PreprocessingLeakageRule(),
        CL002TargetLeakageRule(),
        CL003MissingEvalOrNoGradRule(),
        CL004LossInputMismatchRule(),
        CL005TemporalLeakageRule(),
        CL006SeedDeterminismRule(),
    ]


class RuleEngine:
    def __init__(
        self,
        rules: list[Rule] | None = None,
        config: CodeLeakConfig | None = None,
    ) -> None:
        self.rules = rules if rules is not None else get_default_rules()
        self.config = config if config is not None else CodeLeakConfig()

    def run(self, ctx: ProjectAnalysisContext) -> list[Diagnostic]:
        ignores_by_file = {
            mod.filepath: mod.ignored_lines
            for mod in ctx.modules
        }
        raw_diagnostics: list[Diagnostic] = []

        for rule in self.rules:
            if rule.rule_id.upper() in self.config.ignore_rules:
                continue
            raw_diagnostics.extend(rule.evaluate(ctx))

        filtered: list[Diagnostic] = []
        seen: set[tuple[str, str, int, int]] = set()

        for diag in raw_diagnostics:
            rule_upper = diag.rule_id.upper()
            if rule_upper in self.config.ignore_rules:
                continue

            file_ignores = ignores_by_file.get(diag.filepath, {})
            line_ignores = file_ignores.get(diag.line, set())
            if "*" in line_ignores or rule_upper in line_ignores:
                continue

            severity = diag.severity
            if rule_upper in self.config.severity_overrides:
                override_str = self.config.severity_overrides[rule_upper]
                if override_str in {Severity.ERROR.value, Severity.WARNING.value}:
                    severity = Severity(override_str)

            dedup_key = (diag.filepath, rule_upper, diag.line, diag.col)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            filtered.append(
                Diagnostic(
                    rule_id=rule_upper,
                    message=diag.message,
                    filepath=diag.filepath,
                    line=diag.line,
                    col=diag.col,
                    severity=severity,
                )
            )

        filtered.sort(key=lambda d: (d.filepath, d.line, d.col, d.rule_id))
        return filtered