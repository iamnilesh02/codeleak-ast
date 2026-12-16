from __future__ import annotations

from dataclasses import dataclass

from ..core.dfg_taint import ProjectAnalysisContext
from ..core.models import Diagnostic, Severity, TaintTag


@dataclass
class CL004LossInputMismatchRule:
    rule_id: str = "CL004"
    name: str = "activation-loss-mismatch"
    default_severity: Severity = Severity.ERROR

    LOGITS_BCE_LOSSES = {"BCEWithLogitsLoss", "binary_cross_entropy_with_logits"}
    CROSS_ENTROPY_LOSSES = {"CrossEntropyLoss", "cross_entropy"}

    def evaluate(self, ctx: ProjectAnalysisContext) -> list[Diagnostic]:
        diagnostics: list[Diagnostic] = []
        loss_instances: dict[tuple[str, str], TaintTag] = {}

        for enriched in ctx.enriched_events:
            ev = enriched.event
            if ev.func_name in self.LOGITS_BCE_LOSSES and ev.assigned_targets:
                for target in ev.assigned_targets:
                    loss_instances[(enriched.filepath, target)] = TaintTag.LOSS_LOGITS_BCE
            elif ev.func_name in self.CROSS_ENTROPY_LOSSES and ev.assigned_targets:
                for target in ev.assigned_targets:
                    loss_instances[(enriched.filepath, target)] = TaintTag.LOSS_CROSS_ENTROPY

        for enriched in ctx.enriched_events:
            ev = enriched.event
            loss_tags: set[TaintTag] = set()

            if ev.func_name in self.LOGITS_BCE_LOSSES:
                loss_tags.add(TaintTag.LOSS_LOGITS_BCE)
            if ev.func_name in self.CROSS_ENTROPY_LOSSES:
                loss_tags.add(TaintTag.LOSS_CROSS_ENTROPY)
            if ev.base_obj is None and ev.func_name:
                mapped = loss_instances.get((enriched.filepath, ev.func_name))
                if mapped:
                    loss_tags.add(mapped)

            if not loss_tags:
                continue

            first_arg_tags = enriched.effective_arg_tags[0] if enriched.effective_arg_tags else set()

            if (
                TaintTag.LOSS_LOGITS_BCE in loss_tags
                and TaintTag.ACTIVATION_SIGMOID in first_arg_tags
            ):
                diagnostics.append(
                    Diagnostic(
                        rule_id=self.rule_id,
                        message=(
                            "Loss-input mismatch: Sigmoid-activated probabilities passed into "
                            "BCEWithLogitsLoss / binary_cross_entropy_with_logits (expects raw logits)."
                        ),
                        filepath=enriched.filepath,
                        line=ev.line,
                        col=ev.col,
                        severity=self.default_severity,
                    )
                )

            if (
                TaintTag.LOSS_CROSS_ENTROPY in loss_tags
                and TaintTag.ACTIVATION_SOFTMAX in first_arg_tags
            ):
                diagnostics.append(
                    Diagnostic(
                        rule_id=self.rule_id,
                        message=(
                            "Loss-input mismatch: Softmax-activated probabilities passed into "
                            "CrossEntropyLoss / cross_entropy (expects raw unnormalized logits)."
                        ),
                        filepath=enriched.filepath,
                        line=ev.line,
                        col=ev.col,
                        severity=self.default_severity,
                    )
                )

        return diagnostics