from __future__ import annotations

from dataclasses import dataclass

from ..core.dfg_taint import ProjectAnalysisContext
from ..core.models import Diagnostic, Severity, TaintTag


@dataclass
class CL003MissingEvalOrNoGradRule:
    rule_id: str = "CL003"
    name: str = "missing-eval-or-no-grad"
    default_severity: Severity = Severity.WARNING

    NON_FORWARD_METHODS = {
        "eval",
        "train",
        "to",
        "cuda",
        "cpu",
        "parameters",
        "named_parameters",
        "state_dict",
        "load_state_dict",
        "zero_grad",
        "modules",
        "children",
        "apply",
        "half",
        "float",
        "double",
        "requires_grad_",
    }

    def evaluate(self, ctx: ProjectAnalysisContext) -> list[Diagnostic]:
        diagnostics: list[Diagnostic] = []
        module_map = {m.filepath: m for m in ctx.modules}

        for enriched in ctx.enriched_events:
            if not enriched.effective_in_val_loop:
                continue

            ev = enriched.event
            called_model: str | None = None

            if ev.base_obj is None and ev.func_name:
                if ev.func_name.lower() in {"model", "net", "network", "classifier", "regressor"}:
                    called_model = ev.func_name
                elif enriched.resolved_function is None and ev.func_name[0].islower():
                    mod = module_map.get(enriched.filepath)
                    if mod and any(
                        e.base_obj == ev.func_name and e.method_name in {"eval", "train", "parameters", "to", "cuda"}
                        for e in mod.events
                    ):
                        called_model = ev.func_name
            elif ev.base_obj and ev.method_name == "forward":
                called_model = ev.base_obj
            elif (
                ev.base_obj
                and ev.method_name
                and ev.method_name not in self.NON_FORWARD_METHODS
                and ev.base_obj.lower() in {"model", "net", "network", "classifier", "regressor"}
            ):
                called_model = ev.base_obj

            if called_model is None:
                continue

            has_eval = called_model in ev.active_eval_models
            has_no_grad = enriched.effective_in_no_grad

            if not has_eval or not has_no_grad:
                missing: list[str] = []
                if not has_eval:
                    missing.append(f"'{called_model}.eval()'")
                if not has_no_grad:
                    missing.append("'torch.no_grad()'")
                missing_str = " and ".join(missing)
                diagnostics.append(
                    Diagnostic(
                        rule_id=self.rule_id,
                        message=(
                            f"Validation/inference hygiene: forward pass on '{called_model}' "
                            f"inside evaluation context without {missing_str}."
                        ),
                        filepath=enriched.filepath,
                        line=ev.line,
                        col=ev.col,
                        severity=self.default_severity,
                    )
                )

        return diagnostics