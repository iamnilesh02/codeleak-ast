from __future__ import annotations

from dataclasses import dataclass, field

from .models import CallEvent, FunctionSummary, ParsedModule


@dataclass
class CallEdge:
    caller: str
    callee: str
    filepath: str
    line: int
    col: int


@dataclass
class CallGraph:
    modules: dict[str, ParsedModule] = field(default_factory=dict)
    functions: dict[str, FunctionSummary] = field(default_factory=dict)
    edges: list[CallEdge] = field(default_factory=list)
    adjacency: dict[str, set[str]] = field(default_factory=dict)
    reverse_adjacency: dict[str, set[str]] = field(default_factory=dict)
    _short_name_index: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def build(cls, parsed_modules: list[ParsedModule]) -> CallGraph:
        graph = cls()
        for mod in parsed_modules:
            graph.modules[mod.module_name] = mod
            for qualname, summary in mod.functions.items():
                graph.functions[qualname] = summary
                graph.adjacency.setdefault(qualname, set())
                graph.reverse_adjacency.setdefault(qualname, set())
                short_name = qualname.split(".")[-1]
                graph._short_name_index.setdefault(short_name, []).append(qualname)

        for mod in parsed_modules:
            for event in mod.events:
                resolved = graph.resolve_callee(event, mod)
                if resolved and resolved in graph.functions:
                    caller = event.function_qualname
                    if caller not in graph.functions:
                        graph.functions[caller] = FunctionSummary(
                            qualname=caller,
                            filepath=mod.filepath,
                            line=1,
                            param_names=[],
                        )
                    graph.adjacency.setdefault(caller, set()).add(resolved)
                    graph.reverse_adjacency.setdefault(resolved, set()).add(caller)
                    graph.edges.append(
                        CallEdge(
                            caller=caller,
                            callee=resolved,
                            filepath=mod.filepath,
                            line=event.line,
                            col=event.col,
                        )
                    )

        return graph

    def resolve_callee(self, event: CallEvent, mod: ParsedModule) -> str | None:
        candidate = event.resolved_callee
        if candidate in self.functions:
            return candidate

        local_qual = f"{mod.module_name}.{candidate}"
        if local_qual in self.functions:
            return local_qual

        if event.base_obj is None and event.func_name:
            same_mod_func = f"{mod.module_name}.{event.func_name}"
            if same_mod_func in self.functions:
                return same_mod_func

        for known_qual in self.functions:
            if candidate and known_qual.endswith(f".{candidate}"):
                return known_qual

        leaf = candidate.split(".")[-1] if candidate else event.func_name
        matches = self._short_name_index.get(leaf, [])
        if len(matches) == 1:
            return matches[0]

        return None

    def bottom_up_order(self) -> list[str]:
        visited: set[str] = set()
        visiting: set[str] = set()
        order: list[str] = []

        def dfs(node: str) -> None:
            if node in visited or node in visiting:
                return
            visiting.add(node)
            for callee in sorted(self.adjacency.get(node, set())):
                dfs(callee)
            visiting.remove(node)
            visited.add(node)
            order.append(node)

        for func_qualname in sorted(self.functions.keys()):
            dfs(func_qualname)

        return order

    def get_callees(self, func_qualname: str) -> set[str]:
        return set(self.adjacency.get(func_qualname, set()))

    def get_callers(self, func_qualname: str) -> set[str]:
        return set(self.reverse_adjacency.get(func_qualname, set()))