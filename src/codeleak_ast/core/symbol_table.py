from __future__ import annotations

from typing import Any

from .models import SymbolInfo, TaintTag


class SymbolTable:
    def __init__(self, scope_name: str = "<module>", parent: SymbolTable | None = None) -> None:
        self.scope_name = scope_name
        self.parent = parent
        self.symbols: dict[str, SymbolInfo] = {}

    def get(self, name: str) -> SymbolInfo | None:
        if name in self.symbols:
            return self.symbols[name]
        if self.parent is not None:
            return self.parent.get(name)
        return None

    def get_local(self, name: str) -> SymbolInfo | None:
        return self.symbols.get(name)

    def set(
        self,
        name: str,
        tags: set[TaintTag] | None = None,
        line: int = 0,
        metadata: dict[str, Any] | None = None,
        replace_tags: bool = False,
    ) -> SymbolInfo:
        info = self.symbols.get(name)
        if info is None:
            info = SymbolInfo(name=name, defined_line=line)
            self.symbols[name] = info
        if replace_tags:
            info.tags = set(tags) if tags else set()
        elif tags:
            info.tags.update(tags)
        if metadata:
            info.metadata.update(metadata)
        return info

    def add_tags(self, name: str, tags: set[TaintTag], line: int = 0) -> None:
        existing = self.get(name)
        if existing is not None:
            existing.tags.update(tags)
        else:
            self.set(name, tags=tags, line=line)

    def remove_tag(self, name: str, tag: TaintTag) -> None:
        existing = self.get(name)
        if existing is not None:
            existing.tags.discard(tag)

    def get_tags(self, name: str) -> set[TaintTag]:
        info = self.get(name)
        return set(info.tags) if info else set()

    def models_in_eval(self) -> set[str]:
        active: set[str] = set()
        if self.parent is not None:
            active.update(self.parent.models_in_eval())
        for name, info in self.symbols.items():
            if TaintTag.EVAL_MODE in info.tags:
                active.add(name)
        return active

    def snapshot(self) -> dict[str, set[TaintTag]]:
        merged: dict[str, set[TaintTag]] = {}
        if self.parent is not None:
            merged.update(self.parent.snapshot())
        for name, info in self.symbols.items():
            merged[name] = set(info.tags)
        return merged