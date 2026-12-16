from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re


@dataclass(frozen=True)
class CellLineMapping:
    cell_index: int
    cell_line: int


@dataclass
class ExtractedNotebook:
    filepath: str
    merged_source: str
    line_map: dict[int, CellLineMapping]


_SHELL_ASSIGN_RE = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*)!(.+)$")


def _sanitize_cell_lines(raw_lines: list[str]) -> list[str]:
    sanitized: list[str] = []
    in_cell_magic = False

    for idx, line in enumerate(raw_lines):
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]

        if idx == 0 and stripped.startswith("%%"):
            in_cell_magic = True
            sanitized.append(f"{indent}# {stripped.rstrip()}")
            continue

        if in_cell_magic:
            sanitized.append(f"{indent}# {line.rstrip()}")
            continue

        if stripped.startswith(("!", "%", "?")):
            sanitized.append(f"{indent}# {stripped.rstrip()}")
            continue

        shell_match = _SHELL_ASSIGN_RE.match(line.rstrip("\r\n"))
        if shell_match:
            sanitized.append(f"{shell_match.group(1)}''  # !{shell_match.group(2)}")
            continue

        clean = line.rstrip("\r\n")
        if clean.rstrip().endswith(("?", "??")) and not clean.rstrip().endswith(("'?'", '"?"')):
            sanitized.append(f"{indent}# {stripped.rstrip()}")
            continue

        sanitized.append(clean)

    try:
        ast.parse("\n".join(sanitized))
    except SyntaxError:
        return [f"# [non-python cell] {l.rstrip()}" for l in sanitized]

    return sanitized


def extract_notebook_source(raw_json: str, filepath: str = "<notebook>") -> ExtractedNotebook:
    payload = json.loads(raw_json)
    cells = payload.get("cells", [])

    merged_lines: list[str] = []
    line_map: dict[int, CellLineMapping] = {}
    current_merged_line = 1
    code_cell_num = 0

    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        code_cell_num += 1
        source_field = cell.get("source", [])
        if isinstance(source_field, str):
            raw_lines = source_field.splitlines()
        elif isinstance(source_field, list):
            raw_lines = [str(item) for item in source_field]
        else:
            raw_lines = []

        cleaned_lines = _sanitize_cell_lines(raw_lines)
        for cell_line_idx, code_line in enumerate(cleaned_lines, start=1):
            merged_lines.append(code_line)
            line_map[current_merged_line] = CellLineMapping(
                cell_index=code_cell_num,
                cell_line=cell_line_idx,
            )
            current_merged_line += 1

        merged_lines.append("")
        current_merged_line += 1

    return ExtractedNotebook(
        filepath=filepath,
        merged_source="\n".join(merged_lines),
        line_map=line_map,
    )


def extract_notebook_file(path: str | Path) -> ExtractedNotebook:
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8")
    return extract_notebook_source(raw, filepath=str(file_path))