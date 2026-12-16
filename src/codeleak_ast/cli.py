from __future__ import annotations

import argparse
from pathlib import Path
import sys

from . import analyze_files
from .config import CodeLeakConfig
from .core.models import Severity
from .reporters import format_json, format_sarif, format_text

SUPPORTED_SUFFIXES = {".py", ".ipynb"}


def collect_python_files(targets: list[str], exclude_dirs: set[str]) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    missing: list[str] = []
    seen: set[Path] = set()

    for target in targets:
        p = Path(target)
        if not p.exists():
            missing.append(target)
            continue

        if p.is_file():
            resolved = p.resolve()
            if p.suffix.lower() in SUPPORTED_SUFFIXES and resolved not in seen:
                seen.add(resolved)
                files.append(p)
        elif p.is_dir():
            for candidate in sorted(p.rglob("*")):
                if not candidate.is_file() or candidate.suffix.lower() not in SUPPORTED_SUFFIXES:
                    continue
                if any(part in exclude_dirs or part.startswith(".") for part in candidate.relative_to(p).parts[:-1]):
                    continue
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    files.append(candidate)

    return files, missing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codeleak",
        description="Static AST & inter-procedural DFG taint analyzer for silent ML engineering bugs.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Python files (.py), Jupyter notebooks (.ipynb), or directories to scan.",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json", "sarif"],
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Write report output to a file path instead of stdout.",
    )
    parser.add_argument(
        "--ignore",
        type=str,
        default="",
        help="Comma-separated rule IDs to ignore (e.g. CL003,CL006).",
    )
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="Exit with code 1 only on ERROR diagnostics; ignore WARNING exit status.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = CodeLeakConfig.load()
    if args.ignore:
        cli_ignores = {r.strip().upper() for r in args.ignore.split(",") if r.strip()}
        config.ignore_rules.update(cli_ignores)
    if args.errors_only:
        config.fail_on_warning = False

    files, missing = collect_python_files(args.paths, config.exclude_dirs)
    if missing:
        for item in missing:
            print(f"codeleak: path not found: {item}", file=sys.stderr)
        return 2

    try:
        diagnostics = analyze_files(files, root=Path.cwd(), config=config)
    except SyntaxError as exc:
        filename = exc.filename or "<unknown>"
        line = exc.lineno or 1
        print(f"{filename}:{line}:0: [ERROR] SYNTAX {exc.msg}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"codeleak: I/O error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        rendered = format_json(diagnostics)
    elif args.format == "sarif":
        rendered = format_sarif(diagnostics)
    else:
        rendered = format_text(diagnostics)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if not diagnostics:
        return 0

    has_error = any(d.severity == Severity.ERROR for d in diagnostics)
    if has_error or config.fail_on_warning:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())