"""Block-spacing style of this repository (complements `ruff format`, which does the rest of the layout).

Rules:
* a blank line before and after every block statement (if, for, while, try, with, match) inside a body,
  unless the block is the first or the last statement of that body;
* a blank line between the clauses of a block: before elif / else / except / finally;
* no nested functions (short lambdas are fine).

    python tools/block_style.py [--check] PATH...       (directories are searched for *.py files)
"""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.Match)
BODY_FIELDS = ("body", "orelse", "finalbody", "handlers", "cases")
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _bodies(tree: ast.AST) -> Iterator[list[ast.stmt]]:
    for node in ast.walk(tree):
        for name in BODY_FIELDS:
            value = getattr(node, name, None)

            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                yield value


def _first_code_line(lines: list[str], index: int) -> int:
    """Index of the first line of the comment block that directly precedes line `index` (0-based)."""

    while index > 0 and lines[index - 1].strip().startswith("#"):
        index -= 1

    return index


def _keyword_line(lines: list[str], start: int, stop: int, keyword: str) -> int | None:
    """0-based index of the first line in [start, stop) that starts with `keyword`."""
    return next((i for i in range(start, stop) if lines[i].lstrip().startswith(keyword)), None)


def _around_blocks(lines: list[str], tree: ast.AST) -> set[int]:
    points = set()

    for body in _bodies(tree):
        for position, statement in enumerate(body):
            if not isinstance(statement, BLOCKS):
                continue

            if position > 0:
                points.add(_first_code_line(lines, statement.lineno - 1))

            if position < len(body) - 1:
                points.add(statement.end_lineno)

    return points


def _clauses(node: ast.AST, lines: list[str]) -> Iterator[int | None]:
    """0-based lines of the elif / else / except / finally keywords of a block statement."""

    if isinstance(node, ast.If) and node.orelse:
        yield _keyword_line(lines, start=node.body[-1].end_lineno, stop=node.orelse[0].lineno, keyword="el")

    elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)) and node.orelse:
        yield _keyword_line(lines, start=node.body[-1].end_lineno, stop=node.orelse[0].lineno, keyword="else")

    elif isinstance(node, (ast.Try, ast.TryStar)):
        yield from (handler.lineno - 1 for handler in node.handlers)
        previous = (node.handlers or node.body)[-1].end_lineno

        if node.orelse:
            yield _keyword_line(lines, start=previous, stop=node.orelse[0].lineno, keyword="else")
            previous = node.orelse[-1].end_lineno

        if node.finalbody:
            yield _keyword_line(lines, start=previous, stop=node.finalbody[0].lineno, keyword="finally")


def _between_clauses(lines: list[str], tree: ast.AST) -> set[int]:
    return {
        _first_code_line(lines, line) for node in ast.walk(tree) for line in _clauses(node, lines) if line is not None
    }


def missing_blank_lines(source: str) -> list[int]:
    """0-based line indices before which a blank line is missing."""
    lines, tree = source.splitlines(), ast.parse(source)
    points = _around_blocks(lines, tree) | _between_clauses(lines, tree)
    return sorted(i for i in points if 0 < i < len(lines) and lines[i - 1].strip() and lines[i].strip())


def nested_functions(source: str) -> list[str]:
    tree = ast.parse(source)
    return [
        f"{outer.name}:{inner.lineno} {inner.name}"
        for outer in ast.walk(tree)
        if isinstance(outer, FUNCTIONS)
        for inner in ast.walk(outer)
        if inner is not outer and isinstance(inner, FUNCTIONS)
    ]


def fixed(source: str) -> str:
    lines = source.splitlines(keepends=True)

    for index in reversed(missing_blank_lines(source)):
        lines.insert(index, "\n")

    return "".join(lines)


def python_files(paths: list[str]) -> list[Path]:
    files = []

    for path in map(Path, paths):
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]

    return files


def problems(path: Path) -> list[str]:
    """Style problems of one file (empty if it complies)."""
    source = path.read_text(encoding="utf-8")
    found = [f"{path}: nested function {nested}" for nested in nested_functions(source)]
    found += [f"{path}:{index + 1}: missing blank line" for index in missing_blank_lines(source)]
    return found


def main(arguments: list[str]) -> int:
    check = "--check" in arguments
    files = python_files([a for a in arguments if a != "--check"])

    if check:
        found = [problem for path in files for problem in problems(path)]
        print("\n".join(found) or f"{len(files)} files comply")
        return 1 if found else 0

    for path in files:
        source = path.read_text(encoding="utf-8")
        new_source = fixed(source)

        if new_source != source:
            ast.parse(new_source)
            path.write_text(new_source, encoding="utf-8")
            print(f"{path}: {len(missing_blank_lines(source))} blank lines inserted")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
