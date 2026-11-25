"""Keyword-argument style of this repository.

A call to a function or class defined in this repository that passes 3 or more arguments positionally keeps only
its main parameters positional and passes the rest by keyword:
* dataclass constructors have no main parameter (every field by keyword);
* shape helpers keep their geometric arguments (`MAIN_PARAMETERS`);
* other functions, methods and classes keep their first argument.

    python tools/keyword_arguments.py [--fix] PATH...       (directories are searched for *.py files)
"""

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

MIN_POSITIONAL = 3
"""Calls with fewer positional arguments are left alone."""
MAIN_PARAMETERS = {
    "_box_between": 3,
    "_hollow_between": 3,
    "_zone": 2,
    "_panel_between": 0,
    "box": 2,
    "ellipsoid": 2,
    "cylinder_between": 2,
    "cylinder_along": 2,
    "hollow_box": 2,
    "_template": 2,
    "trace": 2,
    "from_numpy": 2,
}
"""Positional (main) parameters by callee name, where they differ from the default."""


@dataclass(frozen=True)
class Callee:
    name: str
    params: tuple[str, ...]
    main: int


@dataclass(frozen=True)
class Violation:
    path: Path
    call: ast.Call
    callee: Callee


def module_name(path: Path, root: Path) -> str:
    return ".".join(path.resolve().relative_to(root.resolve()).with_suffix("").parts)


def _is_dataclass(node: ast.ClassDef) -> bool:
    decorators = [d.func if isinstance(d, ast.Call) else d for d in node.decorator_list]
    return any(isinstance(d, ast.Name) and d.id == "dataclass" for d in decorators)


def _params(function: ast.FunctionDef, drop_first: bool) -> tuple[str, ...] | None:
    if function.args.vararg is not None:
        return None

    names = tuple(a.arg for a in function.args.posonlyargs + function.args.args)
    return names[1:] if drop_first else names


def _is_static(function: ast.FunctionDef) -> bool:
    return any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in function.decorator_list)


def _main(name: str, default: int) -> int:
    return MAIN_PARAMETERS.get(name, default)


class Symbols:
    """Functions, classes, methods and imports of the scanned modules."""

    def __init__(self) -> None:
        self.callables: dict[tuple[str, str], Callee] = {}
        self.methods: dict[tuple[str, str, str], Callee] = {}
        self.imports: dict[str, dict[str, tuple[str, str]]] = {}

    def add_module(self, module: str, tree: ast.Module) -> None:
        self.imports[module] = {}

        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                self.imports[module].update({a.asname or a.name: (node.module, a.name) for a in node.names})

            elif isinstance(node, ast.FunctionDef):
                self._add_function(module, node)

            elif isinstance(node, ast.ClassDef) and not node.bases:
                self._add_class(module, node)

    def _add_function(self, module: str, node: ast.FunctionDef) -> None:
        params = _params(node, drop_first=False)

        if params is not None:
            self.callables[(module, node.name)] = Callee(
                name=node.name, params=params, main=_main(node.name, default=1)
            )

    def _add_class(self, module: str, node: ast.ClassDef) -> None:
        functions = {f.name: f for f in node.body if isinstance(f, ast.FunctionDef)}

        if _is_dataclass(node):
            fields = tuple(
                s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
            )
            self.callables[(module, node.name)] = Callee(name=node.name, params=fields, main=0)

        elif "__init__" in functions:
            params = _params(functions["__init__"], drop_first=True)

            if params is not None:
                self.callables[(module, node.name)] = Callee(name=node.name, params=params, main=1)

        for name, function in functions.items():
            params = _params(function, drop_first=not _is_static(function))

            if params is not None:
                self.methods[(module, node.name, name)] = Callee(name=name, params=params, main=_main(name, default=1))

    def resolve(self, module: str, name: str) -> tuple[str, str] | None:
        if (module, name) in self.callables or any(key[:2] == (module, name) for key in self.methods):
            return module, name

        return self.imports.get(module, {}).get(name)

    def unique_method(self, name: str) -> Callee | None:
        """The project method of that name, if all project methods of that name share one signature."""
        candidates = [callee for (_, _, method), callee in self.methods.items() if method == name]
        return candidates[0] if len({c.params for c in candidates}) == 1 else None


class CallFinder(ast.NodeVisitor):
    """Calls to project callables that pass non-main arguments positionally."""

    def __init__(self, symbols: Symbols, module: str, path: Path) -> None:
        self.symbols, self.module, self.path = symbols, module, path
        self.classes: list[str] = []
        self.violations: list[Violation] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.classes.append(node.name)
        self.generic_visit(node)
        self.classes.pop()

    def visit_Call(self, node: ast.Call) -> None:
        callee = self._callee(node) if len(node.args) >= MIN_POSITIONAL else None

        if callee is not None and callee.main < len(node.args) <= len(callee.params):
            self.violations.append(Violation(path=self.path, call=node, callee=callee))

        self.generic_visit(node)

    def _callee(self, call: ast.Call) -> Callee | None:
        if any(isinstance(a, ast.Starred) for a in call.args):
            return None

        func, current = call.func, self.classes[-1] if self.classes else None

        if isinstance(func, ast.Name):
            key = (self.module, current) if func.id == "cls" else self.symbols.resolve(self.module, func.id)
            return self.symbols.callables.get(key) if key else None

        if not isinstance(func, ast.Attribute):
            return None

        return self._method(func, current)

    def _method(self, func: ast.Attribute, current: str | None) -> Callee | None:
        owner = func.value.id if isinstance(func.value, ast.Name) else None

        if owner in ("self", "cls") and current:
            return self.symbols.methods.get((self.module, current, func.attr))

        key = self.symbols.resolve(self.module, owner) if owner else None

        if key is not None:
            return self.symbols.methods.get((*key, func.attr))

        return self.symbols.unique_method(func.attr)


def violations(paths: list[Path], root: Path) -> list[Violation]:
    trees = {path: ast.parse(path.read_text(encoding="utf-8")) for path in paths}
    symbols = Symbols()

    for path, tree in trees.items():
        symbols.add_module(module_name(path, root), tree)

    found = []

    for path, tree in trees.items():
        finder = CallFinder(symbols, module=module_name(path, root), path=path)
        finder.visit(tree)
        found += finder.violations

    return found


def _character_column(line: str, byte_offset: int) -> int:
    return len(line.encode("utf-8")[:byte_offset].decode("utf-8"))


def fixed(source: str, file_violations: list[Violation]) -> str:
    """Source with `parameter=` inserted before every argument that should be passed by keyword."""
    lines = source.splitlines(keepends=True)
    insertions = []

    for violation in file_violations:
        for index, argument in enumerate(violation.call.args[violation.callee.main :], start=violation.callee.main):
            line = argument.lineno - 1
            column = _character_column(lines[line], argument.col_offset)
            insertions.append((line, column, f"{violation.callee.params[index]}="))

    for line, column, text in sorted(insertions, reverse=True):
        lines[line] = lines[line][:column] + text + lines[line][column:]

    return "".join(lines)


def python_files(paths: list[str]) -> list[Path]:
    files = []

    for path in map(Path, paths):
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]

    return files


def main(arguments: list[str]) -> int:
    fix = "--fix" in arguments
    found = violations(python_files([a for a in arguments if a != "--fix"]), root=Path.cwd())

    for violation in found:
        print(
            f"{violation.path}:{violation.call.lineno}: {violation.callee.name}() keeps "
            f"{violation.callee.main} positional argument(s), got {len(violation.call.args)}"
        )

    if fix:
        for path in sorted({v.path for v in found}):
            source = fixed(path.read_text(encoding="utf-8"), [v for v in found if v.path == path])
            ast.parse(source)
            path.write_text(source, encoding="utf-8")

    return 1 if found and not fix else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
