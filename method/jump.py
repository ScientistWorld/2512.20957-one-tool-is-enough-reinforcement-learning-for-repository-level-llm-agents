"""Single-tool Python symbol-definition navigation for RepoNavigator.

The paper uses a language server. This scaled implementation follows the same
computational role with Python ASTs: parse source, build module/import/function
symbol tables, find the requested occurrence in the caller file, then return the
definition snippet for the resolved symbol.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Definition:
    file_path: str
    name: str
    qualname: str
    node: ast.AST
    kind: str

    @property
    def start_line(self) -> int:
        return int(getattr(self.node, "lineno", 1))

    @property
    def end_line(self) -> int:
        return int(getattr(self.node, "end_lineno", self.start_line))


@dataclass(frozen=True)
class Occurrence:
    symbol: str
    line: int
    col: int
    scope: tuple[str, ...]
    receiver: str | None = None


@dataclass(frozen=True)
class JumpResult:
    ok: bool
    message: str
    symbol: str
    caller_file: str
    definition_file: str | None = None
    definition_name: str | None = None
    definition_qualname: str | None = None
    code: str | None = None
    start_line: int | None = None
    end_line: int | None = None


class _ImportCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.imports: dict[str, tuple[str, str | None]] = {}

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local = alias.asname or alias.name.split(".", 1)[0]
            self.imports[local] = (alias.name, None)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            return
        module = node.module or ""
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            self.imports[local] = (module, alias.name)


class _DefinitionCollector(ast.NodeVisitor):
    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        self.definitions: dict[str, list[Definition]] = {}
        self.scope_stack: list[str] = []
        self.scope_defs: dict[tuple[str, ...], dict[str, Definition]] = {(): {}}
        self.assignments: dict[tuple[str, ...], dict[str, str]] = {}

    def _add(self, name: str, node: ast.AST, kind: str) -> Definition:
        scope = tuple(self.scope_stack)
        qualname = ".".join((*scope, name)) if scope else name
        definition = Definition(self.file_path, name, qualname, node, kind)
        self.definitions.setdefault(name, []).append(definition)
        self.scope_defs.setdefault(scope, {})[name] = definition
        return definition

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._add(node.name, node, "function")
        self.scope_stack.append(node.name)
        self.scope_defs.setdefault(tuple(self.scope_stack), {})
        self.generic_visit(node)
        self.scope_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._add(node.name, node, "class")
        self.scope_stack.append(node.name)
        self.scope_defs.setdefault(tuple(self.scope_stack), {})
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_Assign(self, node: ast.Assign) -> None:
        rhs_name = _call_or_name(node.value)
        if rhs_name:
            scope = tuple(self.scope_stack)
            table = self.assignments.setdefault(scope, {})
            for target in node.targets:
                for name in _assigned_names(target):
                    table[name] = rhs_name
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        rhs_name = _call_or_name(node.value) if node.value is not None else None
        ann_name = _annotation_name(node.annotation)
        inferred = rhs_name or ann_name
        if inferred:
            scope = tuple(self.scope_stack)
            for name in _assigned_names(node.target):
                self.assignments.setdefault(scope, {})[name] = inferred
        self.generic_visit(node)


class _OccurrenceCollector(ast.NodeVisitor):
    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.occurrences: list[Occurrence] = []
        self.scope_stack: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name == self.symbol:
            self._record(node.name, node)
        self.scope_stack.append(node.name)
        self.generic_visit(node)
        self.scope_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name == self.symbol:
            self._record(node.name, node)
        self.scope_stack.append(node.name)
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self.symbol:
            self._record(node.id, node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self.symbol:
            self._record(node.attr, node, receiver=_root_name(node.value))
        self.generic_visit(node)

    def _record(self, symbol: str, node: ast.AST, receiver: str | None = None) -> None:
        self.occurrences.append(
            Occurrence(
                symbol=symbol,
                line=int(getattr(node, "lineno", 1)),
                col=int(getattr(node, "col_offset", 0)),
                scope=tuple(self.scope_stack),
                receiver=receiver,
            )
        )


class ModuleIndex:
    def __init__(self, repo_root: str | Path) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.sources: dict[str, str] = {}
        self.trees: dict[str, ast.Module] = {}
        self.definitions: dict[str, dict[str, list[Definition]]] = {}
        self.scope_defs: dict[str, dict[tuple[str, ...], dict[str, Definition]]] = {}
        self.assignments: dict[str, dict[tuple[str, ...], dict[str, str]]] = {}
        self.imports: dict[str, dict[str, tuple[str, str | None]]] = {}
        self.modules: dict[str, str] = {}
        self._build()

    def _build(self) -> None:
        for path in sorted(self.repo_root.rglob("*.py")):
            rel = path.relative_to(self.repo_root).as_posix()
            source = path.read_text(encoding="utf-8")
            try:
                tree = ast.parse(source, filename=rel)
            except SyntaxError:
                continue
            self.sources[rel] = source
            self.trees[rel] = tree
            self.modules[_module_name(rel)] = rel

            imports = _ImportCollector()
            imports.visit(tree)
            self.imports[rel] = imports.imports

            collector = _DefinitionCollector(rel)
            collector.visit(tree)
            self.definitions[rel] = collector.definitions
            self.scope_defs[rel] = collector.scope_defs
            self.assignments[rel] = collector.assignments

    def source_segment(self, definition: Definition, max_lines: int = 120) -> str:
        lines = self.sources[definition.file_path].splitlines()
        start = max(definition.start_line - 1, 0)
        end = min(definition.end_line, start + max_lines)
        return "\n".join(lines[start:end])

    def resolve_module(self, module: str) -> str | None:
        if module in self.modules:
            return self.modules[module]
        parts = module.split(".")
        while parts:
            candidate = ".".join(parts)
            if candidate in self.modules:
                return self.modules[candidate]
            parts.pop()
        return None


class PythonJumpTool:
    """Resolve a symbol occurrence in a Python file to its definition."""

    def __init__(self, repo_root: str | Path, max_snippet_lines: int = 120) -> None:
        self.index = ModuleIndex(repo_root)
        self.max_snippet_lines = max_snippet_lines

    def jump(self, file_path: str, symbol: str, index: int = 0) -> JumpResult:
        rel_file = _normalize_rel(file_path)
        symbol = symbol.rsplit(".", 1)[-1].strip()
        if rel_file not in self.index.trees:
            return self._error(symbol, rel_file, f'File "{rel_file}" is not indexed.')
        if not symbol:
            return self._error(symbol, rel_file, "Symbol is empty.")

        occurrences = self._occurrences(rel_file, symbol)
        if index < 0 or index >= len(occurrences):
            return self._error(
                symbol,
                rel_file,
                f'Occurrence index {index} is invalid for symbol "{symbol}" '
                f"in {rel_file}; found {len(occurrences)} occurrence(s).",
            )
        occurrence = occurrences[index]
        definition = self._resolve(rel_file, symbol, occurrence)
        if definition is None:
            return self._error(
                symbol,
                rel_file,
                f'The definition of symbol "{symbol}" cannot be located.',
            )
        code = self.index.source_segment(definition, self.max_snippet_lines)
        return JumpResult(
            ok=True,
            message=f'The definition of symbol "{symbol}" is:\n{code}',
            symbol=symbol,
            caller_file=rel_file,
            definition_file=definition.file_path,
            definition_name=definition.name,
            definition_qualname=definition.qualname,
            code=code,
            start_line=definition.start_line,
            end_line=definition.end_line,
        )

    def _occurrences(self, file_path: str, symbol: str) -> list[Occurrence]:
        collector = _OccurrenceCollector(symbol)
        collector.visit(self.index.trees[file_path])
        return sorted(collector.occurrences, key=lambda occ: (occ.line, occ.col))

    def _resolve(
        self, file_path: str, symbol: str, occurrence: Occurrence
    ) -> Definition | None:
        if occurrence.receiver:
            receiver_type = self._lookup_assignment(file_path, occurrence.scope, occurrence.receiver)
            if receiver_type:
                class_def = self._resolve_name(file_path, receiver_type, occurrence.scope)
                if class_def and class_def.kind == "class":
                    member = self.index.scope_defs[file_path].get((class_def.qualname,), {}).get(symbol)
                    if member:
                        return member
                    member = self._lookup_class_member(class_def, symbol)
                    if member:
                        return member
        return self._resolve_name(file_path, symbol, occurrence.scope)

    def _lookup_assignment(
        self, file_path: str, scope: tuple[str, ...], name: str
    ) -> str | None:
        for candidate in _scope_chain(scope):
            value = self.index.assignments[file_path].get(candidate, {}).get(name)
            if value:
                return value
        return None

    def _resolve_name(
        self, file_path: str, symbol: str, scope: tuple[str, ...]
    ) -> Definition | None:
        for candidate in _scope_chain(scope):
            definition = self.index.scope_defs[file_path].get(candidate, {}).get(symbol)
            if definition:
                return definition

        imported = self.index.imports[file_path].get(symbol)
        if imported:
            module_name, imported_name = imported
            imported_file = self.index.resolve_module(module_name)
            if imported_file is None:
                return None
            target_name = imported_name or symbol
            if imported_name is None:
                module_tail = module_name.rsplit(".", 1)[-1]
                if module_tail == symbol:
                    return self._module_definition(imported_file)
            definitions = self.index.definitions[imported_file].get(target_name)
            if definitions:
                return definitions[0]

        definitions = self.index.definitions[file_path].get(symbol)
        return definitions[0] if definitions else None

    def _lookup_class_member(self, class_def: Definition, symbol: str) -> Definition | None:
        for scope, defs in self.index.scope_defs[class_def.file_path].items():
            if scope and scope[0] == class_def.qualname and symbol in defs:
                return defs[symbol]
            if scope == (class_def.name,) and symbol in defs:
                return defs[symbol]
        return None

    def _module_definition(self, file_path: str) -> Definition | None:
        defs = self.index.definitions[file_path]
        for definitions in defs.values():
            if definitions:
                return definitions[0]
        return None

    @staticmethod
    def _error(symbol: str, file_path: str, message: str) -> JumpResult:
        return JumpResult(False, message, symbol, file_path)


def _normalize_rel(path: str) -> str:
    return Path(path).as_posix().lstrip("./")


def _module_name(rel_path: str) -> str:
    path = Path(rel_path)
    parts = list(path.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _scope_chain(scope: tuple[str, ...]) -> Iterable[tuple[str, ...]]:
    for i in range(len(scope), -1, -1):
        yield scope[:i]


def _assigned_names(node: ast.AST) -> Iterable[str]:
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            yield from _assigned_names(item)


def _call_or_name(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Call):
        return _call_or_name(node.func)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _annotation_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _annotation_name(node.value)
    return None


def _root_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _root_name(node.value)
    if isinstance(node, ast.Call):
        return _root_name(node.func)
    return None
