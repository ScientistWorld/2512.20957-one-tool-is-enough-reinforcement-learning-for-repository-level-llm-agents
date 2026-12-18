"""`jump`: resolve a symbol used in a file to the code that defines it.

A static, language-server-style resolver over a repository snapshot:
LEGB scope lookup, absolute and relative imports (including re-exports and
``from m import *``), module attributes, ``self``/``cls``/``super()`` receivers,
receivers typed by constructor calls or annotations, and member lookup along
base classes. Only files inside the snapshot are visible; anything that
resolves outside it (stdlib, third-party, builtins) is reported as not found.

Usage::

    tool = JumpTool(snapshot)
    result = tool.jump("separability_matrix", "astropy/modeling/tests/test_separable.py")
    result.ok, result.text, result.def_path, result.def_qualname
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from functools import lru_cache

from .store import Snapshot, normalize_path

MAX_DEPTH = 12


@dataclass
class JumpResult:
    ok: bool
    text: str
    symbol: str
    file_path: str
    def_path: str | None = None
    def_qualname: str | None = None
    kind: str | None = None  # function | class | module | assignment
    start_line: int | None = None
    end_line: int | None = None


@dataclass
class Binding:
    kind: str  # def | import | importfrom | assign | param | star
    node: ast.AST | None = None
    module: str | None = None
    name: str | None = None
    level: int = 0
    value: ast.AST | None = None
    annotation: ast.AST | None = None


@dataclass
class Scope:
    node: ast.AST
    kind: str  # module | class | function
    bindings: dict[str, Binding] = field(default_factory=dict)
    stars: list[Binding] = field(default_factory=list)


@dataclass
class Target:
    path: str
    node: ast.AST | None
    kind: str  # function | class | module | assignment


@dataclass
class Occurrence:
    node: ast.AST
    kind: str  # name | attr | def | alias
    scopes: tuple[Scope, ...]
    line: int
    col: int
    symbol: str = ""


class ModuleInfo:
    def __init__(self, path: str, source: str) -> None:
        self.path = path
        self.source = source
        self.lines = source.split("\n")
        try:
            self.tree: ast.Module | None = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            self.tree = None
        self.qualnames: dict[int, str] = {}
        self.scope_of: dict[int, Scope] = {}
        self.module_scope = Scope(self.tree or ast.Module(body=[], type_ignores=[]), "module")
        if self.tree is not None:
            self.module_scope.bindings, self.module_scope.stars = _collect(self.tree.body)
            self._index(self.tree, [])

    def _index(self, node: ast.AST, prefix: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = prefix + [child.name]
                self.qualnames[id(child)] = ".".join(qual)
                self._index(child, qual)
            else:
                self._index(child, prefix)

    def scope(self, node: ast.AST) -> Scope:
        key = id(node)
        if key not in self.scope_of:
            if isinstance(node, ast.ClassDef):
                b, s = _collect(node.body)
                self.scope_of[key] = Scope(node, "class", b, s)
            else:
                b, s = _collect(node.body)
                for arg in _all_args(node.args):
                    b.setdefault(arg.arg, Binding("param", node=arg, annotation=arg.annotation))
                self.scope_of[key] = Scope(node, "function", b, s)
        return self.scope_of[key]


def _all_args(args: ast.arguments) -> list[ast.arg]:
    out = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    if args.vararg:
        out.append(args.vararg)
    if args.kwarg:
        out.append(args.kwarg)
    return out


def _collect(body: list[ast.stmt]) -> tuple[dict[str, Binding], list[Binding]]:
    bindings: dict[str, Binding] = {}
    stars: list[Binding] = []

    def add(name: str, b: Binding) -> None:
        # first definition wins for defs/classes/imports; later plain assignments
        # do not override a def (keeps `foo = decorator(foo)` resolving to the def)
        if name in bindings and bindings[name].kind in ("def",) and b.kind == "assign":
            return
        bindings[name] = b

    def walk(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                add(st.name, Binding("def", node=st))
            elif isinstance(st, ast.Import):
                for alias in st.names:
                    if alias.asname:
                        add(alias.asname, Binding("import", node=st, module=alias.name, name=None))
                    else:
                        top = alias.name.split(".")[0]
                        add(top, Binding("import", node=st, module=top, name=None))
            elif isinstance(st, ast.ImportFrom):
                for alias in st.names:
                    if alias.name == "*":
                        stars.append(Binding("star", node=st, module=st.module or "", level=st.level))
                        continue
                    add(
                        alias.asname or alias.name,
                        Binding("importfrom", node=st, module=st.module or "", name=alias.name, level=st.level),
                    )
            elif isinstance(st, ast.Assign):
                for tgt in st.targets:
                    for n in _target_names(tgt):
                        add(n, Binding("assign", node=st, value=st.value))
            elif isinstance(st, ast.AnnAssign):
                for n in _target_names(st.target):
                    add(n, Binding("assign", node=st, value=st.value, annotation=st.annotation))
            elif isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                walk(st.body)
                walk(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                walk(st.body)
            elif isinstance(st, ast.Try) or (hasattr(ast, "TryStar") and isinstance(st, ast.TryStar)):
                walk(st.body)
                for h in st.handlers:
                    walk(h.body)
                walk(st.orelse)
                walk(st.finalbody)

    walk(body)
    return bindings, stars


def _target_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in node.elts:
            out.extend(_target_names(elt))
        return out
    return []


@lru_cache(maxsize=4096)
def _module_info(path: str, sha: str, source: str) -> ModuleInfo:
    return ModuleInfo(path, source)


class JumpTool:
    def __init__(
        self,
        snapshot: Snapshot,
        max_function_lines: int = 150,
        max_class_lines: int = 80,
    ) -> None:
        self.snap = snapshot
        self.max_function_lines = max_function_lines
        self.max_class_lines = max_class_lines
        self.modules: dict[str, str] = {}
        for path in snapshot.paths():
            for name in _module_names(path):
                self.modules.setdefault(name, path)

    # ------------------------------------------------------------------ api
    def jump(self, symbol: str, file_path: str, index: int | None = None) -> JumpResult:
        file_path = normalize_path(str(file_path))
        symbol = str(symbol).strip()
        if "." in symbol and not symbol.startswith("."):
            symbol = symbol.rsplit(".", 1)[-1]
        if not symbol.isidentifier():
            return self._fail(symbol, file_path, f'"{symbol}" is not a valid Python symbol.')
        if not self.snap.exists(file_path):
            return self._fail(symbol, file_path, f'File "{file_path}" does not exist in the repository.')
        mod = self.module(file_path)
        if mod is None or mod.tree is None:
            return self._fail(symbol, file_path, f'File "{file_path}" could not be parsed.')
        occs = self._occurrences(mod, symbol)
        if not occs:
            return self._fail(symbol, file_path, f'Symbol "{symbol}" is not referred to in {file_path}.')
        if index is not None:
            if not (0 <= index < len(occs)):
                return self._fail(
                    symbol, file_path,
                    f'Index {index} is out of range: "{symbol}" occurs {len(occs)} time(s) in {file_path}.',
                )
            candidates = [occs[index]]
        else:
            candidates = occs[:40]
        for occ in candidates:
            try:
                target = self._resolve_occurrence(mod, occ, 0)
            except RecursionError:
                target = None
            if target is not None:
                return self._render(symbol, file_path, target)
        return self._fail(
            symbol, file_path,
            f'The definition of symbol "{symbol}" cannot be located in the repository '
            f"(it may be a builtin, a third-party name, or a dynamically created attribute).",
        )

    def module(self, path: str) -> ModuleInfo | None:
        path = normalize_path(path)
        if not self.snap.exists(path):
            return None
        return _module_info(path, self.snap.sha(path), self.snap.read(path))

    def function_source(self, path: str, qualname: str) -> str | None:
        mod = self.module(path)
        if mod is None or mod.tree is None:
            return None
        for node in ast.walk(mod.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if mod.qualnames.get(id(node)) == qualname:
                    start, end = _span(node)
                    return "\n".join(mod.lines[start - 1 : end])
        return None

    def references(self, path: str, qualname: str, limit: int = 300) -> list[tuple[str, str | None, str]]:
        """Definitions referenced inside one function: [(path, qualname, kind)], deduplicated."""
        mod = self.module(path)
        if mod is None or mod.tree is None:
            return []
        node = None
        for cand in ast.walk(mod.tree):
            if isinstance(cand, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and mod.qualnames.get(id(cand)) == qualname:
                node = cand
                break
        if node is None:
            return []
        start, end = _span(node)
        seen_sym: set[tuple[str, str]] = set()
        out: list[tuple[str, str | None, str]] = []
        seen_out: set[tuple[str, str | None]] = set()
        for occ in self._occurrences(mod, None):
            if not (start <= occ.line <= end) or occ.node is node:
                continue
            key = (occ.kind, occ.symbol)
            if key in seen_sym:
                continue
            seen_sym.add(key)
            try:
                t = self._resolve_occurrence(mod, occ, 0)
            except RecursionError:
                t = None
            if t is None or t.node is None or t.kind not in ("function", "class"):
                continue
            tm = self.module(t.path)
            q = tm.qualnames.get(id(t.node)) if tm else None
            if (t.path, q) in seen_out:
                continue
            seen_out.add((t.path, q))
            out.append((t.path, q, t.kind))
            if len(out) >= limit:
                break
        return out

    # --------------------------------------------------------- occurrences
    def _occurrences(self, mod: ModuleInfo, symbol: str | None) -> list[Occurrence]:
        """Occurrences of ``symbol`` (or of every name when ``symbol`` is None), in source order."""
        out: list[Occurrence] = []
        match = (lambda name: True) if symbol is None else (lambda name: name == symbol)

        def visit(node: ast.AST, scopes: tuple[Scope, ...]) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if match(child.name):
                        out.append(Occurrence(child, "def", scopes, child.lineno, child.col_offset, child.name))
                    # decorators, bases, defaults and annotations live in the outer scope
                    outer: list[ast.AST] = list(child.decorator_list)
                    if isinstance(child, ast.ClassDef):
                        outer += list(child.bases) + [k.value for k in child.keywords]
                    else:
                        outer += [d for d in child.args.defaults + child.args.kw_defaults if d is not None]
                        outer += [a.annotation for a in _all_args(child.args) if a.annotation is not None]
                        if child.returns is not None:
                            outer.append(child.returns)
                    for o in outer:
                        visit_expr(o, scopes)
                    inner = scopes + (mod.scope(child),)
                    for st in child.body:
                        visit_stmt(st, inner)
                    continue
                visit_stmt(child, scopes)

        def visit_stmt(node: ast.AST, scopes: tuple[Scope, ...]) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                holder = ast.Module(body=[node], type_ignores=[])
                visit(holder, scopes)
                return
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".")[-1]
                    if symbol is None or local == symbol or alias.name.split(".")[-1] == symbol:
                        out.append(Occurrence(node, "alias", scopes, node.lineno, node.col_offset, symbol or local))
                return
            if isinstance(node, ast.Name):
                if match(node.id):
                    out.append(Occurrence(node, "name", scopes, node.lineno, node.col_offset, node.id))
                return
            if isinstance(node, ast.Attribute):
                visit_stmt(node.value, scopes)
                if match(node.attr):
                    line = getattr(node, "end_lineno", node.lineno) or node.lineno
                    col = (getattr(node, "end_col_offset", 0) or 0) - len(node.attr)
                    out.append(Occurrence(node, "attr", scopes, line, col, node.attr))
                return
            if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for child in ast.iter_child_nodes(node):
                    visit_stmt(child, scopes)
                return
            for child in ast.iter_child_nodes(node):
                visit_stmt(child, scopes)

        def visit_expr(node: ast.AST, scopes: tuple[Scope, ...]) -> None:
            visit_stmt(node, scopes)

        visit(mod.tree, (mod.module_scope,))
        out.sort(key=lambda o: (o.line, o.col))
        return out

    # ----------------------------------------------------------- resolution
    def _resolve_occurrence(self, mod: ModuleInfo, occ: Occurrence, depth: int) -> Target | None:
        if occ.kind == "def":
            node = occ.node
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            return Target(mod.path, node, kind)
        if occ.kind == "alias":
            st = occ.node
            for alias in st.names:
                local = alias.asname or alias.name.split(".")[-1]
                if occ.symbol not in (local, alias.name.split(".")[-1]):
                    continue
                if isinstance(st, ast.ImportFrom):
                    b = Binding("importfrom", node=st, module=st.module or "", name=alias.name, level=st.level)
                    t = self._resolve_binding(mod, b, depth + 1)
                    if t is not None:
                        return t
                else:
                    path = self._module_path(alias.name)
                    if path:
                        return Target(path, None, "module")
            return None
        if occ.kind == "name":
            return self._resolve_name(mod, occ.node.id, occ.scopes, depth)
        if occ.kind == "attr":
            return self._resolve_attribute(mod, occ.node, occ.scopes, depth)
        return None

    def _resolve_name(self, mod: ModuleInfo, name: str, scopes: tuple[Scope, ...], depth: int) -> Target | None:
        if depth > MAX_DEPTH:
            return None
        innermost = len(scopes) - 1
        for i in range(innermost, -1, -1):
            scope = scopes[i]
            if scope.kind == "class" and i != innermost:
                continue
            b = scope.bindings.get(name)
            if b is not None:
                return self._resolve_binding(mod, b, depth + 1, scopes[: i + 1])
            if scope.kind == "module":
                for star in scope.stars:
                    path = self._resolve_module_ref(mod.path, star.module or "", star.level)
                    if path:
                        t = self._resolve_in_module(path, name, depth + 1)
                        if t is not None:
                            return t
        return None

    def _resolve_binding(
        self, mod: ModuleInfo, b: Binding, depth: int, scopes: tuple[Scope, ...] | None = None
    ) -> Target | None:
        if depth > MAX_DEPTH:
            return None
        if b.kind == "def":
            kind = "class" if isinstance(b.node, ast.ClassDef) else "function"
            return Target(mod.path, b.node, kind)
        if b.kind == "import":
            path = self._module_path(b.module or "")
            return Target(path, None, "module") if path else None
        if b.kind == "importfrom":
            base = self._resolve_module_ref(mod.path, b.module or "", b.level)
            if base is None:
                return None
            t = self._resolve_in_module(base, b.name or "", depth + 1)
            if t is not None:
                return t
            sub = self._submodule(base, b.name or "")
            return Target(sub, None, "module") if sub else None
        if b.kind == "assign":
            value = b.value
            if isinstance(value, (ast.Name, ast.Attribute)) and scopes is not None:
                t = self._infer_expr_target(mod, value, scopes, depth + 1)
                if t is not None and t.kind in ("function", "class"):
                    return t
            return Target(mod.path, b.node, "assignment")
        return None  # parameters and unknown bindings have no definition code

    def _resolve_in_module(self, path: str, name: str, depth: int) -> Target | None:
        if depth > MAX_DEPTH:
            return None
        m = self.module(path)
        if m is None or m.tree is None:
            return None
        b = m.module_scope.bindings.get(name)
        if b is not None:
            return self._resolve_binding(m, b, depth + 1, (m.module_scope,))
        for star in m.module_scope.stars:
            base = self._resolve_module_ref(path, star.module or "", star.level)
            if base and base != path:
                t = self._resolve_in_module(base, name, depth + 1)
                if t is not None:
                    return t
        sub = self._submodule(path, name)
        if sub:
            return Target(sub, None, "module")
        return None

    def _resolve_attribute(self, mod: ModuleInfo, node: ast.Attribute, scopes: tuple[Scope, ...], depth: int) -> Target | None:
        recv = self._infer_type(mod, node.value, scopes, depth + 1)
        attr = node.attr
        if recv is not None:
            kind, path, cls = recv
            if kind == "module":
                return self._resolve_in_module(path, attr, depth + 1)
            if kind in ("class", "instance", "super"):
                return self._lookup_member(path, cls, attr, depth + 1, skip_self=(kind == "super"))
        return self._fallback_member(mod, attr)

    def _fallback_member(self, mod: ModuleInfo, attr: str) -> Target | None:
        """Receiver type unknown: look for a unique-ish definition nearby."""
        if mod.tree is None:
            return None
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.ClassDef):
                for st in node.body:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and st.name == attr:
                        kind = "class" if isinstance(st, ast.ClassDef) else "function"
                        return Target(mod.path, st, kind)
        seen: set[str] = set()
        for b in list(mod.module_scope.bindings.values()):
            if b.kind not in ("import", "importfrom"):
                continue
            if b.kind == "import":
                path = self._module_path(b.module or "")
            else:
                base = self._resolve_module_ref(mod.path, b.module or "", b.level)
                path = self._submodule(base, b.name or "") if base else None
                if path is None and base is not None:
                    t = self._resolve_in_module(base, b.name or "", 2)
                    path = t.path if t is not None else None
            if not path or path in seen:
                continue
            seen.add(path)
            m = self.module(path)
            if m is None or m.tree is None:
                continue
            for node in ast.walk(m.tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == attr:
                    kind = "class" if isinstance(node, ast.ClassDef) else "function"
                    return Target(m.path, node, kind)
        return None

    def _infer_expr_target(self, mod: ModuleInfo, expr: ast.AST, scopes: tuple[Scope, ...], depth: int) -> Target | None:
        if isinstance(expr, ast.Name):
            return self._resolve_name(mod, expr.id, scopes, depth + 1)
        if isinstance(expr, ast.Attribute):
            return self._resolve_attribute(mod, expr, scopes, depth + 1)
        return None

    def _infer_type(self, mod: ModuleInfo, expr: ast.AST, scopes: tuple[Scope, ...], depth: int):
        """Return ('module', path, None) | ('class'|'instance'|'super', path, ClassDef) | None."""
        if depth > MAX_DEPTH:
            return None
        if isinstance(expr, ast.Name):
            if expr.id in ("self", "cls"):
                cls = self._enclosing_class(scopes)
                if cls is not None:
                    return ("instance" if expr.id == "self" else "class", mod.path, cls)
            b, bscopes = self._lookup_binding(expr.id, scopes)
            if b is None:
                return None
            if b.kind == "param":
                return self._type_from_annotation(mod, b.annotation, scopes, depth + 1)
            if b.kind == "assign":
                if isinstance(b.value, ast.Call):
                    return self._type_of_call(mod, b.value, bscopes, depth + 1)
                if isinstance(b.value, (ast.Name, ast.Attribute)) and b.value is not expr:
                    return self._infer_type(mod, b.value, bscopes, depth + 1)
                if b.annotation is not None:
                    return self._type_from_annotation(mod, b.annotation, bscopes, depth + 1)
                return None
            t = self._resolve_binding(mod, b, depth + 1, bscopes)
            return self._type_from_target(t)
        if isinstance(expr, ast.Attribute):
            base = self._infer_type(mod, expr.value, scopes, depth + 1)
            if base is None:
                return None
            kind, path, cls = base
            if kind == "module":
                return self._type_from_target(self._resolve_in_module(path, expr.attr, depth + 1))
            t = self._lookup_member(path, cls, expr.attr, depth + 1, skip_self=(kind == "super"))
            if t is not None and t.kind == "class":
                return ("class", t.path, t.node)
            if t is not None and t.kind == "function":
                m = self.module(t.path)
                if m is not None and isinstance(t.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if any(isinstance(d, ast.Name) and d.id in ("property", "cached_property") for d in t.node.decorator_list):
                        return self._type_from_annotation(m, t.node.returns, (m.module_scope,), depth + 1)
            return None
        if isinstance(expr, ast.Call):
            return self._type_of_call(mod, expr, scopes, depth + 1)
        return None

    def _type_of_call(self, mod: ModuleInfo, call: ast.Call, scopes: tuple[Scope, ...], depth: int):
        func = call.func
        if isinstance(func, ast.Name) and func.id == "super":
            cls = self._enclosing_class(scopes)
            if cls is not None:
                return ("super", mod.path, cls)
            return None
        t = self._infer_expr_target(mod, func, scopes, depth + 1)
        if t is None:
            return None
        if t.kind == "class":
            return ("instance", t.path, t.node)
        if t.kind == "function" and isinstance(t.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            m = self.module(t.path)
            if m is not None and t.node.returns is not None:
                return self._type_from_annotation(m, t.node.returns, (m.module_scope,), depth + 1)
        return None

    def _type_from_annotation(self, mod: ModuleInfo, ann: ast.AST | None, scopes, depth: int):
        if ann is None or depth > MAX_DEPTH:
            return None
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            try:
                ann = ast.parse(ann.value, mode="eval").body
            except SyntaxError:
                return None
        if isinstance(ann, ast.Subscript):
            # Optional[X] / list[X] -> try the inner type for Optional/Union, else the container
            inner = ann.slice
            if isinstance(inner, ast.Tuple) and inner.elts:
                inner = inner.elts[0]
            r = self._type_from_annotation(mod, inner, scopes, depth + 1)
            return r
        if isinstance(ann, ast.BinOp):  # X | None
            return self._type_from_annotation(mod, ann.left, scopes, depth + 1)
        t = self._infer_expr_target(mod, ann, scopes, depth + 1)
        if t is not None and t.kind == "class":
            return ("instance", t.path, t.node)
        return None

    @staticmethod
    def _type_from_target(t: Target | None):
        if t is None:
            return None
        if t.kind == "module":
            return ("module", t.path, None)
        if t.kind == "class":
            return ("class", t.path, t.node)
        return None

    def _lookup_binding(self, name: str, scopes: tuple[Scope, ...]):
        innermost = len(scopes) - 1
        for i in range(innermost, -1, -1):
            s = scopes[i]
            if s.kind == "class" and i != innermost:
                continue
            if name in s.bindings:
                return s.bindings[name], scopes[: i + 1]
        return None, scopes

    @staticmethod
    def _enclosing_class(scopes: tuple[Scope, ...]) -> ast.ClassDef | None:
        for i in range(len(scopes) - 1, 0, -1):
            if scopes[i].kind == "function" and scopes[i - 1].kind == "class":
                return scopes[i - 1].node  # type: ignore[return-value]
        return None

    def _mro(self, path: str, cls: ast.ClassDef, depth: int) -> list[tuple[str, ast.ClassDef]]:
        out: list[tuple[str, ast.ClassDef]] = []
        seen: set[int] = set()

        def visit(p: str, c: ast.ClassDef, d: int) -> None:
            if id(c) in seen or d > MAX_DEPTH:
                return
            seen.add(id(c))
            out.append((p, c))
            m = self.module(p)
            if m is None:
                return
            scopes = self._scopes_for_class(m, c)
            for base in c.bases:
                t = self._infer_expr_target(m, base, scopes, d + 1)
                if t is not None and t.kind == "class" and isinstance(t.node, ast.ClassDef):
                    visit(t.path, t.node, d + 1)

        visit(path, cls, depth)
        return out

    def _scopes_for_class(self, m: ModuleInfo, cls: ast.ClassDef) -> tuple[Scope, ...]:
        # bases are evaluated in the scope enclosing the class; module scope is a good approximation
        return (m.module_scope,)

    def _lookup_member(self, path: str, cls: ast.AST | None, attr: str, depth: int, skip_self: bool = False) -> Target | None:
        if not isinstance(cls, ast.ClassDef):
            return None
        mro = self._mro(path, cls, depth)
        if skip_self:
            mro = mro[1:]
        for p, c in mro:
            m = self.module(p)
            if m is None:
                continue
            scope = m.scope(c)
            b = scope.bindings.get(attr)
            if b is not None:
                t = self._resolve_binding(m, b, depth + 1, (m.module_scope, scope))
                if t is not None:
                    return t
        # attributes assigned on self in methods (self.x = ...) -> show the assignment
        for p, c in mro:
            m = self.module(p)
            if m is None:
                continue
            for node in ast.walk(c):
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for tg in targets:
                        if isinstance(tg, ast.Attribute) and tg.attr == attr and isinstance(tg.value, ast.Name) and tg.value.id == "self":
                            return Target(p, node, "assignment")
        return None

    # ------------------------------------------------------------- modules
    def _module_path(self, dotted: str) -> str | None:
        if not dotted:
            return None
        return self.modules.get(dotted)

    def _package_of(self, path: str) -> list[str]:
        parts = path.split("/")[:-1]
        return parts

    def _resolve_module_ref(self, from_path: str, module: str, level: int) -> str | None:
        if level == 0:
            return self._module_path(module)
        pkg = self._package_of(from_path)
        if level > 1:
            pkg = pkg[: len(pkg) - (level - 1)] if level - 1 <= len(pkg) else []
        parts = pkg + (module.split(".") if module else [])
        base = "/".join(parts)
        for cand in (base + ".py", base + "/__init__.py"):
            if cand and self.snap.exists(cand):
                return cand
        if not module:
            # `from . import x` in a namespace package without __init__.py
            return (base + "/__init__.py") if base else None
        return None

    def _submodule(self, path: str | None, name: str) -> str | None:
        if not path or not name:
            return None
        if path.endswith("/__init__.py"):
            base = path[: -len("/__init__.py")]
        else:
            base = path[:-3]
        for cand in (f"{base}/{name}.py", f"{base}/{name}/__init__.py"):
            if self.snap.exists(cand):
                return cand
        return None

    # ------------------------------------------------------------ rendering
    def _render(self, symbol: str, file_path: str, target: Target) -> JumpResult:
        m = self.module(target.path)
        if m is None:
            return self._fail(symbol, file_path, f'The definition of symbol "{symbol}" cannot be located.')
        if target.kind == "module" or target.node is None:
            code = self._outline_module(m)
            return JumpResult(True, f'The definition of symbol "{symbol}" is the module:\n{code}\n'
                              f"It is defined in: {target.path}", symbol, file_path, target.path,
                              None, "module", 1, len(m.lines))
        start, end = _span(target.node)
        qual = m.qualnames.get(id(target.node))
        if target.kind == "class":
            code = self._outline_class(m, target.node)
        elif target.kind == "function":
            code = _clip(m.lines[start - 1 : end], self.max_function_lines)
        else:
            code = _clip(m.lines[start - 1 : end], 25)
            qual = None
        text = f'The definition of symbol "{symbol}" is:\n{code}\nIt is defined in: {target.path}'
        return JumpResult(True, text, symbol, file_path, target.path, qual, target.kind, start, end)

    def _outline_class(self, m: ModuleInfo, cls: ast.ClassDef) -> str:
        start, end = _span(cls)
        body_defs = [st for st in cls.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        head_end = (min(_span(d)[0] for d in body_defs) - 1) if body_defs else end
        head = m.lines[start - 1 : head_end]
        lines = head[: self.max_class_lines]
        if len(head) > self.max_class_lines:
            lines.append("    ...")
        for d in body_defs:
            sig_start, _ = _span(d)
            sig_line = d.lineno
            sig = m.lines[sig_line - 1].rstrip()
            j = sig_line
            while not sig.rstrip().endswith(":") and j < len(m.lines) and j - sig_line < 8:
                sig += " " + m.lines[j].strip()
                j += 1
            lines.append(f"{sig} ...  # line {sig_line}")
        return "\n".join(lines)

    def _outline_module(self, m: ModuleInfo) -> str:
        if m.tree is None:
            return "(unparseable module)"
        out = []
        for st in m.tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(f"def {st.name}(...)  # line {st.lineno}")
            elif isinstance(st, ast.ClassDef):
                out.append(f"class {st.name}  # line {st.lineno}")
        if not out:
            return _clip(m.lines, 40)
        return "\n".join(out[:120])

    @staticmethod
    def _fail(symbol: str, file_path: str, message: str) -> JumpResult:
        return JumpResult(False, message, symbol, file_path)


def _span(node: ast.AST) -> tuple[int, int]:
    start = node.lineno  # type: ignore[attr-defined]
    for d in getattr(node, "decorator_list", []) or []:
        start = min(start, d.lineno)
    end = getattr(node, "end_lineno", None) or start
    return start, end


def _clip(lines: list[str], limit: int) -> str:
    if len(lines) <= limit:
        return "\n".join(lines)
    return "\n".join(lines[:limit] + [f"... ({len(lines) - limit} more lines)"])


def _module_names(path: str) -> list[str]:
    if not path.endswith(".py"):
        return []
    parts = path[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return []
    names = [".".join(parts)]
    # src/ and lib/ layouts, and test trees that are put on sys.path (e.g. django's tests/)
    for i in range(1, min(len(parts), 3)):
        if parts[i - 1] in ("src", "lib", "tests", "testing", "python"):
            names.append(".".join(parts[i:]))
    return names
