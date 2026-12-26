"""Find imports, names and fixtures that would not resolve, without running any repository code.

The checker reads every Python file under the given folders with ``ast``. It never imports neuron_sim, tests or
examples, so running it is safe on any machine and needs only the standard library.

It reports one line per problem, ``<path>:<line>: <kind>: <message>``, and the last line of its output is
``IMPORT-CHECK <total>  <kind>=<n> ...``. The exit code is 1 when anything is found and 0 otherwise.

Kinds of problem:

    syntax        a file does not parse.
    module        an import names an in-repo module that does not exist.
    name          ``from X import n`` where X is in-repo and does not define n.
    lazy          a lazily exported name (a ``_LAZY`` map or ``__all__`` served by ``__getattr__``) points at a
                  module or attribute that does not exist.
    import-order  a module-level statement fails while the module is imported: a name taken from a module that is
                  still loading (a circular import), a name used before it is bound, or an attribute that a module
                  does not have yet. A submodule counts as an attribute of its package only when the module that
                  reads it imports it (directly or through what it imports), not when another module did.
    cycle         test modules that import each other in a loop.
    collection    a test file that pytest could not import, in pytest's own order, with the root cause.
    attr          ``x.a`` where x is bound to an in-repo module that has no attribute a.
    fixture       a test asks for a fixture that no conftest, import, parametrize mark or pytest builtin provides.
    external      a module-level import of a third-party package that pyproject.toml does not declare.
    string-ref    a dotted string given to ``patch``, ``import_module``, ``importorskip`` or
                  ``monkeypatch.setattr`` that does not resolve.
    operator      ``ops.get('<name>')`` with a name that is not in neuron_sim/ops/_manifest.py.

An import inside a try is optional when the try catches what the import would raise: a missing module raises
ModuleNotFoundError, a missing name raises ImportError (``except ModuleNotFoundError`` does not catch it).

Names a module serves through ``__getattr__`` are checked when the checker can list them: a ``_LAZY`` map, an
``__all__``, or a ``__getattr__`` made only of ``if name in <literal names>:`` / ``if name == '<name>':`` blocks
that ends with ``raise AttributeError``. Modules whose names cannot be listed are named on stderr.

How module-level code is checked: the checker replays what runs when a module is imported (imports, assignments,
class bodies, decorators, default arguments and annotations) in source order. Function bodies and
``if TYPE_CHECKING:`` blocks do not run. A module that is still loading only has the names it bound so far. The
``collection`` kind replays a whole pytest session the same way: conftest files first, then test files depth-first
in name order, with pytest's ``--import-mode=importlib`` rules.

Run it from the repository root:

    python3 -B tools/check_imports_static.py
    python3 -B tools/check_imports_static.py --kinds module,name --paths tests
    python3 -B tools/check_imports_static.py --collection --json report.json

Use it from Python:

    report = check(root, paths=('neuron_sim', 'tests'), kinds=('module', 'name'))
    report.findings, report.collection, report.counts(), report.total
"""

import argparse
import ast
import builtins
import gc
import json
import os
import sys
import time
import tomllib
import warnings
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import NamedTuple

KINDS = ('syntax', 'module', 'name', 'lazy', 'import-order', 'cycle', 'collection', 'attr',
         'fixture', 'external', 'string-ref', 'operator')
# Top-level folders importable from the repository root (pytest puts the root on sys.path).
LOCAL_ROOTS = ('neuron_sim', 'tests', 'examples', 'tools')
DEFAULT_PATHS = ('neuron_sim', 'tests', 'examples', 'tools')

# Names every module namespace has before its first line runs.
_IMPLICIT = frozenset({'__name__', '__file__', '__doc__', '__package__', '__spec__', '__loader__', '__builtins__',
                       '__cached__', '__annotations__', '__dict__'})
_BUILTINS = frozenset(dir(builtins)) | _IMPLICIT
_CLASS_IMPLICIT = frozenset({'__module__', '__qualname__'})
_FIXTURE_BUILTINS = frozenset({
    'request', 'tmp_path', 'tmp_path_factory', 'tmpdir', 'tmpdir_factory', 'monkeypatch', 'capsys', 'capfd',
    'capsysbinary', 'capfdbinary', 'caplog', 'recwarn', 'pytestconfig', 'cache', 'doctest_namespace',
    'record_property', 'record_xml_attribute', 'record_testsuite_property', 'pytester', 'testdir', 'subtests',
    'worker_id', 'testrun_uid'})
_DISTRIBUTION_IMPORTS = {'neuronx-cc': 'neuronxcc'}
_NORECURSE = ('*.egg', '.*', '_darcs', 'build', 'CVS', 'dist', 'node_modules', 'venv', '{arch}', '__pycache__')
_PATCH_CALLS = frozenset({'patch', 'mock.patch', 'unittest.mock.patch'})
_MODULE_CALLS = frozenset({'import_module', 'importlib.import_module', 'pytest.importorskip'})
_CALL_TAILS = frozenset({'patch', 'import_module', 'importorskip', 'setattr', 'delattr'})
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_TRY = (ast.Try, ast.TryStar)

# Outcomes of looking a name up in a module without running it.
_VALUE = ('v',)
_UNKNOWN = ('u',)
_UNKNOWN_SET = frozenset({_UNKNOWN})
_VALUE_SET = frozenset({_VALUE})
_MISSING = frozenset()
_NOTHING = object()
_UNREADABLE = object()


class Finding(NamedTuple):
    """One problem: its kind, the repo-relative path with ``/``, the 1-based line and a short message."""

    kind: str
    path: str
    line: int
    message: str

    def __str__(self):
        return f'{self.path}:{self.line}: {self.kind}: {self.message}'


@dataclass
class Report:
    """What :func:`check` found.

    ``findings`` holds every problem, sorted by path and line. ``collection`` holds one pair per test file that
    pytest could not import: the test file and the finding that is the root cause. ``kinds`` are the kinds that
    were checked and ``notes`` are informational lines that are not problems.
    """

    findings: list[Finding]
    collection: list[tuple[str, Finding]]
    kinds: tuple[str, ...] = KINDS
    notes: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        """Number of findings per checked kind, in the order of KINDS (kinds with no finding count 0)."""
        counts = {kind: 0 for kind in KINDS if kind in self.kinds}
        for finding in self.findings:
            counts[finding.kind] = counts.get(finding.kind, 0) + 1
        return counts

    @property
    def total(self) -> int:
        return len(self.findings)


# ---------------------------------------------------------------------------------------------------------------
# Small AST helpers.


def _dotted(node):
    """``a.b.c`` for a chain of attributes on a name, else None."""
    parts = []
    while type(node) is ast.Attribute:
        parts.append(node.attr)
        node = node.value
    if type(node) is not ast.Name:
        return None
    parts.append(node.id)
    return '.'.join(reversed(parts))


def _is_type_checking(test):
    return ((type(test) is ast.Name and test.id == 'TYPE_CHECKING')
            or (type(test) is ast.Attribute and test.attr == 'TYPE_CHECKING'))


def _if_kind(test):
    """'type_checking', 'not_type_checking', 'main' (``__name__ == '__main__'``) or None."""
    if _is_type_checking(test):
        return 'type_checking'
    if type(test) is ast.UnaryOp and type(test.op) is ast.Not and _is_type_checking(test.operand):
        return 'not_type_checking'
    if type(test) is ast.Compare and len(test.ops) == 1 and type(test.ops[0]) is ast.Eq:
        sides = (test.left, test.comparators[0])
        names = [side for side in sides if type(side) is ast.Name and side.id == '__name__']
        mains = [side for side in sides if type(side) is ast.Constant and side.value == '__main__']
        if names and mains:
            return 'main'
    return None


def _handler_names(handlers):
    """Exception class names the handlers of a try statement catch; a bare except catches BaseException."""
    names = set()
    for handler in handlers:
        if handler.type is None:
            names.add('BaseException')
            continue
        items = handler.type.elts if type(handler.type) is ast.Tuple else [handler.type]
        for item in items:
            if type(item) is ast.Name:
                names.add(item.id)
            elif type(item) is ast.Attribute:
                names.add(item.attr)
    return names


def _catches(names, exc):
    if 'Exception' in names or 'BaseException' in names or exc in names:
        return True
    return exc == 'ModuleNotFoundError' and 'ImportError' in names


def _caught_at(guards, line):
    """Exception names caught by the try bodies that hold ``line``; empty when none does."""
    caught = frozenset()
    for low, high, names in guards:
        if low <= line <= high:
            caught = caught | names
    return caught


def _toplevel(body, classes=False, guarded=frozenset(), in_class=False):
    """Yield ``(statement, guarded, in_class)`` for the statements that run when a module is imported.

    Compound statements are yielded and then entered. ``if TYPE_CHECKING:`` bodies and ``if __name__ ==
    '__main__':`` bodies are skipped. ``guarded`` holds the exception names the enclosing try statements catch
    (empty outside any try); test it with ``_catches``. Class bodies are entered only when ``classes`` is true.
    """
    for stmt in body:
        yield stmt, guarded, in_class
        kind = type(stmt)
        if kind is ast.If:
            branch = _if_kind(stmt.test)
            if branch in ('type_checking', 'main'):
                yield from _toplevel(stmt.orelse, classes, guarded, in_class)
            elif branch == 'not_type_checking':
                yield from _toplevel(stmt.body, classes, guarded, in_class)
            else:
                yield from _toplevel(stmt.body, classes, guarded, in_class)
                yield from _toplevel(stmt.orelse, classes, guarded, in_class)
        elif kind in _TRY:
            inner = guarded | _handler_names(stmt.handlers)
            yield from _toplevel(stmt.body, classes, inner, in_class)
            for handler in stmt.handlers:
                yield from _toplevel(handler.body, classes, guarded, in_class)
            yield from _toplevel(stmt.orelse, classes, guarded, in_class)
            yield from _toplevel(stmt.finalbody, classes, guarded, in_class)
        elif kind in (ast.For, ast.AsyncFor, ast.While):
            yield from _toplevel(stmt.body, classes, guarded, in_class)
            yield from _toplevel(stmt.orelse, classes, guarded, in_class)
        elif kind in (ast.With, ast.AsyncWith):
            yield from _toplevel(stmt.body, classes, guarded, in_class)
        elif kind is ast.Match:
            for case in stmt.cases:
                yield from _toplevel(case.body, classes, guarded, in_class)
        elif kind is ast.ClassDef and classes:
            yield from _toplevel(stmt.body, classes, guarded, True)


def _target_names(target, out):
    """Add the names an assignment target binds."""
    kind = type(target)
    if kind is ast.Name:
        out.append(target.id)
    elif kind in (ast.Tuple, ast.List):
        for item in target.elts:
            _target_names(item, out)
    elif kind is ast.Starred:
        _target_names(target.value, out)
    return out


def _pattern_names(pattern):
    names = []
    for node in ast.walk(pattern):
        if type(node) in (ast.MatchAs, ast.MatchStar) and node.name:
            names.append(node.name)
        elif type(node) is ast.MatchMapping and node.rest:
            names.append(node.rest)
    return names


def _literal_strings(node):
    """The strings of a literal list or tuple of strings (also joined with +), else None."""
    kind = type(node)
    if kind in (ast.List, ast.Tuple):
        values = []
        for item in node.elts:
            if type(item) is not ast.Constant or not isinstance(item.value, str):
                return None
            values.append(item.value)
        return values
    if kind is ast.BinOp and type(node.op) is ast.Add:
        left, right = _literal_strings(node.left), _literal_strings(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _string(node):
    return node.value if type(node) is ast.Constant and isinstance(node.value, str) else None


def _is_fixture_decorator(decorator):
    target = decorator.func if type(decorator) is ast.Call else decorator
    return ((type(target) is ast.Name and target.id == 'fixture')
            or (type(target) is ast.Attribute and target.attr == 'fixture'))


def _fixture_name(decorator):
    """The ``name=`` given to ``@pytest.fixture(name=...)``, else None."""
    if type(decorator) is ast.Call:
        for keyword in decorator.keywords:
            if keyword.arg == 'name':
                return _string(keyword.value)
    return None


def _is_mark(node):
    """True for ``pytest.mark.x``, ``mark.x`` and calls of them."""
    target = node.func if type(node) is ast.Call else node
    dotted = _dotted(target)
    return dotted is not None and (dotted.startswith('pytest.mark.') or dotted.startswith('mark.'))


_UNPARSED = object()


def _parametrize(node):
    """Argument names of a ``pytest.mark.parametrize(...)`` call: a set, _UNPARSED, or None if not one."""
    if type(node) is not ast.Call:
        return None
    dotted = _dotted(node.func)
    if dotted not in ('pytest.mark.parametrize', 'mark.parametrize'):
        return None
    argnames = node.args[0] if node.args else None
    for keyword in node.keywords:
        if keyword.arg == 'argnames':
            argnames = keyword.value
    text = _string(argnames) if argnames is not None else None
    if text is not None:
        return {part.strip() for part in text.split(',') if part.strip()}
    values = _literal_strings(argnames) if argnames is not None else None
    if values is not None:
        return set(values)
    return _UNPARSED


def _mark_params(node, marks):
    """Parameter names a mark expression provides: a set, or _UNPARSED when it cannot be understood."""
    params = _parametrize(node)
    if params is not None:
        return params
    if type(node) is ast.Name:
        return marks.get(node.id, _UNPARSED)
    if _is_mark(node):
        return set()
    return _UNPARSED


def _requested(function, method):
    """Names a test function asks pytest for: arguments without defaults, minus self/cls."""
    args = function.args
    positional = args.posonlyargs + args.args
    required = positional[:len(positional) - len(args.defaults)]
    static = any(type(d) is ast.Name and d.id == 'staticmethod' for d in function.decorator_list)
    if method and not static and required and positional and required[0] is positional[0]:
        required = required[1:]
    keyword = [arg for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True) if default is None]
    return [arg.arg for arg in required + keyword if arg.arg not in ('self', 'cls')]


def _chain(prefix, dotted):
    parts = dotted.split('.')
    return [prefix + '.'.join(parts[:i]) for i in range(1, len(parts) + 1)]


# ---------------------------------------------------------------------------------------------------------------
# One parsed file and the tables read from it.


class _Fixtures:
    """Fixture-related facts of one module, read from its module-level statements."""

    __slots__ = ('defs', 'refs', 'stars', 'aliases', 'modules', 'plugins', 'generate', 'tests')

    def __init__(self):
        self.defs = {}          # binding name -> name given with name=, or None
        self.refs = []          # (binding, module key, name) from in-repo from-imports
        self.stars = []         # module keys of in-repo star imports
        self.aliases = []       # (binding, name, attribute or None) from ``a = b`` and ``a = b.c``
        self.modules = {}       # name -> import specs, for aliases through a module
        self.plugins = []       # module keys listed in pytest_plugins
        self.generate = False   # defines pytest_generate_tests
        self.tests = []         # (line, test name, names that must be fixtures)


class _Module:
    """A module: its file, parse tree and the tables the checks read."""

    __slots__ = ('key', 'rel', 'path', 'is_pkg', 'namespace', 'script_dir', 'tree', 'error', 'names', 'stars',
                 'all_names', 'all_line', 'has_getattr', 'dynamic', 'lazy_map', 'lazy_sub', 'getattr_names',
                 'future_annotations',
                 'initial', 'raw_edges', 'external', 'fixtures', 'imports', 'attrs', 'calls', 'operators')

    def __init__(self, key, rel, path, is_pkg=False, namespace=False):
        self.key = key
        self.rel = rel
        self.path = path
        self.is_pkg = is_pkg
        self.namespace = namespace
        self.script_dir = None
        self.tree = None
        self.error = None
        self.names = {}
        self.stars = []
        self.all_names = None
        self.all_line = 1
        self.has_getattr = False
        self.dynamic = False
        self.lazy_map = {}
        self.lazy_sub = None
        self.getattr_names = None       # every name __getattr__ serves, when it serves a fixed list
        self.future_annotations = False
        self.initial = ()
        self.raw_edges = []
        self.external = []
        self.fixtures = None
        self.imports = []
        self.attrs = []
        self.calls = []
        self.operators = []

    @property
    def unverifiable(self):
        """True when the module serves names dynamically and the checker cannot list them."""
        if self.has_getattr:
            return not self.lazy_map and self.all_names is None and self.getattr_names is None
        return self.dynamic


class _Repo:
    """The file tree: module lookup, parsing (once per file) and name resolution without running code."""

    def __init__(self, root, python_files):
        self.root = os.path.abspath(os.fspath(root))
        self.python_files = python_files
        self._where = {}
        self._modules = {}
        self._members = {}

    # Locating modules ------------------------------------------------------------------------------------------

    def locate(self, key):
        """('package' | 'module' | 'namespace', path) for a module key, or None."""
        try:
            return self._where[key]
        except KeyError:
            pass
        found = None
        parts = key.split('.')
        if key and all(part.isidentifier() for part in parts):
            base = os.path.join(self.root, *parts)
            if os.path.isdir(base) and os.path.isfile(os.path.join(base, '__init__.py')):
                found = ('package', os.path.join(base, '__init__.py'))
            elif os.path.isfile(base + '.py'):
                found = ('module', base + '.py')
            elif os.path.isdir(base):
                found = ('namespace', base)
        self._where[key] = found
        return found

    def relpath(self, path):
        return os.path.relpath(path, self.root).replace(os.sep, '/')

    def key_of(self, path):
        """Module key of a file: its repo-relative path with dots."""
        rel = self.relpath(path)
        parts = rel[:-3].split('/')
        if parts[-1] == '__init__':
            parts.pop()
        return '.'.join(parts)

    def register(self, path):
        """Make a scanned file reachable under its key, also when the key is not importable."""
        key = self.key_of(path)
        if key not in self._where or self._where[key] is None:
            kind = 'package' if os.path.basename(path) == '__init__.py' else 'module'
            self._where[key] = (kind, path)
        return key

    def resolve_absolute(self, dotted, importer):
        """``(prefix, dotted)`` of an absolute import, with key = prefix + dotted; None when it is not in-repo.

        A file in a folder without ``__init__.py`` is a script: its folder comes first on the import path, so an
        import of a sibling file resolves there.
        """
        top = dotted.partition('.')[0]
        if importer is not None and importer.script_dir is not None:
            prefix = importer.script_dir + '.' if importer.script_dir else ''
            if self.locate(prefix + top) is not None:
                return prefix, dotted
        if top in LOCAL_ROOTS:
            return '', dotted
        return None

    @staticmethod
    def resolve_relative(level, module, importer):
        package = importer.key if (importer.is_pkg or importer.namespace) else importer.key.rpartition('.')[0]
        for _ in range(level - 1):
            if not package:
                return None
            package = package.rpartition('.')[0]
        if not package:
            return None
        return package + ('.' + module if module else '')

    def resolve_from(self, node, importer):
        """``(prefix, dotted)`` of a from-import base, None when external, _UNREADABLE when it cannot resolve."""
        if node.level:
            key = self.resolve_relative(node.level, node.module, importer)
            return ('', key) if key is not None else _UNREADABLE
        return self.resolve_absolute(node.module, importer)

    # Parsing ---------------------------------------------------------------------------------------------------

    def module(self, key):
        """The module for a key, parsed and tabulated on first use; None when no such module exists."""
        try:
            return self._modules[key]
        except KeyError:
            pass
        where = self.locate(key)
        mod = None
        if where is not None:
            kind, path = where
            if kind == 'namespace':
                mod = _Module(key, self.relpath(path), path, namespace=True)
            else:
                mod = self._parse(key, path, kind == 'package')
        self._modules[key] = mod
        return mod

    def _parse(self, key, path, is_pkg):
        mod = _Module(key, self.relpath(path), path, is_pkg=is_pkg)
        folder = os.path.dirname(path)
        if not os.path.isfile(os.path.join(folder, '__init__.py')):
            rel = os.path.relpath(folder, self.root)
            mod.script_dir = '' if rel == os.curdir else rel.replace(os.sep, '.')
        try:
            with open(path, 'rb') as handle:
                source = handle.read()
            mod.tree = ast.parse(source, filename=path)
        except (SyntaxError, ValueError) as error:
            line = getattr(error, 'lineno', None) or 1
            mod.error = Finding('syntax', mod.rel, line, f'{type(error).__name__}: {getattr(error, "msg", error)}')
            return mod
        except OSError as error:
            mod.error = Finding('syntax', mod.rel, 1, f'cannot read the file: {error.strerror}')
            return mod
        mod.dynamic = (b'globals()[' in source or b'globals().update' in source
                       or b'setattr(sys.modules' in source)
        global_names, walrus = _scan(self, mod)
        _tabulate(self, mod, global_names, walrus)
        _prune(mod.tree)
        return mod

    # Looking names up without running code ---------------------------------------------------------------------

    def member(self, key, name):
        """What ``name`` is in module ``key``: a set of ('m', key), _VALUE and _UNKNOWN; empty when missing."""
        memo_key = (key, name)
        found = self._members.get(memo_key)
        if found is not None:
            return found
        self._members[memo_key] = _UNKNOWN_SET          # a re-export loop resolves to "unknown", not "missing"
        found = self._member(key, name)
        self._members[memo_key] = found
        return found

    def _member(self, key, name):
        mod = self.module(key)
        if mod is None:
            return _UNKNOWN_SET
        if name in _IMPLICIT or (name == '__path__' and (mod.is_pkg or mod.namespace)):
            return _VALUE_SET
        sub = key + '.' + name
        if mod.namespace:
            return frozenset({('m', sub)}) if self.locate(sub) is not None else _MISSING
        if mod.error is not None:
            return _UNKNOWN_SET
        targets = mod.names.get(name)
        if targets:
            out = set()
            for target in targets:
                if target[0] == 'v':
                    out.add(_VALUE)
                elif target[0] == 'm':
                    out.add(('m', target[1]) if self.locate(target[1]) is not None else _UNKNOWN)
                else:
                    out |= (self.member(target[1], target[2]) or _UNKNOWN_SET)
            return frozenset(out)
        if self.locate(sub) is not None:
            return frozenset({('m', sub)})
        for star in mod.stars:
            if star is None:
                return _UNKNOWN_SET
            source = self.module(star)
            if source is None or source.error is not None:
                return _UNKNOWN_SET
            if source.all_names is not None:
                if name in source.all_names:
                    return self.member(star, name) or _UNKNOWN_SET
            elif not name.startswith('_'):
                found = self.member(star, name)
                if found:
                    return found
        return self._lazy_member(mod, name)

    def _lazy_member(self, mod, name):
        if not mod.has_getattr:
            return _UNKNOWN_SET if mod.dynamic else _MISSING
        entry = mod.lazy_map.get(name)
        if entry is not None:
            target, attribute, _ = entry
            if target.partition('.')[0] not in LOCAL_ROOTS or self.locate(target) is None:
                return _UNKNOWN_SET
            if attribute is None:
                return frozenset({('m', target)})
            return self.member(target, attribute) or _UNKNOWN_SET
        if mod.all_names is not None and name in mod.all_names:
            if mod.lazy_sub is not None:
                return self.member(mod.lazy_sub, name) or _UNKNOWN_SET
            return _UNKNOWN_SET
        if mod.getattr_names is not None and name in mod.getattr_names:
            return _UNKNOWN_SET
        if mod.unverifiable:
            return _UNKNOWN_SET
        return _MISSING

    def exports(self, key, name):
        """True when ``from key import *`` binds ``name``."""
        mod = self.module(key)
        if mod is None or mod.namespace or mod.error is not None:
            return False
        if mod.all_names is not None:
            return name in mod.all_names
        return not name.startswith('_')

    def module_candidates(self, specs):
        """Module keys an import binding can denote; None when one of the bindings is not a module."""
        keys = set()
        for spec in specs:
            if spec[0] == 'mod':
                if self.locate(spec[1]) is None:
                    return None
                keys.add(spec[1])
            else:
                found = self.member(spec[1], spec[2])
                if not found:
                    return None
                for outcome in found:
                    if outcome[0] != 'm':
                        return None
                    keys.add(outcome[1])
        return keys


# ---------------------------------------------------------------------------------------------------------------
# Reading one file: a single pass over every node, by scope.


def _scan(repo, mod):
    """Collect the imports, attribute chains on module names, and calls the static checks need.

    Scopes are visited one at a time with an explicit stack, so deeply nested code cannot exhaust the recursion
    limit. Each scope records the names its own import statements bind to modules and every other name it binds;
    attribute chains are kept and matched with the scope's bindings once the whole file is read. Returns the names
    declared global inside functions and the names bound at module level by ``:=``.
    """
    queue = [(mod.tree, -1, 'module')]
    scopes = []
    global_names = set()
    walrus = set()
    imports, calls, operators = mod.imports, mod.calls, mod.operators
    guards = []                         # (first line, last line, caught names) of try bodies with handlers
    position = 0
    while position < len(queue):
        node, parent, kind = queue[position]
        index = position
        position += 1
        child_parent = parent if kind == 'class' else index
        bound = {}
        others = set()
        chains = []
        if kind == 'lambda':
            stack = [node.body]
        else:
            stack = list(reversed(node.body))
        if kind in ('function', 'lambda'):
            args = node.args
            for arg in args.posonlyargs + args.args + args.kwonlyargs:
                others.add(arg.arg)
            for arg in (args.vararg, args.kwarg):
                if arg is not None:
                    others.add(arg.arg)
        while stack:
            item = stack.pop()
            t = type(item)
            if t is ast.Attribute:
                if type(item.ctx) is ast.Load:
                    attrs = [item.attr]
                    base = item.value
                    while type(base) is ast.Attribute:
                        attrs.append(base.attr)
                        base = base.value
                    if type(base) is ast.Name:
                        attrs.reverse()
                        chains.append((base.id, tuple(attrs), item.lineno))
                    else:
                        stack.append(base)
                else:
                    stack.append(item.value)
                continue
            if t is ast.Name:
                if type(item.ctx) is not ast.Load:
                    others.add(item.id)
                continue
            if t is ast.Constant:
                continue
            if t in _FUNCTIONS:
                others.add(item.name)
                stack.extend(item.decorator_list)
                args = item.args
                stack.extend(args.defaults)
                stack.extend(d for d in args.kw_defaults if d is not None)
                for arg in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
                    if arg is not None and arg.annotation is not None:
                        stack.append(arg.annotation)
                if item.returns is not None:
                    stack.append(item.returns)
                queue.append((item, child_parent, 'function'))
                continue
            if t is ast.Lambda:
                stack.extend(item.args.defaults)
                stack.extend(d for d in item.args.kw_defaults if d is not None)
                queue.append((item, child_parent, 'lambda'))
                continue
            if t is ast.ClassDef:
                others.add(item.name)
                stack.extend(item.decorator_list)
                stack.extend(item.bases)
                stack.extend(keyword.value for keyword in item.keywords)
                queue.append((item, child_parent, 'class'))
                continue
            if t is ast.Import:
                guarded = _caught_at(guards, item.lineno)
                for alias in item.names:
                    resolved = repo.resolve_absolute(alias.name, mod)
                    imports.append(('import', item.lineno, resolved, alias.name, guarded))
                    name = alias.asname or alias.name.partition('.')[0]
                    if resolved is None:
                        others.add(name)
                        continue
                    prefix, dotted = resolved
                    key = prefix + (dotted if alias.asname else dotted.partition('.')[0])
                    bound.setdefault(name, set()).add(('mod', key))
                continue
            if t is ast.ImportFrom:
                if item.module == '__future__':
                    continue
                resolved = repo.resolve_from(item, mod)
                guarded = _caught_at(guards, item.lineno)
                imports.append(('from', item.lineno, resolved, item.names, guarded))
                for alias in item.names:
                    if alias.name == '*':
                        continue
                    name = alias.asname or alias.name
                    if resolved is None or resolved is _UNREADABLE:
                        others.add(name)
                    else:
                        bound.setdefault(name, set()).add(('from', resolved[0] + resolved[1], alias.name))
                continue
            if t is ast.Global:
                others.update(item.names)
                global_names.update(item.names)
                continue
            if t is ast.Nonlocal:
                others.update(item.names)
                continue
            if t is ast.NamedExpr:
                others.add(item.target.id)
                if kind == 'module':
                    walrus.add(item.target.id)
                stack.append(item.value)
                continue
            if t in _TRY:
                caught = _handler_names(item.handlers)
                if item.body and caught:
                    guards.append((item.body[0].lineno, max(stmt.end_lineno for stmt in item.body), caught))
            elif t is ast.ExceptHandler:
                if item.name:
                    others.add(item.name)
            elif t in (ast.MatchAs, ast.MatchStar):
                if item.name:
                    others.add(item.name)
            elif t is ast.MatchMapping:
                if item.rest:
                    others.add(item.rest)
            elif t is ast.Call:
                _scan_call(item, calls, operators)
            stack.extend(ast.iter_child_nodes(item))
        scopes.append((parent, kind, bound, others, chains))

    envs = []
    seen = set()
    records = mod.attrs
    for parent, kind, bound, others, chains in scopes:
        outer = envs[parent] if parent >= 0 else {}
        if kind == 'module':
            others = others | global_names
        if bound or (others and not others.isdisjoint(outer)):
            env = dict(outer)
            for name in others:
                env.pop(name, None)
            for name, specs in bound.items():
                if name not in others:
                    env[name] = frozenset(specs)
        else:
            env = outer
        envs.append(env)
        if not env:
            continue
        for root, attrs, line in chains:
            specs = env.get(root)
            if specs is not None:
                record = (line, specs, attrs)
                if record not in seen:
                    seen.add(record)
                    records.append(record)
    return global_names, walrus


def _scan_call(node, calls, operators):
    func = node.func
    if type(func) is ast.Attribute:
        if func.attr == 'get':
            owner = func.value
            if ((type(owner) is ast.Name and owner.id == 'ops')
                    or (type(owner) is ast.Attribute and owner.attr == 'ops')):
                literal = _string(node.args[0]) if node.args else None
                if literal is not None:
                    operators.append((node.lineno, literal))
            return
        if func.attr not in _CALL_TAILS:
            return
        dotted = _dotted(func)
    elif type(func) is ast.Name:
        if func.id not in _CALL_TAILS:
            return
        dotted = func.id
    else:
        return
    if dotted in _PATCH_CALLS:
        kind = 'attribute'
    elif dotted in _MODULE_CALLS:
        kind = 'module'
    elif dotted == 'monkeypatch.setattr' and len(node.args) == 2:
        kind = 'attribute'
    elif dotted == 'monkeypatch.delattr':
        kind = 'attribute'
    else:
        return
    literal = _string(node.args[0]) if node.args else None
    if literal is None:
        return
    parts = literal.split('.')
    if parts[0] in LOCAL_ROOTS and all(part.isidentifier() for part in parts):
        calls.append((node.lineno, kind, literal))


def _prune(tree):
    """Drop function bodies once a file is read: no later step needs them, and they hold most of the memory."""
    for stmt, _, _ in _toplevel(tree.body, classes=True):
        if type(stmt) in _FUNCTIONS:
            stmt.body = []


# ---------------------------------------------------------------------------------------------------------------
# Module-level tables: bindings, lazy exports, import edges, third-party imports and fixtures.


def _tabulate(repo, mod, global_names, walrus):
    names = mod.names
    stars = mod.stars
    all_state = None                    # None: no __all__; a list; or _UNPARSED
    getattr_node = None
    fx = _Fixtures()
    marks = {}
    module_params = set()
    test_functions = []
    test_classes = []
    classes = {}
    literals = {}                       # module-level name -> its literal collection of strings, or None

    def bind(name, target):
        names.setdefault(name, []).append(target)

    for stmt, guarded, in_class in _toplevel(mod.tree.body, classes=True):
        t = type(stmt)
        if t is ast.Import:
            for alias in stmt.names:
                resolved = repo.resolve_absolute(alias.name, mod)
                if resolved is None:
                    if not _catches(guarded, 'ModuleNotFoundError'):
                        mod.external.append((stmt.lineno, alias.name.partition('.')[0]))
                    if not in_class:
                        bind(alias.asname or alias.name.partition('.')[0], _VALUE)
                    continue
                prefix, dotted = resolved
                mod.raw_edges.append((stmt.lineno, _chain(prefix, dotted), ()))
                if in_class:
                    continue
                key = prefix + (dotted if alias.asname else dotted.partition('.')[0])
                name = alias.asname or dotted.partition('.')[0]
                bind(name, ('m', key))
                fx.modules.setdefault(name, set()).add(('mod', key))
            continue
        if t is ast.ImportFrom:
            if stmt.module == '__future__':
                if any(alias.name == 'annotations' for alias in stmt.names):
                    mod.future_annotations = True
                continue
            resolved = repo.resolve_from(stmt, mod)
            if resolved is None:
                if not _catches(guarded, 'ModuleNotFoundError') and not stmt.level:
                    mod.external.append((stmt.lineno, stmt.module.partition('.')[0]))
                if not in_class:
                    for alias in stmt.names:
                        if alias.name == '*':
                            stars.append(None)
                        else:
                            bind(alias.asname or alias.name, _VALUE)
                continue
            if resolved is _UNREADABLE:
                if not in_class:
                    for alias in stmt.names:
                        if alias.name != '*':
                            bind(alias.asname or alias.name, _VALUE)
                continue
            base = resolved[0] + resolved[1]
            mod.raw_edges.append((stmt.lineno, _chain(*resolved), tuple(a.name for a in stmt.names)))
            if in_class:
                continue
            for alias in stmt.names:
                if alias.name == '*':
                    stars.append(base)
                    fx.stars.append(base)
                    continue
                name = alias.asname or alias.name
                bind(name, ('r', base, alias.name))
                fx.refs.append((name, base, alias.name))
                fx.modules.setdefault(name, set()).add(('from', base, alias.name))
            continue
        if in_class:
            continue
        if t in _FUNCTIONS:
            bind(stmt.name, _VALUE)
            if stmt.name == '__getattr__':
                getattr_node = stmt
            if stmt.name == 'pytest_generate_tests':
                fx.generate = True
            fixture = [d for d in stmt.decorator_list if _is_fixture_decorator(d)]
            if fixture:
                fx.defs[stmt.name] = _fixture_name(fixture[0])
            elif stmt.name.startswith('test'):
                test_functions.append(stmt)
        elif t is ast.ClassDef:
            bind(stmt.name, _VALUE)
            classes[stmt.name] = stmt
            if stmt.name.startswith('Test'):
                test_classes.append(stmt)
        elif t is ast.Assign:
            targets = []
            for target in stmt.targets:
                _target_names(target, targets)
            for name in targets:
                bind(name, _VALUE)
            single = stmt.targets[0].id if len(stmt.targets) == 1 and type(stmt.targets[0]) is ast.Name else None
            if '__all__' in targets:
                values = _literal_strings(stmt.value) if single == '__all__' else None
                all_state = values if values is not None else _UNPARSED
                mod.all_line = stmt.lineno
            if single is None:
                continue
            literals[single] = _string_collection(stmt.value)
            _lazy_dict(mod, single, stmt.value)
            value = stmt.value
            if type(value) is ast.Name:
                fx.aliases.append((single, value.id, None))
            elif type(value) is ast.Attribute and type(value.value) is ast.Name:
                fx.aliases.append((single, value.value.id, value.attr))
            if single == 'pytest_plugins':
                text = _string(value)
                listed = [text] if text is not None else (_literal_strings(value) or [])
                fx.plugins.extend(listed)
            elif single == 'pytestmark':
                module_params = _merge_marks(module_params, value, marks)
            else:
                params = _parametrize(value)
                if params is not None:
                    marks[single] = params
                elif _is_mark(value):
                    marks[single] = set()
        elif t is ast.AugAssign:
            for name in _target_names(stmt.target, []):
                bind(name, _VALUE)
                if name == '__all__':
                    values = _literal_strings(stmt.value)
                    if values is None or not isinstance(all_state, list):
                        all_state = _UNPARSED if (values is None or all_state is _UNPARSED) else values
                    else:
                        all_state = all_state + values
        elif t is ast.AnnAssign:
            if stmt.value is not None:
                for name in _target_names(stmt.target, []):
                    bind(name, _VALUE)
                    if name == '__all__':
                        values = _literal_strings(stmt.value)
                        all_state = values if values is not None else _UNPARSED
                        mod.all_line = stmt.lineno
        elif t in (ast.For, ast.AsyncFor):
            for name in _target_names(stmt.target, []):
                bind(name, _VALUE)
        elif t in (ast.With, ast.AsyncWith):
            for item in stmt.items:
                if item.optional_vars is not None:
                    for name in _target_names(item.optional_vars, []):
                        bind(name, _VALUE)
        elif t in _TRY:
            for handler in stmt.handlers:
                if handler.name:
                    bind(handler.name, _VALUE)
        elif t is ast.Match:
            for case in stmt.cases:
                for name in _pattern_names(case.pattern):
                    bind(name, _VALUE)
        elif t is ast.Delete:
            for target in stmt.targets:
                if type(target) is ast.Name:
                    names.pop(target.id, None)
        elif t is ast.TypeAlias:
            bind(stmt.name.id, _VALUE)
        elif t is ast.Expr:
            call = stmt.value
            if (type(call) is ast.Call and type(call.func) is ast.Attribute and _dotted(call.func.value) == '__all__'
                    and all_state is not None):
                extra = None
                if call.func.attr == 'append' and len(call.args) == 1 and _string(call.args[0]) is not None:
                    extra = [_string(call.args[0])]
                elif call.func.attr == 'extend' and len(call.args) == 1:
                    extra = _literal_strings(call.args[0])
                if extra is not None and isinstance(all_state, list):
                    all_state = all_state + extra
                else:
                    all_state = _UNPARSED

    for name in global_names | walrus:
        names.setdefault(name, [_VALUE])
    mod.all_names = frozenset(all_state) if isinstance(all_state, list) else None
    if getattr_node is not None:
        mod.has_getattr = True
        mod.lazy_sub = _lazy_submodule(repo, mod, getattr_node)
        mod.getattr_names = _getattr_names(mod, getattr_node, literals)
    else:
        mod.lazy_map = {}
    initial = set(_IMPLICIT) | global_names
    if mod.is_pkg:
        initial.add('__path__')
    mod.initial = tuple(initial)

    fx.plugins = [plugin for plugin in fx.plugins if plugin.partition('.')[0] in LOCAL_ROOTS]
    if PurePosixPath(mod.rel).name and _matches(repo.python_files, PurePosixPath(mod.rel).name):
        _collect_tests(fx, test_functions, test_classes, classes, marks, module_params)
    mod.fixtures = fx


def _lazy_dict(mod, name, value):
    """Record a module-level dict literal that maps names to ``(module, attribute or None)`` pairs."""
    if type(value) is not ast.Dict or not value.keys:
        return
    entries = {}
    for key, item in zip(value.keys, value.values, strict=True):
        label = _string(key) if key is not None else None
        if (label is None or type(item) is not ast.Tuple or len(item.elts) != 2
                or _string(item.elts[0]) is None):
            return
        second = item.elts[1]
        if type(second) is not ast.Constant or not (second.value is None or isinstance(second.value, str)):
            return
        entries[label] = (item.elts[0].value, second.value, key.lineno)
    mod.lazy_map.update(entries)


def _string_collection(node):
    """The strings of a literal tuple, list or set of strings, also wrapped in tuple(), set() or frozenset()."""
    if (type(node) is ast.Call and type(node.func) is ast.Name and node.func.id in ('tuple', 'set', 'frozenset')
            and len(node.args) == 1 and not node.keywords):
        node = node.args[0]
    if type(node) is ast.Set:
        node = ast.Tuple(elts=node.elts, ctx=ast.Load())
    return _literal_strings(node)


def _getattr_names(mod, function, literals):
    """Every name a module-level ``__getattr__`` serves, when its body has this shape; else None::

        def __getattr__(name):
            if name in _NAMES:          # a module-level literal tuple, list or set of strings, or one inline
                ...
            if name == 'other':
                ...
            raise AttributeError(...)

    Any other statement, or a body that does not end with ``raise AttributeError``, means the names are unknown.
    """
    args = function.args
    if len(args.posonlyargs + args.args) != 1 or args.vararg or args.kwarg or args.kwonlyargs:
        return None
    param = (args.posonlyargs + args.args)[0].arg
    body = [stmt for stmt in function.body if not (type(stmt) is ast.Expr and _string(stmt.value) is not None)]
    if not body or type(body[-1]) is not ast.Raise or body[-1].exc is None:
        return None
    error = body[-1].exc.func if type(body[-1].exc) is ast.Call else body[-1].exc
    if type(error) is not ast.Name or error.id != 'AttributeError':
        return None
    served = set()
    for stmt in body[:-1]:
        if type(stmt) is not ast.If or stmt.orelse:
            return None
        test = stmt.test
        if (type(test) is not ast.Compare or len(test.ops) != 1 or type(test.left) is not ast.Name
                or test.left.id != param):
            return None
        operator, right = type(test.ops[0]), test.comparators[0]
        if operator is ast.Eq and _string(right) is not None:
            served.add(_string(right))
            continue
        if operator is not ast.In:
            return None
        if type(right) is ast.Name:
            if right.id == '__all__' or len(mod.names.get(right.id, ())) != 1:
                return None
            values = literals.get(right.id)
        else:
            values = _string_collection(right)
        if values is None:
            return None
        served.update(values)
    return frozenset(served)


def _lazy_submodule(repo, mod, function):
    """The submodule a ``__getattr__`` imports and reads names from (``from P import sub; getattr(sub, name)``)."""
    imports = [node for node in ast.walk(function) if type(node) is ast.ImportFrom]
    if len(imports) != 1 or len(imports[0].names) != 1:
        return None
    node = imports[0]
    alias = node.names[0]
    bound = alias.asname or alias.name
    reads = any(type(call) is ast.Call and type(call.func) is ast.Name and call.func.id == 'getattr' and call.args
                and type(call.args[0]) is ast.Name and call.args[0].id == bound for call in ast.walk(function))
    resolved = repo.resolve_from(node, mod)
    if not reads or resolved is None or resolved is _UNREADABLE:
        return None
    key = resolved[0] + resolved[1] + '.' + alias.name
    return key if repo.locate(key) is not None else None


def _merge_marks(params, value, marks):
    if params is _UNPARSED:
        return params
    items = value.elts if type(value) in (ast.List, ast.Tuple) else [value]
    out = set(params)
    for item in items:
        found = _mark_params(item, marks)
        if found is _UNPARSED:
            return _UNPARSED
        out |= found
    return out


def _decorator_params(decorators, marks):
    """Parameter names given by a test's decorators, or _UNPARSED when a decorator cannot be understood."""
    params = set()
    for decorator in decorators:
        if type(decorator) is ast.Name and decorator.id in ('staticmethod', 'classmethod'):
            continue
        if _is_fixture_decorator(decorator):
            return _UNPARSED
        found = _mark_params(decorator, marks)
        if found is _UNPARSED:
            return _UNPARSED
        params |= found
    return params


def _class_fixtures(cls, classes, seen):
    """Fixture names defined as methods of a test class and its same-module bases; None if a base is unknown."""
    if cls.name in seen:
        return set()
    seen.add(cls.name)
    names = set()
    for base in cls.bases:
        if type(base) is ast.Name and base.id == 'object':
            continue
        if type(base) is not ast.Name or base.id not in classes:
            return None
        inherited = _class_fixtures(classes[base.id], classes, seen)
        if inherited is None:
            return None
        names |= inherited
    for stmt in cls.body:
        if type(stmt) in _FUNCTIONS:
            fixture = [d for d in stmt.decorator_list if _is_fixture_decorator(d)]
            if fixture:
                names.add(_fixture_name(fixture[0]) or stmt.name)
    return names


def _collect_tests(fx, functions, test_classes, classes, marks, module_params):
    if module_params is _UNPARSED:
        return
    for function in functions:
        params = _decorator_params(function.decorator_list, marks)
        if params is _UNPARSED:
            continue
        needed = [name for name in _requested(function, False) if name not in params and name not in module_params]
        if needed:
            fx.tests.append((function.lineno, function.name, tuple(needed)))
    for cls in test_classes:
        if any(type(stmt) in _FUNCTIONS and stmt.name == '__init__' for stmt in cls.body):
            continue
        provided = _class_fixtures(cls, classes, set())
        class_params = _decorator_params(cls.decorator_list, marks)
        if provided is None or class_params is _UNPARSED:
            continue
        for stmt in cls.body:
            if type(stmt) is ast.Assign and any(type(t) is ast.Name and t.id == 'pytestmark' for t in stmt.targets):
                class_params = _merge_marks(class_params, stmt.value, marks)
        if class_params is _UNPARSED:
            continue
        for stmt in cls.body:
            if type(stmt) not in _FUNCTIONS or not stmt.name.startswith('test'):
                continue
            if any(_is_fixture_decorator(d) for d in stmt.decorator_list):
                continue
            params = _decorator_params(stmt.decorator_list, marks)
            if params is _UNPARSED:
                continue
            known = params | class_params | module_params | provided
            needed = [name for name in _requested(stmt, True) if name not in known]
            if needed:
                fx.tests.append((stmt.lineno, f'{cls.name}.{stmt.name}', tuple(needed)))


def _matches(patterns, name):
    return any(PurePosixPath(name).match(pattern) for pattern in patterns)


# ---------------------------------------------------------------------------------------------------------------
# Replaying module-level execution.


class _Failure(Exception):
    """A module-level statement failed. ``frames`` lists (path, line) from the failing statement outwards."""

    def __init__(self, finding, exc):
        super().__init__(finding.message)
        self.finding = finding
        self.exc = exc
        self.frames = []


class _Loaded:
    """A module in the replayed ``sys.modules``: the names bound so far, and whether it is still loading."""

    __slots__ = ('key', 'mod', 'ns', 'loading', 'failed', 'open', 'deps')

    def __init__(self, key, mod):
        self.key = key
        self.mod = mod
        self.ns = {}            # name -> module key when the name is bound to an in-repo module, else None
        self.deps = set()       # module keys its own module-level code imports (loaded or already there)
        self.loading = False
        self.failed = False     # a test file that failed and stayed registered, as pytest leaves it
        self.open = False       # names may be bound in ways the checker cannot follow


class _Scope:
    __slots__ = ('module', 'local', 'extra')

    def __init__(self, module, local=None, extra=frozenset()):
        self.module = module    # the _Loaded whose globals this scope reads
        self.local = local      # class namespace, or None at module level
        self.extra = extra      # comprehension variables

    def with_extra(self, names):
        return _Scope(self.module, self.local, self.extra | names)

    def bind(self, name, value):
        if self.local is not None:
            self.local[name] = value
        else:
            self.module.ns[name] = value

    def unbind(self, name):
        target = self.local if self.local is not None else self.module.ns
        target.pop(name, None)


def _type_param_scope(node, scope):
    """The scope that also sees the type parameters of a generic class or function (``class C[T]: ...``)."""
    params = getattr(node, 'type_params', None)
    if not params:
        return scope
    return scope.with_extra(frozenset(param.name for param in params))


class _Simulator:
    """Replays imports. ``modules`` plays ``sys.modules``; it may start with modules that are already loaded."""

    def __init__(self, repo, modules=None):
        self.repo = repo
        self.modules = modules if modules is not None else {}
        self.added = []
        self._statements = {
            ast.Import: self._import, ast.ImportFrom: self._import_from, ast.FunctionDef: self._function,
            ast.AsyncFunctionDef: self._function, ast.ClassDef: self._class, ast.Assign: self._assign,
            ast.AugAssign: self._augassign, ast.AnnAssign: self._annassign, ast.Expr: self._expr, ast.If: self._if,
            ast.For: self._for, ast.AsyncFor: self._for, ast.While: self._while, ast.With: self._with,
            ast.AsyncWith: self._with, ast.Try: self._try, ast.TryStar: self._try, ast.Match: self._match,
            ast.Delete: self._delete, ast.Assert: self._assert, ast.TypeAlias: self._type_alias,
        }

    # Entry points ----------------------------------------------------------------------------------------------

    def enter(self, key, keep=False):
        """Import ``key`` with its parent packages. Returns the _Failure, or None when the import works.

        With ``keep`` the module itself stays registered when it fails, partially initialised, as pytest leaves a
        test file it imported directly.
        """
        keys = key.split('.')
        try:
            for i in range(1, len(keys)):
                parent = '.'.join(keys[:i])
                if self.repo.locate(parent) is not None:
                    self._load(parent)
            loaded = self._load(key, keep)
            if loaded is None:
                mod = self.repo.module(key)
                raise _Failure(Finding('module', mod.rel if mod else key, 1, f"no module named '{key}'"),
                               'ModuleNotFoundError')
        except _Failure as failure:
            return failure
        return None

    def failure(self, kind, loaded, line, message, exc):
        return _Failure(Finding(kind, loaded.mod.rel, line, message), exc)

    # Loading modules -------------------------------------------------------------------------------------------

    def _load(self, key, keep=False):
        loaded = self.modules.get(key)
        if loaded is not None:
            return loaded
        mod = self.repo.module(key)
        if mod is None:
            return None
        if mod.error is not None:
            raise _Failure(mod.error, 'SyntaxError')
        loaded = _Loaded(key, mod)
        self.modules[key] = loaded
        self.added.append(key)
        if not mod.namespace:
            loaded.ns = dict.fromkeys(mod.initial)
            loaded.open = mod.dynamic and not mod.has_getattr
            loaded.loading = True
            try:
                self._exec(mod.tree.body, _Scope(loaded))
            except _Failure:
                if keep:
                    loaded.failed = True
                else:
                    del self.modules[key]
                raise
            finally:
                loaded.loading = False
        parent_key, _, last = key.rpartition('.')
        parent = self.modules.get(parent_key) if parent_key else None
        if parent is not None:
            parent.ns[last] = key
        return loaded

    def _import_keys(self, keys, line, scope):
        loaded = None
        deps = scope.module.deps
        for key in keys:
            deps.add(key)
            loaded = self._load(key)
            if loaded is None:
                raise self.failure('module', scope.module, line, f"no module named '{key}'", 'ModuleNotFoundError')
        return loaded

    # Statements ------------------------------------------------------------------------------------------------

    def _exec(self, body, scope):
        statements = self._statements
        for stmt in body:
            handler = statements.get(type(stmt))
            if handler is None:
                continue
            try:
                handler(stmt, scope)
            except _Failure as failure:
                frames = failure.frames
                rel = scope.module.mod.rel
                if not frames or frames[-1][0] != rel:
                    frames.append((rel, stmt.lineno))
                raise

    def _import(self, node, scope):
        for alias in node.names:
            resolved = self.repo.resolve_absolute(alias.name, scope.module.mod)
            name = alias.asname or alias.name.partition('.')[0]
            if resolved is None:
                scope.bind(name, None)
                continue
            keys = _chain(*resolved)
            self._import_keys(keys, node.lineno, scope)
            scope.bind(name, keys[-1] if alias.asname else keys[0])

    def _import_from(self, node, scope):
        if node.module == '__future__':
            return
        resolved = self.repo.resolve_from(node, scope.module.mod)
        if resolved is _UNREADABLE:
            raise self.failure('module', scope.module, node.lineno, 'relative import beyond the top-level package',
                               'ImportError')
        if resolved is None:
            for alias in node.names:
                if alias.name == '*':
                    if scope.local is None:
                        scope.module.open = True
                else:
                    scope.bind(alias.asname or alias.name, None)
            return
        keys = _chain(*resolved)
        loaded = self._import_keys(keys, node.lineno, scope)
        base = keys[-1]
        for alias in node.names:
            if alias.name == '*':
                self._star(base, loaded, node.lineno, scope)
            else:
                scope.bind(alias.asname or alias.name, self._from(base, loaded, alias.name, node.lineno, scope))

    def _from(self, base, loaded, name, line, scope):
        sub = base + '.' + name
        if name in loaded.ns:
            value = loaded.ns[name]
            if value == sub:
                scope.module.deps.add(sub)      # on its own, the import would load the submodule
            return value
        if self.repo.locate(sub) is not None:
            self._import_keys([sub], line, scope)
            return sub
        if not loaded.mod.namespace:
            found = self._lazy(loaded.mod, name, line, scope)
            if found is not _NOTHING:
                return found
        if loaded.open:
            return None
        if loaded.loading:
            kind = 'import-order'
            message = f"cannot import name '{name}' from partially initialised module {base} (circular import)"
        elif loaded.failed:
            kind = 'import-order'
            message = (f"cannot import name '{name}' from {base}, which failed to import earlier and stayed "
                       f'partially initialised')
        elif self.repo.member(base, name):
            kind = 'import-order'
            message = f"cannot import name '{name}' from {base}: it is not bound when this line runs"
        else:
            kind = 'name'
            message = f"cannot import name '{name}' from {base}"
        raise self.failure(kind, scope.module, line, message, 'ImportError')

    def _star(self, base, loaded, line, scope):
        mod = loaded.mod
        if mod.namespace:
            return
        if mod.all_names is not None:
            for name in sorted(mod.all_names):
                if name in loaded.ns:
                    if loaded.ns[name] == base + '.' + name:
                        scope.module.deps.add(base + '.' + name)
                    scope.bind(name, loaded.ns[name])
                elif self.repo.locate(base + '.' + name) is not None:
                    self._import_keys([base + '.' + name], line, scope)
                    scope.bind(name, base + '.' + name)
                else:
                    scope.bind(name, None)
        else:
            for name, value in list(loaded.ns.items()):
                if not name.startswith('_'):
                    scope.bind(name, value)
        if (loaded.open or mod.unverifiable) and scope.local is None:
            scope.module.open = True

    def _lazy(self, mod, name, line, scope):
        """Value of a name a module serves through ``__getattr__``; _NOTHING when it serves no such name."""
        if not mod.has_getattr:
            return None if mod.dynamic else _NOTHING
        entry = mod.lazy_map.get(name)
        if entry is not None:
            target, attribute, _ = entry
            if target.partition('.')[0] not in LOCAL_ROOTS:
                return None
            keys = _chain('', target)
            for key in keys:
                scope.module.deps.add(key)
                if self._load(key) is None:
                    raise self.failure('lazy', scope.module, line,
                                       f"lazy name '{name}' of {mod.key} points at missing module {target}",
                                       'ModuleNotFoundError')
            if attribute is None:
                return target
            return self._attribute(target, attribute, line, scope)
        if mod.all_names is not None and name in mod.all_names:
            if mod.lazy_sub is not None:
                self._import_keys(_chain('', mod.lazy_sub), line, scope)
                return self._attribute(mod.lazy_sub, name, line, scope)
            return None
        if mod.getattr_names is not None and name in mod.getattr_names:
            return None
        if mod.unverifiable:
            return None
        return _NOTHING

    def _function(self, node, scope):
        for decorator in node.decorator_list:
            self._eval(decorator, scope)
        args = node.args
        for default in args.defaults:
            self._eval(default, scope)
        for default in args.kw_defaults:
            if default is not None:
                self._eval(default, scope)
        if not scope.module.mod.future_annotations:
            inner = _type_param_scope(node, scope)
            for arg in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
                if arg is not None and arg.annotation is not None:
                    self._eval(arg.annotation, inner)
            if node.returns is not None:
                self._eval(node.returns, inner)
        scope.bind(node.name, None)

    def _class(self, node, scope):
        for decorator in node.decorator_list:
            self._eval(decorator, scope)
        inner = _type_param_scope(node, scope)
        for base in node.bases:
            self._eval(base, inner)
        for keyword in node.keywords:
            self._eval(keyword.value, inner)
        self._exec(node.body, _Scope(scope.module, local={}, extra=inner.extra))
        scope.bind(node.name, None)

    def _assign(self, node, scope):
        value = self._eval(node.value, scope)
        for target in node.targets:
            self._target(target, scope, value if type(target) is ast.Name else None)

    def _target(self, target, scope, value):
        kind = type(target)
        if kind is ast.Name:
            scope.bind(target.id, value)
        elif kind in (ast.Tuple, ast.List):
            for item in target.elts:
                self._target(item, scope, None)
        elif kind is ast.Starred:
            self._target(target.value, scope, None)
        elif kind is ast.Attribute:
            base = self._eval(target.value, scope)
            loaded = self.modules.get(base) if base is not None else None
            if loaded is not None:
                loaded.ns[target.attr] = value
        elif kind is ast.Subscript:
            self._eval(target.value, scope)
            self._eval(target.slice, scope)

    def _augassign(self, node, scope):
        target = node.target
        if type(target) is ast.Name:
            self._load_name(target.id, target.lineno, scope)
            self._eval(node.value, scope)
            scope.bind(target.id, None)
        else:
            self._eval(target.value, scope)
            if type(target) is ast.Subscript:
                self._eval(target.slice, scope)
            self._eval(node.value, scope)

    def _annassign(self, node, scope):
        value = self._eval(node.value, scope) if node.value is not None else None
        if not scope.module.mod.future_annotations:
            self._eval(node.annotation, scope)
        if node.value is not None:
            self._target(node.target, scope, value)
        elif type(node.target) is not ast.Name:
            self._eval(node.target.value, scope)

    def _expr(self, node, scope):
        self._eval(node.value, scope)

    def _assert(self, node, scope):
        self._eval(node.test, scope)

    def _type_alias(self, node, scope):
        scope.bind(node.name.id, None)

    def _if(self, node, scope):
        branch = _if_kind(node.test)
        if branch in ('type_checking', 'main'):
            self._exec(node.orelse, scope)
            return
        if branch == 'not_type_checking':
            self._exec(node.body, scope)
            return
        self._eval(node.test, scope)
        self._exec(node.body, scope)
        self._exec(node.orelse, scope)

    def _for(self, node, scope):
        self._eval(node.iter, scope)
        self._target(node.target, scope, None)
        self._exec(node.body, scope)
        self._exec(node.orelse, scope)

    def _while(self, node, scope):
        self._eval(node.test, scope)
        self._exec(node.body, scope)
        self._exec(node.orelse, scope)

    def _with(self, node, scope):
        for item in node.items:
            self._eval(item.context_expr, scope)
            if item.optional_vars is not None:
                self._target(item.optional_vars, scope, None)
        self._exec(node.body, scope)

    def _try(self, node, scope):
        caught = _handler_names(node.handlers)
        try:
            self._exec(node.body, scope)
        except _Failure as failure:
            if not _catches(caught, failure.exc):
                raise
        for handler in node.handlers:
            if handler.name:
                scope.bind(handler.name, None)
            self._exec(handler.body, scope)
        self._exec(node.orelse, scope)
        self._exec(node.finalbody, scope)

    def _match(self, node, scope):
        self._eval(node.subject, scope)
        for case in node.cases:
            for name in _pattern_names(case.pattern):
                scope.bind(name, None)
            if case.guard is not None:
                self._eval(case.guard, scope)
            self._exec(case.body, scope)

    def _delete(self, node, scope):
        for target in node.targets:
            if type(target) is ast.Name:
                scope.unbind(target.id)
            elif type(target) is ast.Attribute:
                self._eval(target.value, scope)
            elif type(target) is ast.Subscript:
                self._eval(target.value, scope)
                self._eval(target.slice, scope)

    # Expressions -----------------------------------------------------------------------------------------------

    def _eval(self, node, scope):
        """Check the names an expression reads; return the module key when it denotes an in-repo module."""
        kind = type(node)
        if kind is ast.Name:
            if type(node.ctx) is ast.Load:
                return self._load_name(node.id, node.lineno, scope)
            return None
        if kind is ast.Attribute:
            base = self._eval(node.value, scope)
            if base is None or type(node.ctx) is not ast.Load:
                return None
            return self._attribute(base, node.attr, node.lineno, scope)
        if kind is ast.Constant:
            return None
        if kind is ast.Lambda:
            for default in node.args.defaults:
                self._eval(default, scope)
            for default in node.args.kw_defaults:
                if default is not None:
                    self._eval(default, scope)
            return None
        if kind in _COMPREHENSIONS:
            names = set()
            inner = scope
            for generator in node.generators:
                self._eval(generator.iter, inner)
                names.update(_target_names(generator.target, []))
                inner = scope.with_extra(frozenset(names))
                for condition in generator.ifs:
                    self._eval(condition, inner)
            if kind is ast.DictComp:
                self._eval(node.key, inner)
                self._eval(node.value, inner)
            else:
                self._eval(node.elt, inner)
            return None
        if kind is ast.NamedExpr:
            self._eval(node.value, scope)
            target = scope if not scope.extra else _Scope(scope.module, scope.local)
            target.bind(node.target.id, None)
            return None
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self._eval(child, scope)
            elif type(child) is ast.keyword:
                self._eval(child.value, scope)
        return None

    def _load_name(self, name, line, scope):
        if name in scope.extra:
            return None
        if scope.local is not None and name in scope.local:
            return scope.local[name]
        loaded = scope.module
        if name in loaded.ns:
            return loaded.ns[name]
        if name in _BUILTINS or loaded.open:
            return None
        if scope.local is not None and name in _CLASS_IMPLICIT:
            return None
        raise self.failure('import-order', loaded, line,
                           f"name '{name}' is not defined when the module is imported", 'NameError')

    def _reaches(self, start, target):
        """True when importing ``start`` on its own loads module ``target``.

        Its parent packages are imported first, and pytest imports the conftest files of its folders before it.
        """
        parts = start.split('.')
        conftests = ['.'.join(parts[:i] + ['conftest']) for i in range(len(parts))]
        conftests = [key for key in conftests if key != start and self.repo.locate(key) is not None]
        stack = ['.'.join(parts[:i]) for i in range(1, len(parts) + 1)] + conftests
        seen = set()
        while stack:
            key = stack.pop()
            if key == target:
                return True
            if key in seen:
                continue
            seen.add(key)
            loaded = self.modules.get(key)
            if loaded is not None:
                stack.extend(loaded.deps)
        # A conftest that this replay has not imported yet may load it: pytest would import it first.
        return any(key not in self.modules for key in conftests)

    def _attribute(self, base, attr, line, scope):
        """Value of ``base.attr``. A submodule is an attribute of its package only once something imported it.

        In this replay other modules may have imported the submodule already. The access is accepted only when the
        module that runs the line loads the submodule through its own imports, so it also works when imported alone.
        """
        if attr.startswith('__') and attr.endswith('__'):
            return None
        loaded = self.modules.get(base)
        if loaded is None:
            return None
        sub = base + '.' + attr
        if attr in loaded.ns:
            value = loaded.ns[attr]
            if value != sub or self._reaches(scope.module.key, sub):
                return value
        if not loaded.mod.namespace:
            found = self._lazy(loaded.mod, attr, line, scope)
            if found is not _NOTHING:
                return found
        if loaded.open:
            return loaded.ns.get(attr)
        if self.repo.locate(sub) is not None:
            raise self.failure('import-order', scope.module, line,
                               f"module {base} has no attribute '{attr}' unless another module imported the "
                               f'submodule {sub} first: nothing this module imports loads it', 'AttributeError')
        if loaded.loading:
            kind = 'import-order'
            message = f"module {base} has no attribute '{attr}' yet: it is partially initialised (circular import)"
        elif loaded.failed:
            kind = 'import-order'
            message = (f"module {base} has no attribute '{attr}': it failed to import earlier and stayed "
                       f'partially initialised')
        elif self.repo.member(base, attr):
            kind = 'import-order'
            message = f"module {base} has no attribute '{attr}' when this line runs"
        else:
            kind = 'attr'
            message = f"module {base} has no attribute '{attr}'"
        raise self.failure(kind, scope.module, line, message, 'AttributeError')


# ---------------------------------------------------------------------------------------------------------------
# The import graph.


def _strongly_connected(nodes, successors):
    """Tarjan's algorithm without recursion. Components come out dependencies first."""
    index = {}
    low = {}
    on_stack = set()
    stack = []
    components = []
    counter = 0
    for start in nodes:
        if start in index:
            continue
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        work = [(start, iter(successors.get(start, ())))]
        while work:
            node, children = work[-1]
            descended = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(successors.get(child, ()))))
                    descended = True
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            if descended:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(component)
    return components


# ---------------------------------------------------------------------------------------------------------------
# The checks.


def _read_pyproject(root):
    path = os.path.join(root, 'pyproject.toml')
    try:
        with open(path, 'rb') as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        data = {}
    project = data.get('project', {}) if isinstance(data.get('project'), dict) else {}
    requirements = list(project.get('dependencies', []) or [])
    for group in (project.get('optional-dependencies', {}) or {}).values():
        requirements.extend(group or [])
    declared = set()
    for requirement in requirements:
        name = ''
        for char in str(requirement).strip():
            if char.isalnum() or char in '._-':
                name += char
            else:
                break
        if name:
            normal = name.lower().replace('_', '-').replace('.', '-')
            declared.add(_DISTRIBUTION_IMPORTS.get(normal, normal.replace('-', '_')))
    ini = data.get('tool', {}).get('pytest', {}).get('ini_options', {})
    testpaths = ini.get('testpaths', ['tests'])
    python_files = ini.get('python_files', ['test_*.py'])
    if isinstance(testpaths, str):
        testpaths = testpaths.split()
    if isinstance(python_files, str):
        python_files = python_files.split()
    return declared, list(testpaths), list(python_files)


class _Checker:
    def __init__(self, root, paths, kinds):
        self.root = os.path.abspath(os.fspath(root))
        self.kinds = kinds
        self.declared, self.testpaths, python_files = _read_pyproject(self.root)
        self.repo = _Repo(self.root, python_files)
        self.paths = [path for path in paths if os.path.isdir(os.path.join(self.root, path))]
        self.findings = []
        self.keys = set()
        self.notes = []

    def add(self, kind, path, line, message):
        if kind in self.kinds:
            self.findings.append(Finding(kind, path, line, message))

    def run(self):
        scanned = self._discover()
        repo = self.repo
        for key in scanned:
            mod = repo.module(key)
            if mod is not None and mod.error is not None:
                self.add('syntax', mod.rel, mod.error.line, mod.error.message)
        modules = [repo.module(key) for key in scanned]
        modules = [mod for mod in modules if mod is not None and mod.error is None]
        self._check_imports(modules)
        self._check_lazy(modules)
        self._check_attrs(modules)
        self._check_strings(modules)
        self._check_operators(modules)
        self._check_external(modules)
        collection = []
        if self.kinds & {'import-order', 'cycle', 'collection'}:
            collection = self._replay(scanned)
        if 'fixture' in self.kinds:
            self._check_fixtures(modules)
        unverifiable = sorted((mod.rel, mod.has_getattr) for mod in modules if mod.unverifiable)
        self.notes.append(f'unverifiable modules (names they serve are not checked): {len(unverifiable)}')
        for rel, lazy in unverifiable:
            why = ('__getattr__ serves names the checker cannot list' if lazy
                   else 'binds names through globals() or sys.modules')
            self.notes.append(f'  {rel}: {why}')
        unique = sorted(set(self.findings), key=lambda f: (f.path, f.line, KINDS.index(f.kind), f.message))
        return Report(unique, collection, tuple(kind for kind in KINDS if kind in self.kinds), self.notes)

    def _discover(self):
        keys = []
        for top in self.paths:
            for folder, dirs, files in os.walk(os.path.join(self.root, top)):
                dirs[:] = sorted(d for d in dirs if d != '__pycache__' and not d.startswith('.'))
                for name in sorted(files):
                    if name.endswith('.py'):
                        keys.append(self.repo.register(os.path.join(folder, name)))
        self.keys = set(keys)
        return keys

    # module, name ----------------------------------------------------------------------------------------------

    def _check_imports(self, modules):
        if not self.kinds & {'module', 'name'}:
            return
        repo = self.repo
        for mod in modules:
            for kind, line, resolved, data, caught in mod.imports:
                if resolved is None:
                    continue
                if resolved is _UNREADABLE:
                    if not _catches(caught, 'ImportError'):
                        self.add('module', mod.rel, line, 'relative import beyond the top-level package')
                    continue
                keys = _chain(*resolved)
                missing = next((key for key in keys if repo.locate(key) is None), None)
                if missing is not None:
                    if not _catches(caught, 'ModuleNotFoundError'):
                        self.add('module', mod.rel, line, f"no module named '{missing}'")
                    continue
                if kind != 'from' or _catches(caught, 'ImportError'):
                    continue
                base = keys[-1]
                for alias in data:
                    if alias.name != '*' and not repo.member(base, alias.name):
                        self.add('name', mod.rel, line, f"cannot import name '{alias.name}' from {base}")

    # lazy ------------------------------------------------------------------------------------------------------

    def _check_lazy(self, modules):
        if 'lazy' not in self.kinds:
            return
        repo = self.repo
        for mod in modules:
            if not mod.has_getattr:
                continue
            for name, (target, attribute, line) in sorted(mod.lazy_map.items()):
                if target.startswith('.'):
                    level = len(target) - len(target.lstrip('.'))
                    target = repo.resolve_relative(level, target.lstrip('.') or None, mod) or target
                if target.partition('.')[0] not in LOCAL_ROOTS:
                    continue
                if repo.locate(target) is None:
                    self.add('lazy', mod.rel, line, f"lazy name '{name}' points at missing module {target}")
                elif attribute is not None and not repo.member(target, attribute):
                    self.add('lazy', mod.rel, line,
                             f"lazy name '{name}' points at {target}.{attribute}, which {target} does not bind")
            if mod.lazy_sub is not None and mod.all_names is not None:
                for name in sorted(mod.all_names):
                    if name in mod.names or name in _IMPLICIT or name in mod.lazy_map:
                        continue
                    if not repo.member(mod.lazy_sub, name):
                        self.add('lazy', mod.rel, mod.all_line,
                                 f"__all__ name '{name}' is served from {mod.lazy_sub}, which does not bind it")

    # attr ------------------------------------------------------------------------------------------------------

    def _check_attrs(self, modules):
        if 'attr' not in self.kinds:
            return
        repo = self.repo
        for mod in modules:
            for line, specs, attrs in mod.attrs:
                candidates = repo.module_candidates(specs)
                if not candidates:
                    continue
                failures = []
                if any(self._attribute_ok(key, attrs, 0, failures) for key in sorted(candidates)):
                    continue
                key, attr = failures[0]
                self.add('attr', mod.rel, line, f"module {key} has no attribute '{attr}'")

    def _attribute_ok(self, key, attrs, position, failures):
        if position == len(attrs):
            return True
        attr = attrs[position]
        if attr.startswith('__') and attr.endswith('__'):
            return True
        found = self.repo.member(key, attr)
        if not found:
            failures.append((key, attr))
            return False
        if any(outcome[0] != 'm' for outcome in found):
            return True
        return any(self._attribute_ok(outcome[1], attrs, position + 1, failures) for outcome in sorted(found))

    # string-ref ------------------------------------------------------------------------------------------------

    def _check_strings(self, modules):
        if 'string-ref' not in self.kinds:
            return
        repo = self.repo
        for mod in modules:
            for line, kind, literal in mod.calls:
                parts = literal.split('.')
                size = len(parts)
                while size and repo.locate('.'.join(parts[:size])) is None:
                    size -= 1
                if not size:
                    self.add('string-ref', mod.rel, line, f"'{literal}' does not resolve: no module {parts[0]}")
                    continue
                key = '.'.join(parts[:size])
                rest = parts[size:]
                if not rest:
                    continue
                if kind == 'module':
                    self.add('string-ref', mod.rel, line,
                             f"'{literal}' does not resolve: no module {key}.{rest[0]}")
                elif not repo.member(key, rest[0]):
                    self.add('string-ref', mod.rel, line,
                             f"'{literal}' does not resolve: module {key} has no attribute '{rest[0]}'")

    # operator --------------------------------------------------------------------------------------------------

    def _check_operators(self, modules):
        if 'operator' not in self.kinds:
            return
        manifest = self.repo.module('neuron_sim.ops._manifest')
        if manifest is None or manifest.namespace or manifest.error is not None:
            return
        operators = None
        for stmt in manifest.tree.body:
            if (type(stmt) is ast.Assign and len(stmt.targets) == 1 and type(stmt.targets[0]) is ast.Name
                    and stmt.targets[0].id == 'OPERATORS' and type(stmt.value) is ast.Dict):
                operators = {}
                for key, value in zip(stmt.value.keys, stmt.value.values, strict=True):
                    name = _string(key) if key is not None else None
                    if name is None:
                        continue
                    topic = None
                    if type(value) is ast.Dict:
                        for field_key, field_value in zip(value.keys, value.values, strict=True):
                            if field_key is not None and _string(field_key) == 'topic':
                                topic = _string(field_value)
                    operators[name.lstrip('_')] = topic
        if operators is None:
            return
        for mod in modules:
            for line, literal in mod.operators:
                topic, _, unit = literal.rpartition('.')
                unit = unit.lstrip('_')
                if unit not in operators:
                    self.add('operator', mod.rel, line,
                             f"ops.get('{literal}'): no operator '{unit}' in neuron_sim/ops/_manifest.py")
                elif topic and operators[unit] is not None and topic != operators[unit]:
                    self.add('operator', mod.rel, line,
                             f"ops.get('{literal}'): '{unit}' belongs to topic '{operators[unit]}', not '{topic}'")

    # external --------------------------------------------------------------------------------------------------

    def _check_external(self, modules):
        if 'external' not in self.kinds:
            return
        known = set(sys.stdlib_module_names) | {'__future__'} | set(LOCAL_ROOTS) | self.declared
        for mod in modules:
            if not (mod.rel.startswith('neuron_sim/') or mod.rel.startswith('tests/')):
                continue
            for line, top in mod.external:
                if top not in known:
                    self.add('external', mod.rel, line,
                             f"module-level import of '{top}', which pyproject.toml does not declare")

    # fixture ---------------------------------------------------------------------------------------------------

    def _check_fixtures(self, modules):
        repo = self.repo
        tests = [mod for mod in modules if mod.fixtures.tests and self._is_test_file(mod.rel)]
        conftests = {}
        for mod in tests:
            conftests[mod.key] = self._conftests(mod.rel)
        keys = []
        seen = set()
        pending = [mod.key for mod in tests] + sorted({key for chain in conftests.values() for key in chain})
        aliases = {}
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            mod = repo.module(key)
            if mod is None or mod.namespace or mod.error is not None:
                continue
            seen.add(key)
            keys.append(key)
            fx = mod.fixtures
            resolved = []
            for binding, name, attribute in fx.aliases:
                if attribute is None:
                    resolved.append((binding, None, name))
                elif name in fx.modules:
                    for target in repo.module_candidates(fx.modules[name]) or ():
                        resolved.append((binding, target, attribute))
                        pending.append(target)
            aliases[key] = resolved
            pending.extend(base for _, base, _ in fx.refs)
            pending.extend(fx.stars)
            pending.extend(fx.plugins)
        bindings = {key: dict(repo.module(key).fixtures.defs) for key in keys}
        extra = {key: set() for key in keys}

        def requestable(key):
            return {explicit or name for name, explicit in bindings[key].items()} | extra[key]

        changed = True
        while changed:
            changed = False
            for key in keys:
                fx = repo.module(key).fixtures
                mine = bindings[key]
                before = (len(mine), len(extra[key]))
                for binding, base, name in fx.refs:
                    if base in bindings and name in bindings[base] and binding not in mine:
                        mine[binding] = bindings[base][name]
                for star in fx.stars:
                    if star in bindings:
                        for name, explicit in list(bindings[star].items()):
                            if name not in mine and repo.exports(star, name):
                                mine[name] = explicit
                for binding, target, name in aliases[key]:
                    source = bindings.get(target) if target is not None else mine
                    if source is not None and name in source and binding not in mine:
                        mine[binding] = source[name]
                for plugin in fx.plugins:
                    if plugin in bindings:
                        extra[key] |= requestable(plugin)
                if (len(mine), len(extra[key])) != before:
                    changed = True
        for mod in tests:
            chain = conftests[mod.key]
            if mod.fixtures.generate or any(repo.module(key).fixtures.generate for key in chain if key in bindings):
                continue
            visible = set(_FIXTURE_BUILTINS) | requestable(mod.key)
            for key in chain:
                if key in bindings:
                    visible |= requestable(key)
            for line, name, needed in mod.fixtures.tests:
                for request in needed:
                    if request not in visible:
                        self.add('fixture', mod.rel, line, f"{name} requests unknown fixture '{request}'")

    def _is_test_file(self, rel):
        name = PurePosixPath(rel).name
        if not _matches(self.repo.python_files, name):
            return False
        return any(rel.startswith(path.rstrip('/') + '/') for path in self.testpaths)

    def _conftests(self, rel):
        """Keys of the conftest.py files that apply to a file, from the root down."""
        parts = rel.split('/')[:-1]
        keys = []
        for size in range(0, len(parts) + 1):
            folder = parts[:size]
            if os.path.isfile(os.path.join(self.root, *folder, 'conftest.py')):
                key = '.'.join(folder + ['conftest'])
                self.repo.register(os.path.join(self.root, *folder, 'conftest.py'))
                keys.append(key)
        return keys

    # import-order, cycle, collection ---------------------------------------------------------------------------

    def _graph(self, scanned):
        """Module-level import edges between in-repo modules, over every module the scanned files reach."""
        repo = self.repo
        successors = {}
        lines = {}
        pending = list(reversed(scanned))
        while pending:
            key = pending.pop()
            if key in successors:
                continue
            mod = repo.module(key)
            targets = []
            successors[key] = targets
            if mod is None or mod.namespace or mod.error is not None:
                continue
            for line, keys, names in mod.raw_edges:
                found = [target for target in keys if repo.locate(target) is not None]
                if names and len(found) == len(keys):
                    base = repo.module(keys[-1])
                    for name in names:
                        if name == '*' or base is None:
                            continue
                        sub = keys[-1] + '.' + name
                        if not base.namespace and name in base.names:
                            continue
                        if repo.locate(sub) is not None:
                            found.append(sub)
                        elif not base.namespace and base.has_getattr:
                            entry = base.lazy_map.get(name)
                            if entry is not None and entry[0].partition('.')[0] in LOCAL_ROOTS:
                                found.extend(_chain('', entry[0]))
                            elif base.lazy_sub is not None and base.all_names and name in base.all_names:
                                found.append(base.lazy_sub)
                for target in found:
                    if target == key or repo.locate(target) is None:
                        continue
                    if (key, target) not in lines:
                        lines[(key, target)] = line
                        targets.append(target)
                    if target not in successors:
                        pending.append(target)
        return successors, lines

    def _replay(self, scanned):
        repo = self.repo
        successors, lines = self._graph(scanned)
        components = _strongly_connected(sorted(successors), successors)
        roots = []

        # cycle: loops among test modules.
        for component in components:
            if len(component) < 2 or not any(key.startswith('tests.') for key in component):
                continue
            members = sorted(component)
            inside = set(members)
            edges = []
            for member in members:
                for target in sorted(t for t in successors[member] if t in inside):
                    edges.append(f'{member}:{lines[(member, target)]} -> {target}')
            first = members[0]
            first_line = min(lines[(first, t)] for t in successors[first] if t in inside)
            self.add('cycle', repo.module(first).rel, first_line,
                     f'test modules import each other in a loop ({len(members)} modules): ' + '; '.join(edges))

        if not self.kinds & {'import-order', 'collection'}:
            return []

        # import-order: each module once, and every module of a loop once per entry, from a fresh state.
        shared = {}
        unclean = set()
        for component in components:
            loop = len(component) > 1 or component[0] in successors.get(component[0], ())
            if not loop:
                key = component[0]
                if key in shared:
                    continue
                simulator = _Simulator(repo, shared)
                failure = simulator.enter(key)
                if failure is not None:
                    roots.append(failure.finding)
                    for added in simulator.added:
                        shared.pop(added, None)
                for member in unclean.intersection(shared):
                    del shared[member]
                continue
            inside = set(component)
            base = {key: value for key, value in shared.items() if key not in inside}
            clean = True
            last = None
            for member in sorted(component):
                simulator = _Simulator(repo, dict(base))
                failure = simulator.enter(member)
                if failure is not None:
                    roots.append(failure.finding)
                    clean = False
                else:
                    last = simulator
            if clean and last is not None:
                shared.update(last.modules)
            else:
                unclean |= inside
                for member in inside:
                    shared.pop(member, None)
        self._merge_roots(roots)

        if 'collection' not in self.kinds:
            return []
        return self._collect(successors, shared)

    def _merge_roots(self, roots):
        """Add replay findings: import-order ones, and others the static checks did not already report."""
        reported = {(f.kind, f.path, f.line) for f in self.findings}
        for root in roots:
            if root.kind == 'import-order' or (root.kind, root.path, root.line) not in reported:
                if root.kind == 'syntax' or root.path.endswith('.py'):
                    self.add(root.kind, root.path, root.line, root.message)
                    reported.add((root.kind, root.path, root.line))

    def _collection_order(self):
        """(key, path) of conftest files and test files in the order pytest imports them."""
        order = []
        repo = self.repo

        def conftest(folder):
            path = os.path.join(folder, 'conftest.py')
            if os.path.isfile(path):
                order.append((repo.register(path), repo.relpath(path)))

        def visit(folder):
            conftest(folder)
            try:
                entries = sorted(os.scandir(folder), key=lambda entry: entry.name)
            except OSError:
                return
            for entry in entries:
                if entry.is_dir():
                    if not any(PurePosixPath(entry.name).match(pattern) for pattern in _NORECURSE):
                        visit(entry.path)
                elif entry.is_file() and entry.name.endswith('.py') and _matches(repo.python_files, entry.name):
                    order.append((repo.register(entry.path), repo.relpath(entry.path)))

        conftest(self.root)
        for testpath in self.testpaths:
            folder = os.path.join(self.root, testpath)
            if not os.path.isdir(folder):
                continue
            if not any(testpath == path or testpath.startswith(path.rstrip('/') + '/')
                       or path.startswith(testpath.rstrip('/') + '/') for path in self.paths):
                continue
            relative = os.path.relpath(folder, self.root).split(os.sep)
            for size in range(1, len(relative)):
                conftest(os.path.join(self.root, *relative[:size]))
            visit(folder)
        seen = set()
        return [(key, rel) for key, rel in order if not (key in seen or seen.add(key))]

    def _collect(self, successors, shared):
        """Replay a pytest session: one finding per test file that fails to import."""
        order = self._collection_order()
        entries = {key for key, _ in order}
        predecessors = {}
        for key, targets in successors.items():
            for target in targets:
                predecessors.setdefault(target, []).append(key)
        reaches = set()
        pending = [key for key in entries if key in successors]
        while pending:
            key = pending.pop()
            if key in reaches:
                continue
            reaches.add(key)
            pending.extend(predecessors.get(key, ()))
        simulator = _Simulator(self.repo, {key: value for key, value in shared.items() if key not in reaches})
        results = []
        for key, rel in order:
            if key in simulator.modules:
                continue
            failure = simulator.enter(key, keep=True)
            if failure is None:
                continue
            root = failure.finding
            line = next((frame_line for frame_rel, frame_line in reversed(failure.frames) if frame_rel == rel),
                        root.line if root.path == rel else 1)
            results.append((rel, root))
            self.add('collection', rel, line, f'importing this file fails at {root.path}:{root.line}: {root.message}')
        return results


# ---------------------------------------------------------------------------------------------------------------
# Public interface.


def _kinds(kinds):
    if kinds is None:
        return frozenset(KINDS)
    if isinstance(kinds, str):
        kinds = [kinds]
    chosen = frozenset(kinds)
    unknown = chosen - set(KINDS)
    if unknown:
        raise ValueError(f'unknown kinds: {", ".join(sorted(unknown))}; known: {", ".join(KINDS)}')
    return chosen


def _default_root():
    return Path(__file__).resolve().parent.parent


def check(root=None, paths=DEFAULT_PATHS, kinds=None) -> Report:
    """Check a source tree and return a :class:`Report`.

    ``root`` is the directory that holds the packages (the repository root by default). ``paths`` are the folders
    under it whose files are checked; a missing folder is skipped. ``kinds`` restricts the checks to some of KINDS.
    Modules outside ``paths`` are still read when a checked file imports them.
    """
    root = _default_root() if root is None else root
    if isinstance(paths, str):
        paths = [paths]
    chosen = _kinds(kinds)
    collecting = gc.isenabled()
    limit = sys.getrecursionlimit()
    gc.disable()                                    # parsing allocates millions of nodes; collection cycles cost time
    sys.setrecursionlimit(max(limit, 20000))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return _Checker(root, tuple(paths), chosen).run()
    finally:
        sys.setrecursionlimit(limit)
        if collecting:
            gc.enable()


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog='check_imports_static.py',
        description='Report imports, names and fixtures that would not resolve, without running any code.')
    parser.add_argument('--root', default=None, help='repository root (default: the parent of tools/)')
    parser.add_argument('--paths', nargs='+', default=list(DEFAULT_PATHS),
                        help='folders to check, relative to the root (default: %(default)s)')
    parser.add_argument('--kinds', default=None,
                        help='comma-separated kinds to check (default: all of ' + ','.join(KINDS) + ')')
    parser.add_argument('--collection', action='store_true',
                        help='also print the pytest collection view: one COLLECT-FAIL line per failing test file')
    parser.add_argument('--json', metavar='FILE', default=None, help='also write the report as JSON to FILE')
    parser.add_argument('--quiet', action='store_true', help='do not print informational lines')
    args = parser.parse_args(argv)
    if args.kinds is not None:
        chosen = [kind.strip() for kind in args.kinds.split(',') if kind.strip()]
        unknown = [kind for kind in chosen if kind not in KINDS]
        if unknown:
            parser.error(f'unknown kinds: {", ".join(unknown)} (known: {", ".join(KINDS)})')
        args.kinds = chosen
        if args.collection and 'collection' not in chosen:
            parser.error('--collection needs the collection kind: add it to --kinds')
    return args


def main(argv=None) -> int:
    """Command line entry point. Returns 1 when anything is found, else 0."""
    args = _parse_args(argv)
    started = time.perf_counter()
    report = check(args.root, tuple(args.paths), args.kinds)
    elapsed = time.perf_counter() - started
    for finding in report.findings:
        print(finding)
    if args.collection:
        for test_file, root in report.collection:
            print(f'COLLECT-FAIL {test_file}: {root}')
        print(f'COLLECTION {len(report.collection)} test files fail to import')
    if not args.quiet:
        for note in report.notes:
            print(note, file=sys.stderr)
        print(f'checked in {elapsed:.1f} s', file=sys.stderr)
    if args.json:
        counts = {kind: n for kind, n in report.counts().items() if n}
        payload = {
            'total': report.total,
            'counts': counts,
            'findings': [finding._asdict() for finding in report.findings],
            'collection': [{'file': test_file, **root._asdict()} for test_file, root in report.collection],
        }
        with open(args.json, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2)
            handle.write('\n')
    counts = '  ' + ' '.join(f'{kind}={n}' for kind, n in report.counts().items() if n) if report.total else ''
    print(f'IMPORT-CHECK {report.total}{counts}')
    return 1 if report.total else 0


if __name__ == '__main__':
    sys.exit(main())
