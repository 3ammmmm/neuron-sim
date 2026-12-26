"""Static audit of the level markers of the test suite.

A test that needs the NKI simulator, the device compiler or a chip must carry the matching marker
(``simulator``, ``compiled`` or ``chip``, see ``tests/conftest.py``), so that the cpu tier skips it with a
reason instead of failing on ``ModuleNotFoundError: nki`` or hiding it behind a file-level skip. This script
finds the tests that break that rule, without importing anything it reads::

    python3 -B tools/release_run/marker_audit.py [--root DIR] [--paths tests/rigid ...] [--json FILE]
            [--strict] [--show-allowed]

How it works:

- Every ``.py`` file under ``neuron_sim/``, ``tests/``, ``tools/`` and ``examples/`` is parsed once. Its
  module-level imports (also inside module-level ``if``/``else``, ``try`` and ``with`` blocks) form a module
  graph. ``if TYPE_CHECKING:`` blocks and ``try`` blocks with an ``except ImportError`` or
  ``except ModuleNotFoundError`` handler are optional imports and are left out. Importing ``a.b.c`` also runs
  ``a`` and ``a.b``, so edges go to every package prefix.
- The toolchain roots are ``nki`` (needs ``simulator``), ``neuronxcc`` (needs ``compiled``) and ``nrtpy``
  (needs ``chip``). Reach is computed once with a reverse breadth-first search from the modules that import a
  root directly, keeping the next module on the way so that a chain ``a -> b -> nki`` can be printed.
- ``tests.support.compiled`` imports the toolchain only when it is first used. Importing it does not make a
  file fail at collection, but a test that uses it (a name bound to it, at module level or in the body) needs
  ``compiled``.
- A test's markers (``level_of``, ``Auditor.test_level``) come from its decorators, its class, class and
  module ``pytestmark``, the ``tests/chip/`` folder, ``pytest.param(..., marks=...)`` values of its
  ``parametrize`` marks and of the ``params`` of the fixtures it requests, and the ``level`` and
  ``software_level`` fixtures. ``strength`` is the level every run carries, ``ceiling`` the strongest level
  some run carries.
- What a test needs comes from its body, the helpers it calls by name (same file, imported from another
  ``tests`` module, ``self.method``) and the fixtures it requests (same file, imported, or
  ``tests/conftest.py``), followed transitively. A use the test always makes must be covered by ``strength``;
  a use under a branch of the test or fixture (``if level == 'nki': ...``, after an early ``return``, in a
  nested function) by ``ceiling``. A use under a branch inside a helper is not counted: which branch runs
  depends on arguments a static scan cannot follow.

Finding kinds. Certain (count for ``--strict``): ``unregistered-marker``, ``collection-import``,
``body-import``, ``helper-import``, ``fixture-import``, ``marker-too-weak``, ``allow-line``, ``stale-allow``.
Review (printed, never fail): ``device-literal``.

Reviewed false positives go into ``tools/release_run/marker_audit_allow/*.txt``, one per line::

    <kind> <nodeid>  # <reason>

A line without a reason allows nothing and is itself reported (``allow-line``). A line that matches no
finding is reported as ``stale-allow``, so the list cannot rot.

Output: one tab-separated line per finding (``kind``, ``nodeid``, ``needs``, ``detail``), sorted by node id,
then ``MARKER-AUDIT certain=<n> review=<m> allowed=<k>``, where ``certain`` and ``review`` count the findings
that are not allowed. Exit status 1 with ``--strict`` when ``certain`` is not zero, else 0; 2 on a usage error.
"""

import argparse
import ast
import json
import sys
import tomllib
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ('neuron_sim', 'tests', 'tools', 'examples')
LEVELS = ('simulator', 'compiled', 'chip')
STRENGTH = {name: rank for rank, name in enumerate(LEVELS, start=1)}
TOOLCHAIN = {'nki': 'simulator', 'neuronxcc': 'compiled', 'nrtpy': 'chip'}
# Modules that bind a toolchain package when first used rather than when imported.
RUNTIME_BINDING = {'tests.support.compiled': 'neuronxcc'}
BUILTIN_MARKERS = frozenset({'parametrize', 'skip', 'skipif', 'xfail', 'usefixtures', 'filterwarnings'})
HANDLED_FIXTURES = frozenset({'level', 'software_level'})
DEVICE_LITERALS = frozenset({'sim', 'simulator', 'trn', 'trainium'})
CERTAIN_KINDS = ('unregistered-marker', 'collection-import', 'body-import', 'helper-import', 'fixture-import',
                 'marker-too-weak', 'allow-line', 'stale-allow')
REVIEW_KINDS = ('device-literal',)
KINDS = CERTAIN_KINDS + REVIEW_KINDS
ALLOW_DIR = Path('tools') / 'release_run' / 'marker_audit_allow'
CHIP_DIR = 'tests/chip/'
CONFTEST = 'tests.conftest'
IMPORT_ERRORS = frozenset({'ImportError', 'ModuleNotFoundError'})
MAX_HOPS = 6


@dataclass
class Finding:
    """One problem: ``needs`` is the marker the test should carry ('-' when none applies)."""

    kind: str
    nodeid: str
    path: str
    line: int
    needs: str = '-'
    detail: str = ''
    certain: bool = True
    allowed: bool = False
    reason: str = ''

    def text(self, show_reason=False):
        columns = [self.kind, self.nodeid, self.needs, self.detail]
        if show_reason and self.allowed:
            columns.append(f'allowed: {self.reason}')
        return '\t'.join(columns)

    def sort_key(self):
        return self.nodeid, self.kind, self.detail, self.line


@dataclass
class Module:
    """A parsed source file of the tree. ``tree`` is None when the file could not be parsed."""

    name: str
    path: str
    is_package: bool
    tree: ast.Module | None


@dataclass
class Graph:
    """Module-level imports of every module of the tree.

    ``imports[m]`` maps each tree module that ``m`` imports at module level to the line of the import;
    ``direct[m]`` maps each toolchain root that ``m`` imports at module level to (imported name, line).
    """

    root: Path
    modules: dict[str, Module] = field(default_factory=dict)
    imports: dict[str, dict[str, int]] = field(default_factory=dict)
    direct: dict[str, dict[str, tuple[str, int]]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


@dataclass
class Level:
    """The markers of one test.

    ``strength`` is the level every run of the test carries (0: some run is unmarked); ``ceiling`` is the
    strongest level some run carries (a parameter marked ``compiled``, for example); ``handled`` means the test
    takes the ``level`` or ``software_level`` fixture, so each run carries its own level.
    """

    names: set[str] = field(default_factory=set)
    strength: int = 0
    ceiling: int = 0
    handled: bool = False

    def covers(self, need):
        return self.handled or self.strength >= need

    def describe(self):
        if self.handled:
            return 'level fixture'
        named = sorted(self.names, key=STRENGTH.get)
        return ', '.join(named) if named else LEVELS[self.strength - 1] if self.strength else 'none'


@dataclass
class Hit:
    """A way a test reaches the toolchain: ``kind`` is body, helper or fixture.

    ``branch`` is true when the use sits under a condition of the test or fixture itself; ``deep`` is true when
    it sits under a condition inside a helper (whose branch depends on arguments a static scan cannot follow).
    """

    kind: str
    need: int
    detail: str
    line: int
    branch: bool = False
    deep: bool = False


# -- small AST helpers ------------------------------------------------------------------------------------------


def _dotted(node):
    """'a.b.c' for a Name/Attribute chain, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return '.'.join(reversed(parts))
    return None


def _is_type_checking(test):
    name = _dotted(test)
    return name is not None and name.rpartition('.')[2] == 'TYPE_CHECKING'


def _catches_import_error(node):
    """True when a try statement has an ``except ImportError`` or ``except ModuleNotFoundError`` handler."""
    for handler in node.handlers:
        kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        for kind in kinds:
            name = _dotted(kind) if kind is not None else None
            if name is not None and name.rpartition('.')[2] in IMPORT_ERRORS:
                return True
    return False


def _top_level(body, optional=False):
    """Yield (statement, optional) for the statements run when a module is imported.

    Descends into module-level if/else, try and with blocks. ``optional`` is true inside a try block that
    handles ImportError (and its else block). ``if TYPE_CHECKING:`` bodies are never run and are skipped.
    """
    for statement in body:
        if isinstance(statement, ast.If):
            if not _is_type_checking(statement.test):
                yield from _top_level(statement.body, optional)
            yield from _top_level(statement.orelse, optional)
        elif isinstance(statement, (ast.Try, ast.TryStar)):
            guarded = optional or _catches_import_error(statement)
            yield from _top_level(statement.body, guarded)
            for handler in statement.handlers:
                yield from _top_level(handler.body, optional)
            yield from _top_level(statement.orelse, guarded)
            yield from _top_level(statement.finalbody, optional)
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            yield from _top_level(statement.body, optional)
        else:
            yield statement, optional


_COMPOUND = (ast.If, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.Match)


def _returns_early(statement):
    """True when a compound statement holds a ``return`` or a ``pytest.skip`` call (outside nested functions).

    That is how a test or a helper picks one path (``if level == 'nki': return simulate(...)``), so the
    statements after it may not run. A ``raise`` is error handling and does not count.
    """
    if not isinstance(statement, _COMPOUND):
        return False
    stack = list(ast.iter_child_nodes(statement))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, ast.Return):
            return True
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if (_dotted(node.value.func) or '').rpartition('.')[2] == 'skip':
                return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _sequence(statements, conditional):
    """[(statement, conditional)] of a block; after a statement that may return early, the rest may not run."""
    result = []
    for statement in statements:
        result.append((statement, conditional))
        if _returns_early(statement):
            conditional = True
    return result


def _branches(node):
    """[(child, conditional)] for the children of a node; conditional marks code that may not run."""
    if isinstance(node, ast.If):
        return [(node.test, False)] + _sequence(node.body, True) + _sequence(node.orelse, True)
    if isinstance(node, ast.IfExp):
        return [(node.test, False), (node.body, True), (node.orelse, True)]
    if isinstance(node, ast.While):
        return [(node.test, False)] + _sequence(node.body, True) + _sequence(node.orelse, True)
    if isinstance(node, (ast.Try, ast.TryStar)):
        return (_sequence(node.body, False) + [(child, True) for child in node.handlers]
                + _sequence(node.orelse, True) + _sequence(node.finalbody, False))
    if isinstance(node, ast.Match):
        return [(node.subject, False)] + [(case, True) for case in node.cases]
    if isinstance(node, ast.BoolOp):
        return [(node.values[0], False)] + [(value, True) for value in node.values[1:]]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        # a nested function runs only when something calls it
        body = node.body if isinstance(node.body, list) else [node.body]
        return [(child, True) for child in body]
    children = []
    for _, value in ast.iter_fields(node):
        if isinstance(value, list):
            if value and isinstance(value[0], ast.stmt):
                children += _sequence(value, False)
            else:
                children += [(item, False) for item in value if isinstance(item, ast.AST)]
        elif isinstance(value, ast.AST):
            children.append((value, False))
    return children


def _walk_body(statements):
    """(node, conditional) for every node of a function body.

    ``if TYPE_CHECKING:`` bodies and try blocks that handle ImportError (optional imports) are left out.
    ``conditional`` is true under an if, else, while, except, match case or the right side of and/or, and
    after a statement that may return early (``if fast: return ...``), and inside nested functions.
    """
    stack = list(reversed(_sequence(statements, False)))
    while stack:
        node, conditional = stack.pop()
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            stack.extend((child, True) for child in reversed(node.orelse))
            continue
        if isinstance(node, (ast.Try, ast.TryStar)) and _catches_import_error(node):
            stack.extend((child, conditional) for child in reversed(node.finalbody))
            stack.extend((child, True) for child in reversed(node.handlers))
            continue
        yield node, conditional
        stack.extend((child, conditional or flag) for child, flag in reversed(_branches(node)))


def _is_literal(node):
    """True for a constant, or a tuple or list of literals (a parameter value that carries no mark)."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_literal(element) for element in node.elts)
    return False


def _absolute(module, is_package, level, target):
    """The absolute module named by a (possibly relative) ``from`` import, or None when it leaves the tree."""
    if not level:
        return target
    parts = module.split('.')
    if not is_package:
        parts = parts[:-1]
    if level > 1:
        if level - 1 > len(parts):
            return None
        parts = parts[:len(parts) - (level - 1)]
    if target:
        parts.append(target)
    return '.'.join(parts) or None


def _prefixes(name):
    parts = name.split('.')
    return ['.'.join(parts[:index]) for index in range(1, len(parts) + 1)]


def _imported_names(node, module, is_package):
    """The dotted names an Import/ImportFrom statement imports (``from M import a`` gives ``M`` and ``M.a``)."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base = _absolute(module, is_package, node.level, node.module)
    if base is None:
        return []
    return [base] + [f'{base}.{alias.name}' for alias in node.names if alias.name != '*']


def _import_locals(node, module):
    """[(dotted name, local name)] of an import statement inside a function body.

    The local name is the one the statement binds for that dotted name: ``import a.b as c`` gives
    ``('a.b', 'c')``; ``import a.b`` gives ``('a.b', None)`` (it binds ``a``, which is not followed);
    ``from m import x as y`` gives ``('m', '')`` for the module itself and ``('m.x', 'y')``.
    """
    if isinstance(node, ast.Import):
        return [(alias.name, alias.asname) for alias in node.names]
    base = _absolute(module.name, module.is_package, node.level, node.module)
    if base is None:
        return []
    found = [(base, '')]
    for alias in node.names:
        found.append((base, None) if alias.name == '*' else (f'{base}.{alias.name}', alias.asname or alias.name))
    return found


def _toolchain_root(name):
    root = name.partition('.')[0]
    return root if root in TOOLCHAIN else None


def _module_name(relative):
    parts = list(relative.with_suffix('').parts)
    is_package = parts[-1] == '__init__'
    if is_package:
        parts.pop()
    return '.'.join(parts), is_package


# -- module graph and reach -------------------------------------------------------------------------------------


def _parse(path, errors):
    try:
        return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as error:
        errors.append(f'{path}: {error}')
        return None


def build_graph(root):
    """Parse every module under the four folders of ``root`` once and record its module-level imports."""
    root = Path(root).resolve()
    graph = Graph(root=root)
    for folder in FOLDERS:
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob('*.py')):
            relative = path.relative_to(root)
            if any(part.startswith('.') or part == '__pycache__' for part in relative.parts):
                continue
            name, is_package = _module_name(relative)
            graph.modules[name] = Module(name, relative.as_posix(), is_package, _parse(path, graph.errors))
    for name, module in graph.modules.items():
        imports, direct = {}, {}
        if module.tree is not None:
            for statement, optional in _top_level(module.tree.body):
                if optional or not isinstance(statement, (ast.Import, ast.ImportFrom)):
                    continue
                for imported in _imported_names(statement, name, module.is_package):
                    root_name = _toolchain_root(imported)
                    if root_name is not None:
                        direct.setdefault(root_name, (imported, statement.lineno))
                        continue
                    for prefix in _prefixes(imported):
                        if prefix in graph.modules and prefix != name:
                            imports.setdefault(prefix, statement.lineno)
        graph.imports[name] = imports
        graph.direct[name] = direct
    return graph


def reach(graph, runtime=True):
    """For every toolchain root, map each module that reaches it to the next step on the way.

    The next step is another module, or the imported toolchain name itself for a module that imports the root
    directly. With ``runtime`` true, the modules of ``RUNTIME_BINDING`` reach their root too, but that reach
    does not pass to the modules that import them: importing such a module binds nothing, only using it does.
    """
    reverse = {}
    for name, targets in graph.imports.items():
        for target in targets:
            reverse.setdefault(target, []).append(name)
    result = {}
    for root_name in TOOLCHAIN:
        steps = {}
        queue = deque()
        for name in sorted(graph.modules):
            if root_name in graph.direct.get(name, {}):
                steps[name] = graph.direct[name][root_name][0]
                queue.append(name)
        while queue:
            current = queue.popleft()
            for importer in sorted(reverse.get(current, ())):
                if importer not in steps:
                    steps[importer] = current
                    queue.append(importer)
        if runtime:
            for name, bound in RUNTIME_BINDING.items():
                if bound == root_name and name in graph.modules and name not in steps:
                    steps[name] = f'{root_name} (bound when first used)'
        result[root_name] = steps
    return result


def _chain(steps, name):
    chain = [name]
    current = name
    while current in steps and len(chain) < 64:      # next pointers form a tree towards the roots
        current = steps[current]
        chain.append(current)
    return chain


def need_of(reach_map, name):
    """(strength, chain) of the strongest toolchain root a module or toolchain name reaches; (0, []) if none."""
    root_name = _toolchain_root(name)
    if root_name is not None:
        return STRENGTH[TOOLCHAIN[root_name]], [name]
    best = (0, [])
    for root_name, steps in reach_map.items():
        strength = STRENGTH[TOOLCHAIN[root_name]]
        if name in steps and strength > best[0]:
            best = (strength, _chain(steps, name))
    return best


# -- per-file facts ---------------------------------------------------------------------------------------------


class SourceFile:
    """Names a tests module binds at module level: imports, functions, classes, fixtures and mark aliases."""

    def __init__(self, module, known):
        self.module = module
        self.name = module.name
        self.path = module.path
        self.bindings = {}            # local name -> (module, attribute or None)
        self.functions = {}           # module-level function name -> node
        self.classes = {}             # module-level class name -> node
        self.fixtures = {}            # fixture name -> node (module level)
        self.constants = {}           # module-level name -> List/Tuple node
        self.aliases = {}             # module-level name -> expression holding marks
        self.pytest_names = set()     # names bound to the pytest module
        self.mark_names = set()       # names bound to pytest.mark
        self.param_names = set()      # names bound to pytest.param
        self.fixture_names = set()    # names bound to pytest.fixture
        self.pytestmark = None
        tree = module.tree
        if tree is None:
            return
        for statement, _ in _top_level(tree.body):
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    if alias.asname:
                        self.bindings[alias.asname] = (alias.name, None)
                    else:
                        top = alias.name.partition('.')[0]
                        self.bindings[top] = (top, None)
                    if alias.name == 'pytest':
                        self.pytest_names.add(alias.asname or 'pytest')
            elif isinstance(statement, ast.ImportFrom):
                base = _absolute(module.name, module.is_package, statement.level, statement.module)
                if base is None:
                    continue
                for alias in statement.names:
                    if alias.name == '*':
                        continue
                    local = alias.asname or alias.name
                    full = f'{base}.{alias.name}'
                    self.bindings[local] = (full, None) if full in known else (base, alias.name)
                    if base == 'pytest' and alias.name in ('mark', 'param', 'fixture'):
                        getattr(self, f'{alias.name}_names').add(local)
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions[statement.name] = statement
                fixture = self.fixture_info(statement)
                if fixture is not None:
                    self.fixtures[fixture[0]] = statement
            elif isinstance(statement, ast.ClassDef):
                self.classes[statement.name] = statement
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                for target in targets:
                    if not isinstance(target, ast.Name) or statement.value is None:
                        continue
                    if target.id == 'pytestmark':
                        self.pytestmark = statement.value
                    elif isinstance(statement.value, (ast.List, ast.Tuple)):
                        self.constants[target.id] = statement.value
                    self.aliases[target.id] = statement.value

    # marks ---------------------------------------------------------------------------------------------------

    def is_mark_root(self, node):
        if isinstance(node, ast.Name):
            return node.id in self.mark_names
        return (isinstance(node, ast.Attribute) and node.attr == 'mark' and isinstance(node.value, ast.Name)
                and node.value.id in self.pytest_names)

    def mark_name(self, node):
        """The marker name of ``pytest.mark.<name>`` (or ``mark.<name>``), else None."""
        if isinstance(node, ast.Attribute) and self.is_mark_root(node.value):
            return node.attr
        return None

    def marks(self, node, depth=0):
        """[(name, call or None)] for an expression holding one mark, a list or tuple of marks, or an alias."""
        if node is None or depth > MAX_HOPS:
            return []
        if isinstance(node, (ast.List, ast.Tuple)):
            return [mark for element in node.elts for mark in self.marks(element, depth + 1)]
        if isinstance(node, ast.Call):
            name = self.mark_name(node.func)
            if name is not None:
                return [(name, node)]
            if (isinstance(node.func, ast.Name) and node.func.id == 'getattr' and len(node.args) == 2
                    and self.is_mark_root(node.args[0]) and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)):
                return [(node.args[1].value, None)]
            return []
        name = self.mark_name(node)
        if name is not None:
            return [(name, None)]
        if isinstance(node, ast.Name) and node.id in self.aliases:
            return self.marks(self.aliases[node.id], depth + 1)
        return []

    def is_param_call(self, node):
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        if isinstance(func, ast.Name):
            return func.id in self.param_names
        return (isinstance(func, ast.Attribute) and func.attr == 'param' and isinstance(func.value, ast.Name)
                and func.value.id in self.pytest_names)

    def param_levels(self, values):
        """(strength, ceiling) of a parameter list whose values may carry marks through ``pytest.param``.

        ``strength`` is None when the values cannot be read (not a literal list or tuple, or a value that is
        neither ``pytest.param`` nor a literal), 0 when some value carries no level, else the weakest level
        among the values (each value counts its strongest level). ``ceiling`` is the strongest level any value
        carries (0 when none does).
        """
        if isinstance(values, ast.Name) and values.id in self.constants:
            values = self.constants[values.id]
        if not isinstance(values, (ast.List, ast.Tuple)) or not values.elts:
            return None, 0
        strengths, readable = [], True
        for value in values.elts:
            strength = 0
            if self.is_param_call(value):
                for keyword in value.keywords:
                    if keyword.arg == 'marks':
                        levels = [STRENGTH[name] for name, _ in self.marks(keyword.value) if name in STRENGTH]
                        strength = max(levels, default=0)
            elif not _is_literal(value):
                readable = False
            strengths.append(strength)
        ceiling = max(strengths)
        if not readable and min(strengths) == 0:
            return None, ceiling
        return min(strengths), ceiling

    # fixtures ------------------------------------------------------------------------------------------------

    def fixture_info(self, node):
        """(name, decorator call or None, autouse) when a function is a pytest fixture, else None."""
        for decorator in node.decorator_list:
            call = decorator if isinstance(decorator, ast.Call) else None
            target = call.func if call is not None else decorator
            dotted = _dotted(target)
            if dotted is None:
                continue
            head, _, tail = dotted.rpartition('.')
            if not ((tail == 'fixture' and head in self.pytest_names) or (not head and tail in self.fixture_names)):
                continue
            name, autouse = node.name, False
            for keyword in call.keywords if call is not None else ():
                if keyword.arg == 'name' and isinstance(keyword.value, ast.Constant):
                    name = str(keyword.value.value)
                elif keyword.arg == 'autouse' and isinstance(keyword.value, ast.Constant):
                    autouse = bool(keyword.value.value)
            return name, call, autouse
        return None

    def fixture_params(self, node):
        info = self.fixture_info(node)
        if info is None or info[1] is None:
            return None
        for keyword in info[1].keywords:
            if keyword.arg == 'params':
                return keyword.value
        return None

    def class_fixtures(self, cls):
        found = {}
        if cls is None:
            return found
        for statement in cls.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                info = self.fixture_info(statement)
                if info is not None:
                    found[info[0]] = statement
        return found

    def class_pytestmark(self, cls):
        for statement in cls.body:
            if isinstance(statement, ast.Assign):
                if any(isinstance(target, ast.Name) and target.id == 'pytestmark' for target in statement.targets):
                    return statement.value
        return None

    # tests ---------------------------------------------------------------------------------------------------

    def is_test_file(self):
        return self.path.startswith('tests/') and Path(self.path).name.startswith('test_')

    def tests(self):
        """[(class node or None, function node, node id)] for the tests pytest collects from this file."""
        found = []
        if not self.is_test_file() or self.module.tree is None:
            return found
        for statement, _ in _top_level(self.module.tree.body):
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.name.startswith('test'):
                if self.fixture_info(statement) is None:
                    found.append((None, statement, f'{self.path}::{statement.name}'))
            elif isinstance(statement, ast.ClassDef) and statement.name.startswith('Test'):
                for member in statement.body:
                    if (isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith('test')
                            and self.fixture_info(member) is None):
                        found.append((statement, member, f'{self.path}::{statement.name}::{member.name}'))
        return found


def _decorator_marks(source, node):
    return [mark for decorator in node.decorator_list for mark in source.marks(decorator)]


def _argnames(call):
    """The argument names of a parametrize call."""
    first = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == 'argnames'), None)
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return {part.strip() for part in first.value.split(',') if part.strip()}
    if isinstance(first, (ast.List, ast.Tuple)):
        return {element.value for element in first.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)}
    return set()


def _argvalues(call):
    if len(call.args) > 1:
        return call.args[1]
    return next((keyword.value for keyword in call.keywords if keyword.arg == 'argvalues'), None)


def _all_marks(source, func, cls):
    """Every mark that applies to a test: its decorators, its class, class pytestmark and module pytestmark."""
    marks = _decorator_marks(source, func)
    if cls is not None:
        marks += _decorator_marks(source, cls)
        marks += source.marks(source.class_pytestmark(cls))
    marks += source.marks(source.pytestmark)
    return marks


def level_of(source, func, cls=None):
    """Markers of a test from its file alone (no fixtures): decorators, class, pytestmark, folder, parametrize.

    Returns (Level, names the parametrize marks bind, names requested through ``usefixtures``).
    """
    level = Level()
    parametrized, used = set(), []
    for name, call in _all_marks(source, func, cls):
        if name in STRENGTH:
            level.names.add(name)
        elif name == 'parametrize' and call is not None:
            parametrized |= _argnames(call)
            strength, ceiling = source.param_levels(_argvalues(call))
            level.strength = max(level.strength, strength or 0)
            level.ceiling = max(level.ceiling, ceiling)
        elif name == 'usefixtures' and call is not None:
            used += [arg.value for arg in call.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
    if source.path.startswith(CHIP_DIR):
        level.names.add('chip')
    level.strength = max([level.strength] + [STRENGTH[name] for name in level.names])
    level.ceiling = max(level.ceiling, level.strength)
    return level, parametrized, used


def _arguments(func):
    """The arguments pytest fills with fixtures: those without a default value, except self and cls."""
    args = func.args
    positional = args.posonlyargs + args.args
    positional = positional[:len(positional) - len(args.defaults)]
    keywords = [arg for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True) if default is None]
    return [arg.arg for arg in positional + keywords if arg.arg not in ('self', 'cls')]


# -- the audit --------------------------------------------------------------------------------------------------


@dataclass
class _Facts:
    """What one function body does, cached per function. ``conditional`` flags code under a branch."""

    imports: list = field(default_factory=list)          # (dotted name, line, conditional, local name)
    calls: list = field(default_factory=list)            # (name, line, conditional)
    attribute_calls: list = field(default_factory=list)  # (base name, attribute, line, conditional)
    names: dict = field(default_factory=dict)            # loaded name -> (line, conditional), unconditional first
    devices: list = field(default_factory=list)          # (literal, line, conditional)
    local: set = field(default_factory=set)              # names the function binds itself (arguments, stores)


class Auditor:
    """Holds the graph, both reach maps and the per-file caches for one audit."""

    def __init__(self, root):
        self.graph = build_graph(root)
        self.root = self.graph.root
        self.reach_import = reach(self.graph, runtime=False)
        self.reach_use = reach(self.graph, runtime=True)
        self._files = {}
        self._facts = {}
        self._direct_hits = {}

    # files -------------------------------------------------------------------------------------------------

    def source(self, name):
        if name not in self._files:
            module = self.graph.modules.get(name)
            self._files[name] = SourceFile(module, self.graph.modules) if module is not None else None
        return self._files[name]

    def tests_module(self, name):
        return name.startswith('tests.') and name in self.graph.modules

    def resolve_function(self, module_name, attribute, depth=0):
        """(SourceFile, node) of a module-level function of a tests module, following re-exports."""
        if depth > MAX_HOPS or not self.tests_module(module_name) or module_name in RUNTIME_BINDING:
            return None
        source = self.source(module_name)
        if source is None:
            return None
        if attribute in source.functions:
            return source, source.functions[attribute]
        target = source.bindings.get(attribute)
        if target is not None and target[1] is not None:
            return self.resolve_function(target[0], target[1], depth + 1)
        return None

    # body facts --------------------------------------------------------------------------------------------

    def facts(self, source, func):
        key = (source.name, func.lineno, func.col_offset)
        if key in self._facts:
            return self._facts[key]
        facts = _Facts()
        arguments = func.args
        facts.local.update(arg.arg for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs)
        facts.local.update(arg.arg for arg in (arguments.vararg, arguments.kwarg) if arg is not None)
        for node, conditional in _walk_body(func.body):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                facts.local.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                facts.local.add(node.name)
            elif isinstance(node, ast.arg):
                facts.local.add(node.arg)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for name, local in _import_locals(node, source.module):
                    facts.imports.append((name, node.lineno, conditional, local))
            elif isinstance(node, ast.Call):
                func_node = node.func
                if isinstance(func_node, ast.Name):
                    facts.calls.append((func_node.id, node.lineno, conditional))
                elif isinstance(func_node, ast.Attribute) and isinstance(func_node.value, ast.Name):
                    facts.attribute_calls.append((func_node.value.id, func_node.attr, node.lineno, conditional))
                dotted = _dotted(func_node)
                if (dotted in ('importlib.import_module', 'import_module') and node.args
                        and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                    facts.imports.append((node.args[0].value, node.lineno, conditional, None))
                for keyword in node.keywords:
                    if (keyword.arg == 'device' and isinstance(keyword.value, ast.Constant)
                            and keyword.value.value in DEVICE_LITERALS):
                        facts.devices.append((keyword.value.value, node.lineno, conditional))
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                known = facts.names.get(node.id)
                if known is None or (known[1] and not conditional):
                    facts.names[node.id] = (node.lineno, conditional)
        self._facts[key] = facts
        return facts

    def direct_hits(self, source, func):
        """[(need, chain, line, conditional)] for the imports and runtime-bound names a body uses itself."""
        key = (source.name, func.lineno, func.col_offset)
        if key in self._direct_hits:
            return self._direct_hits[key]
        facts = self.facts(source, func)
        hits = []
        runtime = {name: target[0] for name, target in source.bindings.items()
                   if target[0] in RUNTIME_BINDING and name not in facts.local}
        for name, line, conditional, local in facts.imports:
            best = (0, [])
            for prefix in _prefixes(name):
                if prefix in self.graph.modules or _toolchain_root(prefix):
                    found = need_of(self.reach_import, prefix)
                    if found[0] > best[0]:
                        best = found
            if best[0]:
                hits.append((best[0], ' -> '.join(best[1]), line, conditional))
            bound = name if name in RUNTIME_BINDING else name.rpartition('.')[0]
            if bound not in RUNTIME_BINDING or local == '':
                continue
            if local is None:               # no name to follow: the import itself counts
                found = need_of(self.reach_use, bound)
                hits.append((found[0], ' -> '.join(found[1]), line, conditional))
            else:
                runtime[local] = bound      # the import binds nothing; using the name does
        for local, (line, conditional) in facts.names.items():
            if local in runtime:
                found = need_of(self.reach_use, runtime[local])
                if found[0]:
                    hits.append((found[0], f'{local}: ' + ' -> '.join(found[1]), line, conditional))
        self._direct_hits[key] = hits
        return hits

    def callees(self, source, func, cls):
        """[(SourceFile, function node, class or None, label, conditional)] of the helpers a body calls by name.

        Followed: module-level functions of the same file, functions imported at module level from another
        ``tests`` module (called by name or as ``module.function``), and ``self.method`` inside a class.
        """
        facts = self.facts(source, func)
        found = []
        for name, _, conditional in facts.calls:
            if name in facts.local:         # a nested function or a local value shadows the module name
                continue
            if name in source.functions and name not in source.fixtures:
                if not name.startswith('test'):
                    found.append((source, source.functions[name], None, name, conditional))
                continue
            target = source.bindings.get(name)
            if target is not None and target[1] is not None:
                resolved = self.resolve_function(target[0], target[1])
                if resolved is not None:
                    found.append((resolved[0], resolved[1], None, f'{target[0]}.{target[1]}', conditional))
        for base, attribute, _, conditional in facts.attribute_calls:
            if base == 'self' and cls is not None:
                for member in cls.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == attribute:
                        found.append((source, member, cls, f'{cls.name}.{attribute}', conditional))
                continue
            target = source.bindings.get(base)
            if target is not None and target[1] is None:
                resolved = self.resolve_function(target[0], attribute)
                if resolved is not None:
                    found.append((resolved[0], resolved[1], None, f'{target[0]}.{attribute}', conditional))
        return found

    def walk(self, start, kind, label, seen):
        """Hits and device literals of a function and of every helper it calls, transitively.

        Each function is visited once per kind of path (straight, under a branch of the start function, under
        a branch inside a helper), the straightest first, so a helper shared by many callers costs little.
        """
        hits, devices = [], []
        queue = deque([(start[0], start[1], start[2], (label,) if label else (), 0, False, False)])
        while queue:
            source, func, cls, via, depth, branch, deep = queue.popleft()
            key = (source.name, func.lineno, func.col_offset)
            flags = (deep, branch)
            if any(old <= flags for old in seen.get(key, ())):
                continue
            seen.setdefault(key, []).append(flags)
            here = 'helper' if kind == 'body' and depth else kind
            prefix = f'via {" > ".join(via)}: ' if via else ''
            for need, chain, line, conditional in self.direct_hits(source, func):
                hits.append(Hit(here, need, prefix + chain, line, branch or (conditional and not depth),
                                deep or bool(conditional and depth)))
            for literal, line, _ in self.facts(source, func).devices:
                devices.append((literal, prefix + f"device='{literal}' ({source.path}:{line})"))
            callees = self.callees(source, func, cls)
            for callee_source, callee, callee_cls, name, conditional in sorted(callees, key=lambda item: item[4]):
                if depth:
                    queue.append((callee_source, callee, callee_cls, via + (name,), depth + 1, branch,
                                  deep or conditional))
                else:
                    queue.append((callee_source, callee, callee_cls, via + (name,), 1, conditional, False))
        return hits, devices

    # fixtures ----------------------------------------------------------------------------------------------

    def lookup_fixture(self, name, source, cls, exclude):
        """(SourceFile, node, class) of the fixture a name resolves to from a file (and class), or None."""
        scopes = []
        if cls is not None:
            scopes.append((source, source.class_fixtures(cls), cls))
        scopes.append((source, source.fixtures, None))
        target = source.bindings.get(name)
        if target is not None and target[1] is not None:
            resolved = self.resolve_function(target[0], target[1])
            if resolved is not None and resolved[0].fixture_info(resolved[1]) is not None:
                scopes.append((resolved[0], {name: resolved[1]}, None))
        conftest = self.source(CONFTEST)
        if conftest is not None and conftest is not source:
            scopes.append((conftest, conftest.fixtures, None))
        for owner, table, owner_cls in scopes:
            node = table.get(name)
            if node is not None and (owner.name, node.lineno) != exclude:
                return owner, node, owner_cls
        return None

    def autouse(self, source, cls):
        found = []
        conftest = self.source(CONFTEST)
        tables = [(conftest, conftest.fixtures)] if conftest is not None and conftest is not source else []
        tables.append((source, source.fixtures))
        if cls is not None:
            tables.append((source, source.class_fixtures(cls)))
        for owner, table in tables:
            for name, node in table.items():
                info = owner.fixture_info(node)
                if info is not None and info[2]:
                    found.append(name)
        return found

    def fixture_closure(self, source, func, cls, requested):
        """Every fixture a test requests, directly or through other fixtures.

        Returns [(name, SourceFile, node, class, path)], where ``path`` is the chain of fixture names from the
        test to this fixture.
        """
        found = []
        queue = deque((name, source, cls, None, (name,)) for name in requested)
        seen = set()
        while queue:
            name, context, context_cls, exclude, path = queue.popleft()
            resolved = self.lookup_fixture(name, context, context_cls, exclude)
            if resolved is None:
                continue
            owner, node, owner_cls = resolved
            key = (owner.name, node.lineno)
            if key in seen:
                continue
            seen.add(key)
            found.append((name, owner, node, owner_cls, path))
            for argument in _arguments(node):
                if argument != 'request':
                    queue.append((argument, owner, owner_cls, key if argument == name else None, path + (argument,)))
        return found

    # one test ----------------------------------------------------------------------------------------------

    def test_level(self, source, func, cls=None):
        """Full markers of a test, fixtures included, and the fixtures it reaches."""
        level, parametrized, used = level_of(source, func, cls)
        requested = [name for name in _arguments(func) if name not in parametrized]
        requested += used + self.autouse(source, cls)
        closure = self.fixture_closure(source, func, cls, requested)
        for name, owner, node, _, _ in closure:
            strength, ceiling = owner.param_levels(owner.fixture_params(node))
            level.strength = max(level.strength, strength or 0)
            level.ceiling = max(level.ceiling, ceiling, level.strength)
            if strength is None and ceiling == 0 and name in HANDLED_FIXTURES:
                level.handled = True
        return level, closure

    def audit_test(self, source, cls, func, nodeid):
        """(Level, findings) of one test.

        A use the test always makes must be covered by the level every run carries (``strength``). A use under
        a branch of the test or of a fixture must be covered by some run (``ceiling``): the branch is how the
        test picks its level. A use under a branch inside a helper is not counted: which branch runs depends
        on arguments a static scan cannot follow.
        """
        level, closure = self.test_level(source, func, cls)
        seen = {}
        hits, devices = self.walk((source, func, cls), 'body', '', seen)
        for _, owner, node, owner_cls, path in closure:
            label = f'fixture {" > ".join(path)}'
            fixture_hits, fixture_devices = self.walk((owner, node, owner_cls), 'fixture', label, seen)
            hits += fixture_hits
            devices += fixture_devices
        findings = []
        if level.handled:
            return level, findings
        counted = [hit for hit in hits if not hit.deep
                   and hit.need > (level.ceiling if hit.branch else level.strength)]
        if level.strength == 0:
            best = {}
            for hit in counted:
                if hit.kind not in best or hit.need > best[hit.kind].need:
                    best[hit.kind] = hit
            for kind, hit in best.items():
                findings.append(Finding(f'{kind}-import', nodeid, source.path, hit.line, LEVELS[hit.need - 1],
                                        hit.detail))
            if level.ceiling == 0:
                for _literal, detail in devices[:1]:
                    findings.append(Finding('device-literal', nodeid, source.path, func.lineno, '-', detail,
                                            certain=False))
        else:
            strongest = max(counted, key=lambda hit: hit.need, default=None)
            if strongest is not None:
                findings.append(Finding('marker-too-weak', nodeid, source.path, strongest.line,
                                        LEVELS[strongest.need - 1],
                                        f'marked {level.describe()}; {strongest.kind}: {strongest.detail}'))
        return level, findings

    def unregistered(self, source, registered, tests):
        """unregistered-marker findings of one tests file."""
        if source.module.tree is None:
            return []
        spans = []
        for _cls, func, nodeid in tests:
            first = min([func.lineno] + [decorator.lineno for decorator in func.decorator_list])
            spans.append((first, func.end_lineno or func.lineno, nodeid))
        classes = [(min([node.lineno] + [d.lineno for d in node.decorator_list]), node.end_lineno or node.lineno,
                    f'{source.path}::{node.name}') for node in source.classes.values()]
        findings, reported = [], set()
        for node in ast.walk(source.module.tree):
            name = source.mark_name(node)
            if name is None and isinstance(node, ast.Call) and _dotted(node.func) == 'getattr':
                pairs = source.marks(node)
                name = pairs[0][0] if pairs else None
            if name is None or name in BUILTIN_MARKERS or name in registered:
                continue
            line = node.lineno
            nodeid = next((n for first, last, n in spans if first <= line <= last), None)
            nodeid = nodeid or next((n for first, last, n in classes if first <= line <= last), source.path)
            if (nodeid, name) in reported:
                continue
            reported.add((nodeid, name))
            findings.append(Finding('unregistered-marker', nodeid, source.path, line, '-', name))
        return findings

    def audit_file(self, source, registered):
        tests = source.tests()
        findings = self.unregistered(source, registered, tests)
        uncovered = 0
        need, chain = 0, []
        if not source.path.startswith(CHIP_DIR):
            need, chain = need_of(self.reach_import, source.name)
        for cls, func, nodeid in tests:
            level, test_findings = self.audit_test(source, cls, func, nodeid)
            findings += test_findings
            if need and not level.covers(need):
                uncovered += 1
        if need and uncovered:
            line = 0
            if len(chain) > 1:
                line = self.graph.imports.get(source.name, {}).get(chain[1], 0)
                root_name = _toolchain_root(chain[1])
                if root_name is not None:
                    line = self.graph.direct[source.name][root_name][1]
            detail = ' -> '.join(chain) + f' ({uncovered} of {len(tests)} tests not marked {LEVELS[need - 1]})'
            findings.append(Finding('collection-import', source.path, source.path, line, LEVELS[need - 1], detail))
        return findings


def registered_markers(root):
    """Marker names declared in ``[tool.pytest.ini_options] markers`` of ``root/pyproject.toml``."""
    path = Path(root) / 'pyproject.toml'
    if not path.is_file():
        return set()
    data = tomllib.loads(path.read_text(encoding='utf-8'))
    entries = data.get('tool', {}).get('pytest', {}).get('ini_options', {}).get('markers', [])
    names = set()
    for entry in entries:
        name = str(entry).split(':', 1)[0].split('(', 1)[0].strip()
        if name:
            names.add(name)
    return names


@dataclass
class AllowLine:
    kind: str
    nodeid: str
    reason: str
    path: str
    line: int
    used: bool = False


def read_allow(root):
    """(allow lines, allow-line findings) from every ``marker_audit_allow/*.txt`` under ``root``."""
    folder = Path(root) / ALLOW_DIR
    lines, problems = [], []
    if not folder.is_dir():
        return lines, problems
    for path in sorted(folder.glob('*.txt')):
        relative = path.relative_to(root).as_posix()
        for number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
            text = raw.strip()
            if not text or text.startswith('#'):
                continue
            entry, hash_mark, reason = text.partition('#')
            fields = entry.split()
            reason = reason.strip()
            where = f'{relative}:{number}'
            if len(fields) != 2:
                problems.append(Finding('allow-line', where, relative, number, '-',
                                        "expected '<kind> <nodeid>  # <reason>'"))
            elif fields[0] not in KINDS or fields[0] in ('allow-line', 'stale-allow'):
                problems.append(Finding('allow-line', where, relative, number, '-', f'unknown kind {fields[0]!r}'))
            elif not hash_mark or not reason:
                problems.append(Finding('allow-line', where, relative, number, '-',
                                        f'{fields[0]} {fields[1]} has no reason'))
            else:
                lines.append(AllowLine(fields[0], fields[1], reason, relative, number))
    return lines, problems


def _within(path, paths):
    if not paths:
        return True
    return any(path == prefix or path.startswith(prefix + '/') for prefix in paths)


def _normal_paths(root, paths):
    """``--paths`` as posix paths relative to ``root``; an empty list means the whole tree."""
    result = []
    for entry in paths or ():
        candidate = Path(entry)
        if candidate.is_absolute():
            try:
                candidate = candidate.resolve().relative_to(Path(root).resolve())
            except ValueError:
                continue
        text = candidate.as_posix().rstrip('/')
        if text in ('', '.'):
            return []
        result.append(text.removeprefix('./'))
    return result


def audit(root=ROOT, paths=None, auditor=None):
    """Every finding of the audit of ``root``, allowed ones included, sorted by node id.

    ``paths`` (relative to ``root``) limits which test files are examined; the module graph always covers
    the whole tree. Allow lines whose node id lies outside ``paths`` are not checked for staleness.
    """
    root = Path(root).resolve()
    auditor = auditor or Auditor(root)
    limits = _normal_paths(root, paths)
    registered = registered_markers(root)
    findings = []
    for name in sorted(auditor.graph.modules):
        module = auditor.graph.modules[name]
        if not module.path.startswith('tests/') or not _within(module.path, limits):
            continue
        source = auditor.source(name)
        findings += auditor.audit_file(source, registered)
    allow, problems = read_allow(root)
    table = {}
    for entry in allow:
        table.setdefault((entry.kind, entry.nodeid), []).append(entry)
    for finding in findings:
        entries = table.get((finding.kind, finding.nodeid))
        if entries:
            finding.allowed = True
            finding.reason = entries[0].reason
            for entry in entries:
                entry.used = True
    findings += problems
    for entry in allow:
        if not entry.used and _within(entry.nodeid.partition('::')[0], limits):
            findings.append(Finding('stale-allow', entry.nodeid, entry.path, entry.line, '-',
                                    f'{entry.kind} at {entry.path}:{entry.line} matches no finding'))
    for finding in findings:
        finding.certain = finding.kind in CERTAIN_KINDS
    findings.sort(key=Finding.sort_key)
    return findings


def counts(findings):
    """(certain not allowed, review not allowed, allowed)."""
    certain = sum(1 for f in findings if f.certain and not f.allowed)
    review = sum(1 for f in findings if not f.certain and not f.allowed)
    return certain, review, sum(1 for f in findings if f.allowed)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--root', type=Path, default=ROOT, help='repository root (default: this checkout)')
    parser.add_argument('--paths', nargs='+', default=None, metavar='PATH',
                        help='report only test files under these paths, relative to the root')
    parser.add_argument('--json', type=Path, default=None, metavar='FILE', help='also write every finding as JSON')
    parser.add_argument('--strict', action='store_true', help='exit 1 when a certain finding is not allowed')
    parser.add_argument('--show-allowed', action='store_true', help='print allowed findings too, with the reason')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    if not (root / 'tests').is_dir():
        print(f'marker_audit: {root} has no tests folder', file=sys.stderr)
        return 2
    auditor = Auditor(root)
    for error in auditor.graph.errors:
        print(f'marker_audit: could not parse {error}', file=sys.stderr)
    findings = audit(root, args.paths, auditor=auditor)
    for finding in findings:
        if args.show_allowed or not finding.allowed:
            print(finding.text(show_reason=args.show_allowed))
    certain, review, allowed = counts(findings)
    print(f'MARKER-AUDIT certain={certain} review={review} allowed={allowed}')
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps([asdict(finding) for finding in findings], indent=1) + '\n',
                             encoding='utf-8')
    return 1 if args.strict and certain else 0


# Short names for the tests: the module graph, reach, the markers of one test.
def test_markers(source, func, cls=None, auditor=None):
    """The Level of a test: from its file alone, or with fixtures when an Auditor is given.

    Named for what it computes; it lives in ``tools/`` and is not collected by pytest.
    """
    if auditor is not None:
        return auditor.test_level(source, func, cls)[0]
    return level_of(source, func, cls)[0]


test_markers.__test__ = False


if __name__ == '__main__':
    sys.exit(main())
