"""Every script under examples/ runs as a user would run it and uses only the public names of neuron_sim.

The static tests read the files with ``ast``. This module imports neither ``neuron_sim`` nor any example.

    test_examples_exist                the tutorials and one example per topic folder are there, and none of
                                       the measurement scripts that live in tools/chip_runs/ is left behind
    test_example_uses_public_names     each example imports and reaches only public names (rules below)
    test_example_command_line          each example has a docstring, a literal DEVICES tuple, the flags
                                       --device, --nenv, --steps and --out, a main() and a __main__ guard,
                                       and no line longer than 120 characters
    test_example_names_itself          the ``example`` value of each summary is the file's own path
    test_extra_options_exist           every smaller option the run test passes (EXTRA) is declared by its
                                       example
    test_readme_lists_every_example    examples/README.md names every example and no file that is missing
    test_assets_are_listed             examples/assets/LICENSES.md names every file in examples/assets/
    test_example_runs                  each example runs on each device in its DEVICES tuple
    test_moved_scripts_are_tools       the measurement scripts are in tools/chip_runs/ and import no example

Public names. ``PUBLIC`` is ``__all__`` of ``neuron_sim/__init__.py`` plus the speed settings in ``SETTINGS``;
``PUBLIC_MODULES`` are the modules behind the names of ``__all__`` in the package's lazy table. An example may
import ``neuron_sim`` (with or without ``as``), ``from neuron_sim import X`` with ``X`` public, and
``from neuron_sim.M import Y`` with ``neuron_sim.M`` a public module and ``Y`` in that module's ``__all__``.
An attribute chain on the package, ``ns.A``, needs ``A`` public; ``ns.A.B`` with ``A`` a module needs ``B`` in
that module's ``__all__``. Other imports: the standard library, NumPy and MuJoCo. No attribute anywhere may
start with one underscore (dunders are fine), and no example imports tests, examples, tools or unittest.mock,
imports by name at run time, edits ``sys.path``, changes directory or reads environment variables.

The run test starts each example as a subprocess of the current Python, from an empty folder outside the
repository, with ``--nenv 2 --steps 3``, the smaller options of ``EXTRA`` and ``--out`` in a temporary folder.
It checks the exit code, the ``summary.json`` the example writes and that no file appeared under examples/.
The cpu run has no marker. The simulator run is marked ``simulator`` and is skipped without the NKI simulator;
the trainium run is marked ``chip`` and runs only with ``--chip``.
"""

import ast
import fnmatch
import functools
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / 'examples'
EXAMPLES = sorted(p.relative_to(EXAMPLES_DIR).as_posix() for p in EXAMPLES_DIR.rglob('*.py')
                  if '__pycache__' not in p.parts)
DEVICE_NAMES = ('cpu', 'simulator', 'trainium')
SETTINGS = ('fused', 'substeps', 'shards', 'envs_per_partition', 'convergence_exit', 'balance_engines',
            'dense_inertia', 'matrix_engine_hessian')
THIRD_PARTY = frozenset({'numpy', 'mujoco'})
SMOKE = ('--nenv', '2', '--steps', '3')
EXTRA = {                       # smaller sizes for examples whose own options cost time
    'render/pathtrace_room.py': ('--spp', '1', '--bounces', '1'),
    'render/pathtrace_materials.py': ('--spp', '1', '--bounces', '1'),
    'tutorials/02_parallel_rl.py': ('--iterations', '1'),
    'tutorials/04_cameras.py': ('--width', '32', '--height', '24'),
    'render/raster_lighting.py': ('--width', '32', '--height', '24'),
    'robotics/inverse_kinematics_arm.py': ('--iters', '20'),
    'sensors/lidar_ring.py': ('--beams', '8'),
    # the simulator runs every Newton iteration and line-search step (the box stack asks for 50 and 50): five
    # minutes a step uncapped
    'speed/speed_settings.py': ('--iterations', '4'),
    'solver/constraints_and_solvers.py': ('--iterations', '4'),
    # the capsule, box and mesh height-field contacts take most of an hour a step in the simulator
    'contact/meshes_on_terrain.py': ('--kinds', 'sphere'),
}
TIMEOUT = {'cpu': 600, 'simulator': 1800, 'trainium': 3600}

TUTORIALS = ('01_hello.py', '02_parallel_rl.py', '03_pd_control.py', '04_cameras.py', '05_soft_and_rigid.py')
TOPICS = ('tutorials', 'rigid', 'contact', 'solver', 'actuation', 'mpm', 'sph', 'pbd', 'fem', 'cloth', 'cable',
          'coupling', 'sensors', 'render', 'robotics', 'terrain', 'state', 'randomize', 'usd', 'speed')
FLAGS = ('--device', '--nenv', '--steps', '--out')
MAX_LINE = 120
MOVED_PATTERNS = ('train_*', 'benchmark_*', '*_benchmark.py', 'plan_timing_windows.py', 'pendulum_step_samples.py')
MOVED_SCRIPTS = (
    'envs/train_arm_reach.py',
    'envs/train_humanoid_elbow.py',
    'render/raster_tile_benchmark.py',
    'rigid/benchmark_euler_no_contact.py',
    'rigid/pendulum_step_samples.py',
    'runtime/humanoid_resident_benchmark.py',
    'runtime/plan_timing_windows.py',
    'solver/benchmark_boxstack_cg.py',
    'solver/benchmark_humanoid_newton.py',
)
LOCAL_ROOTS = frozenset({'tests', 'examples', 'tools'})
FORBIDDEN_ATTRIBUTES = {          # module -> attributes an example must not touch (paths, directory, environment)
    'os': frozenset({'chdir', 'environ', 'environb', 'getenv', 'getenvb', 'putenv', 'unsetenv'}),
    'sys': frozenset({'path'}),
}
DYNAMIC_IMPORTS = frozenset({'__import__', 'import_module'})
PYTHON_PATH = re.compile(r'[\w./-]+\.py')


# -- static helpers --------------------------------------------------------------------------------

@functools.cache
def _module(path):
    """The syntax tree of a source file."""
    path = Path(path)
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def _assigned(tree, name):
    """The literal value a module assigns to `name` at its top level, or None when it is not a literal.

    The last plain or annotated assignment wins; ``+=`` with a literal list or tuple extends it.
    """
    value = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, source = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, source = [node.target], node.value
        elif (isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add) and isinstance(node.target, ast.Name)
              and node.target.id == name):
            try:
                extra = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                value = None
                continue
            if isinstance(value, (list, tuple)) and isinstance(extra, (list, tuple)):
                value = type(value)([*value, *extra])
            else:
                value = None
            continue
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            try:
                value = ast.literal_eval(source)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                value = None
    return value


def _devices(relative):
    """The literal ``DEVICES`` tuple of an example (path relative to examples/), or None when it has none."""
    try:
        tree = _module(EXAMPLES_DIR / relative)
    except (OSError, SyntaxError, ValueError):
        return None
    value = _assigned(tree, 'DEVICES')
    if isinstance(value, tuple) and all(isinstance(name, str) for name in value):
        return value
    return None


class _Tables(NamedTuple):
    """What ``neuron_sim/__init__.py`` makes public, read without importing it."""

    all: tuple                  # __all__
    lazy: dict                  # _LAZY: public name -> (module, attribute or None for the module itself)
    public: frozenset           # __all__ plus SETTINGS
    public_modules: frozenset   # the modules behind the names of __all__


@functools.cache
def _package_tables():
    """``__all__``, ``_LAZY``, ``PUBLIC`` and ``PUBLIC_MODULES`` of the package, read with ``ast``."""
    tree = _module(ROOT / 'neuron_sim' / '__init__.py')
    names = _assigned(tree, '__all__')
    lazy = _assigned(tree, '_LAZY')
    assert isinstance(names, (list, tuple)), 'neuron_sim/__init__.py has no literal __all__'
    assert isinstance(lazy, dict), 'neuron_sim/__init__.py has no literal _LAZY table'
    missing = [name for name in SETTINGS if name not in lazy]
    assert not missing, f'speed settings missing from _LAZY in neuron_sim/__init__.py: {missing}'
    public_modules = frozenset(lazy[name][0] for name in names if name in lazy)
    return _Tables(tuple(names), dict(lazy), frozenset(names) | frozenset(SETTINGS), public_modules)


@functools.cache
def _module_all(dotted):
    """The names a package module makes public, read with ``ast``; None when they cannot be read.

    ``neuron_sim.camera`` is read from ``neuron_sim/camera.py`` or ``neuron_sim/camera/__init__.py``. The
    result is the literal ``__all__``; without one, the keys of a literal ``_LAZY`` table; else None.
    """
    parts = dotted.split('.')
    if parts[0] != 'neuron_sim':
        return None
    base = ROOT.joinpath(*parts)
    for path in (base.parent / (base.name + '.py'), base / '__init__.py'):
        if path.is_file():
            break
    else:
        return None
    try:
        tree = _module(path)
    except (OSError, SyntaxError, ValueError):
        return None
    names = _assigned(tree, '__all__')
    if isinstance(names, (list, tuple)) and all(isinstance(name, str) for name in names):
        return frozenset(names)
    lazy = _assigned(tree, '_LAZY')
    if isinstance(lazy, dict):
        return frozenset(name for name in lazy if isinstance(name, str))
    return None


def _is_private(name):
    """True for a name with a leading underscore that is not a dunder."""
    return name.startswith('_') and not (name.startswith('__') and name.endswith('__') and len(name) > 4)


def _chain(node):
    """For ``a.b.c`` return ``('a', ['b', 'c'])``; None when the chain does not start at a plain name."""
    attributes = []
    while isinstance(node, ast.Attribute):
        attributes.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return node.id, attributes[::-1]


def _import_problem(module):
    """Why an example may not import a module outside neuron_sim, or None when it may."""
    top = module.partition('.')[0]
    if top in LOCAL_ROOTS:
        return f'imports {module}: examples never import {top}'
    if module == 'unittest.mock' or module.startswith('unittest.mock.'):
        return f'imports {module}: examples use the real engine, not mocks'
    if top in sys.stdlib_module_names or top in THIRD_PARTY:
        return None
    return f'imports {module}, which is neither the standard library nor one of {sorted(THIRD_PARTY)}'


def _violations(relative):
    """Every use of a name an example may not use, as ``'<line>: <message>'`` (path relative to examples/)."""
    tables = _package_tables()
    tree = _module(EXAMPLES_DIR / relative)
    found = []
    package = set()                             # local names bound to neuron_sim itself
    modules = {}                                # local name -> public module it is bound to
    stdlib = {}                                 # local name -> 'os' or 'sys'

    def problem(node, message):
        found.append((getattr(node, 'lineno', 0), message))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == 'neuron_sim':
                    package.add(alias.asname or name)
                elif name.startswith('neuron_sim.'):
                    if name not in tables.public_modules:
                        problem(node, f'imports {name}, which is not a public module')
                    elif alias.asname is None:
                        problem(node, f'import {name} binds neuron_sim; write "from {name} import ..." or '
                                      f'"import {name} as <name>"')
                    else:
                        modules[alias.asname] = name
                else:
                    message = _import_problem(name)
                    top = name.partition('.')[0]
                    if message:
                        problem(node, message)
                    elif alias.asname is not None and name in FORBIDDEN_ATTRIBUTES:
                        stdlib[alias.asname] = name
                    elif alias.asname is None and top in FORBIDDEN_ATTRIBUTES:
                        stdlib[top] = top
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problem(node, 'relative import: an example is a script, not part of a package')
                continue
            module = node.module or ''
            imported = [alias.name for alias in node.names]
            if '*' in imported:
                problem(node, f'from {module} import *')
            if module == 'neuron_sim':
                for alias in node.names:
                    if alias.name == '*':
                        continue
                    if alias.name not in tables.public:
                        problem(node, f'neuron_sim.{alias.name} is not a public name')
                        continue
                    target = tables.lazy.get(alias.name)
                    if target is not None and target[1] is None:
                        modules[alias.asname or alias.name] = target[0]
            elif module.startswith('neuron_sim.'):
                if module not in tables.public_modules:
                    problem(node, f'imports from {module}, which is not a public module')
                    continue
                allowed = _module_all(module)
                for name in imported:
                    if name == '*':
                        continue
                    if _is_private(name) or (allowed is not None and name not in allowed):
                        problem(node, f'{module}.{name} is not in the __all__ of {module}')
            else:
                if module == 'unittest' and 'mock' in imported:
                    problem(node, 'imports unittest.mock: examples use the real engine, not mocks')
                message = _import_problem(module)
                if message:
                    problem(node, message)
                for name in imported:
                    if name in FORBIDDEN_ATTRIBUTES.get(module, ()):
                        problem(node, f'imports {module}.{name}: examples do not touch paths, the working '
                                      f'directory or environment variables')
                    elif _is_private(name):
                        problem(node, f'imports the private name {module}.{name}')

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            called = function.id if isinstance(function, ast.Name) else (
                function.attr if isinstance(function, ast.Attribute) else None)
            if called in DYNAMIC_IMPORTS:
                problem(node, f'calls {called}(): examples import by name, at the top of the file')
        if not isinstance(node, ast.Attribute):
            continue
        if _is_private(node.attr):
            problem(node, f'uses the private attribute .{node.attr}')
            continue
        chain = _chain(node)
        if chain is None:
            continue
        root, attributes = chain
        depth = len(attributes)
        if root in package:
            first = attributes[0]
            if depth == 1 and first not in tables.public:
                problem(node, f'{root}.{first} is not a public name')
            elif depth == 2 and first in tables.public:
                target = tables.lazy.get(first)
                if target is not None and target[1] is None:
                    allowed = _module_all(target[0])
                    if allowed is not None and attributes[1] not in allowed:
                        problem(node, f'{root}.{first}.{attributes[1]} is not in the __all__ of {target[0]}')
        elif root in modules and depth == 1:
            allowed = _module_all(modules[root])
            if allowed is not None and attributes[0] not in allowed:
                problem(node, f'{root}.{attributes[0]} is not in the __all__ of {modules[root]}')
        elif root in stdlib and depth == 1 and attributes[0] in FORBIDDEN_ATTRIBUTES[stdlib[root]]:
            problem(node, f'uses {stdlib[root]}.{attributes[0]}: examples do not touch paths, the working '
                          f'directory or environment variables')
    return [f'{line}: {message}' for line, message in sorted(set(found))]


def _is_main_guard(node):
    """True for ``if __name__ == '__main__':`` (either order of the two sides)."""
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    test = node.test
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    sides = (test.left, test.comparators[0])
    has_name = any(isinstance(side, ast.Name) and side.id == '__name__' for side in sides)
    has_main = any(isinstance(side, ast.Constant) and side.value == '__main__' for side in sides)
    return has_name and has_main


def _flags(tree):
    """The option strings of every ``add_argument`` call in a syntax tree (``'--device'``, ``'--nenv'``, ...)."""
    return {argument.value for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'add_argument'
            for argument in node.args if isinstance(argument, ast.Constant) and isinstance(argument.value, str)}


def _contract_problems(relative):
    """Every way an example breaks the shape of a file every example shares (path relative to examples/)."""
    path = EXAMPLES_DIR / relative
    text = path.read_text(encoding='utf-8')
    tree = _module(path)
    problems = []
    docstring = ast.get_docstring(tree, clean=False)
    if not docstring:
        problems.append('no module docstring')
    elif not docstring.splitlines()[0].strip():
        problems.append('the first line of the docstring is empty (it is the description of --help)')
    devices = _devices(relative)
    if devices is None:
        problems.append('no module-level DEVICES tuple literal')
    elif not devices:
        problems.append('DEVICES is empty')
    elif devices != tuple(name for name in DEVICE_NAMES if name in devices) or len(set(devices)) != len(devices):
        problems.append(f'DEVICES {devices} is not an ordered subset of {DEVICE_NAMES}')
    flags = _flags(tree)
    missing = [flag for flag in FLAGS if flag not in flags]
    if missing:
        problems.append(f'no add_argument for {", ".join(missing)}')
    if not any(isinstance(node, ast.FunctionDef) and node.name == 'main' for node in tree.body):
        problems.append('no top-level def main')
    if not any(_is_main_guard(node) for node in tree.body):
        problems.append("no top-level if __name__ == '__main__': guard")
    long_lines = [number for number, line in enumerate(text.splitlines(), 1) if len(line) > MAX_LINE]
    if long_lines:
        problems.append(f'lines longer than {MAX_LINE} characters: {long_lines}')
    return problems


def _paths(folder):
    """Every file and folder under `folder`, relative to it."""
    return {path.relative_to(folder).as_posix() for path in folder.rglob('*')}


def _not_finite(value, where='summary'):
    """The places in a parsed JSON value that hold a number that is not finite (NaN or infinity)."""
    if isinstance(value, bool):
        return []
    if isinstance(value, float):
        return [] if math.isfinite(value) else [f'{where} = {value}']
    if isinstance(value, dict):
        return [bad for key, item in value.items() for bad in _not_finite(item, f'{where}[{key!r}]')]
    if isinstance(value, list):
        return [bad for index, item in enumerate(value) for bad in _not_finite(item, f'{where}[{index}]')]
    return []


def _tail(text, count=40):
    """The last `count` lines of a captured stream."""
    if isinstance(text, bytes):
        text = text.decode('utf-8', 'replace')
    return '\n'.join((text or '').splitlines()[-count:])


def _report(example, device, outcome, stdout, stderr):
    """The failure message of a run: what happened and the end of both output streams."""
    return (f'{example} on {device} {outcome}\n'
            f'--- last 40 lines of stdout ---\n{_tail(stdout)}\n'
            f'--- last 40 lines of stderr ---\n{_tail(stderr)}')


_MARKS = {'cpu': (), 'simulator': (pytest.mark.simulator,), 'trainium': (pytest.mark.chip,)}


def _run_params():
    """One parameter per example and device in its DEVICES tuple; an example without the tuple runs on cpu."""
    params = []
    for example in EXAMPLES:
        for device in _devices(example) or ('cpu',):
            if device in _MARKS:
                params.append(pytest.param(example, device, marks=_MARKS[device], id=f'{example}-{device}'))
    return params


def _summary_names(tree):
    """The literal values given to an ``example`` key anywhere in a file: ``dict(example=...)`` or ``{'example': ...}``.

    A value that is not a string literal is returned as None.
    """
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
            values += [_literal_string(keyword.value) for keyword in node.keywords if keyword.arg == 'example']
        elif isinstance(node, ast.Dict):
            values += [_literal_string(value) for key, value in zip(node.keys, node.values, strict=True)
                       if isinstance(key, ast.Constant) and key.value == 'example']
    return values


def _literal_string(node):
    """The string of a string literal node, else None."""
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


# -- tests -----------------------------------------------------------------------------------------

def test_examples_exist():
    """The tutorials, the quick start and one example per topic exist; no measurement script is left behind."""
    problems = []
    if 'quick_start.py' not in EXAMPLES:
        problems.append('examples/quick_start.py is missing')
    problems += [f'examples/tutorials/{name} is missing' for name in TUTORIALS
                 if f'tutorials/{name}' not in EXAMPLES]
    folders = {example.split('/')[0] for example in EXAMPLES if '/' in example}
    problems += [f'no example in examples/{topic}/' for topic in TOPICS if topic not in folders]
    for path in sorted(EXAMPLES_DIR.rglob('*')):
        if path.is_file() and any(fnmatch.fnmatch(path.name, pattern) for pattern in MOVED_PATTERNS):
            problems.append(f'examples/{path.relative_to(EXAMPLES_DIR).as_posix()} is a measurement script; '
                            f'it belongs in tools/chip_runs/')
    assert not problems, '\n'.join(problems)


@pytest.mark.parametrize('example', EXAMPLES)
def test_example_uses_public_names(example):
    """An example imports and reaches only public names of neuron_sim, the standard library, NumPy and MuJoCo."""
    found = _violations(example)
    assert not found, f'examples/{example} uses names it may not use:\n' + '\n'.join(found)


@pytest.mark.parametrize('example', EXAMPLES)
def test_example_command_line(example):
    """An example has a docstring, DEVICES, the four common flags, main(), a __main__ guard and short lines."""
    problems = _contract_problems(example)
    assert not problems, f'examples/{example}:\n' + '\n'.join(problems)


@pytest.mark.parametrize('example', EXAMPLES)
def test_example_names_itself(example):
    """The summary of an example names the file: one literal ``example`` value, its path relative to examples/."""
    names = _summary_names(_module(EXAMPLES_DIR / example))
    assert names == [example], f'examples/{example}: the summary names {names}, expected [{example!r}]'


def test_extra_options_exist():
    """Every row of EXTRA names an example, and every option in it is one that example declares."""
    problems = []
    for example, extra in sorted(EXTRA.items()):
        if example not in EXAMPLES:
            problems.append(f'EXTRA names examples/{example}, which does not exist')
            continue
        options = [word for word in extra if word.startswith('--')]
        if not options:
            problems.append(f'EXTRA[{example!r}] holds no option')
        declared = _flags(_module(EXAMPLES_DIR / example))
        problems += [f'EXTRA[{example!r}] passes {option}, which examples/{example} does not declare'
                     for option in options if option not in declared]
        problems += [f'EXTRA[{example!r}] passes {option}, which the run test already sets'
                     for option in options if option in FLAGS]
    assert not problems, '\n'.join(problems)


def test_readme_lists_every_example():
    """examples/README.md names every example and no Python file that does not exist."""
    readme = EXAMPLES_DIR / 'README.md'
    assert readme.is_file(), 'examples/README.md is missing'
    text = readme.read_text(encoding='utf-8')
    problems = [f'examples/{example} is not in examples/README.md' for example in EXAMPLES if example not in text]
    named = set()
    for span in _spans(text.replace('```', '`'), '`', '`'):
        named.update(_python_paths(span))
    for target in _spans(text, '](', ')'):
        named.update(_python_paths(target.split('#')[0]))
    for name in sorted(named):
        relative = name.removeprefix('./')
        if not ((EXAMPLES_DIR / relative).is_file() or (ROOT / relative).is_file()):
            problems.append(f'examples/README.md names {name}, which does not exist')
    assert not problems, '\n'.join(problems)


def _spans(text, start, end):
    """The pieces of `text` between each `start` and the next `end`."""
    pieces = []
    position = text.find(start)
    while position >= 0:
        begin = position + len(start)
        stop = text.find(end, begin)
        if stop < 0:
            break
        pieces.append(text[begin:stop])
        position = text.find(start, stop + len(end))
    return pieces


def _python_paths(text):
    """The words of `text` that are plain paths of Python files; placeholders such as ``<name>.py`` are skipped."""
    words = (word.strip('"\'()[]').rstrip('.,;:') for word in text.split())
    return {word for word in words if PYTHON_PATH.fullmatch(word)}


def test_assets_are_listed():
    """examples/assets/LICENSES.md names every other file in examples/assets/."""
    assets = EXAMPLES_DIR / 'assets'
    licences = assets / 'LICENSES.md'
    assert licences.is_file(), 'examples/assets/LICENSES.md is missing'
    text = licences.read_text(encoding='utf-8')
    files = sorted(path.relative_to(assets).as_posix() for path in assets.rglob('*')
                   if path.is_file() and path != licences and '__pycache__' not in path.parts)
    missing = [name for name in files if name not in text]
    assert not missing, f'examples/assets/LICENSES.md does not list: {missing}'


@pytest.mark.parametrize(('example', 'device'), _run_params())
def test_example_runs(example, device, tmp_path):
    """The example runs from a folder outside the repository and writes a sound summary.json to --out."""
    cwd = tmp_path / 'run'
    cwd.mkdir()
    out = tmp_path / 'out'
    env = dict(os.environ)                      # read now: device tests get their compile target per test
    env['PYTHONPATH'] = os.pathsep.join(part for part in (str(ROOT), env.get('PYTHONPATH')) if part)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    command = [sys.executable, str(EXAMPLES_DIR / example), '--device', device, *SMOKE, *EXTRA.get(example, ()),
               '--out', str(out)]
    before = _paths(EXAMPLES_DIR)
    try:
        result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True,
                                timeout=TIMEOUT[device], check=False)
    except subprocess.TimeoutExpired as error:
        pytest.fail(_report(example, device, f'did not finish in {TIMEOUT[device]} s', error.stdout, error.stderr))
    assert result.returncode == 0, _report(example, device, f'exited with {result.returncode}', result.stdout,
                                           result.stderr)

    summary_path = out / 'summary.json'
    assert summary_path.is_file(), f'{example} on {device} wrote no summary.json to --out'
    try:
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
    except ValueError as error:
        pytest.fail(f'{example} on {device}: summary.json is not JSON: {error}')
    assert isinstance(summary, dict), f'{example} on {device}: summary.json holds {type(summary).__name__}'
    expected = {'example': example, 'device': device, 'nenv': 2, 'steps': 3}
    wrong = {key: summary.get(key) for key, value in expected.items() if summary.get(key) != value}
    assert not wrong, f'{example} on {device}: summary.json has {wrong}, expected {expected}'
    bad = _not_finite(summary)
    assert not bad, f'{example} on {device}: summary.json holds numbers that are not finite: {bad}'

    after = _paths(EXAMPLES_DIR)
    assert after == before, (f'{example} on {device} changed examples/: added {sorted(after - before)}, '
                             f'removed {sorted(before - after)}')


def test_moved_scripts_are_tools():
    """The measurement scripts that use internal modules live in tools/chip_runs/ and import no example."""
    folder = ROOT / 'tools' / 'chip_runs'
    problems = []
    for relative in MOVED_SCRIPTS:
        path = folder / relative
        if not path.is_file():
            problems.append(f'tools/chip_runs/{relative} is missing')
            continue
        for node in ast.walk(_module(path)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or '']
            else:
                continue
            for name in names:
                if name == 'examples' or name.startswith('examples.'):
                    problems.append(f'tools/chip_runs/{relative}:{node.lineno}: imports {name}')
    assert not problems, '\n'.join(problems)
