"""The package is fully declared, registered, reachable and layered, the operator manifest is current, and every
NKI kernel takes named inputs.

These checks read source only: they need neither NumPy nor the device toolchain.
"""

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script, *arguments):
    return subprocess.run([sys.executable, '-B', str(ROOT / 'tools' / script), *arguments], cwd=ROOT,
                          capture_output=True, text=True, check=False)


def test_package_is_declared_reachable_and_layered():
    done = _run('check_package.py', '--strict')
    assert done.returncode == 0, done.stdout[-6000:] + done.stderr[-2000:]


def test_manifest_matches_the_declarations():
    done = _run('build_manifest.py', '--check')
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-6000:]


def _jit(node):
    """True for ``nki.jit``, ``jit`` or a call of either (``nki.jit(...)``)."""
    if isinstance(node, ast.Call):
        node = node.func
    return isinstance(node, (ast.Name, ast.Attribute)) and (getattr(node, 'id', None) or node.attr) == 'jit'


def _kernel_problems(path, tree):
    """``path:line: name`` for each kernel that takes ``*args``, ``**kwargs`` or keyword-only inputs, for each
    optional input whose default is not None, and for each ``nki.jit(...)`` call whose argument is not a function
    named in the module."""
    wrapped, problems = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _jit(node.func):
            for argument in node.args:
                if isinstance(argument, ast.Name):
                    wrapped.add(argument.id)
                else:
                    problems.append(f'{path}:{node.lineno}: nki.jit of {ast.unparse(argument)}, not a named function')
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not (any(_jit(decorator) for decorator in node.decorator_list) or node.name in wrapped):
            continue
        arguments = node.args
        if arguments.vararg or arguments.kwarg or arguments.kwonlyargs or arguments.posonlyargs:
            problems.append(f'{path}:{node.lineno}: {node.name} takes a variable or keyword-only input list')
        defaults = arguments.defaults
        if any(not (isinstance(value, ast.Constant) and value.value is None) for value in defaults):
            problems.append(f'{path}:{node.lineno}: {node.name} has an optional input whose default is not None')
    return problems


def test_kernels_take_named_inputs():
    """Every NKI kernel names its inputs: no ``*args``, ``**kwargs`` or keyword-only inputs, and an optional input
    defaults to None. A launch passes the inputs by position, in the order of the kernel's ports."""
    problems = []
    for path in sorted((ROOT / 'neuron_sim').rglob('*.py')):
        source = path.read_text(encoding='utf-8')
        if 'jit' not in source:
            continue
        problems += _kernel_problems(path.relative_to(ROOT).as_posix(), ast.parse(source, str(path)))
    assert not problems, '\n'.join(problems)
