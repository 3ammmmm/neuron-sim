"""Replay the simulator tests of a standalone operator with every kernel launch on the NeuronCore.

A chip test of a standalone operator reuses the inputs, the reference and the checks of the operator's simulator
test module, unchanged, and moves only the launches::

    from tests.solver.sleep import test_sleep_excitation as simulator
    from tests.support import chip_replay

    pytestmark = pytest.mark.chip
    chip_replay.replay_module(simulator, globals())

:func:`replay_module` puts into the chip module one test per simulator-level test of ``simulator``:

- a test is simulator-level when it carries the ``simulator`` mark, when one of its parametrizations has values
  marked ``simulator``, or when it uses (directly or through another fixture of the module) a fixture whose
  parameters are marked ``simulator``;
- execution-level parametrizations keep only their ``simulator`` values (``'nki'``, ``'level1'``...): the values
  marked ``compiled`` are dropped, as is the ``simulator`` mark itself; every other parametrization and fixture is
  the simulator module's own;
- the body is the simulator test's body, run inside :func:`on_chip`.

:func:`on_chip` routes the launches and keeps the execution witness:

- ``neuron_sim.runtime.executor.using('trainium')`` is entered, so ``Kernel.simulate_batch``, ``Kernel.simulate``
  and every array-level entry that launches through them run on the core;
- ``kernel_contract_checks.simulator_only``, the simulator tests' witness, is replaced by :func:`chip_only`,
  which keeps its rule that the NumPy reference is never called and asserts that the block launched on the core
  (and launched nothing for a call with no work);
- after the body, the test must have launched at least once on the core, so a test whose launches bypass
  ``Kernel.simulate_batch`` fails instead of passing in the simulator.

Tolerances are the simulator tests' own: nothing in the checks changes. ``exclude`` names simulator tests that
do not launch a kernel (input validation that raises before any launch), with the reason.
"""

import functools
import inspect
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from _pytest.fixtures import FixtureFunctionDefinition
from _pytest.mark.structures import ParameterSet

KEEP, DROP = 'simulator', ('compiled', 'chip')
SIMULATOR_NAMES, COMPILED_NAMES = ('nki', 'level1'), ('trn2', 'level2')


def _reference_files():
    from neuron_sim import ops
    from neuron_sim.runtime import conv as _conv

    root = Path(_conv.__file__).resolve().parents[2]
    units = [ops.get(name) for name in ops.names(internal=True)]
    files = {str(root.joinpath(*unit.module.split('.'), 'reference.py')) for unit in units
             if unit.shape == 'package' and unit.reference}
    files |= {str(root.joinpath(*unit.module.split('.'))) + '.py' for unit in units
              if unit.shape == 'module' and unit.reference and not unit.kernel}
    return files


@contextmanager
def chip_only(launch=True):
    """Chip counterpart of ``kernel_contract_checks.simulator_only``: the reference never runs, the core does."""
    from neuron_sim.runtime import executor

    scope = executor._SCOPE.get()
    assert scope is not None and scope.device == 'trn', 'chip_only needs executor.using("trainium")'
    reference = _reference_files()
    before = scope.launches
    old = sys.getprofile()

    def observe(frame, event, arg):
        if event == 'call' and frame.f_code.co_filename in reference:
            raise AssertionError('chip run called the reference')
        if old is not None:
            old(frame, event, arg)

    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(old)
    if launch:
        assert scope.launches > before, 'no launch reached the NeuronCore'
    else:
        assert scope.launches == before, 'the NeuronCore launched for a call with no work'


@contextmanager
def on_chip(monkeypatch):
    """Run the block with standalone launches on the core and the simulator witness replaced by :func:`chip_only`."""
    from neuron_sim.runtime import executor
    from tests.support import kernel_contract_checks

    monkeypatch.setattr(kernel_contract_checks, 'simulator_only', chip_only)
    with executor.using('trainium') as scope:
        yield scope
    assert scope.launches > 0, 'no launch reached the NeuronCore'


def _level(value):
    """'keep' for a simulator value, 'drop' for a compiled or chip one, None for an ordinary value.

    A value is a level by its mark, or, unmarked, by its name: ``'nki'`` / ``'level1'`` run in the simulator and
    ``'trn2'`` / ``'level2'`` compile for trn2 in the simulator tests that name their levels so.
    """
    names = {mark.name for mark in getattr(value, 'marks', ())} if isinstance(value, ParameterSet) else set()
    if KEEP in names:
        return 'keep'
    if names & set(DROP):
        return 'drop'
    raw = value.values if isinstance(value, ParameterSet) else (value,)
    if len(raw) == 1 and isinstance(raw[0], str):
        if raw[0] in SIMULATOR_NAMES:
            return 'keep'
        if raw[0] in COMPILED_NAMES:
            return 'drop'
    return None


def _strip(value):
    if not isinstance(value, ParameterSet):
        return value
    marks = [mark for mark in value.marks if mark.name != KEEP]
    return pytest.param(*value.values, marks=marks, id=value.id)


def _filtered(values, ids=None):
    """(values, ids, is_level) with the compiled values dropped and the simulator marks stripped."""
    values = list(values)
    levels = [_level(value) for value in values]
    if not any(levels):
        return values, ids, False
    kept = [index for index, level in enumerate(levels) if level != 'drop']
    new = [_strip(values[index]) if levels[index] else values[index] for index in kept]
    if isinstance(ids, (list, tuple)):
        ids = [ids[index] for index in kept]
    return new, ids, True


def _parametrize(mark):
    values = mark.args[1] if len(mark.args) > 1 else mark.kwargs['argvalues']
    ids = mark.kwargs.get('ids')
    new, ids, level = _filtered(values, ids)
    if not level:
        return mark, False
    kwargs = {key: value for key, value in mark.kwargs.items() if key not in ('argvalues', 'ids')}
    if ids is not None:
        kwargs['ids'] = ids
    return pytest.mark.parametrize(mark.args[0], new, **kwargs).mark, True


def _level_fixture(definition):
    """A copy of fixture ``definition`` with its compiled parameters dropped, or None when it has no level."""
    marker = definition._fixture_function_marker
    if not marker.params:
        return None
    params, ids, level = _filtered(marker.params, marker.ids)
    if not level:
        return None
    return pytest.fixture(scope=marker.scope, params=params, ids=ids, autouse=marker.autouse,
                          name=marker.name)(definition._get_wrapped_function())


def _replay(function, marks):
    parameters = inspect.signature(function).parameters

    @functools.wraps(function)
    def test(monkeypatch, **arguments):
        if 'monkeypatch' in parameters:
            arguments['monkeypatch'] = monkeypatch
        with on_chip(monkeypatch):
            function(**arguments)

    own = [inspect.Parameter('monkeypatch', inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    test.__signature__ = inspect.Signature(own + [parameter for name, parameter in parameters.items()
                                                  if name != 'monkeypatch'])
    del test.__wrapped__
    test.pytestmark = marks
    return test


def replay_module(simulator, namespace, exclude=None):
    """Put into ``namespace`` the fixtures of ``simulator`` and a chip replay of each simulator-level test.

    Returns the names of the replayed tests. ``exclude`` maps simulator tests that launch no kernel to the reason.
    """
    exclude = dict(exclude or {})
    fixtures, level_names = {}, set()
    for name, value in vars(simulator).items():
        if isinstance(value, FixtureFunctionDefinition):
            copy = _level_fixture(value)
            fixtures[name] = copy or value
            if copy is not None:
                level_names.add(value._fixture_function_marker.name or name)
    requires = {(value._fixture_function_marker.name or name): set(
        inspect.signature(value._get_wrapped_function()).parameters) for name, value in fixtures.items()}
    changed = True
    while changed:
        changed = False
        for name, needs in requires.items():
            if name not in level_names and needs & level_names:
                level_names.add(name)
                changed = True
    replayed = []
    for name, function in vars(simulator).items():
        if not name.startswith('test') or not inspect.isfunction(function) or function.__module__ != simulator.__name__:
            continue
        marks, level = [], False
        for mark in getattr(function, 'pytestmark', ()):
            if mark.name == KEEP:
                level = True
                continue
            if mark.name in DROP:          # the level marks of the function; its own levels are kept below
                continue
            if mark.name == 'parametrize':
                mark, is_level = _parametrize(mark)
                level |= is_level
            marks.append(mark)
        level |= bool(set(inspect.signature(function).parameters) & level_names)
        if not level:
            continue
        if name in exclude:
            exclude.pop(name)
            continue
        namespace[name] = _replay(function, marks)
        replayed.append(name)
    if exclude:
        raise ValueError(f'{simulator.__name__} has no simulator-level tests {sorted(exclude)}')
    if not replayed:
        raise ValueError(f'{simulator.__name__} has no simulator-level test to replay')
    namespace.update(fixtures)
    return replayed


__all__ = ['chip_only', 'on_chip', 'replay_module']
