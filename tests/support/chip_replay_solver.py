"""Replay the simulator tests of a standalone operator with every kernel launch on the NeuronCore.

A chip test of a standalone operator reuses the inputs, the reference and the checks of the operator's simulator
test module, unchanged, and moves only the launches::

    from tests.solver.sleep import test_sleep_excitation as simulator
    from tests.support import chip_replay_solver as chip_replay

    pytestmark = pytest.mark.chip
    chip_replay.replay_module(simulator, globals())

:func:`replay_module` puts into the chip module one test per simulator-level test of ``simulator``:

- a test is simulator-level when it carries the ``simulator`` mark, when one of its parametrizations has values
  marked ``simulator``, or when it uses (directly or through another fixture of the module) a fixture whose
  parameters are marked ``simulator``;
- execution-level parametrizations keep only their ``simulator`` values (``'nki'``, ``'level1'``...): the values
  marked ``compiled`` are dropped, as is the ``simulator`` mark itself; every other parametrization and fixture is
  the simulator module's own;
- the body is the simulator test's body, run inside :func:`on_chip`; the fixtures that carry the level, and those
  that use them, set up (and tear down) with their launches on the core too, since a module fixture may compute
  every frame once for the tests that read it.

:func:`on_chip` routes the launches and keeps the execution witness:

- ``neuron_sim.runtime.executor.using('trainium')`` is entered, so ``Kernel.simulate_batch``, ``Kernel.simulate``
  and every array-level entry that launches through them run on the core; a test that calls
  ``nki.simulate(function)(*arrays)`` on a bare kernel function gets :func:`chip_simulate`, which compiles the
  function for those inputs, runs it on the core and returns what ``nki.simulate`` would;
- ``kernel_contract_checks.simulator_only``, the simulator tests' witness, is replaced by :func:`chip_only`,
  which keeps its rule that the NumPy reference is never called and asserts that the block launched on the core
  (and launched nothing for a call with no work), and ``kernel_contract_checks.launches``, which records the
  simulator calls of a block, by :func:`chip_launches`, which records its launches on the core;
- a test passes only when the core did its work: its body launched on the core, a :func:`chip_only` witness
  checked the launches, or the fixtures it reads launched on the core when they were set up. A test whose
  launches bypass ``Kernel.simulate_batch`` fails instead of passing in the simulator.

Tolerances are the simulator tests' own: nothing in the checks changes. ``exclude`` names simulator tests, or
cases of one, that launch no kernel (input validation that raises before any launch, plan construction, an empty
batch), with the reason.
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
SIMULATOR_NAMES, COMPILED_NAMES = ('nki', 'level1'), ('trn2', 'level2', 'compiler', 'compiled')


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
    scope.witnessed = True


@contextmanager
def chip_launches():
    """Chip counterpart of ``kernel_contract_checks.launches``: records the function of each kernel the block
    launches on the core."""
    from neuron_sim.runtime import executor

    device = executor._launch_on_device
    calls = []

    def observe(kernel, args):
        calls.append(kernel.function)
        return device(kernel, args)

    executor._launch_on_device = observe
    try:
        yield calls
    finally:
        executor._launch_on_device = device


# (kernel function, input shapes and dtypes) -> (compiled kernel, loaded program, input keys by argument index)
_PROGRAMS = {}


def _program(function, args):
    """Compile a bare ``nki.jit`` function for these inputs once per process and load it on the core."""
    from tempfile import TemporaryDirectory

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime import device

    key = (function, tuple((array.shape, array.dtype.str) for array in args))
    if key not in _PROGRAMS:
        runtime, _ = device._runtime()
        names = tuple(f'arg{index}' for index in range(len(args)))
        kernel = _conv.Kernel(f'chip_replay_{getattr(function, "__name__", "kernel")}', names, (), 1, {}, None,
                              function, tuple(array.shape for array in args),
                              tuple(array.dtype.type for array in args))
        with TemporaryDirectory(prefix='chip_replay_') as folder:
            compiled, tensors = device._compile_neff(kernel, folder)
            model = runtime.NrtpyModel.load_from_neff(compiled.neff_path, core_id=device._CORE)
        index = dict(zip(tensors, range(len(args)), strict=True))
        if any(key.endswith('.must_alias_input') for key in model.input_tensors_info):
            raise NotImplementedError(f'{kernel.segment}: an in-place output needs resident execution')
        _PROGRAMS[key] = compiled, model, {key: index[key] for key in model.input_tensors_info}
    return _PROGRAMS[key]


def chip_simulate(function):
    """Chip counterpart of ``nki.simulate`` for a bare kernel function: runs it on the core and returns its outputs
    in the form ``nki.simulate`` returns them (one array or a tuple, as the function returns)."""
    import numpy as np
    from nki.compiler.driver import _build_nki_return_value
    from nki.compiler.ncc_driver import copy_to_outputs

    from neuron_sim.runtime import device, executor
    from neuron_sim.sim import Sim

    def run(*args, **kwargs):
        if kwargs or not all(isinstance(array, np.ndarray) for array in args):
            raise TypeError('chip_simulate launches a kernel function on arrays passed by position only')
        compiled, model, sources = _program(function, args)
        runtime, session = device._runtime()
        buffers = Sim._buffers(executor._TRANSFERS)
        uploaded, inputs = [], {}
        for key, position in sources.items():
            array = np.ascontiguousarray(args[position])
            info = model.input_tensors_info[key]
            if array.nbytes != info.size or array.dtype != np.dtype(info.dtype):
                raise ValueError(f'input {position} is {array.nbytes} bytes of {array.dtype}; the compiled kernel '
                                 f'expects {info.size} bytes of {np.dtype(info.dtype)}')
            uploaded.append(buffers.write(array=array, name=f'arg{position}', core=device._CORE))
            inputs[key] = uploaded[-1].tensor_ref
        specs = [spec for spec in compiled.output_specs if spec is not None]
        results, outputs = [], {}
        for spec in specs:
            info = model.output_tensors_info[spec.name]
            ref = session.allocate_tensor(size=info.size, core_id=device._CORE, name=spec.name)
            results.append(runtime.NrtpyTensor(ref, tuple(info.shape), np.dtype(info.dtype), spec.name))
            outputs[spec.name] = results[-1].tensor_ref
        session.execute(model.model_ref, inputs, outputs)
        scope = executor._SCOPE.get()
        if scope is not None:
            scope.launches += 1
        arrays = compiled.prepare_outputs()
        copy_to_outputs([buffers.read(tensor) for tensor in results], specs, arrays)
        return _build_nki_return_value(compiled, arrays)

    return run


@contextmanager
def _routed():
    """Standalone launches on the core, the simulator witnesses replaced by their chip counterparts (:func:`chip_only`,
    :func:`chip_launches`) and ``nki.simulate`` by :func:`chip_simulate`; yields the scope."""
    import nki

    from neuron_sim.runtime import executor
    from tests.support import kernel_contract_checks

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernel_contract_checks, 'simulator_only', chip_only)
        patch.setattr(kernel_contract_checks, 'launches', chip_launches)
        patch.setattr(nki, 'simulate', chip_simulate)
        with executor.using('trainium') as scope:
            scope.witnessed = False
            yield scope


@contextmanager
def on_chip(setup_launches=0):
    """Run the block on the core (:func:`_routed`) and require that the core did the work.

    The block passes when it launched on the core, when a :func:`chip_only` witness in it checked the launches
    (an empty batch launches nothing), or when the fixtures it uses launched on the core when they were set up
    (``setup_launches``), as a module fixture that computes every frame once does.
    """
    with _routed() as scope:
        yield scope
    assert scope.launches > 0 or scope.witnessed or setup_launches > 0, 'no launch reached the NeuronCore'


# (fixture name, fixture parameter) -> launches its setup sent to the core
_SETUP = {}


def _level(value):
    """'keep' for a simulator value, 'drop' for a compiled or chip one, None for an ordinary value.

    A value is a level by its mark, or, unmarked, by its name: ``'nki'`` / ``'level1'`` run in the simulator and
    ``'trn2'`` / ``'level2'`` / ``'compiler'`` / ``'compiled'`` compile for trn2 in the simulator tests that name their levels so.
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
    """(values, ids, is_level) with the compiled values dropped and the simulator marks stripped.

    Unmarked values are classified by their ids when the ids name the levels (``ids=['nki', 'trn2']``).
    """
    values = list(values)
    levels = [_level(value) for value in values]
    if not any(levels) and isinstance(ids, (list, tuple)) and len(ids) == len(values):
        levels = [_level(name) for name in ids]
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


def _fixture_level(definition):
    """(params, ids) of fixture ``definition`` with its compiled parameters dropped, or None when it has no level."""
    marker = definition._fixture_function_marker
    if not marker.params:
        return None
    params, ids, level = _filtered(marker.params, marker.ids)
    return (params, ids) if level else None


def _param(request):
    return getattr(request, 'param', None)


def _routed_fixture(definition, name, params, ids):
    """A copy of fixture ``definition`` whose setup and teardown launch on the core; records the setup launches."""
    marker = definition._fixture_function_marker
    original = definition._get_wrapped_function()
    parameters = inspect.signature(original).parameters

    def arguments_of(request, arguments):
        if 'request' in parameters:
            arguments['request'] = request
        return arguments

    if inspect.isgeneratorfunction(original):
        def fixture(request, **arguments):
            with _routed() as scope:
                steps = original(**arguments_of(request, arguments))
                value = next(steps)
            _SETUP[name, _param(request)] = scope.launches
            yield value
            with _routed():
                next(steps, None)
    else:
        def fixture(request, **arguments):
            with _routed() as scope:
                value = original(**arguments_of(request, arguments))
            _SETUP[name, _param(request)] = scope.launches
            return value

    own = [inspect.Parameter('request', inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    fixture.__signature__ = inspect.Signature(own + [parameter for key, parameter in parameters.items()
                                                     if key != 'request'])
    fixture.__name__ = fixture.__qualname__ = original.__name__
    if params is None:
        params, ids = marker.params, marker.ids
    return pytest.fixture(scope=marker.scope, params=params, ids=ids, autouse=marker.autouse,
                          name=marker.name)(fixture)


def _replay(function, marks, level_fixtures, skips):
    parameters = inspect.signature(function).parameters

    @functools.wraps(function)
    def test(request, **arguments):
        if request.node.name in skips:
            pytest.skip(skips[request.node.name])
        if 'request' in parameters:
            arguments['request'] = request
        callspec = getattr(request.node, 'callspec', None)
        values = callspec.params if callspec is not None else {}
        setup = sum(_SETUP.get((name, values.get(name)), 0)
                    for name in level_fixtures & set(request.fixturenames))
        with on_chip(setup):
            function(**arguments)

    own = [inspect.Parameter('request', inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    test.__signature__ = inspect.Signature(own + [parameter for name, parameter in parameters.items()
                                                  if name != 'request'])
    del test.__wrapped__
    test.pytestmark = marks
    return test


def replay_module(simulator, namespace, exclude=None):
    """Put into ``namespace`` the fixtures of ``simulator`` and a chip replay of each simulator-level test.

    Returns the names of the replayed tests. ``exclude`` maps simulator tests that launch no kernel to the reason:
    a test name leaves the test out, a test id with its parameters (``'test_empty[0-2-1]'``) skips that case.
    """
    exclude = dict(exclude or {})
    skips = {key: exclude.pop(key) for key in list(exclude) if '[' in key}
    unused = {key.partition('[')[0] for key in skips}
    definitions, levels = {}, {}
    for key, value in vars(simulator).items():
        if isinstance(value, FixtureFunctionDefinition):
            name = value._fixture_function_marker.name or key
            definitions[name] = (key, value)
            level = _fixture_level(value)
            if level is not None:
                levels[name] = level
    level_names = set(levels)
    requires = {name: set(inspect.signature(value._get_wrapped_function()).parameters)
                for name, (_, value) in definitions.items()}
    changed = True
    while changed:
        changed = False
        for name, needs in requires.items():
            if name not in level_names and needs & level_names:
                level_names.add(name)
                changed = True
    fixtures = {}
    for name, (key, value) in definitions.items():
        if name in level_names:
            value = _routed_fixture(value, name, *levels.get(name, (None, None)))
        fixtures[key] = value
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
        unused.discard(name)
        namespace[name] = _replay(function, marks, level_names, skips)
        replayed.append(name)
    if exclude or unused:
        raise ValueError(f'{simulator.__name__} has no simulator-level tests {sorted({*exclude, *unused})}')
    if not replayed:
        raise ValueError(f'{simulator.__name__} has no simulator-level test to replay')
    namespace.update(fixtures)
    return replayed


__all__ = ['chip_launches', 'chip_only', 'chip_simulate', 'on_chip', 'replay_module']
