"""Run a kernel's simulator checks again with every launch on a NeuronCore.

Inside :func:`on_device` the NKI simulator entry ``nki.simulate(function)(*args)`` is replaced by a launch on the
first visible NeuronCore: the kernel is compiled for trn2 with the inputs' shapes, the NEFF is loaded on core 0,
the inputs are copied to the device, the program runs, and the outputs are read back and returned in the form the
simulator returns them (one array or a tuple, as the kernel function returns). Every simulator launch of the
package goes through that entry (``neuron_sim.runtime.executor.launch``, the body of ``Kernel.simulate_batch``), as
do the tests that call ``nki.simulate`` themselves, so a simulator test run inside the block checks the chip's
results with its own reference, its own checks and its own tolerances.

``tests.support.kernel_contract_checks.simulator_only`` asks :func:`witness` which code object proves a launch:
inside the block it is the device launch below, so a check that "the simulator executed" becomes a check that the
chip executed, and the reference is still forbidden to run.

:func:`replay` turns the simulator tests of one test module into chip tests::

    pytestmark = pytest.mark.chip
    globals().update(replay('tests.actuation.drives.test_drive_lag'))

It returns the module's fixtures and one wrapper per test that carries the ``simulator`` marker (on the function
or as the module's ``pytestmark``), with the same parameters, run inside :func:`on_device`. Each fixture keeps its
scope, parameters and name, and its body (the setup, and the teardown after a ``yield``) runs inside
:func:`on_device` too: a fixture that launches the kernel and hands the outputs to the tests launches it on the
chip, so those tests check the chip's outputs. A test case passes as a chip test only when a kernel launch reached
the chip in its own body or in a fixture whose value it takes; otherwise it is skipped with the reason. A case whose
parameter is marked ``compiled`` and not ``simulator`` (the compiled-program level of the same test) is skipped:
that level runs with the simulator tests, and here every launch is already a compiled program on the chip.

Compiled programs are cached for the life of the process by a digest of the lowered program, so a kernel that is
rebuilt for every call (a new closure with the same instructions) is compiled once.
"""

import functools
import hashlib
import inspect
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from threading import Lock

import numpy as np
import pytest

_CORE = 0
_LOCK = Lock()
_PROGRAMS = {}
_ACTIVE = []
_FOLDER = None
_FIXTURE_LAUNCHES = {}                  # id(fixture value) -> (value, launches): the value is kept so its id stays its own


class Counter:
    """The number of device launches of one :func:`on_device` block."""

    def __init__(self):
        self.launches = 0


def witness():
    """The code object that proves a kernel launch inside :func:`on_device`, or None outside it."""
    return _launch.__code__ if _ACTIVE else None


@contextmanager
def on_device():
    """Launch every NKI simulator call of the block on NeuronCore 0; yields the block's :class:`Counter`."""
    import nki

    counter = Counter()
    original = nki.simulate

    def simulate(function, *unused, **options):
        if unused or options:
            raise TypeError('nki.simulate takes the kernel function alone')
        return functools.partial(_launch, function, counter)

    _ACTIVE.append(counter)
    nki.simulate = simulate
    try:
        yield counter
    finally:
        nki.simulate = original
        _ACTIVE.remove(counter)


def _folder():
    global _FOLDER
    if _FOLDER is None:
        _FOLDER = Path(tempfile.mkdtemp(prefix='neuron_sim_chip_replay_'))
    return _FOLDER


def _digest(folder):
    """A digest of the lowered program in ``folder``: every file the frontend wrote there, in name order."""
    hasher = hashlib.sha256()
    for path in sorted(Path(folder).rglob('*')):
        if path.is_file():
            hasher.update(path.name.encode())
            hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _compile(function, args, kwargs, frame):
    """Compile ``function`` for trn2 with these inputs; return ``(program, loaded model, tensor inputs)``."""
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs
    from nki.framework.compiled import compile_kernel_to_nir

    from neuron_sim.runtime import device as adapter

    runtime, _ = adapter._runtime()
    folder = Path(tempfile.mkdtemp(dir=_folder()))
    jit, frontend = _resolve_framework_and_get_kernel_frontend(function, frame, *args, **kwargs)
    inputs = jit._bind_args(args, kwargs)
    options = replace(jit._compile_opts(), artifacts_dir=str(folder), output_path=str(folder / 'kernel.neff'),
                      enable_simulation=False)
    graph = compile_kernel_to_nir(jit, inputs=inputs, compile_opts=options, frontend=frontend, enable_cache=False)
    tensors = _tensor_inputs(inputs)
    signature = tuple((name, value.shape, value.dtype.str) for name, value in tensors.items())
    key = (_digest(graph.work_dir), signature)
    with _LOCK:
        if key not in _PROGRAMS:
            program = _compile_bir_to_neff(graph, options, tensors)
            model = runtime.NrtpyModel.load_from_neff(program.neff_path, core_id=_CORE)
            _PROGRAMS[key] = program, model
        program, model = _PROGRAMS[key]
    return program, model, tensors


def _launch(function, counter, *args, **kwargs):
    """Run ``function`` once on NeuronCore 0 and return its outputs as ``nki.simulate`` returns them."""
    from nki.compiler.driver import _build_nki_return_value

    from neuron_sim.runtime import device as adapter
    from neuron_sim.sim import Sim

    program, model, tensors = _compile(function, args, kwargs, sys._getframe(1))
    runtime, session = adapter._runtime()
    buffers = Sim._buffers(dict.fromkeys(('bytes_in', 'uploads', 'bytes_out', 'downloads'), 0))
    inputs = {}
    for key, info in model.input_tensors_info.items():
        if key.endswith('.must_alias_input'):
            raise NotImplementedError(f'{key}: a kernel with an in-place output is not launched standalone')
        array = np.ascontiguousarray(tensors[key])
        if array.nbytes != info.size:
            raise ValueError(f'input {key} is {array.nbytes} bytes; the compiled kernel expects {info.size}')
        inputs[key] = buffers.write(array=array, name=key, core=_CORE).tensor_ref
    arrays = program.prepare_outputs()
    results, outputs = {}, {}
    for name, array in arrays.items():
        info = model.output_tensors_info[name]
        if info.size != array.nbytes:
            raise ValueError(f'output {name} is {info.size} bytes on the device and {array.nbytes} in the program')
        reference = session.allocate_tensor(size=info.size, core_id=_CORE, name=name)
        results[name] = runtime.NrtpyTensor(reference, tuple(info.shape), np.dtype(info.dtype), name)
        outputs[name] = results[name].tensor_ref
    session.execute(model.model_ref, inputs, outputs)
    for name, array in arrays.items():
        value = np.asarray(buffers.read(results[name]))
        array[...] = value.view(array.dtype).reshape(array.shape)
    counter.launches += 1
    return _build_nki_return_value(program, arrays)


def _marks(item):
    marks = getattr(item, 'pytestmark', [])
    return list(marks) if isinstance(marks, (list, tuple)) else [marks]


def _marked(item, name):
    return any(mark.name == name for mark in _marks(item))


def _chip_marks(marks):
    return [mark for mark in marks if mark.name not in ('simulator', 'compiled')]


def _simulator_params(values):
    """True when one of the parameter values carries the ``simulator`` marker."""
    return any(any(mark.name == 'simulator' for mark in getattr(value, 'marks', ())) for value in values or ())


def _fixture_params(value):
    marker = getattr(value, '_fixture_function_marker', None) or getattr(value, '_pytestfixturefunction', None)
    return getattr(marker, 'params', None) if marker is not None else None


def _fixture_arguments(value):
    function = getattr(value, '_fixture_function', None) or getattr(value, '__wrapped__', None) or value
    try:
        return set(inspect.signature(function).parameters)
    except (TypeError, ValueError):
        return set()


def _is_fixture(value):
    return type(value).__name__ == 'FixtureFunctionDefinition' or hasattr(value, '_pytestfixturefunction')


def _fixture_launches(values):
    """The device launches that produced these fixture values (0 for a value no :func:`_on_device_fixture` made)."""
    return sum(_FIXTURE_LAUNCHES.get(id(value), (None, 0))[1] for value in values)


def _note(value, launches):
    if launches and value is not None and not isinstance(value, (bool, int, float, str, bytes)):
        _FIXTURE_LAUNCHES[id(value)] = value, launches


def _on_device_fixture(value):
    """``value`` (a fixture definition) with its body run inside :func:`on_device`: same scope, parameters, ids,
    autouse and name. A value it returns after launching on the chip is noted, so a test taking it counts those
    launches."""
    marker = getattr(value, '_fixture_function_marker', None)
    function = getattr(value, '_fixture_function', None)
    if marker is None or function is None:
        raise TypeError(f'{value!r}: chip replay needs a pytest fixture definition (pytest 8.4 or later)')
    if inspect.isgeneratorfunction(function):
        @functools.wraps(function)
        def body(*args, **kwargs):
            steps = function(*args, **kwargs)
            with on_device() as counter:
                result = next(steps)
            _note(result, counter.launches + _fixture_launches(kwargs.values()))
            yield result
            with on_device():
                for _ in steps:
                    raise RuntimeError(f'fixture {value.name} yields more than once')
    else:
        @functools.wraps(function)
        def body(*args, **kwargs):
            with on_device() as counter:
                result = function(*args, **kwargs)
            _note(result, counter.launches + _fixture_launches(kwargs.values()))
            return result
    return pytest.fixture(scope=marker.scope, params=marker.params, autouse=marker.autouse, ids=marker.ids,
                          name=value.name)(body)


def _wrap(test, inherited, whole):
    """``whole``: every case of the test is a simulator case (the function or its module carries the marker)."""
    @functools.wraps(test)
    def chip_test(*args, **kwargs):
        with on_device() as counter:
            test(*args, **kwargs)
        if not (counter.launches or _fixture_launches(kwargs.values())):
            pytest.skip('this case launches no kernel')

    chip_test.chip_replay_whole = whole
    chip_test.pytestmark = _chip_marks(_marks(test)) + inherited
    return chip_test


@pytest.fixture(autouse=True)
def chip_replay_case(request):
    """Skip a case of a replayed test that is not a simulator case, before any other fixture is set up."""
    whole = getattr(request.function, 'chip_replay_whole', None)
    if whole is None:
        return
    case = {mark.name for mark in getattr(getattr(request.node, 'callspec', None), 'marks', ())}
    if 'compiled' in case and 'simulator' not in case:
        pytest.skip('the compiled-program level runs with the simulator tests; here every launch is on the chip')
    if not (whole or 'simulator' in case):
        pytest.skip('a host-only case of this test; it runs with the simulator tests')


def replay(module_name):
    """Return the fixtures and the simulator tests of ``module_name``, the tests wrapped to launch on the chip.

    A test is taken when it or its module carries the ``simulator`` marker, when one of its ``parametrize`` values
    does, or when it uses a fixture of the module one of whose parameters does; in the last two cases only the
    simulator cases run, the others are skipped with the reason.
    """
    module = import_module(module_name)
    everywhere = _marked(module, 'simulator')
    inherited = _chip_marks(_marks(module))
    fixtures = {name: value for name, value in vars(module).items() if _is_fixture(value)}
    marked_fixtures = {getattr(value, 'name', None) or name for name, value in fixtures.items()
                       if _simulator_params(_fixture_params(value))}
    arguments = {getattr(value, 'name', None) or name: _fixture_arguments(value) for name, value in fixtures.items()}
    grown = True
    while grown:                        # a fixture that uses a marked fixture brings its simulator cases too
        before = len(marked_fixtures)
        marked_fixtures |= {name for name, used in arguments.items() if marked_fixtures & used}
        grown = len(marked_fixtures) > before
    found = {name: _on_device_fixture(value) for name, value in fixtures.items()}
    found['chip_replay_case'] = chip_replay_case
    for name, value in vars(module).items():
        if not (name.startswith('test') and inspect.isfunction(value) and value.__module__ == module.__name__):
            continue
        whole = everywhere or _marked(value, 'simulator')
        params = any(mark.name == 'parametrize' and len(mark.args) > 1 and _simulator_params(mark.args[1])
                     for mark in _marks(value))
        uses = marked_fixtures.intersection(inspect.signature(value).parameters)
        if whole or params or uses:
            found[name] = _wrap(value, inherited, whole)
    if not any(name.startswith('test') for name in found):
        raise ValueError(f'{module_name} has no simulator test to run on the chip')
    return found


__all__ = ['Counter', 'on_device', 'replay', 'witness']
