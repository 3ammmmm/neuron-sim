"""Run a simulator kernel test with its launches on the NeuronCore.

A kernel test of the simulator level launches through ``Kernel.simulate_batch``, which delegates to
``neuron_sim.runtime.executor.launch``. Inside :func:`on_trainium` every such launch goes to the device
instead, and the witness ``kernel_contract_checks.simulator_only`` the test opens becomes
:func:`device_only`: the NumPy reference is still never allowed to run inside it, and it fails unless a
launch reached the device (or, with ``launch=False``, unless none did). The inputs, the reference and the
comparison, tolerances included, stay those of the simulator test.
"""

import functools
import inspect
import sys
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

import pytest

from neuron_sim import ops
from neuron_sim.runtime import executor
from tests.support import kernel_contract_checks


def _reference_files():
    root = Path(executor.__file__).resolve().parents[2]
    units = [ops.get(name) for name in ops.names(internal=True)]
    files = {str(root.joinpath(*unit.module.split('.'), 'reference.py')) for unit in units
             if unit.shape == 'package' and unit.reference}
    files |= {str(root.joinpath(*unit.module.split('.'))) + '.py' for unit in units
              if unit.shape == 'module' and unit.reference and not unit.kernel}
    return files


@contextmanager
def device_only(launch=True):
    """The device form of ``simulator_only``: no reference call inside, and launches on the NeuronCore."""
    reference = _reference_files()
    old = sys.getprofile()

    def observe(frame, event, arg):
        if event == 'call' and frame.f_code.co_filename in reference:
            raise AssertionError('device launch called the reference')
        if old is not None:
            old(frame, event, arg)

    with ExitStack() as stack:
        scope = executor._SCOPE.get()
        if scope is None or scope.device != 'trn':          # outside on_trainium: a scope of its own
            scope = stack.enter_context(executor.using('trn'))
        before = scope.launches
        sys.setprofile(observe)
        try:
            yield scope
        finally:
            sys.setprofile(old)
    if launch:
        assert scope.launches > before, 'no kernel launch reached the NeuronCore'
    else:
        assert scope.launches == before, 'a call with no work launched on the NeuronCore'


_LAUNCHING = ContextVar('chip_launch_kernel', default=None)


def _device_simulate(function):
    """``nki.simulate`` inside :func:`on_trainium`: the device launch of the kernel ``_launch`` is launching."""
    kernel = _LAUNCHING.get()
    if kernel is None:
        raise AssertionError('nki.simulate was called outside a kernel launch inside on_trainium')
    return lambda *args: executor._launch_on_device(kernel, args)


def _launch(kernel, *args):
    """``executor.launch`` inside :func:`on_trainium`: the device launch, entered through ``nki.simulate``.

    A simulator test that counts its launches by wrapping ``nki.simulate`` then counts device launches.
    """
    import nki

    scope = executor._SCOPE.get()
    assert scope is not None and scope.device == 'trn'
    token = _LAUNCHING.set(kernel)
    try:
        outputs = nki.simulate(kernel.function)(*args)
    finally:
        _LAUNCHING.reset(token)
    scope.launches += 1
    return outputs


@contextmanager
def on_trainium(*modules, witness=device_only):
    """Send every standalone launch of the block to the NeuronCore; ``simulator_only`` becomes ``witness``.

    ``modules`` are test modules that bound ``simulator_only`` by name when they were imported; their name is
    replaced too. Inside the block ``nki.simulate`` is the device launch of the kernel being launched, so a
    test that counts launches through it counts device launches; called any other way it fails. Yields the
    executor scope, whose ``launches`` counts the device launches of the whole block.
    """
    import nki

    with ExitStack() as stack:
        scope = executor._SCOPE.get()
        if scope is None or scope.device != 'trn':          # nested blocks count into the outer scope
            scope = stack.enter_context(executor.using('trn'))
            stack.enter_context(patch.object(executor, 'launch', _launch))
            stack.enter_context(patch.object(nki, 'simulate', _device_simulate))
        for module in (kernel_contract_checks, *modules):
            if hasattr(module, 'simulator_only'):
                stack.enter_context(patch.object(module, 'simulator_only', witness))
        yield scope


def _device_mark(mark):
    """One parametrize mark without its ``compiled`` parameter sets (the simulator test runs them)."""
    names, values = mark.args[:2]
    kwargs = dict(mark.kwargs)
    ids = kwargs.get('ids')
    listed = isinstance(ids, (list, tuple))
    kept, kept_ids = [], []
    for index, value in enumerate(values):
        marks = getattr(value, 'marks', ())
        if any(item.name == 'compiled' for item in marks):
            continue
        if marks:
            value = pytest.param(*value.values, id=value.id,
                                 marks=[item for item in marks if item.name != 'simulator'])
        kept.append(value)
        if listed:
            kept_ids.append(ids[index])
    if listed:
        kwargs['ids'] = kept_ids
    return pytest.mark.parametrize(names, kept, **kwargs).mark


def device_variant(test, *modules, launched_in_setup=False, values=None, **bound):
    """``test`` of a simulator test module as a chip test: the same cases, launched on the NeuronCore.

    ``bound`` fixes arguments of ``test`` (``level='nki'``, the simulator level, whose launches
    :func:`on_trainium` sends to the device); a parametrize mark over a bound argument is dropped. The other
    parametrize marks are kept without their ``compiled`` parameter sets, and the ``simulator`` mark is left
    out. ``modules`` are passed to :func:`on_trainium`. The wrapper fails unless a launch reached the device,
    except when every witness the test opened was ``simulator_only(launch=False)`` (a call with no work), or
    when ``launched_in_setup`` says its launches are made by fixtures from :func:`device_fixture` (each of those
    goes through :func:`on_trainium`, and the witnesses it opens check the device launches). ``values`` maps
    the argument names of a parametrize mark (as written in the mark) to the parameter sets kept on the chip,
    for a case with no work that launches nothing.
    """
    signature = inspect.signature(test)
    parameters = [parameter for name, parameter in signature.parameters.items() if name not in bound]

    def on_device(*args, **kwargs):
        witnessed = []

        @contextmanager
        def counted(launch=True):
            witnessed.append(launch)
            with device_only(launch) as inner:
                yield inner

        with on_trainium(*modules, witness=counted) as scope:
            test(*args, **kwargs, **bound)
        if not launched_in_setup and (not witnessed or any(witnessed)):
            assert scope.launches, 'no kernel launch reached the NeuronCore'

    on_device.__signature__ = signature.replace(parameters=parameters)
    on_device.__doc__ = test.__doc__
    marks = []
    for mark in getattr(test, 'pytestmark', ()):
        if mark.name == 'simulator':
            continue
        if mark.name == 'parametrize':
            names = mark.args[0]
            names = [name.strip() for name in names.split(',')] if isinstance(names, str) else list(names)
            if set(names) & set(bound):
                continue
            mark = _device_mark(mark)
            if values and mark.args[0] in values:
                mark = pytest.mark.parametrize(mark.args[0], values[mark.args[0]]).mark
        marks.append(mark)
    on_device.pytestmark = marks
    on_device.__name__ = on_device.__qualname__ = f'{test.__name__}_on_trainium'
    return on_device


def _launched(value, modules):
    """``value``, or when it is a callable (a launch function) the same callable run inside :func:`on_trainium`."""
    if not callable(value):
        return value

    @functools.wraps(value)
    def launched(*args, **kwargs):
        with on_trainium(*modules):
            return value(*args, **kwargs)

    return launched


class _Request:
    """The fixture request of a test, with ``param`` set to the simulator level."""

    def __init__(self, request, param):
        self._request, self.param = request, param

    def __getattr__(self, name):
        return getattr(self._request, name)


def device_fixture(fixture, *modules, param='nki', scope='function', params=None, ids=None):
    """A fixture of a simulator test module, at its simulator level ``param``, with its launches on the device.

    The fixture body runs inside :func:`on_trainium`; when it returns a callable (a launch function), every
    call of that callable runs inside :func:`on_trainium` too. Assign the result to the name of the original
    fixture in the chip test module, so that the tests and fixtures taken from the simulator module use it.
    ``param=None`` is for a fixture that only depends on a level fixture: its request is left as it is, and
    ``params``/``ids`` are its own parameters.
    """
    function = fixture.__wrapped__
    signature = inspect.signature(function)

    def on_device(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        if param is not None and 'request' in bound.arguments:
            bound.arguments['request'] = _Request(bound.arguments['request'], param)
        if inspect.isgeneratorfunction(function):
            steps = function(*bound.args, **bound.kwargs)
            with on_trainium(*modules):
                value = next(steps)
            yield _launched(value, modules)
            with on_trainium(*modules):
                next(steps, None)
            return
        with on_trainium(*modules):
            value = function(*bound.args, **bound.kwargs)
        yield _launched(value, modules)

    on_device.__signature__ = signature
    on_device.__name__ = on_device.__qualname__ = function.__name__
    return pytest.fixture(scope=scope, name=function.__name__, params=params, ids=ids)(on_device)
