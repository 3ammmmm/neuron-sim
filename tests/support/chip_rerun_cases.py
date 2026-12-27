"""Run the simulator kernel cases of an operator's test module on a NeuronCore.

A chip module re-exports the cases of one simulator test module::

    from tests.mpm.material.test_mpm_cyclic_material import *     # noqa: F401,F403
    from tests.support.chip_rerun_cases import trainium_module                # noqa: F401

    CHIP_RERUN = True

and ``tests/chip/<topic>/conftest.py`` calls :func:`install` and :func:`select` from
``pytest_collection_modifyitems``. Every case
keeps its inputs, its reference and its tolerances; only the device of its launches changes:

- ``trainium_module`` (autouse, module scope, so it precedes the module fixtures that build or launch kernels)
  runs the module inside ``executor.using('trn')``: every ``Kernel.simulate_batch`` is compiled for trn2 and
  executed on the core. The NKI simulator is refused for the whole module, so a kernel that launches some
  other way fails instead of passing on simulator numbers.
- Inside ``using('trn')``, ``kernel_contract_checks.simulator_only`` acts as :func:`device_only`: the same
  witness (the NumPy reference never runs inside it, and ``launch=False`` means nothing launches) with the
  device launch as the witness. :func:`install` puts the switch in place once, at collection, so a fixture
  that imported the witness by name gets it too; outside ``using('trn')`` the witness is unchanged.
- A module that launched nothing on the core fails, and so does a module ``test_<operator>`` that never launched
  a kernel of that operator's package on the core. A case may launch nothing itself: its kernel results come
  from a module fixture (launched on the core all the same), or it checks a refusal made before any launch.

:func:`select` skips the cases that do not launch a kernel in the simulator tier (the reference cases, which
run in the cpu tier) and the compiled-level cases (a trn2 compile with the compiler's own instruction
simulation, which runs in the simulator tier): a case marked compiled only, or one whose level parameter is
one of ``COMPILED_LEVELS``.
"""

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

MODULE_FLAG = 'CHIP_RERUN'
# The parameter values the simulator test modules give their compiled level (a test marked both simulator and
# compiled runs one case per level).
COMPILED_LEVELS = frozenset({'trn2', 'compiler', 'level2'})


def select(items):
    for item in items:
        module = getattr(item, 'module', None)
        if module is None or not getattr(module, MODULE_FLAG, False):
            continue
        params = getattr(getattr(item, 'callspec', None), 'params', {})
        compiled_level = any(isinstance(value, str) and value in COMPILED_LEVELS for value in params.values())
        if compiled_level or ('compiled' in item.keywords and 'simulator' not in item.keywords):
            item.add_marker(pytest.mark.skip(reason='compiled level: a trn2 compile checked in the simulator tier'))
        elif 'simulator' not in item.keywords:
            item.add_marker(pytest.mark.skip(reason='no kernel launch: a reference case of the cpu tier'))


@contextmanager
def device_only(launch=True):
    """The device form of ``kernel_contract_checks.simulator_only``: the block launches on the core, or not at all.

    The reference is never allowed to run inside the block.
    """
    from neuron_sim import ops
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime import executor

    root = Path(_conv.__file__).resolve().parents[2]
    units = [ops.get(name) for name in ops.names(internal=True)]
    numpy_ref = {str(root.joinpath(*unit.module.split("."), "reference.py")) for unit in units
                 if unit.shape == "package" and unit.reference}
    numpy_ref |= {str(root.joinpath(*unit.module.split("."))) + ".py" for unit in units
                  if unit.shape == "module" and unit.reference and not unit.kernel}
    witness = executor._launch_on_device.__code__
    called = False
    old = sys.getprofile()

    def observe(frame, event, arg):
        nonlocal called
        if event == "call":
            if frame.f_code.co_filename in numpy_ref:
                raise AssertionError("device launch called the reference")
            called |= frame.f_code is witness
        if old is not None:
            old(frame, event, arg)

    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(old)
    if launch:
        assert called, "the kernel did not execute on the NeuronCore"
    else:
        assert not called, "the NeuronCore launched for a call with no work"


def install():
    """Make ``kernel_contract_checks.simulator_only`` the device witness inside ``executor.using('trn')``."""
    from tests.support import kernel_contract_checks

    original = kernel_contract_checks.simulator_only
    if getattr(original, 'chip_rerun', False):
        return

    def simulator_only(launch=True):
        from neuron_sim.runtime import executor

        return device_only(launch) if executor.current() == 'trn' else original(launch)

    simulator_only.chip_rerun = True
    simulator_only.__doc__ = original.__doc__
    kernel_contract_checks.simulator_only = simulator_only


def _kernel_module(kernel):
    """The module that defines the NKI function of ``kernel`` (unwrapping the decorator objects)."""
    function = getattr(kernel, 'function', None)
    for attr in ('func', '__wrapped__', 'fn', 'function', 'kernel'):
        inner = getattr(function, attr, None)
        if inner is not None and getattr(inner, '__module__', None):
            return inner.__module__
    return getattr(function, '__module__', None)


def _operator_package(module_name):
    """The package of the operator a chip module ``test_<operator>`` re-runs, or None for another module."""
    from neuron_sim import ops

    name = module_name.rsplit('.', 1)[-1].removeprefix('test_')
    return ops.get(name).module if name in ops.names(internal=True) else None


@pytest.fixture(scope='module', autouse=True)
def trainium_module(request):
    import nki
    import nki._simulator as backend

    from neuron_sim.runtime import executor

    def refuse(*args, **kwargs):
        raise AssertionError('NKI simulator called inside a chip case; the kernel must launch on the NeuronCore')

    package = _operator_package(request.module.__name__)
    launched = set()
    original = executor.launch

    def launch(kernel, *args):
        outputs = original(kernel, *args)
        if executor.current() == 'trn':
            launched.add(_kernel_module(kernel))
        return outputs

    with pytest.MonkeyPatch.context() as patch, executor.using('trn') as scope:
        patch.setattr(nki, 'simulate', refuse)
        patch.setattr(backend, 'simulate_kernel', refuse)
        patch.setattr(executor, 'launch', launch)
        yield scope
    assert scope.launches > 0, 'the module launched nothing on the NeuronCore'
    if package is not None:
        assert any(name == package or str(name).startswith(package + '.') for name in launched), (
            f'the module never launched a kernel of {package} on the NeuronCore (launched: {sorted(map(str, launched))})')
