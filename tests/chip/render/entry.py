"""Replay the simulator cases of a standalone render operator on a NeuronCore.

A standalone operator launches its kernel through ``Kernel.simulate_batch``, which ``runtime.executor``
sends to a Trainium core inside ``executor.using('trn')``. The chip test of such an operator reuses its
simulator test module whole: the same inputs, the same comparison with the NumPy reference, the same
tolerances. Only the device changes.

A chip test module calls :func:`replay` with the simulator test module; ``replay`` copies its tests and
fixtures into the chip module, and ``tests/chip/render/conftest.py`` keeps only the cases that carry the
``simulator`` mark (every parametrization for the compiled program or the reference is dropped). Around
every case:

- the whole module runs inside ``executor.using('trn')``, its module-scoped fixtures included, so no
  launch of the module stays in the simulator;
- the simulator witness ``kernel_contract_checks.simulator_only`` becomes :func:`chip_only`: the block
  must launch on the chip (or, with ``launch=False``, must not launch), and must not call the reference;
- the module must launch on the chip at least once. A case may launch nothing itself: it reads results
  that a module-scoped fixture launched, or it checks an argument that is refused before any launch.
"""

import sys
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import pytest

from neuron_sim.runtime import executor

_STATE = {'scope': None}


def _is_fixture(value):
    return hasattr(value, '_fixture_function_marker') or hasattr(value, '_pytestfixturefunction')


@contextmanager
def chip_only(launch=True):
    """The chip counterpart of ``simulator_only``: the block launches on Trainium and never runs the reference."""
    from neuron_sim import ops
    from neuron_sim.runtime import conv as _conv

    scope = _STATE['scope']
    assert scope is not None and scope.device == 'trn'
    root = Path(_conv.__file__).resolve().parents[2]
    units = [ops.get(name) for name in ops.names(internal=True)]
    numpy_ref = {str(root.joinpath(*unit.module.split('.'), 'reference.py')) for unit in units
                 if unit.shape == 'package' and unit.reference}
    numpy_ref |= {str(root.joinpath(*unit.module.split('.'))) + '.py' for unit in units
                  if unit.shape == 'module' and unit.reference and not unit.kernel}
    old = sys.getprofile()

    def observe(frame, event, arg):
        if event == 'call' and frame.f_code.co_filename in numpy_ref:
            raise AssertionError('the chip run called the reference')
        if old is not None:
            old(frame, event, arg)

    before = scope.launches
    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(old)
    if launch:
        assert scope.launches > before, 'no kernel launched on the chip'
    else:
        assert scope.launches == before, 'the chip launched for a call with no work'


@pytest.fixture(scope='module', autouse=True)
def trainium():
    """Every launch of the module, its module-scoped fixtures included, goes to the chip; at least one does."""
    from tests.support import kernel_contract_checks as _testing

    original = _testing.simulator_only
    _testing.simulator_only = chip_only
    try:
        with executor.using('trn') as scope:
            _STATE['scope'] = scope
            yield scope
    finally:
        _STATE['scope'] = None
        _testing.simulator_only = original
    assert scope.launches > 0, 'the module launched nothing on the chip'


def launch_built(built, args, compiled, folder):
    """Stand-in for the simulator tests' ``execute(built, args, compiled, folder)`` that calls the simulator directly:
    the built kernel launches through ``Kernel.simulate_batch``, which goes to the chip inside :func:`trainium`."""
    assert not compiled, 'a compiled-level case runs on the host, never on the chip'
    return built.simulate_batch(*args)


def launches():
    """How many kernels the module has launched on the chip so far (the counterpart of counting simulator calls)."""
    return _STATE['scope'].launches


def replay(name, namespace, skip=(), direct=()):
    """Copy the tests and fixtures of simulator test module ``name`` into the chip module ``namespace``.

    A test or fixture the chip module already defines is kept: a simulator test that counts simulator calls
    is restated there with :func:`launches`.

    ``skip`` names tests that cannot say anything on the chip (a kernel mutated in place, which the
    compiled-program cache would not see); each one is listed with its reason in the chip module. ``direct`` names
    the module-level helpers of the simulator module that call ``nki.simulate`` themselves with the signature of
    ``execute(built, args, compiled, folder)``; inside the chip module they are :func:`launch_built`.
    """
    module = import_module(name)
    if direct:
        @pytest.fixture(scope='module', autouse=True)
        def direct_launches(trainium):
            saved = {key: getattr(module, key) for key in direct}
            for key in direct:
                setattr(module, key, launch_built)
            yield
            for key, value in saved.items():
                setattr(module, key, value)

        namespace['direct_launches'] = direct_launches
    for key, value in vars(module).items():
        if key in skip:
            continue
        if key.startswith('test_') and callable(value) or _is_fixture(value):
            namespace.setdefault(key, value)
    namespace.update(REPLAYED=module, trainium=trainium)
    return module
