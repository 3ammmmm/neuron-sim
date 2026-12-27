"""Run the simulator tests of an operator with its kernel launches on a NeuronCore.

A chip test module imports ``on_chip`` (an autouse fixture: importing it turns it on for that module) and calls
the simulator tests of the operator, or their helpers, with the runner they expect from their fixture, so the
checks and tolerances are the simulator's, unchanged. Inside ``on_chip``:

- every ``Kernel.simulate_batch`` launch goes through ``runtime.executor`` to the NeuronCore instead of the
  NKI simulator;
- ``kernel_contract_checks.simulator_only``, the simulator tests' execution witness, is replaced by
  :func:`chip_only`, the same witness for the device: the NumPy reference must not run and the device must
  execute (or, with ``launch=False``, must not);
- a test during which no launch reached the device, or during which the NKI simulator ran, fails at teardown.
"""

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest


@contextmanager
def chip_only(launch=True):
    """Fail when the NumPy reference runs, or when no launch (``launch=False``: any launch) reached the device."""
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
                raise AssertionError("the device run called the reference")
            called |= frame.f_code is witness
        if old is not None:
            old(frame, event, arg)

    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(old)
    if launch:
        assert called, "no kernel launch reached the NeuronCore"
    else:
        assert not called, "the NeuronCore launched for a call with no work"


@pytest.fixture(autouse=True)
def on_chip(monkeypatch):
    import nki._simulator as backend

    from neuron_sim.runtime import executor
    from tests.support import kernel_contract_checks

    monkeypatch.setattr(kernel_contract_checks, 'simulator_only', chip_only)
    witness = backend.simulate_kernel.__code__
    simulated = 0
    old = sys.getprofile()

    def observe(frame, event, arg):
        nonlocal simulated
        if event == "call" and frame.f_code is witness:
            simulated += 1
        if old is not None:
            old(frame, event, arg)

    sys.setprofile(observe)
    try:
        with executor.using('trn') as scope:
            yield scope
    finally:
        sys.setprofile(old)
    assert not simulated, f'the NKI simulator ran {simulated} times in a chip test'
    assert scope.launches, 'no kernel launch reached the NeuronCore'
