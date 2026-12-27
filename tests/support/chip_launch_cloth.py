"""Run a simulator test body with every standalone kernel launch on a NeuronCore.

The kernel tests of an operator call its array-level entry function inside
``kernel_contract_checks.simulator_only()``, a witness that fails unless the NKI simulator ran and that refuses
any call into the NumPy reference. Inside :func:`on_chip` the entry runs within ``runtime.executor.using('trn')``,
so every ``Kernel.simulate_batch`` it reaches is compiled for trn2 and launched on a core, and that witness
becomes :func:`chip_only`: it fails when no launch reached the device, when the simulator ran, or when the
reference was called. The body's comparisons and
tolerances are the simulator test's own: the chip output is checked against the reference exactly as the
simulator output is.
"""

import sys
from contextlib import contextmanager
from pathlib import Path

from neuron_sim import ops
from neuron_sim.runtime import conv as _conv


def _reference_files():
    root = Path(_conv.__file__).resolve().parents[2]
    units = [ops.get(name) for name in ops.names(internal=True)]
    files = {str(root.joinpath(*unit.module.split('.'), 'reference.py')) for unit in units
             if unit.shape == 'package' and unit.reference}
    files |= {str(root.joinpath(*unit.module.split('.'))) + '.py' for unit in units
              if unit.shape == 'module' and unit.reference and not unit.kernel}
    return files


@contextmanager
def chip_only(launch=True):
    """The device form of ``simulator_only``: launches reached the core, the simulator and the reference did not."""
    import nki._simulator as backend

    from neuron_sim.runtime import executor

    scope = executor._SCOPE.get()
    assert scope is not None and scope.device == 'trn', 'chip_only runs inside executor.using("trn")'

    numpy_ref = _reference_files()
    witness = backend.simulate_kernel.__code__
    before = scope.launches
    old = sys.getprofile()

    def observe(frame, event, arg):
        if event == 'call':
            if frame.f_code.co_filename in numpy_ref:
                raise AssertionError('device run called the reference')
            if frame.f_code is witness:
                raise AssertionError('device run launched the NKI simulator')
        if old is not None:
            old(frame, event, arg)

    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(old)
    if launch:
        assert scope.launches > before, 'no kernel launch reached the NeuronCore'
    else:
        assert scope.launches == before, 'a call with no work launched on the NeuronCore'


@contextmanager
def on_chip():
    """Launch the standalone kernels of the block on the NeuronCore; yields the executor scope."""
    from neuron_sim.runtime import executor

    with executor.using('trn') as scope:
        yield scope
    assert scope.launches, 'no kernel launch reached the NeuronCore'
