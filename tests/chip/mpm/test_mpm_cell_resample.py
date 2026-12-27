"""The simulator kernel cases of mpm_cell_resample, launched on the NeuronCore."""

import numpy as np
import pytest

from tests.mpm.domain.test_mpm_cell_resample import *  # noqa: F401,F403
from tests.mpm.domain.test_mpm_cell_resample import Particles, Result, compare, mpm_cell_resample, scene
from tests.support.chip_rerun_cases import trainium_module  # noqa: F401

CHIP_RERUN = True

# The simulator case calls ops.run(device='simulator'); the chip case is the same call on device='trainium'.
del test_operator_history_shapes  # noqa: F821


@pytest.mark.simulator
@pytest.mark.parametrize('tail', [(), (2,), (3, 3)])
def test_operator_history_shapes_trainium(tail):
    from neuron_sim import ops
    from neuron_sim.mpm.domain.mpm_cell_resample import kernel as device

    particles, args = scene(np.float32, 7)
    history = np.random.default_rng(41).uniform(.1, .9, (7, 7, *tail)).astype(np.float32)
    particles = particles._replace(history=history)
    spec, _ = device.bind(particles, **args)
    assert spec.nhistory == max(1, int(np.prod(tail)))
    expected = mpm_cell_resample(particles, **args)
    outputs = ops.run('mpm_cell_resample', particles, device='trainium', **args)
    actual = Result(Particles(*(outputs[name] for name in device.PARTICLE)),
                    *(outputs[name] for name in device.BINDING.writes[9:]))
    assert actual.particles.history.shape == history.shape
    compare(actual, expected)
