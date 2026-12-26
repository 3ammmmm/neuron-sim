"""The fused step of an RK4 model builds without an enclosing ``plan.fused()``.

``test_fused_step.py`` enables fusion for every test. These tests do not: the substeps route, the speed
switches, ``fused_step.footprint`` and ``ops.build('fused_step', model)`` all build the step outside that
context, and the RK4 stage groups must still be found.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, plan
from tests.runtime.test_resident_rk4_kernel import frame, spring
from tests.support import kernel_contract_checks as _testing

FIELDS = ('qpos', 'qvel', 'act', 'time')


def _expected(source, states, nstep):
    for state in states:
        for _ in range(nstep):
            mujoco.mj_step(source, state)
    return {key: np.asarray([getattr(state, key) for state in states], np.float32) for key in FIELDS}


@pytest.mark.simulator
def test_rk4_build_outside_fused():
    from neuron_sim.runtime.fused import fused_step

    assert not plan.fusion_enabled()
    source, model, _ = spring()
    data, states = frame(source, model, 7, 3)
    kernel = fused_step.build(model)
    assert not plan.fusion_enabled()
    actual = kernel.simulate(data)
    _testing.assert_kernel_fields('step', '*', vars(actual), _expected(source, states, 1))


@pytest.mark.simulator
def test_rk4_footprint_outside_fused():
    from neuron_sim.runtime.fused import fused_step

    assert not plan.fusion_enabled()
    _, model, _ = spring()
    footprint = fused_step.footprint(model)
    assert footprint['envs_per_partition'] == 1 and footprint['substeps'] == 1


@pytest.mark.simulator
def test_rk4_substeps_outside_fused():
    assert not plan.fusion_enabled()
    source, model, _ = spring()
    data, states = frame(source, model, 7, 3)
    with plan.substeps(2):
        actual = launcher.run_plan(model, data, device='sim', nstep=2)
    route = launcher.last_run()
    assert (route['path'], route['substeps'], route['nstep']) == ('step', 2, 2)
    _testing.assert_kernel_fields('step', '*', vars(actual), _expected(source, states, 2))
