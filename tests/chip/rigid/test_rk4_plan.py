"""Partial zero slopes in the Trainium RK4 activation subchain."""

from copy import copy
from functools import cache

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.chip.rigid import test_rk4_smooth_stage as chip
from tests.rigid.integrators import test_rk4_actuation_chain as reference

pytestmark = pytest.mark.chip


@cache
def _setup(zero_stage, slot):
    mjm = mujoco.MjModel.from_xml_string(reference.XML)
    step = mjm.opt.timestep
    ratio = 2. if zero_stage == 2 else next(root.real for root in np.roots([1, -2, 4, -4]) if np.isreal(root))
    mjm.actuator_dynprm[[1, 3], 0] = [.125, .125]
    mjm.actuator_dynprm[1 + 2 * slot, 0] = step / ratio
    model = loader.put_model(mjm).cast(np.float32)
    np.testing.assert_array_equal(model.actuator_actadr, [-1, 0, -1, 1])
    return mjm, model, chip._kernels(model)


def _inputs(mjm, count, slot):
    sources = []
    for lane in range(count):
        source = mujoco.MjData(mjm)
        sign = (-1) ** lane
        offset = lane / 1024
        source.act[slot] = sign * .125
        source.act[1 - slot] = sign * (.25 + offset)
        source.ctrl[:] = [.25 + offset, 0, -.5 - offset, 0]
        source.ctrl[1 + 2 * slot] = sign * .25
        source.ctrl[3 - 2 * slot] = -sign * (.375 - offset)
        source.act_dot[:] = [91, -73]
        mujoco.mj_fwdPosition(mjm, source)
        sources.append(source)
    return sources


def _reference(mjm, sources):
    initial = np.stack([source.act for source in sources])
    step = mjm.opt.timestep
    trial = initial
    points = [copy(source) for source in sources]
    stages = []
    for fraction in (.5, .5, 1, 0):
        for point, act in zip(points, trial, strict=True):
            point.act[:] = act
            mujoco.mj_fwdActuation(mjm, point)
        stage = {name: np.stack([getattr(point, name) for point in points]) for name in reference.FORCES}
        stages.append(dict(act=trial, **stage))
        trial = initial + fraction * step * stage['act_dot']
    weighted = np.average([stage['act_dot'] for stage in stages], axis=0, weights=[1, 2, 2, 1])
    lower, upper = mjm.actuator_actrange[[1, 3]].T
    ends = [copy(source) for source in sources]
    for end in ends:
        mujoco.mj_step(mjm, end)
    return stages, np.clip(initial + step * weighted, lower, upper), {'act': np.stack([end.act for end in ends])}


def _run(zero_stage, slot, count, log):
    mjm, model, kernels = _setup(zero_stage, slot)
    sources = _inputs(mjm, count, slot)
    data = loader.put_data(mjm, sources, model, np.float32)
    stages, final, rates = chip._chain(model, data, kernels, log)
    expected = _reference(mjm, sources)
    chip._verify(stages, final, expected)
    history = rates['previous_act_dot']
    mask = np.zeros_like(history, dtype=bool)
    mask[:, zero_stage - 1, slot] = True
    np.testing.assert_array_equal(history == 0, mask)
    hit = stages[zero_stage - 1]
    np.testing.assert_array_equal(hit['act'][:, slot], data.ctrl[:, 1 + 2 * slot])
    assert np.all(hit['actuator_force'][:, 1 + 2 * slot] != 0)
    assert np.all(final['act'] != data.act)
    if zero_stage == 2:
        np.testing.assert_array_equal(stages[2]['act'][:, slot], data.act[:, slot])
        assert np.all(stages[2]['act'][:, 1 - slot] != data.act[:, 1 - slot])
    return data, stages, final, rates, expected


def _reject(zero_stage, slot, run, fault, log):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    _, model, kernels = _setup(zero_stage, slot)
    data, _, final, rates, expected = run
    history = rates['previous_act_dot'].copy()
    if fault == 'freeze_vector':
        history[-1] = 0
    else:
        history[-1, zero_stage - 1, slot] = history[-1, zero_stage - 2, slot]

    def launch(leaf, *args):
        return chip._launch(model, data, leaf, args, log)

    wrong = _rk4_plan._bind(kernels[-1], data, launch, **dict(rates, previous_act_dot=history))
    np.testing.assert_array_equal(wrong['act'][:-1], final['act'][:-1])
    if fault == 'freeze_vector':
        np.testing.assert_array_equal(wrong['act'][-1], data.act[-1])
    else:
        assert wrong['act'][-1, 1 - slot] == final['act'][-1, 1 - slot]
    with pytest.raises(AssertionError, match='act:'):
        reference._check('integrate_rk4', wrong, {'act': expected[1]}, ('act',))
    return wrong['act'][-1]


@pytest.fixture(scope='module', params=[(2, 0), (2, 1), (4, 0), (4, 1)])
def case(request):
    return request.param


@pytest.fixture(scope='module', params=[1, 7, 129])
def sequence(case, request):
    return _run(*case, request.param, [])


def test_weighted_history(sequence):
    data, stages, _, rates, _ = sequence
    np.testing.assert_array_equal(data.act_dot, np.broadcast_to([91, -73], data.act_dot.shape))
    np.testing.assert_array_equal(rates['previous_act_dot'], np.stack([stage['act_dot'] for stage in stages], axis=1))


@pytest.mark.parametrize('fault', ['freeze_vector', 'reuse_previous'])
def test_reject_bad_commit(case, sequence, fault):
    _reject(*case, sequence, fault, [])
