"""Distinguish raw RK4 trials, actearly force limits and bounded commits."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.rigid.integrators import test_rk4_actuation_chain as chain


def _case(count):
    mjm = mujoco.MjModel.from_xml_string(chain.XML)
    mjm.opt.timestep = .0390625
    mjm.actuator_dynprm[[1, 3], 0] = [.015625, .03125]
    model = loader.put_model(mjm).cast(np.float32)
    np.testing.assert_array_equal(model.actuator_actadr, [-1, 0, -1, 1])
    sources = []
    for lane in range(count):
        source = mujoco.MjData(mjm)
        offset = (lane // 4) / 1024
        source.act[:] = [.0625 + offset, -.125 + offset]
        source.ctrl[:] = [.25 + offset, (2, -2, .4375, .125)[lane % 4], -.5 - offset, .25]
        if lane >= 4:
            source.ctrl[3] = (1.5, -1.5, 1, 0)[lane % 4]
        mujoco.mj_fwdPosition(mjm, source)
        sources.append(source)
    return mjm, model, sources, loader.put_data(mjm, sources, model, np.float32)


def _reference(mjm, sources):
    trials = [copy(source) for source in sources]
    initial = np.stack([source.act for source in sources])
    step = mjm.opt.timestep
    stages = []
    for fraction in (0, .5, .5, 1):
        activation = initial if not stages else initial + step * fraction * stages[-1]['act_dot']
        for trial, act in zip(trials, activation, strict=True):
            trial.act[:] = act
            mujoco.mj_fwdActuation(mjm, trial)
        fields = {name: np.stack([getattr(trial, name) for trial in trials]) for name in chain.FORCES}
        stages.append(dict(act=activation, **fields))
    rates = np.average([stage['act_dot'] for stage in stages], axis=0, weights=[1, 2, 2, 1])
    lower, upper = mjm.actuator_actrange[mjm.actuator_actadr >= 0].T
    raw = initial + step * rates
    final = np.clip(raw, lower, upper)
    for source in sources:
        mujoco.mj_step(mjm, source)
    end = {name: np.stack([getattr(source, name) for source in sources]) for name in chain.STATE}
    return stages, raw, final, end


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    return request.param


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(request, backend, tmp_path_factory):
    mjm, model, sources, initial = _case(request.param)
    reference = _reference(mjm, sources)
    directory = tmp_path_factory.mktemp('limits') if backend == 'trn2' else None
    stages, final, _ = chain._run(model, initial, directory)
    return stages, final, reference


@pytest.mark.parametrize('stage', range(4))
def test_raw_trial_and_drive(trajectory, stage):
    actual, _, (expected, _, _, _) = trajectory
    chain._check('integrate_rk4', actual[stage], expected[stage], ('act',))
    chain._check('actuation', actual[stage], expected[stage], chain.FORCES)


def test_bounded_commit(trajectory):
    _, actual, (_, _, bounded, end) = trajectory
    chain._check('integrate_rk4', actual, {'act': bounded}, ('act',))
    chain._check('integrate_rk4', actual, end, chain.STATE)


def test_limit_witnesses_and_neighbors(trajectory):
    stages, final, (_, raw, _, _) = trajectory
    assert stages[1]['act'][0, 0] > .5 and raw[0, 0] > .5
    assert final['act'][0, 0] == .5
    if len(raw) == 1:
        return
    assert stages[1]['act'][1, 0] < -.5 and raw[1, 0] < -.5
    assert final['act'][1, 0] == -.5
    assert stages[1]['act'][2, 0] > .5 and abs(stages[2]['act'][2, 0]) < .5
    assert abs(raw[2, 0]) < .5
    assert stages[1]['act'][4, 1] > .75 and stages[1]['act'][5, 1] < -.75
    np.testing.assert_array_equal(final['act'][4:6, 1], [.75, -.75])
    for stage in stages:
        assert abs(stage['act'][3, 0]) < .5 and abs(stage['actuator_force'][3, 1]) < 1
        for name in ('act', 'act_dot'):
            np.testing.assert_array_equal(stage[name][:4, 1], stage[name][0, 1])
        for owner in (0, 2, 3):
            np.testing.assert_array_equal(stage['actuator_force'][:4, owner], stage['actuator_force'][0, owner])
    np.testing.assert_array_equal(final['act'][:4, 1], final['act'][0, 1])
