"""Observe actual joint stages separately from the final sleep commit."""

from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.solver.sleep.island_sleep_update import reference as island_sleep_update
from neuron_sim.solver.sleep.sleep_after_noslip import reference as sleep_after_noslip
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from tests.support.cases import noslip_sleep as case

pytestmark = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def _measure(sample):
    control = sample.control
    plain = solve_newton.run(control.solve, sample.solve)
    entry = sample.entry(plain)
    before = {name: getattr(plain, name).copy() for name in case.SOLVE}
    before['qvel'] = integrate_euler.run(control.solve, plain).qvel.copy()
    after, decision = {}, {}
    euler = integrate_euler.run
    update = island_sleep_update.run

    def observe_euler(model, data):
        advanced = euler(model, data)
        after.update({name: getattr(data, name).copy() for name in case.SOLVE})
        after['qvel'] = advanced.qvel.copy()
        return advanced

    def observe_decision(*args):
        result = update(*args)
        decision.update(qvel=np.concatenate(args[2:4], axis=-1), body_island=args[0].copy(),
                        wake=args[10].copy(), active=~result.asleep, quiet_time=result.quiet_time.copy())
        return result

    with (patch.object(integrate_euler, 'run', observe_euler),
          patch.object(island_sleep_update, 'run', observe_decision)):
        result = sleep_after_noslip.run(control, entry)
    for name in ('qacc', 'efc_force', 'qfrc_constraint'):
        equal(getattr(result, 'solve_' + name), after[name], strict=True)
    commit = {name: getattr(result, name).copy() for name in case.COMMIT}
    return result, dict(before=before, after=after, decision=decision, commit=commit)


@pytest.mark.parametrize('enabled', [False, True])
def test_history(dtype, enabled, record_property):
    ratios = []
    trajectory = case.frames(enabled, dtype=dtype, seed=19)
    sample = next(trajectory)
    for index in range(14):
        previous, measured = _measure(sample)
        ratios.append(sample.check(**measured))
        if sample.index == 7:
            equal(previous.first_awake[0], [True, True, False, False, False])
            assert not previous.wake[2].any()
            equal(previous.quiet_time[0, :2], 0)
            assert abs(previous.qvel[0, 0, 0]) == 1.5 * sample.control.dt
        if sample.index == 8:
            assert not previous.wake.any()
            assert measured['after']['efc_active'][0].all()
        if not enabled:
            for name in case.SOLVE:
                equal(measured['before'][name], measured['after'][name])
        assert not measured['after']['efc_active'][6].any()
        if index < 13:
            sample = trajectory.send(previous)
            equal(sample.inputs.xpos, previous.xpos)
            equal(sample.inputs.quiet_time, previous.quiet_time)
    with pytest.raises(StopIteration):
        trajectory.send(previous)
    assert previous.sleeping[:6].all() and previous.active[6, 0]
    record_property('max_ratio', max(ratios))
    record_property('threshold_points', 0)


def test_activity_flip(dtype):
    off, on = [next(case.frames(enabled, dtype=dtype, nenv=1)) for enabled in (False, True)]
    for name in case.SOLVE:
        equal(off.reference['before'][name], on.reference['before'][name])
    limit = on.control.linear_threshold
    assert on.reference['after']['qvel'][0, 0] < limit < on.reference['before']['qvel'][0, 0]
    assert off.reference['decision']['active'][0, 0]
    assert not on.reference['decision']['active'][0, 0]
    assert on.reference['decision']['qvel'][0, 0, 0] != 0
    assert not on.reference['commit']['qvel'][0, 0].any()


def test_tail_batch(dtype):
    sample = next(case.frames(True, dtype=dtype, nenv=129))
    _, measured = _measure(sample)
    measured['before']['solver_niter'] = np.zeros(129, np.int32)
    measured['after']['solver_niter'] = np.ones(129, np.int32)
    sample.check(**measured)
    measured['decision']['active'][-1, 0] ^= True
    with pytest.raises(AssertionError, match='decision.active'):
        sample.check(**measured)


@pytest.mark.parametrize(('fault', 'field'), [
    ('old_velocity', 'decision.qvel'), ('old_activity', 'decision.active'),
    ('double_count', 'commit.quiet_time'), ('cross_component', 'decision.wake'),
    ('wake_history', 'commit.quiet_time'), ('lost_force', 'before.efc_force'),
    ('omit_correction', 'after.qvel'), ('missing', 'decision.active'),
])
def test_reject_stage_fault(dtype, fault, field):
    index = 7 if fault in ('cross_component', 'wake_history') else 0
    sample = next(frame for frame in case.frames(True, dtype=dtype) if frame.index == index)
    _, measured = _measure(sample)
    sample.check(**measured)
    decision, commit = measured['decision'], measured['commit']
    if fault == 'old_velocity':
        decision['qvel'][0, 0, :3] = measured['before']['qvel'][0]
    elif fault == 'old_activity':
        decision['active'][0, :2] = True
    elif fault == 'double_count':
        commit['quiet_time'][0, 2:4] += sample.control.dt
    elif fault == 'cross_component':
        decision['wake'][0, 2:4] = True
    elif fault == 'wake_history':
        commit['quiet_time'][0, :2] = sample.inputs.quiet_time[0, :2]
    elif fault == 'lost_force':
        measured['before']['efc_force'][0] = 0
    elif fault == 'omit_correction':
        measured['after']['qvel'] = measured['before']['qvel']
    else:
        del decision['active']
    with pytest.raises(AssertionError, match=field):
        sample.check(**measured)
