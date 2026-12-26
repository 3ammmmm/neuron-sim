"""Exercise the private smooth RK4 chain, not the RK4 entry point."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators import rk4_final_state as _rk4_final_state, rk4_smooth_stages as _rk4_smooth_stages

STATE = ('qpos', 'qvel', 'time')
RK4 = 'integrate_rk4'


def _scene(count):
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep="0.125" integrator="RK4" gravity="0 0 0"><flag constraint="disable"/></option>
      <worldbody><body><freejoint/><inertial mass="1" pos="0 0 0" diaginertia="0.12 0.14 0.2"/>
      </body></worldbody></mujoco>''')
    rng = np.random.default_rng(70)
    sources = []
    for owner in range(count):
        source = mujoco.MjData(model)
        quat = rng.normal(size=4)
        source.qpos[3:] = quat / np.linalg.norm(quat)
        source.qpos[:3] = rng.uniform(-1, 1, 3)
        source.qvel[:3] = rng.uniform(-1, 1, 3)
        source.qvel[3:] = rng.uniform(3, 6, 3) * rng.choice([-1, 1], 3)
        source.time = (owner + 1) / 8
        sources.append(source)
    return model, sources


def _state(data):
    return {key: np.copy(getattr(data, key)) for key in STATE}


def _stack(rows, axis=0):
    return {key: np.stack([row[key] for row in rows], axis=axis) for key in rows[0]}


def _reference(model, source):
    frames = []
    for fraction in (0, .5, .5, 1):
        current = copy(source)
        if frames:
            interval = model.opt.timestep * fraction
            mujoco.mj_integratePos(model, current.qpos, frames[-1]['rate'], interval)
            current.qvel[:] += interval * frames[-1]['qacc_smooth']
            current.time += interval
        mujoco.mj_forward(model, current)
        assert current.ncon == current.nefc == 0 and not current.warning.number.any()
        jacobian = np.empty((3, 3))
        mujoco.mjd_subQuat(current.qpos[3:], source.qpos[3:], jacobian, None)
        rate = current.qvel.copy()
        rate[3:] = jacobian @ current.qvel[3:]
        frames.append(dict(_state(current), rate=rate, qacc_smooth=current.qacc_smooth.copy()))
    final = copy(source)
    mujoco.mj_step(model, final)
    assert final.ncon == final.nefc == 0 and not final.warning.number.any()
    return _stack(frames), _state(final)


def _numpy_ref(model, initial):
    frames = []

    def forward(converted, state):
        frames.append(_state(state))
        return launcher.run_plan(converted, state, device='reference', nstep=0)

    derivatives = _rk4_smooth_stages.run(model, initial, forward=forward)
    for frame, (rate, acceleration, _) in zip(frames, derivatives, strict=True):
        frame.update(rate=rate, qacc_smooth=acceleration)
    final = _state(_rk4_final_state.run(model, initial, derivatives))
    final['time'] = initial.time + initial.dtype.type(model.opt.timestep)
    return _stack(frames, 1), final


def _compare(actual, expected):
    trace, final = actual
    reference, end = expected

    def check(segment, got, want):
        testing.assert_fields(got, want, segment, dtype=final['qpos'].dtype)

    check(RK4, trace, {key: reference[key] for key in STATE})
    check(RK4, {'qvel': trace['rate']}, {'qvel': reference['rate']})
    check('acceleration', trace, {'qacc_smooth': reference['qacc_smooth']})
    check(RK4, final, end)


def _reduce(model, trace, base):
    timestep = model.opt.timestep
    rate = np.average(trace['rate'], axis=1, weights=(1, 2, 2, 1))
    acceleration = np.average(trace['qacc_smooth'], axis=1, weights=(1, 2, 2, 1))
    position = base.astype(np.float64)
    for row, tangent in zip(position, rate, strict=True):
        mujoco.mj_integratePos(model, row, tangent, timestep)
    return dict(qpos=position, qvel=trace['qvel'][:, 0] + timestep * acceleration,
                time=trace['time'][:, 0] + timestep)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_rotation_chain(count):
    mjm, sources = _scene(count)
    dtype = np.float64
    model = loader.put_model(mjm).cast(dtype)
    reference = tuple(_stack(rows) for rows in zip(*[_reference(mjm, source) for source in sources], strict=True))
    assert np.any(np.ptp(reference[0]['qacc_smooth'][:, :, 3:], axis=1) > 0)

    def run(order):
        initial = loader.put_data(mjm, [sources[index] for index in order], model, dtype=dtype)
        expected = tuple({key: value[order] for key, value in fields.items()} for fields in reference)
        numpy_ref = _numpy_ref(model, initial)
        _compare(numpy_ref, expected)
        actual = numpy_ref
        trace, final = actual
        reduced = _reduce(mjm, trace, initial.qpos)
        testing.assert_fields(final, reduced, RK4, dtype=dtype)
        return actual

    owners = np.arange(count)
    baseline = run(owners)
    if count == 129:
        owners[[0, -1]] = owners[[-1, 0]]
        swapped = run(owners)
        for original, reordered in zip(baseline, swapped, strict=True):
            for key in original:
                np.testing.assert_array_equal(reordered[key][owners], original[key], err_msg=key)

