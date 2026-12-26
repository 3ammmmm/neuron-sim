"""Analytic encoder tracks and independent two-inertia momentum solves.

Dynamic traces on both NKI execution levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.dual_encoder_elastic import reference as enc
from neuron_sim.actuation.drives.dual_encoder_elastic import reference as numpy_ref
from tests.support import compiled

equal = np.testing.assert_array_equal


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1


def _reference_frame(dtype, nenv=1):
    shape = (nenv, 2, 2)
    return dict(angle=np.zeros(shape, dtype), time=np.zeros(shape, dtype), valid=np.ones(shape, bool),
                zero=np.array([[0.25, -0.5], [-0.125, 0.25]], dtype), gear=np.array([2, -1.5], dtype),
                stiffness=np.array([4, 8], dtype), damping=np.array([0.5, 0.25], dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('skew', [-0.125, 0, 0.125])
def test_aligned_tracks(dtype, skew):
    data = _reference_frame(dtype, 129)
    env = np.arange(129)[:, None]
    rotor = (env % 9 - 4) / 8
    load = (env % 7 - 3) / 8
    state = None
    for tick in (0, 0.5, 1.25, 1.5):
        stamp = tick + env / 16
        data['time'][..., 0] = stamp + skew
        data['time'][..., 1] = stamp
        data['angle'][..., 0] = 0.125 + rotor * (stamp + skew) + data['zero'][:, 0]
        data['angle'][..., 1] = -0.25 + load * stamp + data['zero'][:, 1]
        obs = enc.observe(**data, state=state)
        state = obs.state
        for field in state:
            field.setflags(write=False)
        equal(obs.valid, bool(tick or not skew))
        equal(obs.rate_valid, bool(tick))
        common = stamp + min(skew, 0)
        speed = np.column_stack((rotor - 2 * load, rotor + 1.5 * load))
        stretch = [0.625, -0.25] + common * speed
        if not tick:
            speed.fill(0)
            if skew:
                stretch.fill(0)
                common.fill(0)
        spring = stretch * [4, 8]
        damper = speed * [0.5, 0.25]
        for actual, reference in zip(obs[3:], (np.repeat(common, 2, axis=1), stretch, speed, spring, damper,
                                               (spring + damper) * [2, -1.5]), strict=True):
            _reference_check(actual, reference, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_stretch_and_reversal(dtype):
    data = _reference_frame(dtype)
    state = None
    for tick, offset, rate in [(0, 0, 0), (0.5, 0.25, 0.5), (0.75, 0, -1), (1.25, -0.5, -1)]:
        data['time'].fill(tick)
        data['angle'][0] = data['zero'] + [[1 + offset, 0.5], [-0.75 + offset, 0.5]]
        obs = enc.observe(**data, state=state)
        equal(obs.deflection, offset)
        equal(obs.rate, rate)
        equal(obs.load_torque, [[8 * offset + rate, -12 * offset - 0.375 * rate]])
        state = obs.state


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('side', [0, 1])
@pytest.mark.parametrize('fault', ['masked', 'old', 'duplicate', 'nonfinite'])
def test_loss_and_resync(dtype, side, fault):
    data = _reference_frame(dtype, 7)
    data['time'].fill(2)
    data['angle'][:] = data['zero']
    initial = enc.observe(**data)
    data['time'].fill(3)
    bad = (slice(None, None, 2), 1, side)
    data['angle'][bad] = 50
    if fault == 'masked':
        data['valid'][bad] = False
    elif fault == 'nonfinite':
        data['angle'][bad] = np.nan
    else:
        data['time'][bad] = 1 if fault == 'old' else 2
    lost = enc.observe(**data, state=initial.state)
    healthy = np.ones((7, 2), bool)
    healthy[::2, 1] = False
    equal(lost.valid, healthy)
    equal(lost.rate_valid, healthy)
    equal(lost.load_torque, 0)
    equal(lost.state.time[bad], 2)
    equal(lost.state.time[::2, 1, 1-side], 3)
    equal(lost.state.angle[bad], initial.state.angle[bad])
    data['valid'].fill(True)
    data['time'].fill(4)
    data['angle'][:] = data['zero']
    data['angle'][..., 0] += 1
    back = enc.observe(**data, state=lost.state)
    equal(back.valid, True)
    equal(back.rate_valid, healthy)
    equal(back.rate, healthy.astype(dtype))
    equal(back.load_torque[::2, 1], -12)
    data['time'].fill(4.25)
    data['angle'][..., 0] -= 0.5
    recovered = enc.observe(**data, state=back.state)
    equal(recovered.rate_valid, True)
    equal(recovered.rate, -2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disjoint_intervals_and_reset(dtype):
    data = _reference_frame(dtype, 2)
    data['time'][:] = [1, 5]
    first = enc.observe(**data)
    data['time'][:] = [2, 6]
    gap = enc.observe(**data, state=first.state)
    equal(gap.valid, False)
    equal(gap.load_torque, 0)
    data['time'][:] = [7, 8]
    data['time'][0] = 0
    obs = enc.observe(**data, state=gap.state, reset=[True, False])
    equal(obs.valid, True)
    equal(obs.rate_valid, [[False, False], [True, True]])
    equal(obs.time, [[0, 0], [7, 7]])


def _plant(dtype, nenv):
    shape = (nenv, 2)
    return dict(rotor_velocity=np.zeros(shape, dtype), deflection=np.zeros(shape, dtype), qvel=np.zeros(shape, dtype),
                ctrl=np.zeros(shape, dtype), target_load=np.zeros(shape, dtype), gain=np.array([2, 3], dtype),
                qfrc_applied=np.zeros(shape, dtype), load_invweight=np.ones(shape, dtype), timestep=0.125,
                rotor_inertia=np.array([0.25, 0.5], dtype), ctrlrange=np.array([[-1, 1], [-1, 1]], dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_static_balance(dtype):
    data = _reference_frame(dtype)
    plant = _plant(dtype, 1)
    data['angle'][:] = data['zero'] + [[0.625, 0.25], [-0.4375, 0.25]]
    plant['deflection'][:] = [0.125, -0.0625]
    plant['ctrl'][:] = [0.5, -0.5]
    plant['target_load'][:] = [1, 0.75]
    plant['qfrc_applied'][:] = [-1, -0.75]
    state = enc.observe(**data).state
    data['time'].fill(1)
    result = enc.step(**data, **plant, state=state)
    equal(result.observation.load_torque, [[1, 0.75]])
    equal(result.unlimited, plant['ctrl'])
    equal(result.response.qfrc_actuator, plant['target_load'])
    equal(result.response.rotor_velocity, 0)
    equal(result.response.qvel, 0)
    equal(result.response.deflection, plant['deflection'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_driven_motion_samples(dtype):
    data = _reference_frame(dtype)
    plant = _plant(dtype, 1)
    plant['ctrlrange'][:] = [-64, 64]
    plant['load_invweight'][:] = [0.5, 0.25]
    data['angle'][:] = data['zero']
    state = enc.observe(**data).state
    data['time'].fill(0.25)
    position = np.zeros((2, 2))
    velocity = np.zeros((2, 2))
    stretch = np.zeros(2)
    force = np.zeros(2)
    for dt, speeds in [(0.125, [[1, 0.5], [-0.5, 0.25]]), (0.25, [[-0.25, 0.5], [0.5, -0.5]]),
                       (0.125, [[-1, -0.25], [-0.5, -0.25]]), (0.25, [[0, 0], [0, 0]])]:
        plant['timestep'] = dt
        plant['rotor_velocity'][:] = velocity[:, 0]
        plant['qvel'][:] = velocity[:, 1]
        plant['deflection'][:] = stretch
        next_velocity = np.array(speeds, float)
        acceleration = (next_velocity - velocity) / dt
        position += dt * next_velocity
        next_stretch = position[:, 0] - [2, -1.5] * position[:, 1]
        relative = next_velocity[:, 0] - [2, -1.5] * next_velocity[:, 1]
        next_force = [4, 8] * next_stretch + [0.5, 0.25] * relative
        plant['target_load'][:] = [2, -1.5] * next_force
        plant['ctrl'][:] = [0.25, 0.5] * acceleration[:, 0] + next_force
        plant['qfrc_applied'][:] = [2, 4] * acceleration[:, 1] - plant['target_load']
        result = enc.step(**data, **plant, state=state)
        equal(result.observation.rate_valid, True)
        equal(result.observation.load_torque, ([2, -1.5] * force)[None])
        _reference_check(result.unlimited, plant['ctrl'].astype(float), dtype)
        _reference_check(result.response.actuator_force, next_force[None], dtype)
        _reference_check(result.response.rotor_velocity, next_velocity[None, :, 0], dtype)
        _reference_check(result.response.qvel, next_velocity[None, :, 1], dtype)
        _reference_check(result.response.deflection, next_stretch[None], dtype)
        state = result.observation.state
        data['time'] += dt
        data['angle'][:] = position + data['zero']
        velocity, stretch, force = next_velocity, next_stretch, next_force


def _solve(rotor, load, stretch, arm, mass, mobility, stiffness, damping, applied, ctrl, gain, target, dt):
    matrix = [[mass, 0, dt, -dt], [0, 1, -dt * mobility * arm, 0],
              [-(damping + dt * stiffness), arm * (damping + dt * stiffness), 1, 0], [0, 0, gain * arm, arm]]
    rhs = [mass * rotor, load + dt * mobility * applied, stiffness * stretch, arm * ctrl + gain * target]
    return np.linalg.solve(matrix, rhs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_two_inertia_response(dtype, nenv):
    data = _reference_frame(dtype, nenv)
    plant = _plant(dtype, nenv)
    rng = np.random.default_rng(96)
    for name in ('rotor_velocity', 'qvel', 'deflection', 'ctrl', 'target_load', 'qfrc_applied'):
        plant[name][:] = rng.integers(-16, 17, (nenv, 2)) / 16
    plant['load_invweight'][::3, 1] = 0
    data['angle'][:] = data['zero']
    state = enc.observe(**data).state
    data['time'].fill(0.5)
    data['angle'] += rng.integers(-8, 9, data['angle'].shape) / 32
    data['valid'][2::5, 0, 1] = False
    for field in (*data.values(), *plant.values()):
        if isinstance(field, np.ndarray):
            field.setflags(write=False)
    result = enc.step(**data, **plant, state=state)
    expected = np.empty((7, nenv, 2))
    dt = plant['timestep']
    for env, axis in np.ndindex(nenv, 2):
        index = (env, axis)
        arm = float(data['gear'][axis])
        params = (arm, float(plant['rotor_inertia'][axis]), float(plant['load_invweight'][index]),
                  float(data['stiffness'][axis]), float(data['damping'][axis]), float(plant['qfrc_applied'][index]))
        rotor, load = data['angle'][index].astype(float) - data['zero'][axis]
        ctrl = float(plant['ctrl'][index])
        if data['valid'][index].all():
            ctrl = _solve(2 * rotor, 2 * load, rotor - arm * load, *params, ctrl,
                          float(plant['gain'][axis]), float(plant['target_load'][index]), dt)[3]
        motor = min(1, max(-1, ctrl))
        stretch = float(plant['deflection'][index])
        rotor, load, force, _ = _solve(float(plant['rotor_velocity'][index]), float(plant['qvel'][index]),
                                       stretch, *params, motor, 0, 0, dt)
        expected[:, env, axis] = ctrl, rotor, stretch + dt * (rotor - arm * load), load, motor, force, arm * force
    for actual, reference in zip((result.unlimited, *result.response), expected, strict=True):
        _reference_check(actual, reference, dtype)
    clipped = np.abs(expected[0]) > 1
    equal(result.response.motor_torque[clipped], expected[4][clipped])
    equal(result.response.qvel[::3, 1], plant['qvel'][::3, 1])
    equal(result.unlimited[2::5, 0], plant['ctrl'][2::5, 0])


def _launch(kernel, data, folder):
    if folder is None:
        return kernel.simulate(data)
    compiler = compiled.fresh()
    batches = []
    for index, inputs in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        batches.append(outputs)
    result = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        tail = getattr(data, name).shape[1:]
        result[name] = np.concatenate(parts).reshape(-1, *tail)[:data.nenv]
    return data.replace(**result)


def _kernel_check(actual, expected, inputs):
    from neuron_sim.actuation.drives.dual_encoder_elastic import kernel as enc

    obs = expected.observation
    refs = (*obs.state, *obs[1:], expected.unlimited, *expected.response)
    equal = np.testing.assert_array_equal
    for name, reference in zip(enc.BINDING.writes, refs, strict=True):
        value = getattr(actual, name)
        assert value.dtype == np.float32 and value.shape == reference.shape
        if name in ('next_angle', 'next_time', 'paired', 'usable', 'rate_valid', 'common_time'):
            equal(value, reference, err_msg=name)
            continue
        error = np.abs(value.astype(float) - reference)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + np.abs(reference.astype(float))))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], reference[worst])
    equal(actual.unlimited[~obs.rate_valid], inputs['ctrl'][~obs.rate_valid])
    equal(actual.rate[~obs.rate_valid], 0)
    equal(actual.damping_torque[~obs.rate_valid], 0)
    if inputs['timestep'] == 0:
        equal(actual.next_rotor_velocity, expected.response.rotor_velocity)
        equal(actual.next_deflection, expected.response.deflection)
        equal(actual.next_qvel, expected.response.qvel)
    fixed = inputs['load_invweight'] == 0
    equal(actual.next_qvel[fixed], expected.response.qvel[fixed])
    lower, upper = inputs['ctrlrange'].T
    clipped = (expected.unlimited < lower) | (expected.unlimited > upper)
    equal(actual.motor_torque[clipped], expected.response.motor_torque[clipped])
    for name in ('observed_deflection', 'rate', 'spring_torque', 'damping_torque', 'load_torque'):
        equal(getattr(actual, name)[~obs.valid], 0)


def _kernel_frame(case, nenv, tick):
    rng = np.random.default_rng(196 + tick)

    def sample():
        return rng.uniform(-0.75, 0.75, (nenv, 2)).astype(np.float32)

    zero = np.array([[0.25, -0.5], [-0.125, 0.375]], np.float32)
    angle = np.broadcast_to(zero, (nenv, 2, 2)).copy()
    angle[..., 0] += (0.25, 0.5, -0.125, 0.125)[tick] + sample() / 8
    angle[..., 1] += sample() / 4
    time = np.full_like(angle, 1 + tick * 0.375)
    valid = np.ones_like(angle, bool)
    reset = np.zeros(nenv, bool)
    mobility = np.abs(sample())
    mobility[::3, 1] = 0
    if case in ('async', 'tail'):
        time[:, 0, 0] += 0.125
        time[:, 1, 1] += 0.0625
        if tick == 1:
            time[::4, 0, 1] = 1.0625
    if case == 'loss' and tick == 1:
        valid[0::4, 0, 1] = False
        angle[1::4, 1, 0] = np.nan
        time[2::4, 0, 0] = np.inf
        time[3::4, 1, 1] = np.nan
        angle[::2, 1, 1] = -np.inf
    if case == 'reset' and tick == 1:
        reset[::2] = True
        time[::2] = -2
        valid[::4, 0, 0] = False
        time[1::2, 0, 1] = 1
        time[1::2, 1, 0] = 0.75
    return dict(angle=angle, time=time, valid=valid, zero=zero, rotor_velocity=sample(), deflection=sample(),
                qvel=sample(), ctrl=sample(), target_load=sample(), gain=np.array([0.625, 1.25], np.float32),
                qfrc_applied=sample(), load_invweight=mobility, timestep=(0., 0.0625, 0.15, 0.025)[tick],
                gear=np.array([2 + tick / 8, -1.5], np.float32), rotor_inertia=np.array([0.35, 0.625], np.float32),
                stiffness=np.array([4, 3 + tick], np.float32), damping=np.array([0.25, 0.375], np.float32),
                ctrlrange=np.array([[-0.5, 0.75], [-0.875, 0.5]], np.float32), reset=reset)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize(('case', 'nenv', 'frames'), [
    ('first', 1, 1), ('reverse', 1, 3), ('async', 7, 3), ('loss', 7, 4), ('reset', 7, 3), ('tail', 129, 2),
])
def test_feedback(level, case, nenv, frames, tmp_path):
    from neuron_sim.actuation.drives.dual_encoder_elastic import kernel as enc

    kernel = enc.build(nu=2)
    device, reference = {}, {}
    for tick in range(frames):
        inputs = _kernel_frame(case, nenv, tick)
        expected = numpy_ref.step(**(inputs | reference))
        data = enc.bind(**(inputs | device))
        actual = _launch(kernel, data, tmp_path / str(tick) if level == 'trn2' else None)
        _kernel_check(actual, expected, inputs)
        device = dict(state=(actual.next_angle, actual.next_time, actual.paired),
                      rotor_velocity=actual.next_rotor_velocity, deflection=actual.next_deflection,
                      qvel=actual.next_qvel)
        reference = dict(state=expected.observation.state, rotor_velocity=expected.response.rotor_velocity,
                         deflection=expected.response.deflection, qvel=expected.response.qvel)
