"""Analytic interval budgets and independent spatial-Jacobian replay.

Check every substep and cache port against an independent float32 replay.
"""

from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_frame_warmstart.reference import FrameHistory
from neuron_sim.solver.tgs.tgs_history_timestep.reference import tgs_history_timestep
from neuron_sim.solver.tgs.tgs_history_timestep.reference import tgs_history_timestep as reference


def _reference_scene(dtype, times=(0.125, 0.25, 0.125), rows=1, slots=1):
    duration = np.tile(np.array(times, dtype), (rows, 1))
    mass = np.tile(np.array([0, 1, 0.5], dtype), (rows, 1))
    velocity = np.zeros((rows, 3, 3), dtype)
    force = velocity.copy()
    force[:, 1, 0] = -2
    contact_id = np.tile(np.arange(slots), (rows, 1))
    body = np.tile(np.array([[0, 1], [1, 2]])[:slots], (rows, 1, 1))
    anchor = np.zeros((rows, slots, 2, 3), dtype)
    frame = np.tile(np.eye(3, dtype=dtype), (rows, slots, 1, 1))
    impulse = np.tile(np.array([1, 0, 0], dtype), (rows, slots, 1))
    history = FrameHistory(contact_id.copy(), body.copy(), anchor.copy(), np.ones((rows, slots), bool),
                           frame.copy(), impulse, np.full((rows, slots), 0.5, dtype))
    return dict(xpos=velocity.copy(), xquat=np.tile(np.array([1, 0, 0, 0], dtype), (rows, 3, 1)),
                linear=velocity.copy(), angular=velocity.copy(), force=force, inv_mass=mass,
                inv_inertia=mass[..., None, None] * np.eye(3, dtype=dtype), contact_id=contact_id,
                body=body, anchor=anchor, frame=frame, gap0=np.zeros((rows, slots), dtype),
                friction=np.full((rows, slots), 0.5, dtype), valid=np.ones((rows, slots, len(times)), bool),
                duration=duration, iterations=2, history=history)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('times', [(0.5,), (0.5, 0.5), (0.125, 0.125), (0, 0.125, 0, 0.25, 0.125)])
def test_once_per_share(dtype, times):
    data = _reference_scene(dtype, times)
    data['history'] = data['history']._replace(timestep=dtype(0.5))
    result = tgs_history_timestep(**data)
    expected = 2 * np.array(times)
    np.testing.assert_array_equal(result.seed[0, 0, :, 0], expected)
    np.testing.assert_array_equal(result.impulse, result.seed)
    np.testing.assert_array_equal(result.cumulative[0, 0, :, 0], expected.cumsum())
    np.testing.assert_array_equal(result.covered[0, 0], np.cumsum(times))
    np.testing.assert_array_equal(result.linear, 0)
    np.testing.assert_array_equal(result.xpos, 0)
    np.testing.assert_array_equal(result.history.impulse[0, 0], [expected.sum(), 0, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('old', [0, -1, np.nan, np.inf, None])
def test_cold_start(dtype, old):
    data = _reference_scene(dtype)
    if old is None:
        data['history'] = None
    else:
        data['history'].timestep.fill(old)
        data['history'].impulse.fill(np.nan)
    result = tgs_history_timestep(**data)
    np.testing.assert_array_equal(result.source, -1)
    np.testing.assert_array_equal(result.seed, 0)
    np.testing.assert_array_equal(result.history.impulse[0, 0], [1, 0, 0])
    np.testing.assert_array_equal(result.history.timestep, 0.5)
    np.testing.assert_array_equal(result.history.valid, True)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_release_and_resume(dtype):
    data = _reference_scene(dtype, rows=3)
    data['valid'][0, 0, 1:] = False
    data['valid'][1, 0, 1] = False
    data['valid'][2, 0, 0] = False
    result = tgs_history_timestep(**data)
    np.testing.assert_array_equal(result.source[:, 0], [0, 0, -1])
    np.testing.assert_array_equal(result.seed[:, 0, :, 0], [[0.25, 0, 0], [0.25, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.linear[0, 1, :, 0], [0, -0.5, -0.75])
    np.testing.assert_array_equal(result.history.valid[:, 0], [False, True, True])
    np.testing.assert_array_equal(result.history.timestep[:, 0], [0.125, 0.125, 0.375])
    np.testing.assert_array_equal(result.history.impulse[1, 0], result.impulse[1, 0, -1])
    np.testing.assert_array_equal(result.history.impulse[0, 0], [0.25, 0, 0])
    follow = _reference_scene(dtype, (0.25,), rows=3)
    follow['history'] = result.history
    next_step = tgs_history_timestep(**follow)
    np.testing.assert_array_equal(next_step.source[:, 0], [-1, 0, 0])
    np.testing.assert_array_equal(next_step.seed[0], 0)
    np.testing.assert_array_equal(next_step.seed[1, 0, 0], 2 * result.history.impulse[1, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reference_transport_and_unwind(dtype):
    data = _reference_scene(dtype, (0.25,))
    data['history'].impulse[:] = [2, 3, 4]
    data['frame'][:] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    data['linear'][0, 1, 0] = 2
    result = tgs_history_timestep(**data)
    expected = np.array([1, 0.4, -0.3])
    assert np.all(abs(result.seed[0, 0, 0] - expected) <= 16 * np.finfo(dtype).eps * (1 + abs(expected)))
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.linear[0, 1, 0], [1.5, 0, 0])
    data['frame'][0, 0, :2] *= -1
    np.testing.assert_array_equal(tgs_history_timestep(**data).seed, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_continuous_commit(dtype):
    data = _reference_scene(dtype, (0.25, 0.25))
    data['force'][0, 1, 1] = 2
    data['history'].impulse[:] = [0.25, 0, 0]
    first = tgs_history_timestep(**data)
    np.testing.assert_array_equal(first.history.impulse[0, 0], [1, -0.5, 0])
    np.testing.assert_array_equal(first.linear[0, 1, -1], [0, 0.5, 0])
    follow = _reference_scene(dtype, (0.125, 0.125, 0.75))
    for name in ('xpos', 'xquat', 'linear', 'angular'):
        follow[name] = getattr(first, name)[:, :, -1]
    follow['history'] = first.history
    follow['frame'][:] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    follow['friction'][:] = 0.25
    second = tgs_history_timestep(**follow)
    np.testing.assert_array_equal(second.seed[0, 0], follow['duration'].T * [2, 0, 0.5])
    np.testing.assert_array_equal(second.history.impulse[0, 0], [2, 0, 0.5])
    np.testing.assert_array_equal(second.history.timestep, 1)
    np.testing.assert_array_equal(second.linear[0, 1, -1], 0)
    np.testing.assert_array_equal(first.history.impulse[0, 0], [1, -0.5, 0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_anchor_and_pair_identity(dtype):
    data = _reference_scene(dtype, rows=3)
    data['history'].anchor[0, 0, 1, 0] = 0.125
    data['history'].anchor[1, 0, 0, 0] = 0.25
    data['history'].body[2, 0] = [1, 0]
    result = tgs_history_timestep(**data, anchor_tol=0.125)
    np.testing.assert_array_equal(result.source[:, 0], [0, -1, -1])
    np.testing.assert_array_equal(result.seed[1:], 0)
    np.testing.assert_array_equal(result.history.impulse[..., 0], 1)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_empty_static_and_padding(dtype):
    empty = tgs_history_timestep(**_reference_scene(dtype, slots=0))
    assert empty.seed.shape == (1, 0, 3, 3)
    data = _reference_scene(dtype, rows=3)
    data['inv_mass'][0] = 0
    data['inv_inertia'][0] = 0
    data['valid'][1] = False
    data['body'][1] = -1
    data['anchor'][1] = np.nan
    data['frame'][1] = np.nan
    data['duration'][2] = 0
    result = tgs_history_timestep(**data)
    np.testing.assert_array_equal(result.seed, 0)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.history.valid, False)
    np.testing.assert_array_equal(result.covered, 0)
    np.testing.assert_array_equal(result.linear[[0, 2]], 0)
    np.testing.assert_array_equal(result.linear[1], empty.linear[0])


def _matrix(quat):
    values = np.empty(9)
    mujoco.mju_quat2Mat(values, quat)
    return values.reshape(3, 3)


def _disk(vector, radius):
    length = np.linalg.norm(vector)
    return vector * (radius / length) if length > radius else vector


def _replay(data, row):
    pos, quat, mass, inertia, force, linear, angular, basis, anchor, gap, friction, times = (
        data[key][row].astype(float) for key in ('xpos', 'xquat', 'inv_mass', 'inv_inertia', 'force', 'linear',
                                               'angular', 'frame', 'anchor', 'gap0', 'friction', 'duration'))
    old = data['history']
    pairs = data['body'][row]
    velocity = np.column_stack((linear, angular)).flatten()
    inverse = np.zeros((velocity.size, velocity.size))
    for index, value in enumerate(mass):
        start = 6 * index
        inverse[start:start+3, start:start+3] = value * np.eye(3)
        inverse[start+3:start+6, start+3:start+6] = inertia[index]
    source = np.full(len(pairs), -1)
    total = np.zeros((len(pairs), 3))
    covered = np.zeros(len(pairs))
    ongoing = set()
    trace = []
    origin = pos.copy()
    initial = quat.copy()
    for step, duration in enumerate(times):
        velocity.reshape(-1, 6)[:, :3] += duration * mass[:, None] * force
        operators = {}
        seed = np.zeros_like(total)
        for slot, pair in enumerate(pairs):
            if not data['valid'][row, slot, step]:
                ongoing.discard(slot)
                continue
            if slot not in ongoing:
                covered[slot] = 0
                total[slot] = 0
                ongoing.add(slot)
            if step == 0:
                for candidate, key in enumerate(old.contact_id[row]):
                    if (key == data['contact_id'][row, slot] and old.valid[row, candidate]
                            and old.timestep[row, candidate] > 0):
                        source[slot] = candidate
            if source[slot] >= 0 and data['valid'][row, slot, :step+1].all():
                key = row, source[slot]
                world = old.frame[key].astype(float).T @ old.impulse[key].astype(float)
                trial = basis[slot] @ (world * (duration / float(old.timestep[key])))
                seed[slot, 0] = max(0, trial[0])
                seed[slot, 1:] = _disk(trial[1:], friction[slot] * seed[slot, 0])
            jacobian = np.zeros((3, velocity.size))
            distance = gap[slot]
            for side, index in enumerate(pair):
                sign = 2 * side - 1
                lever = _matrix(quat[index]) @ anchor[slot, side]
                travel = pos[index] - origin[index] + (lever - _matrix(initial[index]) @ anchor[slot, side])
                distance += sign * (basis[slot, 0] @ travel)
                start = 6 * index
                jacobian[:, start:start+3] = sign * basis[slot]
                jacobian[:, start+3:start+6] = sign * np.cross(lever, basis[slot])
            push = inverse @ jacobian.T
            operators[slot] = jacobian, push, jacobian @ push, -distance / duration
            velocity += push @ seed[slot]
            covered[slot] += duration
        impulse = seed.copy()
        for _ in range(data['iterations']):
            for slot, (jacobian, push, response, target) in operators.items():
                current = impulse[slot]
                change = max(-current[0], (target - jacobian[0] @ velocity) / response[0, 0])
                current[0] += change
                velocity += change * push[:, 0]
                trial = current[1:] - np.linalg.solve(response[1:, 1:], jacobian[1:] @ velocity)
                projected = _disk(trial, friction[slot] * current[0])
                velocity += push[:, 1:] @ (projected - current[1:])
                current[1:] = projected
        total += impulse
        linear, angular = np.split(velocity.reshape(-1, 6), 2, axis=1)
        pos += duration * linear
        for index, spin in enumerate(angular):
            mujoco.mju_quatIntegrate(quat[index], _matrix(quat[index]).T @ spin, duration)
        trace.append((seed, impulse, total.copy(), covered.copy(), pos.copy(), quat.copy(),
                      linear.copy(), angular.copy()))
    return source, *(np.stack(field, axis=1) for field in zip(*trace, strict=True))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mixed_129(dtype):
    rows = 129
    rng = np.random.default_rng(990)
    data = _reference_scene(dtype, (0.25, 0.125, 0.375, 0.25), rows, 2)
    for key in ('linear', 'angular', 'anchor'):
        data[key][:] = rng.uniform(-0.15, 0.15, data[key].shape)
    data['linear'][:, 0] = data['angular'][:, 0] = 0
    data['duration'][:] = rng.uniform(0.125, 0.375, (rows, 4))
    data['force'][:, 2] = [-0.75, 0.25, 0.125]
    data['frame'][:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    data['friction'][:] = rng.uniform(0.1, 0.75, (rows, 2))
    data['valid'][::5, 1, 2:] = False
    data['valid'][1::7, 0, 1] = False
    data['contact_id'][2::9, 1] = 9
    old = data['history']
    old.anchor[:] = data['anchor']
    old.impulse[:] = rng.uniform(0.05, 0.5, old.impulse.shape)
    old.impulse[:, 1, 1] *= -1
    old.timestep[:] = rng.uniform(0.25, 1, old.timestep.shape)
    old.timestep[::4, 0] = 0
    old.valid[::3, 1] = False
    data['history'] = FrameHistory(*(field[:, ::-1].copy() for field in old))
    before = [field.copy() for field in data['history']]
    result = tgs_history_timestep(**data)
    for field, original in zip(data['history'], before, strict=True):
        np.testing.assert_array_equal(field, original)
    expected = [_replay(data, row) for row in range(rows)]
    for name, actual, values in zip(result._fields[:-1], result[:-1], zip(*expected, strict=True), strict=True):
        reference = np.stack(values)
        if name == 'source':
            np.testing.assert_array_equal(actual, reference)
            continue
        assert actual.dtype == dtype and actual.shape == reference.shape
        ratio = abs(actual - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    for name in ('linear', 'angular', 'xpos', 'xquat'):
        np.testing.assert_array_equal(getattr(result, name)[:, 0], np.repeat(data[name][:, :1], 4, axis=1))
    np.testing.assert_array_equal(result.history.valid, data['valid'][..., -1])
    np.testing.assert_array_equal(result.history.impulse, result.cumulative[:, :, -1])
    np.testing.assert_array_equal(result.history.timestep, result.covered[:, :, -1])
    np.testing.assert_array_equal(result.history.frame, data['frame'])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path_factory):
    if request.param == 'nki':
        return None
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled as compiled_support

    def compiled(kernel, *args):
        from neuron_sim.runtime import conv as _conv

        folder = tmp_path_factory.mktemp('history_timestep')
        neff, outputs = compiled_support.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
        counts = compiled_support.instruction_counts(folder)
        assert Path(neff).stat().st_size and counts['TENSOR_TENSOR'] and counts['ACTIVATE']
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        return outputs

    return compiled


def _kernel_scene(rows=7, slots=1, times=(.125, .25, .125)):
    def repeat(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype=dtype)[None], rows, axis=0)

    mass = repeat([0, 1, .5])
    identity = np.eye(3, dtype=np.float32)
    velocity = np.zeros((rows, 3, 3), np.float32)
    force = velocity.copy()
    force[:, 1, 0] = -2
    ids = repeat([16777216, 16777217][:slots], np.int32)
    pair = repeat([[0, 1], [1, 2]][:slots], np.int32)
    anchor = np.zeros((rows, slots, 2, 3), np.float32)
    frame = np.tile(identity, (rows, slots, 1, 1))
    history = FrameHistory(ids.copy(), pair.copy(), anchor.copy(), np.ones(ids.shape, bool), frame.copy(),
                           repeat([[1, 0, 0]] * slots), np.full(ids.shape, .5, np.float32))
    return dict(xpos=velocity.copy(), xquat=repeat([[1, 0, 0, 0]] * 3), linear=velocity, angular=velocity.copy(),
                inv_mass=mass, inv_inertia=mass[..., None, None] * identity, force=force, contact_id=ids, body=pair,
                anchor=anchor, frame=frame, gap0=np.zeros_like(ids, np.float32),
                friction=np.full(ids.shape, .5, np.float32),
                valid=np.ones((rows, slots, len(times)), bool), duration=repeat(times), iterations=1, history=history)


def _compare(actual, expected):
    worst = 0.
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        if name == 'history':
            worst = max(worst, _compare(value, target))
            continue
        assert value.shape == target.shape
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value, target)
            continue
        assert value.dtype == target.dtype == np.float32
        assert np.isfinite(value).all() and np.isfinite(target).all()
        exact = target.astype(np.float64)
        ratio = abs(value - exact) / (16 * np.finfo(np.float32).eps * (abs(exact) + 1))
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, location, value[location], target[location], ratio.max())
        worst = max(worst, float(ratio.max()))
    return worst


def _run(data, launch, expected_inputs=None):
    from neuron_sim.solver.tgs.tgs_history_timestep.kernel import tgs_history_timestep
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only() if launch is None else nullcontext():
        actual = tgs_history_timestep(**data, launch=launch)
    expected = reference(**(data if expected_inputs is None else expected_inputs))
    _compare(actual, expected)
    np.testing.assert_array_equal(actual.history.impulse, actual.cumulative[:, :, -1])
    np.testing.assert_array_equal(actual.history.timestep, actual.covered[:, :, -1])
    for name in ('xpos', 'xquat', 'linear', 'angular'):
        initial = data[name][:, 0]
        fixed = np.repeat(initial[:, None], data['duration'].shape[1], axis=1)
        np.testing.assert_array_equal(getattr(actual, name)[:, 0], fixed)
    return actual, expected


def test_share_once(launch):
    data = _kernel_scene(1, times=(.125, .25, .625))
    data['history'] = data['history']._replace(timestep=np.float32(.5))
    data['iterations'] = 2
    actual, expected = _run(data, launch)
    np.testing.assert_array_equal(expected.seed[0, 0, :, 0], [.25, .5, 1.25])
    np.testing.assert_array_equal(expected.impulse, expected.seed)
    np.testing.assert_array_equal(expected.cumulative[0, 0, :, 0], [.25, .75, 2])
    np.testing.assert_array_equal(actual.linear, 0)


def test_release_reentry_padding(launch):
    data = _kernel_scene()
    data['valid'][0, 0, 1:] = False
    data['valid'][1, 0, 1] = False
    data['valid'][2, 0, 0] = False
    data['duration'][3, 1] = 0
    data['valid'][3, 0, 1] = False
    data['duration'][4] = 0
    data['duration'][5, 0] = 0
    data['valid'][5, 0, 0] = False
    data['inv_mass'][6] = data['inv_inertia'][6] = 0
    actual, _ = _run(data, launch)
    np.testing.assert_array_equal(actual.history.valid[:, 0], [False, True, True, True, False, True, False])
    np.testing.assert_array_equal(actual.history.timestep[:, 0], [.125, .125, .375, .25, 0, .375, 0])
    np.testing.assert_array_equal(actual.seed[1, 0, 2], 0)
    np.testing.assert_array_equal(actual.linear[0, 1, :, 0], [0, -.5, -.75])
    np.testing.assert_array_equal(actual.impulse[6], 0)


def test_cold_and_new(launch):
    data = _kernel_scene(times=(.25, .125))
    old = data['history']
    old.timestep[:4, 0] = [0, -1, np.nan, np.inf]
    old.valid[4] = False
    old.contact_id[5] += 1
    old.body[6] = [1, 0]
    old.impulse.fill(np.nan)
    actual, _ = _run(data, launch)
    np.testing.assert_array_equal(actual.source, -1)
    np.testing.assert_array_equal(actual.seed, 0)
    np.testing.assert_array_equal(actual.history.impulse[..., 0], .75)


def test_kernel_transport_and_unwind(launch):
    data = _kernel_scene(times=(.125, .25))
    data['frame'][:] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    data['history'].impulse[:] = [2, 1, 1.5]
    data['history'].impulse[1] = [2, -1, 1]
    data['friction'][2] = 0
    data['body'][3:] = data['history'].body[3:] = [1, 2]
    data['anchor'][3:] = data['history'].anchor[3:] = [[.25, 0, .125], [0, .25, -.125]]
    data['linear'][3:, 2] = [.125, -1, .25]
    data['angular'][3:, 1] = [.1, .2, .3]
    data['gap0'][4:] = -.01
    actual, _ = _run(data, launch)
    np.testing.assert_array_equal(actual.seed[1], 0)
    np.testing.assert_array_equal(actual.seed[2, 0, :, 1:], 0)
    assert actual.seed[0, 0, 0, 1] < 0 and actual.seed[0, 0, 0, 2] > 0
    assert np.any(actual.angular[3:, 2] != 0)


def test_claim_and_duplicates(launch):
    data = _kernel_scene(slots=2, times=(.25,))
    old = data['history']
    data['anchor_tol'] = .25
    data['contact_id'][:] = old.contact_id[:] = 12
    data['body'][:] = old.body[:] = [0, 1]
    data['anchor'][:, 1, 1, 1] = .125
    old.anchor[:, 0, 1, 1] = .125
    old.impulse[:, 1, 0] = .25
    old.anchor[1, :, 1, 1] = .0625
    old.valid[2, 0] = False
    data['anchor'][3, 1] = 0
    data['anchor'][4, 1, 0, 2] = .5
    data['contact_id'][5, 1] = -1
    data['valid'][6] = False
    data['body'][6] = -1
    data['anchor'][6] = data['frame'][6] = np.nan
    actual, _ = _run(data, launch)
    np.testing.assert_array_equal(actual.source, [[1, 0], [0, 1], [1, -1], [1, -1], [1, -1], [1, -1], [-1, -1]])


def test_continuous_tail(launch):
    data = _kernel_scene(129, 2, times=(.125, .25))
    rng = np.random.default_rng(199)
    for name in ('linear', 'angular', 'anchor'):
        field = data[name]
        field[:] = rng.uniform(-.12, .12, field.shape)
    data['linear'][:, 0] = data['angular'][:, 0] = 0
    data['duration'][:] = rng.uniform(.125, .375, (129, 2))
    data['force'][:, 2] = [-1, .25, -.125]
    data['friction'][:] = rng.uniform(.2, .75, (129, 2))
    data['valid'][::5, 1, 1] = False
    data['history'] = None
    data['iterations'] = 2
    actual, expected = _run(data, launch)
    np.testing.assert_array_equal(actual.source, -1)
    data['duration'][:] = rng.uniform(.0625, .25, (129, 2))
    data['frame'][:, 0] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    data['valid'][:] = True
    data['contact_id'] = data['contact_id'].copy()
    data['contact_id'][::9, 1] += 1
    for name in ('body', 'contact_id', 'anchor', 'frame', 'gap0', 'friction'):
        data[name] = data[name][:, ::-1].copy()

    def follow(trace):
        state = {name: getattr(trace, name)[:, :, -1] for name in ('xpos', 'xquat', 'linear', 'angular')}
        return dict(data, **state, history=trace.history)

    second, _ = _run(follow(actual), launch, follow(expected))
    np.testing.assert_array_equal(second.source[-1], [1, 0])
    assert np.any(second.seed[-1] != 0)
    np.testing.assert_array_equal(second.seed[::5, 0], 0)
