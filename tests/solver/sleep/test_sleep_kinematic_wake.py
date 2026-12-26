"""Independent point kinematics and graph traversal for prescribed supports.

Then the same resident graph on successive runtime frames, in the NKI simulator and as a trn2 compiled program.
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from neuron_sim.solver.sleep.sleep_kinematic_wake import reference as sleep_kinematic_wake
from neuron_sim.solver.sleep.sleep_kinematic_wake import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

equal = np.testing.assert_array_equal


def _frame(dtype, count=1):
    def identity(*shape):
        quat = np.zeros((count, *shape, 4), dtype)
        quat[..., 0] = 1
        return quat

    def batch(values):
        return np.tile(np.array(values, np.int32), (count, 1, 1))

    shape = (count, 9)
    state = sleep_commit.SleepState(np.zeros((*shape, 3), dtype), identity(9), np.zeros((*shape, 6), dtype),
                                    np.full((*shape, 6), 7, dtype), np.ones(shape, bool))
    return dict(state=state, quiet_time=np.full(shape, 0.5, dtype), xpos=np.zeros((count, 3, 2, 3), dtype),
                xquat=identity(3, 2), attachments=batch([[0, 0], [0, 4], [1, 0], [2, 6]]),
                local_anchor=np.zeros((count, 4, 2, 3), dtype), enabled=np.ones((count, 4), bool),
                edges=batch([[2, 3], [2, 1], [0, 1], [4, 5], [7, 6], [3, 4]]),
                valid=np.tile([True] * 5 + [False], (count, 1)), linear_threshold=0.5,
                angular_threshold=0.25, sleep_duration=0.5, dt=0.125)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_support_eccentric_rotation(dtype):
    frame = _frame(dtype)
    frame['xquat'][0, 0, 1] = [0, 0, 0, 1]
    frame['local_anchor'][0, :2, 0] = [[1, 0, 0], [0, 0, 2]]
    frame['state'].qvel.fill(9)
    result = sleep_kinematic_wake.run(**frame)
    equal(result.displacement[0, 0], [-2, 0, 0])
    equal(result.relative_velocity[0, 0], [16, 0, 0])
    equal(result.source, [[True, False, False, False]])
    equal(result.wake, [[True] * 4 + [False] * 5])
    equal(result.first_awake, result.wake)
    equal(result.state.sleeping, ~result.wake)
    equal(result.quiet_time, np.where(result.wake, 0, 0.5))
    for actual, old in zip(result.state, frame['state'], strict=True):
        equal(actual[~result.wake], old[~result.wake])
    equal(result.state.qvel[result.wake], 0)
    equal(result.state.qacc_warmstart[result.wake], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_point_and_disabled_slots(dtype):
    frame = _frame(dtype)
    frame['xquat'][0, 0, 1] = [0, 0, 1, 0]
    frame['local_anchor'][0, 0, 0, 0] = 1
    frame['xpos'][0, 0, 1, 0] = 2
    frame['xquat'][0, 1, 1, 0] = -1
    frame['local_anchor'][0, 2, 0] = [1, 2, 3]
    frame['enabled'][0, 1] = False
    frame['attachments'][0, 1] = [-1, 99]
    frame['local_anchor'][0, 1] = np.nan
    frame['edges'][0, -1] = [-1, 99]
    result = sleep_kinematic_wake.run(**frame)
    equal(result.displacement, 0)
    equal(result.relative_velocity, 0)
    equal(result.wake, False)
    equal(result.quiet_time, frame['quiet_time'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_threshold_and_environment_isolation(dtype):
    frame = _frame(dtype, 129)
    frame['dt'] = np.where(np.arange(129) % 2, 0.25, 0.125).astype(dtype)
    frame['linear_threshold'] = np.linspace(0.25, 0.75, 129, dtype=dtype)
    frame['xpos'][:, 0, 1, 1] = 0.0625
    frame['enabled'][:, 1] = False
    frame['valid'][::3, 1] = False
    result = sleep_kinematic_wake.run(**frame)
    speed = 0.0625 / frame['dt']
    expected = speed > frame['linear_threshold']
    equal(result.source[:, 0], expected)
    equal(result.wake[:, 1], expected)
    equal(result.wake[:, 3], expected & (np.arange(129) % 3 != 0))
    equal(result.wake[:, 4:], False)
    if dtype == np.float32:
        near = abs(speed - frame['linear_threshold']) <= 16 * np.finfo(dtype).eps * (frame['linear_threshold'] + 1)
        assert near.mean() <= 0.01


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_dynamic_point_and_continuing_motion(dtype):
    frame = _frame(dtype)
    state = frame['state']
    state.sleeping.fill(False)
    frame['quiet_time'].fill(0.125)
    state.qvel[0, 0, 5] = 0.125
    state.xquat[0, 0] = [0, 0, 0, 1]
    frame['local_anchor'][0, 0, 1, 0] = 8
    frame['xpos'][0, 0, 1, 1] = -0.125
    state.qvel[0, 7, 3] = 0.375
    result = sleep_kinematic_wake.run(**frame)
    equal(result.relative_velocity[0, 0], 0)
    equal(result.source, [[False, True, False, False]])
    equal(result.quiet_time, [[0.25] * 4 + [0] * 4 + [0.25]])
    equal(result.first_awake, False)
    equal(result.state.qvel, state.qvel)
    equal(result.state.qacc_warmstart[0, 4:6], 0)
    equal(result.state.qacc_warmstart[0, :4], 7)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_first_step_and_resleep(dtype):
    frame = _frame(dtype)
    frame['state'].qvel.fill(3)
    frame['xpos'][0, 2, 1, 0] = 1
    result = sleep_kinematic_wake.run(**frame)
    acceleration = np.zeros_like(result.state.qvel)
    acceleration[..., 0] = 2
    shape = result.wake.shape
    committed = sleep_commit.run(result.state, acceleration, np.zeros_like(acceleration), np.ones(shape, dtype),
                                 np.zeros((*shape, 3, 3), dtype), frame['dt'], wake=result.wake,
                                 active=~result.state.sleeping, fixed=np.zeros(shape, bool), flags=result.flags)
    equal(committed.xpos[..., 0], np.where(result.wake, 0.03125, 0))
    equal(committed.qvel[..., 0], np.where(result.wake, 0.25, 0))
    equal(committed.qacc_warmstart[..., 0], np.where(result.wake, 2, 0))
    frame['xpos'][:, :, 0] = frame['xpos'][:, :, 1]
    committed.qvel.fill(0)
    frame['state'] = committed
    frame['dt'] = 0.15625
    for step in range(1, 6):
        frame['quiet_time'] = result.quiet_time
        result = sleep_kinematic_wake.run(**frame)
        equal(result.wake, False)
        equal(result.first_awake, False)
        equal(result.quiet_time[0, 6:8], min(step * 0.15625, 0.5))
        equal(result.state.sleeping[0, 6:8], step >= 4)
        equal(result.state.qacc_warmstart[0, 6:8, 0], 0 if step >= 4 else 2)
        frame['state'] = result.state


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_repeated_wake_after_cut(dtype):
    frame = _frame(dtype)
    frame['xpos'][0, 2, 1] = [0.05, 0.05, 0]
    initial = sleep_kinematic_wake.run(**frame)
    equal(initial.first_awake[0, 6:8], True)
    frame['state'] = initial.state
    frame['quiet_time'] = initial.quiet_time
    frame['state'].qvel[0, 6, 2] = 0.125
    frame['state'].qacc_warmstart[0, 6:8] = 3
    frame['valid'][0, 4] = False
    frame['xpos'][0, 2] += frame['xpos'][0, 2, 1].copy()
    result = sleep_kinematic_wake.run(**frame)
    equal(result.first_awake, False)
    equal(result.wake[0, 6:8], [True, False])
    equal(result.quiet_time[0, 6:8], [0, 0.125])
    equal(result.state.qvel[0, 6, 2], 0.125)
    equal(result.state.qacc_warmstart[0, 6], 0)
    equal(result.state.qacc_warmstart[0, 7], 3)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_connections(dtype):
    frame = _frame(dtype)
    for key in ('xpos', 'xquat', 'attachments', 'local_anchor', 'enabled', 'edges', 'valid'):
        frame[key] = frame[key][:, :0]
    result = sleep_kinematic_wake.run(**frame)
    equal(result.wake, False)
    equal(result.quiet_time, frame['quiet_time'])
    assert result.displacement.shape == (1, 0, 3)


def _rotate(vector, quat):
    result = np.empty(3)
    mujoco.mju_rotVecQuat(result, vector.astype(float), quat.astype(float))
    return result


def _reference(frame, env):
    state = frame['state']
    asleep = state.sleeping[env]
    twist = state.qvel[env].astype(float)
    twist[asleep] = 0
    direct = set()
    delta = np.zeros((frame['enabled'].shape[1], 3))
    relative = np.zeros_like(delta)
    scales = np.zeros((2, *delta.shape))
    source = np.zeros(len(delta), bool)
    for slot in np.flatnonzero(frame['enabled'][env]):
        support, body = frame['attachments'][env, slot]
        local, offset = frame['local_anchor'][env, slot]
        points = [frame['xpos'][env, support, time].astype(float) +
                  _rotate(local, frame['xquat'][env, support, time]) for time in (0, 1)]
        delta[slot] = points[1] - points[0]
        arm = _rotate(offset, state.xquat[env, body])
        spin = np.cross(twist[body, 3:], arm)
        relative[slot] = twist[body, :3] + spin - delta[slot] / frame['dt']
        scales[0, slot] = abs(points[1]) + abs(points[0])
        scales[1, slot] = abs(twist[body, :3]) + abs(spin) + abs(delta[slot] / frame['dt'])
        if np.linalg.norm(relative[slot]) > frame['linear_threshold']:
            source[slot] = True
            direct.add(body)

    neighbors = [set() for _ in asleep]
    for left, right in frame['edges'][env, frame['valid'][env]]:
        neighbors[left].add(right)
        neighbors[right].add(left)
    remaining = set(range(len(asleep)))
    wake = np.zeros_like(asleep)
    timers = frame['quiet_time'][env].copy()
    frozen = asleep.copy()
    while remaining:
        stack = [remaining.pop()]
        group = []
        while stack:
            node = stack.pop()
            group.append(node)
            new = neighbors[node] & remaining
            stack.extend(new)
            remaining -= new
        wake[group] = bool(direct.intersection(group)) or len(set(asleep[group])) > 1
        moving = any(np.linalg.norm(twist[node, :3]) > frame['linear_threshold'] or
                     np.linalg.norm(twist[node, 3:]) > frame['angular_threshold'] for node in group)
        if wake[group[0]] or moving:
            timers[group] = 0
            frozen[group] = False
        elif not asleep[group[0]]:
            elapsed = min(timers[group]) + frame['dt']
            timers[group] = min(elapsed, frame['sleep_duration'])
            frozen[group] = elapsed >= frame['sleep_duration']
    return delta, relative, source, wake, timers, frozen, scales


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_independent_graph(dtype, count):
    frame = _frame(dtype, count)
    rng = np.random.default_rng(7623)
    state = frame['state']
    for field in (frame['xquat'], state.xquat):
        field[:] = rng.choice([-0.5, 0.5], field.shape)
    for field in (frame['xpos'], frame['local_anchor'], state.xpos, state.qvel):
        field[:] = rng.integers(-7, 8, field.shape) / 32
    frame['enabled'][:] = rng.random(frame['enabled'].shape) < 0.7
    frame['edges'][:] = rng.integers(0, 9, frame['edges'].shape)
    frame['valid'][:] = rng.random(frame['valid'].shape) < 0.8
    frame['attachments'][..., 1] = rng.integers(0, 9, frame['enabled'].shape)
    state.sleeping[:] = rng.random(state.sleeping.shape) < 0.6
    frame['quiet_time'][~state.sleeping] = rng.choice([0, 0.125, 0.4375], (~state.sleeping).sum())
    frame['angular_threshold'] = 0.265625
    frame['linear_threshold'] = 0.515625
    inputs = [*state, *(value for value in frame.values() if isinstance(value, np.ndarray))]
    saved = [value.copy() for value in inputs]
    result = sleep_kinematic_wake.run(**frame)
    for value, old in zip(inputs, saved, strict=True):
        equal(value, old)
    equal(result.flags, 0)
    equal(result.state.xpos, state.xpos)
    equal(result.state.xquat, state.xquat)
    for field in (result.displacement, result.relative_velocity, result.quiet_time, *result.state[:-1]):
        assert field.dtype == dtype
    for env in range(count):
        delta, relative, source, wake, timers, frozen, _ = _reference(frame, env)
        equal(result.displacement[env], delta)
        equal(result.relative_velocity[env], relative)
        equal(result.source[env], source)
        equal(result.wake[env], wake)
        equal(result.quiet_time[env], timers)
        equal(result.state.sleeping[env], frozen)
        equal(result.first_awake[env], state.sleeping[env] & ~frozen)
        changed = frozen != state.sleeping[env]
        equal(result.state.qvel[env], np.where(changed[:, None], 0, state.qvel[env]))
        equal(result.state.qacc_warmstart[env], np.where((changed | wake)[:, None], 0, state.qacc_warmstart[env]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_general_rotations(dtype):
    frame = _frame(dtype, 129)
    rng = np.random.default_rng(509)
    state = frame['state']
    state.sleeping.fill(False)
    frame['quiet_time'].fill(0)
    frame['dt'] = 0.375
    for quat in (frame['xquat'], state.xquat):
        raw = rng.normal(size=quat.shape)
        quat[:] = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    for field in (frame['xpos'], frame['local_anchor'], state.qvel):
        field[:] = rng.uniform(-0.25, 0.25, field.shape)
    result = sleep_kinematic_wake.run(**frame)
    maximum = 0
    near = 0
    for env in range(129):
        delta, relative, source, wake, timers, frozen, scales = _reference(frame, env)
        equal(result.source[env], source)
        equal(result.wake[env], wake)
        equal(result.quiet_time[env], timers)
        equal(result.state.sleeping[env], frozen)
        speed = np.linalg.norm(relative, axis=-1)
        limit = frame['linear_threshold']
        near += np.count_nonzero(abs(speed - limit) <= 16 * np.finfo(dtype).eps * (limit + 1))
        actual = np.stack((result.displacement[env], result.relative_velocity[env]))
        error = abs(actual - np.stack((delta, relative)))
        bound = 16 * np.finfo(dtype).eps * (scales + 1)
        assert np.all(error <= bound)
        maximum = max(maximum, np.max(error / bound))
    assert near <= result.source.size * 0.01


_BOUND = 16 * np.finfo(np.float32).eps


def _compiled(program, data, folder):
    from neuron_sim.runtime import conv as _conv

    compiler = compiled.fresh()
    compile_bir = compiler._compile_bir_to_neff

    def with_stats(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_bir(graph, replace(options, neuronx_cc_args=args), inputs)

    chunks = []
    for index, inputs in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        with patch.object(compiler, '_compile_bir_to_neff', with_stats):
            neff, outputs = compiler.compile_trn2(program.function, *inputs, artifacts_dir=str(path),
                                                  simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(path)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert stats['instructions']['Vector'] and stats['instructions']['DMA']
        chunks.append(outputs)
    fields = {}
    for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
        target = getattr(data, name)
        raw = np.concatenate(parts)
        assert raw.shape[:2] == (128 * len(chunks), program.G)
        assert raw.dtype == (np.int32 if target.dtype == np.bool_ else target.dtype)
        if target.dtype == np.bool_:
            assert np.isin(raw, [0, 1]).all()
        fields[name] = raw.reshape(-1, *target.shape[1:])[:data.nenv].astype(target.dtype, copy=False)
    return data.replace(**fields)


def _compare(actual, expected, frame):
    from neuron_sim.solver.sleep.sleep_kinematic_wake import kernel as device

    worst = 0.
    for name in device.BINDING.writes:
        got = getattr(actual, name)
        want = getattr(expected.state if name in SleepState._fields else expected, name)
        if name in ('source', 'relative_velocity', 'displacement'):
            got = got[:, :want.shape[1]]
        assert got.dtype == want.dtype and got.shape == want.shape
        if name not in ('displacement', 'relative_velocity', 'quiet_time'):
            np.testing.assert_array_equal(got, want, strict=True, err_msg=name)
            continue
        ratio = abs(got.astype(float) - want) / (_BOUND * (abs(want.astype(float)) + 1))
        assert np.all(ratio <= 1), (name, ratio.max())
        worst = max(worst, ratio.max(initial=0))
        if name != 'quiet_time':
            np.testing.assert_array_equal(got[~frame['enabled']], 0)
    speed = np.hypot.reduce(expected.relative_velocity, axis=-1)
    limit = np.broadcast_to(frame['linear_threshold'], (len(speed),))[:, None]
    near = np.count_nonzero(frame['enabled'] & (abs(speed - limit) <= _BOUND * (abs(limit) + 1)))
    assert near <= .01 * speed.size


def _check(level, folder, frame, model=None):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_kinematic_wake import kernel as device
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.run(**frame)
    current, data = device.bind(**frame)
    if model is None:
        model = current
    assert current == model
    program = device.build(model)
    assert program is device.build(model) and 0 < program.sbuf_peak <= _conv.CAPACITY
    if level == 'level1':
        with _testing.simulator_only():
            actual, info = _conv.run_segment(model, data, device.BINDING.segment)
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('sleep_kinematic_wake', 'kernel')
        assert info['instructions']['DMA'] == ((data.nenv + 127) // 128) * program.instructions['DMA']
    else:
        actual = _compiled(program, data, folder)
    _compare(actual, expected, frame)
    return actual


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('eccentric', 1), ('fixed', 7), ('tail', 129), ('point', 7),
                                        ('random', 129), ('bad_timer', 7), ('empty', 1)])
def test_frame(level, case, count, tmp_path):
    frame = _frame(np.float32, count)
    state = frame['state']
    state.xpos[:] = np.arange(27).reshape(9, 3) / 8
    state.qvel.fill(3)
    state.qacc_warmstart[:] = np.arange(54).reshape(9, 6) + 1
    if case == 'eccentric':
        frame['xquat'][0, 0, 1] = [0, 0, 0, 1]
        frame['local_anchor'][0, 0, 0, 0] = 1
    elif case == 'fixed':
        frame['xquat'][:, 0, 1] = [0, 0, 1, 0]
        frame['local_anchor'][:, 0, 0, 0] = 1
        frame['xpos'][:, 0, 1, 0] = 2
        frame['enabled'][:, 1] = False
        frame['attachments'][:, 1] = [-1, 90]
        frame['local_anchor'][:, 1] = np.nan
        frame['edges'][:, -1] = [90, -1]
    elif case == 'tail':
        frame['dt'] = np.where(np.arange(count) % 2, .25, .125).astype(np.float32)
        frame['linear_threshold'] = np.linspace(.25, .75, count, dtype=np.float32)
        frame['xpos'][:, 0, 1, 2] = .0625
        frame['enabled'][:, 1] = False
        frame['valid'][::3, 1] = False
        frame['linear_threshold'][:2] = [1e-30, 1e24]
        frame['xpos'][:2, 0, 1, 2] = [1e-30, 1e24]
        frame['enabled'][0, 2:] = False
        frame['xpos'][-1, 2, 1, 0] = .5
    elif case == 'point':
        state.sleeping.fill(False)
        state.qvel.fill(0)
        state.qvel[:, 0, 5] = .125
        state.qvel[:, 7, 4] = .375
        state.xquat[:, 0] = [0, 0, 0, 1]
        frame['local_anchor'][:, 0, 1, 0] = 8
        frame['xpos'][:, 0, 1, 1] = -.125
        frame['quiet_time'][:] = .40625
        frame['quiet_time'][:, 2] = .125
    elif case == 'random':
        rng = np.random.default_rng(121)
        for quat in (frame['xquat'], state.xquat):
            raw = rng.normal(size=quat.shape)
            quat[:] = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
        for field in (frame['xpos'], frame['local_anchor'], state.qvel):
            field[:] = rng.uniform(-.25, .25, field.shape)
        for mask in (state.sleeping, frame['enabled'], frame['valid']):
            mask[:] = rng.random(mask.shape) < .65
        frame['edges'][:] = rng.integers(0, 9, frame['edges'].shape)
        frame['attachments'][:] = rng.integers([0, 0], [3, 9], frame['attachments'].shape)
        frame['quiet_time'][:] = rng.uniform(.01, .48, state.sleeping.shape)
        frame['dt'] = np.linspace(.3, .4, count, dtype=np.float32)
    elif case == 'bad_timer':
        state.sleeping[:, :4] = False
        state.qvel[:, :4] = 0
        frame['quiet_time'][::2, 2] = -1
        frame['quiet_time'][:, 0] = .25
    elif case == 'empty':
        for name in ('xpos', 'xquat', 'attachments', 'local_anchor', 'enabled', 'edges', 'valid'):
            frame[name] = frame[name][:, :0]
    actual = _check(level, tmp_path, frame)
    if case == 'eccentric':
        np.testing.assert_array_equal(actual.displacement[0, 0], [-2, 0, 0])
        np.testing.assert_array_equal(actual.first_awake[0], [True] * 4 + [False] * 5)
    elif case == 'tail':
        np.testing.assert_array_equal(actual.wake[-1], [False] * 6 + [True, True, False])


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
def test_rewire(level, tmp_path):
    from neuron_sim.solver.sleep.sleep_kinematic_wake import kernel as device

    frame = _frame(np.float32, 7)
    model, _ = device.bind(**frame)
    program = device.build(model)
    for step in range(3):
        if step == 0:
            frame['xpos'][:, 2, 1, 0] = .25
        elif step == 1:
            frame['xpos'][:, 2, :, 0] = [.25, .5]
            frame['valid'][:, 4] = False
            frame['state'].qvel[:, 6, 2] = .125
            frame['state'].qacc_warmstart[:, 6:8] = 3
        else:
            frame['xpos'][:, 2, 0, 0] = .5
            frame['state'].qvel[:, 6] = 0
            frame['edges'][:, 4] = [7, 4]
            frame['valid'][::2, 4] = True
            frame['attachments'][:, 3] = [1, 8]
            frame['xpos'][:, 1, 1, 1] = .25
        actual = _check(level, tmp_path / str(step), frame, model)
        assert device.build(model) is program
        if step == 1:
            np.testing.assert_array_equal(actual.quiet_time[0, 6:8], [0, .125])
            np.testing.assert_array_equal(actual.qacc_warmstart[0, 7], 3)
        if step == 2:
            np.testing.assert_array_equal(actual.wake[:, 7], np.arange(7) % 2 == 0)
            np.testing.assert_array_equal(actual.quiet_time[1, 6:8], [.125, .25])
        frame['state'] = SleepState(*(getattr(actual, name) for name in SleepState._fields))
        frame['quiet_time'] = actual.quiet_time
