"""Independent component traversal, direct mixed sweeps and hand-solved replays.

Identical runtime frames on NKI and the scheduled trn2 program.
"""

import inspect
from contextlib import nullcontext

import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_wake_solve import static as ports
from neuron_sim.constraint.maximal.maximal_mixed_joint_step import reference as mixed
from neuron_sim.constraint.maximal.maximal_wake_solve import reference as solve
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from neuron_sim.constraint.maximal.maximal_wake_solve import reference as numpy_ref
from tests.constraint.maximal.test_maximal_mixed_joint_step import compiled as compiled

Joint = mixed.Joint
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected):
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1)


def scene(dtype, joints, count=1, bodies=4):
    shape = (count, bodies)
    xyz = np.zeros((*shape, 3), dtype)
    quat = np.zeros((*shape, 4), dtype)
    quat[..., 0] = 1
    speed = np.zeros((*shape, 6), dtype)
    state = SleepState(xyz, quat, speed, np.full_like(speed, 7), np.zeros(shape, bool))
    return dict(state=state, quiet_time=np.zeros(shape, dtype), prev_xpos=xyz.copy(), prev_xquat=quat.copy(),
                mass=np.ones(shape, dtype), inertia=np.eye(3, dtype=dtype), force=xyz.copy(), torque=xyz.copy(),
                gravity=(0, 0, 0), dt=0.125, joints=joints, joint_id=np.arange(len(joints)) + 20,
                beta=0, iterations=1, linear_threshold=0.25, angular_threshold=0.25, sleep_duration=2,
                fixed=np.zeros(shape, bool), kinematic=np.zeros(shape, bool))


def test_binding():
    assert solve.BINDING is ports.BINDING
    assert ports.STAGES == ()
    assert ports.BINDING.segment == 'maximal_wake_solve'
    assert ports.BINDING.reads == tuple(inspect.signature(solve.run).parameters)
    assert ports.BINDING.writes == solve.WakeSolveResult._fields


def traverse(joints, moving, asleep, dynamic):
    source = np.zeros((len(moving), len(joints)), bool)
    wake = np.zeros_like(dynamic)
    active = np.zeros_like(source)
    for env, shifted in enumerate(moving):
        graph = {body: set() for body in np.flatnonzero(dynamic[env])}
        direct = set()
        connected = []
        for index, joint in enumerate(joints):
            if not np.broadcast_to(joint.valid, moving.shape)[env]:
                continue
            connected.append(index)
            left, right = joint.body_id
            if left in graph and right in graph:
                graph[left].add(right)
                graph[right].add(left)
            elif 0 in joint.body_id and shifted:
                source[env, index] = True
                direct.add(left + right)
        remaining = set(graph)
        while remaining:
            pending = [remaining.pop()]
            group = set()
            while pending:
                body = pending.pop()
                group.add(body)
                pending.extend(graph[body] & remaining)
                remaining -= graph[body]
            if group & direct or len({asleep[env, body] for body in group}) > 1:
                wake[env, list(group)] = True
        for index in connected:
            active[env, index] = any(body in graph and (wake[env, body] or not asleep[env, body])
                                     for body in joints[index].body_id)
    return source, wake, active


@pytest.mark.parametrize('case', ['still', 'chain', 'loop', 'cut', 'detached', 'merge', 'batch'])
def test_graph_and_first_solve(dtype, case):
    count = 129 if case == 'batch' else 1
    rows = np.arange(count)
    moving = rows % 3 != 0 if count > 1 else np.array([case != 'still'])
    bridge = rows % 4 != 1 if count > 1 else case != 'cut'
    loop = rows % 5 == 2 if count > 1 else case == 'loop'
    joints = [Joint('ball', (1, 0), valid=case != 'detached'),
              Joint('hinge', (1, 2), target_speed=1, max_force=2),
              Joint('slider', (2, 3), valid=bridge, target_speed=-1, max_force=3, limits=(0.1, 1)),
              Joint('ball', (3, 4)), Joint('hinge', (4, 1), valid=loop),
              Joint('ball', (5, 6)), Joint('ball', (4, 7)), Joint('ball', (7, 5)),
              Joint('ball', (0, 5), valid=False)]
    args = scene(dtype, joints, count, 8)
    state = args['state']
    args['kinematic'][:, 0] = True
    args['fixed'][:, 7] = True
    dynamic = ~(args['fixed'] | args['kinematic'])
    state.sleeping[:] = dynamic
    if case == 'merge':
        state.sleeping[:, 4] = False
        moving[:] = False
    state.xpos[:, 0, 0] = moving * 0.125
    state.qvel[:, 0, 0] = moving
    state.qvel[state.sleeping] = 3
    args['quiet_time'][state.sleeping] = 2
    args.update(beta=0.125, iterations=3, gravity=(0, -1, 0))
    args['force'][:, :, 1] = rows[:, None] / 128
    args['torque'][:, :, 2] = 0.25
    source, wake, active = traverse(joints, moving, state.sleeping, dynamic)
    frozen = state.sleeping & ~wake
    speed = state.qvel.copy()
    speed[state.sleeping & wake] = 0
    selected = [joint._replace(valid=active[:, index]) for index, joint in enumerate(joints)]
    expected = mixed.run(state.xpos, state.xquat, speed[..., :3], speed[..., 3:], args['mass'], args['inertia'],
                         args['force'], args['torque'], args['gravity'], args['dt'], selected, args['beta'],
                         args['iterations'], args['fixed'] | frozen, args['kinematic'])
    result = solve.run(**args)
    equal(result.source, source)
    equal(result.wake, wake)
    equal(result.first_awake, wake & state.sleeping)
    equal(result.active, active)
    equal(result.state.sleeping, frozen)
    equal(result.no_response, expected.no_response[:, -1])
    equal(result.history.valid, ~result.no_response)
    equal(result.impulse[~active], 0)
    equal(result.impulse[..., 5:7], expected.limit_impulse[:, -1])
    equal(result.impulse[..., 7], expected.motor_impulse[:, -1])
    equal(result.state.qvel[..., :3], expected.velocity)
    equal(result.state.qvel[..., 3:], expected.omega)
    equal(result.state.xpos, expected.xpos)
    equal(result.state.xquat, expected.xquat)
    equal(result.state.qacc_warmstart[result.first_awake], 0)
    equal(result.flags, 0)
    for old, new in zip(state, result.state, strict=True):
        assert new.dtype == old.dtype
        assert new[frozen | ~dynamic].tobytes() == old[frozen | ~dynamic].tobytes()
    assert result.impulse.dtype == dtype
    if case == 'chain':
        assert result.state.qvel[0, 3, 0] > 0
        assert result.impulse[0, 3, 0] > 0


def test_rotating_support_does_not_bridge(dtype):
    args = scene(dtype, [Joint('ball', (0, 1), ((1, 0, 0), (0, 0, 0))), Joint('ball', (2, 0))])
    args['kinematic'][:, 0] = True
    state = args['state']
    state.sleeping[:, 1:] = True
    state.xquat[:, 0] = [0, 0, 0, 1]
    state.qvel[:, 0, 5] = 2
    result = solve.run(**args)
    equal(result.source, [[True, False]])
    equal(result.wake, [[False, True, False, False]])
    equal(result.active, [[True, False]])
    check(result.impulse[0, 0, :3], [0, -2, 0])
    check(result.state.xpos[0, 1], [0, -0.25, 0])


@pytest.mark.parametrize('kind', ['ball', 'hinge', 'slider'])
def test_reorder_replays_before_first_sweep(dtype, kind):
    args = scene(dtype, [Joint(kind, (0, 1)), Joint(kind, (1, 2))])
    state = args['state']
    state.qvel[:, 0, 0] = 4
    old = solve.run(**args)
    check(old.state.qvel[0, :, 0], [2, 1, 1, 0])
    state.qvel[:] = 0
    args.update(joints=args['joints'][::-1], joint_id=[21, 20], history=old.history)
    result = solve.run(**args)
    equal(result.history_slot, [[1, 0]])
    equal(result.seed, old.impulse[:, ::-1])
    check(result.state.qvel[0, :, 0], [-0.5, -0.5, 1, 0])
    check(result.state.xpos[0, :, 0], [-0.0625, -0.0625, 0.125, 0])
    check(np.linalg.norm(result.impulse[0], axis=-1), [1, 0.5])


def test_break_reconnect_and_wake(dtype):
    joints = [Joint('ball', (0, 1)), Joint('ball', (1, 2))]
    args = scene(dtype, joints, 3)
    args['kinematic'][:, 0] = True
    state = args['state']
    state.xpos[:, 0, 0] = 0.125
    state.qvel[:, 0, 0] = 1
    old = solve.run(**args)
    state.sleeping[0, 1:] = True
    args.update(history=old.history, joints=[joints[0], joints[1]._replace(valid=[True, False, True])])
    step = solve.run(**args)
    equal(step.history_slot, [[-1, -1], [0, -1], [0, 1]])
    equal(step.seed[0], 0)
    equal(step.seed[2], old.impulse[2])
    equal(step.first_awake[0], [False, True, True, False])
    args.update(state=step.state, quiet_time=step.quiet_time, history=step.history, joints=joints)
    again = solve.run(**args)
    equal(again.history_slot, [[0, 1], [0, -1], [0, 1]])
    equal(again.seed[1, 1], 0)
    equal(again.first_awake, False)


@pytest.mark.parametrize('change', ['id', 'family', 'ends', 'reverse', 'singular'])
def test_changed_identity_or_response(dtype, change):
    joint = Joint('hinge', (0, 1))
    args = scene(dtype, [joint])
    args['state'].qvel[0, 0, 0] = 1
    args['history'] = solve.run(**args).history
    if change == 'id':
        args['joint_id'] = [99]
    elif change == 'family':
        args['joints'] = [joint._replace(kind='slider')]
    elif change == 'singular':
        args['state'].xquat[0, 1] = [0, 1, 0, 0]
    else:
        args['joints'] = [joint._replace(body_id=(1, 0) if change == 'reverse' else (0, 2))]
    result = solve.run(**args)
    equal(result.history_slot, -1)
    equal(result.seed, 0)
    equal(result.no_response, change == 'singular')
    if change == 'singular':
        equal(result.impulse, 0)
        equal(result.state.qvel, args['state'].qvel)


@pytest.mark.parametrize('kind,component', [('hinge', 5), ('slider', 2)])
def test_axial_history_and_budget(dtype, kind, component):
    joint = Joint(kind, (0, 1), limits=(0.125, 2), target_speed=2, max_force=4)
    args = scene(dtype, [joint])
    args['fixed'][:, 0] = True
    args['state'].qvel[:, 1, component] = -1
    old = solve.run(**args)
    check(old.impulse[0, 0, 5:], [1, 0, 0.5])
    args.update(history=old.history, joints=[joint._replace(max_force=2)])
    result = solve.run(**args)
    check(result.seed[0, 0, 5:], [1, 0, 0.25])
    check(result.impulse[0, 0, 5:], [0.75, 0, 0.25])
    check(result.state.qvel[0, 1, component], 0)
    args['joints'] = [joint._replace(limits=(-2, -0.125))]
    equal(solve.run(**args).seed, 0)


def test_sleep_and_resume(dtype):
    args = scene(dtype, [Joint('ball', (0, 1))])
    args['kinematic'][:, 0] = True
    args['sleep_duration'] = 0.25
    for frame in range(2):
        result = solve.run(**args)
        equal(result.state.sleeping[:, 1:], frame == 1)
        equal(result.active, frame == 0)
        equal(result.quiet_time[:, 1:], (frame + 1) * 0.125)
        args.update(state=result.state, quiet_time=result.quiet_time, history=result.history)
    args['state'].xpos[0, 0, 0] = 0.125
    args['state'].qvel[0, 0, 0] = 1
    result = solve.run(**args)
    equal(result.first_awake, [[False, True, False, False]])
    equal(result.seed, 0)
    check(result.state.xpos[0, 1, 0], 0.125)


def test_replay_at_rotated_arm(dtype):
    joints = [Joint('ball', (1, 2)), Joint('ball', (0, 1), ((0, 0, 0), (0, 1, 0)))]
    args = scene(dtype, joints)
    args['fixed'][:, 0] = True
    args['state'].xquat[0, 1] = [0, 0, 0, 1]
    previous = np.zeros((1, 1, 8), dtype)
    previous[0, 0, 0] = 2
    args['history'] = solve.History(np.array([[[21, 0, 0, 1]]]), np.ones((1, 1), bool), previous)
    result = solve.run(**args)
    check(result.state.qvel[0, :, 0], [0, -0.5, 1, 0])
    check(result.state.qvel[0, :, 5], [0, 0.5, 0, 0])
    check(result.impulse[0, :, 0], [1, 0.5])
    equal(previous[0, 0, 0], 2)


@pytest.mark.parametrize('kind,tag,row,value', [('hinge', 1, 3, -2), ('slider', 2, 2, 2)])
def test_angular_replay(dtype, kind, tag, row, value):
    args = scene(dtype, [Joint('hinge', (1, 2)), Joint(kind, (0, 1))])
    args['fixed'][:, 0] = True
    previous = np.zeros((1, 1, 8), dtype)
    previous[0, 0, row] = value
    args['history'] = solve.History(np.array([[[21, tag, 0, 1]]]), np.ones((1, 1), bool), previous)
    result = solve.run(**args)
    check(result.state.qvel[0, :, 3], [0, 0, 1, 0])
    check(result.impulse[0, :, 3 if kind == 'hinge' else 2], [-1, -1] if kind == 'hinge' else [0, 1])


def test_parallel_joint_ids_per_environment(dtype):
    args = scene(dtype, [Joint('ball', (0, 1)), Joint('ball', (0, 1))], 7)
    args['state'].qvel[:, 0, 0] = np.arange(1, 8) * 2
    old = solve.run(**args)
    ids = np.tile([20, 21], (7, 1))
    ids[::2] = [21, 20]
    args.update(joint_id=ids, history=old.history)
    result = solve.run(**args)
    equal(result.history_slot, ids - 20)
    check(result.seed[..., 0], np.where(ids == 20, np.arange(1, 8)[:, None], 0))
    ids[0] = [20, 20]
    with pytest.raises(ValueError, match='duplicate'):
        solve.run(**args)


def test_empty_topology(dtype):
    args = scene(dtype, [])
    args['state'].sleeping[:, 1:] = True
    args['gravity'] = (0, 0, -8)
    result = solve.run(**args)
    assert result.impulse.shape == (1, 0, 8)
    check(result.state.xpos[0, :, 2], [-0.125, 0, 0, 0])
    equal(result.wake, False)


CASES = ('chain', 'still', 'loop', 'reconnect', 'reorder', 'merge', 'batch', 'rotating', 'history', 'reject',
         'freeze', 'parallel')


def _frame(case):
    count = 129 if case == 'batch' else 1 if case in ('chain', 'still') else 7
    env = np.arange(count)
    bridge = env % 3 != 1 if case == 'batch' else case != 'reconnect'
    loop = env % 4 == 2 if case == 'batch' else case == 'loop'
    joints = [Joint('ball', (1, 0)),
              Joint('hinge', (1, 2), target_speed=.4, max_force=1.5),
              Joint('slider', (2, 3), valid=bridge, target_speed=-.5, max_force=2., limits=(.1, 1.)),
              Joint('ball', (3, 1), valid=loop), Joint('ball', (4, 5))]
    data = scene(np.float32, joints, count, 7)
    data['joint_id'] = 2**40 + env[:, None] * 8 + np.arange(5)
    data['kinematic'][:, 0] = True
    data['fixed'][:, 6] = True
    state = data['state']
    state.sleeping[:, 1:6] = True
    state.qvel[:, 0, :3] = (.75, .125, 0.)
    state.qvel[:, 1:6] = 3.
    state.qvel[:, 6] = -.25
    state.xpos[:, 4:, 2] = 2.
    data['force'][:, :, 1] = .5
    data['torque'][:, :, 2] = -.25
    data['gravity'] = (0., 0., -1.)
    data['beta'] = .05
    data['quiet_time'][:] = .5
    if case == 'batch':
        state.xpos[env % 5 != 0, 0, 0] = .125
        state.qvel[:, 0, 0] += env / 256
    elif case == 'merge':
        state.sleeping[:, 3] = False
    elif case == 'rotating':
        state.xquat[:, 0] = (0., 0., 0., 1.)
        joints[0] = joints[0]._replace(local_anchor=((0., .2, 0.), (.25, 0., 0.)))
    elif case == 'freeze':
        state.sleeping[:, 1:4] = False
        state.qvel[:, 1:4] = .01
        data['quiet_time'][:, 1:4] = 1.95
    elif case != 'still':
        state.xpos[:, 0, 0] = .125
    if case == 'parallel':
        joints[3] = Joint('ball', (1, 0))
    if case in ('loop', 'chain'):
        data['iterations'] = 2
    if case in ('history', 'reject'):
        state.sleeping[:, 1:4] = False
        state.qvel[:, 1:4] = 0.
        if case == 'reject':
            joints[1] = joints[1]._replace(local_axis=((0, 0, 1), (0, 0, -1)))
        keys = np.empty((count, 5, 4), np.int64)
        keys[..., 0] = data['joint_id']
        keys[..., 1] = (0, 1, 2, 0, 0)
        keys[..., 2:] = [joint.body_id for joint in joints]
        keys[1, 1, 0] += 1
        keys[2, 1, 0] += 2**32
        keys[3, 1, 2:] = (2, 1)
        keys[4, 1, 1] = 2
        keys[5, 3] = keys[5, 1]
        valid = np.ones((count, 5), bool)
        valid[6, 1] = False
        impulses = np.full((count, 5, 8), .125, np.float32)
        impulses[..., 7] = -.75
        data['history'] = numpy_ref.History(keys, valid, impulses)
    return data


def _compare(actual, expected, prefix=''):
    assert actual._fields == expected._fields
    peak = 0.
    for name, value in actual._asdict().items():
        field = prefix + name
        ref = getattr(expected, name)
        if isinstance(value, tuple):
            peak = max(peak, _compare(value, ref, field + '.'))
            continue
        assert value.dtype == ref.dtype and value.shape == ref.shape, field
        if value.dtype != np.float32 or name in ('seed', 'qacc_warmstart'):
            np.testing.assert_array_equal(value, ref, strict=True, err_msg=field)
            continue
        assert np.isfinite(value).all() and np.isfinite(ref).all(), field
        target = ref.astype(float)
        ratio = abs(value - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
        worst = ratio.max(initial=0.)
        assert worst <= 1., (field, worst, np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, worst)
    return peak


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_frame(level, case, compiled):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.maximal.maximal_wake_solve import kernel as device

    data = _frame(case)
    trace = []

    def launch(leaf, *args):
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        trace.append(leaf.segment)
        outputs = (leaf.simulate_batch(*args) if level == 'nki'
                   else compiled((leaf.segment, leaf.shapes), leaf, args))
        for name, value in zip(leaf.writes, outputs, strict=True):
            if name in ('source', 'wake', 'first_awake', 'sleeping', 'active', 'no_response', 'responded'):
                assert np.isin(value, [0, 1]).all(), name
        return outputs

    def step():
        expected = numpy_ref.run(**data)
        trace.clear()
        with _testing.simulator_only() if level == 'nki' else nullcontext():
            result = device.run(**data, launch=launch)
        batches = (len(data['state'].xpos) + 127) // 128
        turns = data['iterations'] + int('history' in data)
        names = ['maximal_wake_solve_prepare', 'sleep_kinematic_wake', 'maximal_wake_solve_claim',
                 'maximal_free_motion']
        names += ['maximal_wake_solve_' + joint.kind for joint in data['joints']] * turns
        names.append('maximal_mixed_joint_pose')
        assert trace == [name for name in names for _ in range(batches)]
        _compare(result, expected)
        frozen = (expected.state.sleeping & data['state'].sleeping) | data['fixed'] | data['kinematic']
        for before, after in zip(data['state'], result.state, strict=True):
            assert after[frozen].tobytes() == before[frozen].tobytes()
        assert not result.impulse[expected.no_response].any()
        return result

    first = step()
    if case == 'chain':
        assert first.first_awake[:, 1:4].all() and first.active[:, :3].all()
        assert first.impulse[0, 2].any() and first.state.sleeping[:, 4:6].all()
    elif case == 'still':
        assert not first.wake.any() and not first.active.any()
    elif case == 'freeze':
        assert first.state.sleeping[:, 1:4].all() and not first.active.any()
        assert not first.state.qvel[:, 1:4].any()
    elif case == 'history':
        np.testing.assert_array_equal(first.history_slot[:, 1], [1, -1, -1, -1, -1, -1, -1])
        assert not first.seed[:, 2, 7].any()
    elif case == 'reject':
        assert first.active[:, 1].all() and first.no_response[:, 1].all()
    elif case in ('reconnect', 'reorder', 'parallel'):
        data.update(state=first.state, quiet_time=first.quiet_time, history=first.history,
                    prev_xpos=data['state'].xpos, prev_xquat=data['state'].xquat)
        if case == 'reconnect':
            assert first.state.sleeping[:, 3].all()
            data['joints'][2] = data['joints'][2]._replace(valid=True)
            second = step()
            assert second.first_awake[:, 3].all() and second.active[:, 2].all()
            assert (second.history_slot[:, 2] == -1).all()
        elif case == 'parallel':
            ids = data['joint_id']
            ids[1::2, 0], ids[1::2, 3] = ids[1::2, 3].copy(), ids[1::2, 0].copy()
            second = step()
            np.testing.assert_array_equal(second.history_slot[:, 0], [0, 3, 0, 3, 0, 3, 0])
        else:
            order = [2, 0, 1, 4, 3]
            data['joints'] = [data['joints'][index] for index in order]
            data['joint_id'] = data['joint_id'][:, order]
            second = step()
            assert (second.history_slot[:, :3] == order[:3]).all()
            assert second.seed[:, :3].any()
