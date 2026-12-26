"""Separate drum travel, support motion and rigid-anchor power across reversals."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cable.core import cable_step_state as schema
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as cable_rigid_exchange
from neuron_sim.cable.supports.cable_winch import reference as cable_winch
from tests.support.cases.cable_endpoint_work import cable_work, dot, rigid_work

GRID = schema.Dimensions(1, 3)
DT = .5
ENDS = [0, 2]
COMMAND = (.125, .875, .125, -.875, -.25, .125, -.25)
MOTION = (1, -1, -1, 1, 1, -1, 1)
TURN = (0, 1, 2, 3, 2, 1, 0)


def check(name, actual, expected):
    assert actual.shape == expected.shape, name
    reference = expected.astype(float)
    ratio = abs(actual - reference) / (16 * np.finfo(actual.dtype).eps * (1 + abs(reference)))
    assert ratio.max() <= 1, (name, ratio.max())


def initial(count, dtype):
    state = batch.empty(count, 1, 3, dtype)
    state.cable_id[:, 0] = 19 + np.arange(count)
    state.node_id[:] = [73, 11, 29]
    state.fixed[:] = [True, False, True]
    state.position[:, 0, :, 0] = [0, 1.046875, 2]
    state.position[:, 0, :, 1] = np.arange(count)[:, None] / 256
    state.arc[:] = [3, 4, 5]
    state.mass[:] = state.reference_length[:] = 1
    return schema.pack(GRID, state, length=np.full_like(state.mass, [.875, .84375]))


def advance(old, mode, frame):
    state = batch.State(**schema.unpack(GRID, old))
    speed = state.velocity[:, 0, :, 0]
    amplitude = .0625 + np.arange(len(speed)) / 16384
    if mode in ('motion', 'mixed'):
        speed[:, 2] = MOTION[frame] * amplitude
    if mode == 'motion':
        speed[:, 0] = -speed[:, 2] / 2
    state.position[:, 0, ENDS, 0] += DT * speed[:, ENDS]
    command = COMMAND[frame] if mode in ('feed', 'mixed') else 0
    length = old['length'][:, 0]
    step = cable_winch.run(state.position[:, 0], state.velocity[:, 0], [0, 1, 0], [[0, 1], [1, 2]],
                           length, command, .75, 1.25, 0, DT, 1)
    travel = np.clip(length + DT * command, .75, 1.25) - length
    state.arc[:, 0, ENDS] += travel * [-1, 1]
    state.mass[:, 0] = state.reference_length[:, 0] = np.diff(state.arc[:, 0])
    state.position[:, 0] = step.position
    speed[:, 1] = step.velocity[:, 1, 0]
    return schema.pack(GRID, state, length=step.length[:, None], moving=(speed[:, None, ENDS] != 0),
                       actual_change=step.actual_change[:, None], tension=step.tension[:, None],
                       reaction=step.reaction[:, None], work=step.work[:, None])


def connections(state, mode, frame, ledger):
    count = len(state['arc'])
    dtype = state['arc'].dtype

    def repeated(values, kind=dtype):
        return np.repeat(np.asarray(values, kind)[None], count, axis=0)

    order = [1, 0] if frame % 2 else [0, 1]
    arm = repeated([[0, -.375, .125], [0, .5, -.25]])
    centers = repeated([[2.75, 0, 0], [-.75, 0, 0]]) - arm[:, ::-1]
    centers[..., 1] += np.arange(count)[:, None] / 256
    linear = np.zeros_like(centers)
    if mode == 'mixed':
        linear[..., 0] = [.015625, -.0078125]
    centers += DT * frame * linear
    scale = repeated([.25, .25]) if mode in ('spin', 'mixed') else repeated([0, 0])
    angle = scale * TURN[frame]
    omega = np.zeros_like(centers)
    omega[..., 2] = scale * (TURN[frame] - TURN[frame - 1]) / DT
    quat = repeated([[1, 0, 0, 0]] * 2)
    quat[..., 0], quat[..., 3] = np.cos(angle / 2), np.sin(angle / 2)
    inputs = {name: state[name] for name in ('cable_id', 'reverse', 'node_id', 'arc', 'position', 'velocity')}
    return dict(inputs, connection_id=repeated([53, 47], int)[:, order], target_cable=state['cable_id'].repeat(2, 1),
                target_node=repeated([73, 29], int)[:, order], coordinate=repeated([0, 0]),
                body_id=repeated([1, 0], int)[:, order], anchor=arm[:, order], rest_length=repeated([.56, .56]),
                stiffness=repeated([2, 3])[:, order], damping=repeated([.0625, .0625]), xpos=centers,
                xquat=quat, body_velocity=linear, omega=omega, dt=DT, frame=repeated(frame, int),
                arc_frame=repeated(frame, int), **ledger)


def trajectory(count, dtype, mode):
    old = initial(count, dtype)
    ledger = dict(committed=np.full(count, -1), history_id=np.full((count, 2), -1),
                  history_impulse=np.zeros((count, 2, 3), dtype))
    for frame in range(len(COMMAND)):
        state = advance(old, mode, frame)
        args = connections(state, mode, frame, ledger)
        load = cable_rigid_exchange.run(**args)
        yield old, state, args, load
        ledger = {name: getattr(load, name) for name in ledger}
        old = state


def verify_cable(old, state):
    ref = cable_work(old, state, DT)
    equal(state['endpoint_id'][:, 0], np.tile([73, 29], (len(state['arc']), 1)))
    equal(state['endpoint_fixed'], True)
    equal(state['moving'][:, 0], ref['speed'] != 0)
    equal(state['tension'][:, 0] > 0, ref['tension'] > 0)
    reaction = state['reaction'][:, 0, ENDS, 0]
    work = reaction * state['velocity'][:, 0, ENDS, 0] * DT
    check('support_work', work, ref['support_work'])
    equal(work[~state['moving'][:, 0]], 0)
    equal(state['velocity'][:, 0, ENDS, 0], ref['speed'])
    check('material_work', state['work'][:, 0], ref['material_work'])
    equal(state['work'][:, 0][ref['tension'] * ref['actual_change'] == 0], 0)
    for name in ('length', 'actual_change', 'tension'):
        check(name, state[name][:, 0], ref[name])
    check('reaction', reaction, ref['reaction'])
    check('middle', state['position'][:, 0, 1, 0], ref['middle'])
    check('middle_speed', state['velocity'][:, 0, 1, 0], ref['middle_speed'])


def verify_links(old, state, args, load):
    ref = rigid_work(old, state, args)
    left = args['target_node'] == 73
    equal(args['target_node'], np.where(left, 73, 29))
    equal(args['connection_id'], np.where(left, 53, 47))
    equal(args['body_id'], left.astype(int))
    equal(args['target_cable'], state['cable_id'].repeat(2, axis=1))
    equal(load.active, True)
    equal(load.cable_slot, 0)
    equal(load.left, ref['slots'])
    equal(load.right, ref['slots'])
    equal(load.history_id, args['connection_id'])
    equal(load.committed, args['frame'])
    equal(load.tension > 0, ref['tension'] > 0)
    for name in ('material', 'point', 'point_velocity'):
        equal(getattr(load, name), ref[name])
    for name in ('anchor_position', 'anchor_velocity', 'tension', 'point_force', 'body_force', 'body_torque'):
        check(name, getattr(load, name), ref[name])
    rows = np.arange(len(load.active))[:, None]
    check('node_force', load.node_force[rows, 0, ref['slots']], ref['point_force'])
    equal(load.node_force[:, 0, 1], 0)
    equal(load.point_force[ref['tension'] == 0], 0)
    check('body_impulse', load.body_impulse, DT * ref['body_force'])
    check('angular_impulse', load.angular_impulse, DT * ref['body_torque'])
    point = dot(load.point_force, load.point_velocity)
    rigid = dot(load.body_force, args['body_velocity']) + dot(load.body_torque, args['omega'])
    rigid = rigid[rows, args['body_id']]
    check('point_power', point, ref['point_power'])
    check('rigid_power', rigid, ref['rigid_power'])
    check('link_power', point + rigid, ref['link_power'])
    return ref['point_force']


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 129])
@pytest.mark.parametrize('mode', ['feed', 'motion', 'spin', 'mixed'])
def test_work(count, dtype, mode):
    history = np.zeros((count, 2, 3))
    for frame, (old, state, args, load) in enumerate(trajectory(count, dtype, mode)):
        assert state['tension'].dtype == load.tension.dtype == dtype
        verify_cable(old, state)
        force = verify_links(old, state, args, load)
        history = history[:, ::-1] + DT * force
        check('history_impulse', load.history_impulse, history)
        if mode in ('feed', 'mixed'):
            equal(state['tension'][:, 0, 0] > 0, frame != 1 and (frame != 2 or mode == 'mixed'))
            equal(state['tension'][:, 0, 1] > 0, frame not in (1, 2))
            if frame == 2:
                equal(state['actual_change'], 0)
            if frame in (4, 5, 6):
                equal(np.sign(state['work']), -np.sign(COMMAND[frame]))
        else:
            equal(state['actual_change'], 0)
            assert np.all(state['tension'] > 0)
        if mode in ('spin', 'mixed'):
            equal(load.tension[args['target_node'] == 73] > 0, frame != 3)
            if mode == 'spin' or frame != 2:
                equal(load.tension[args['target_node'] == 29] > 0, frame not in (2, 3, 4))
            elif count == 129:
                right = load.tension[args['target_node'] == 29]
                assert right.min() == 0 < right.max()
        else:
            assert np.all(load.tension > 0)
        if mode == 'spin' and frame == 1:
            assert np.all(dot(load.body_torque, args['omega']) != 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('fault', ['fixed', 'material_speed', 'stale', 'torque'])
def test_reject_fault(dtype, fault):
    old, state, args, load = list(trajectory(1, dtype, 'mixed'))[5]
    verify_cable(old, state)
    verify_links(old, state, args, load)
    if fault == 'torque':
        bad = load._replace(body_torque=load.body_torque[:, ::-1])
        with pytest.raises(AssertionError, match='body_torque'):
            verify_links(old, state, args, bad)
    elif fault == 'stale':
        state['tension'][:] = old['tension']
        state['work'][:] = -old['tension'] * state['actual_change']
        with pytest.raises(AssertionError, match='material_work'):
            verify_cable(old, state)
    else:
        side = int(fault == 'material_speed')
        state['velocity'][:, 0, ENDS[side], 0] = state['actual_change'][:, 0, side] / DT
        with pytest.raises(AssertionError, match='support_work'):
            verify_cable(old, state)
