"""Replay logical CG reads before writes against an independent lane ledger."""

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.cg import cg_active_workspace as workspace
from neuron_sim.runtime import loader
from neuron_sim.types import ConstraintType

pytestmark = pytest.mark.simulator

BODY = '''<body><joint type="slide" range="-1 1"/><geom size=".1" contype="0" conaffinity="0"/>
          <body><joint type="hinge" range="-1 1"/><geom size=".1" contype="0" conaffinity="0"/></body></body>'''
PHYSICAL = {'qacc', 'qfrc_constraint', 'efc_force'}
HISTORY = {'gradold', 'Mgradold', 'searchold'}
CACHE = {'Ma', 'grad', 'Jaref'}


def build(budget=3, training=False, body=BODY, solver='CG'):
    xml = f'''<mujoco><compiler angle="radian"/><option solver="{solver}" iterations="{budget}"
              tolerance="{0 if training else 1e-6}" ls_iterations="3"/><worldbody>{body}</worldbody></mujoco>'''
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)
    return workspace.build(model)


def events(nenv, frame, training):
    positions = np.array([[-2, 0], [0, 2], [2, 0], [0, 0], [-2, 2], [0, -2], [0, 0]], np.float32)
    joint = positions[(np.arange(nenv) + frame) % len(positions)]
    rows = np.column_stack((joint[:, 0] < -1, joint[:, 0] > 1, joint[:, 1] < -1, joint[:, 1] > 1))
    entry = rows.any(axis=1)
    if not training:
        entry[6::11] = False
    commit = np.zeros((3, nenv), bool)
    keep = np.zeros_like(commit)
    for env in np.flatnonzero(entry):
        for step in range(3):
            if (env + frame) % 5 == step + 1:
                break
            commit[step, env] = True
            if not training and env % 4 == step + 1:
                break
            keep[step, env] = step < 2
    return rows, entry, commit, keep


def replay(frame, inputs, training, slots):
    rows, entry, commit, keep = inputs
    nenv = len(entry)
    assert len(frame.stages) == (4 if training else 5)
    start, *rounds = frame.stages[:4]
    assert set(start.writes) == PHYSICAL | CACHE | {'history', 'qLDiagInv'}
    assert set(frame.exit) == PHYSICAL
    for env in range(nenv):
        last = 0
        running = bool(entry[env])
        active = set(np.flatnonzero(rows[env]))
        ledger = slots.setdefault(env, {})
        for number, stage in enumerate((start, *rounds)):
            if number:
                assert set(stage.writes) == PHYSICAL | CACHE | HISTORY | {'direction'}
                for port in HISTORY | CACHE | PHYSICAL | {'qLDiagInv'}:
                    read = stage.reads[port]
                    previous = 'history' if number == 1 and port in HISTORY else port
                    for index in range(4 if port in ('Jaref', 'efc_force') else 2):
                        required = port in PHYSICAL or (running and (port != 'Jaref' or index in active))
                        assert read.valid[env, index] == required
                        if required:
                            key, token = ledger[read.slot, index]
                            assert key == previous
                            read.check(env, index, token)
                if commit[number - 1, env]:
                    last = number
            future = keep[number - 1, env] if number else running
            for port, write in stage.writes.items():
                expected = number if port == 'direction' else 0 if port == 'qLDiagInv' else last
                assert write.origin[env] == expected
                for index in range(4 if port in ('Jaref', 'efc_force') else 2):
                    valid = running if port == 'direction' else future
                    if port in PHYSICAL or (port == 'grad' and number == 3 and not training):
                        valid = True
                    if port == 'Jaref' and index not in active:
                        valid = False
                    assert write.valid[env, index] == valid
                    ledger.pop((write.slot, index), None)
                    if valid:
                        clear = (port == 'history' or (port == 'efc_force' and index not in active)
                                 or (port == 'qfrc_constraint' and not active))
                        assert write.zero[env, index] == clear
                        ledger[write.slot, index] = port, write.owner(env, index)
            running = future
        if not training:
            grad = frame.stages[-1].reads['grad']
            grad.check(env, 0, ledger[grad.slot, 0][1])
        for port, output in frame.exit.items():
            assert output.origin[env] == last
            for index in range(4 if port == 'efc_force' else 2):
                output.check(env, index, ledger[output.slot, index][1])


@pytest.mark.parametrize('nenv', [128, 129, 1024])
@pytest.mark.parametrize('training', [False, True])
def test_three_frames(nenv, training):
    plan = build(training=training)
    assert plan.rows == tuple((ConstraintType.LIMIT_JOINT, joint, side) for joint in range(2) for side in range(2))
    slots = {}
    previous = None
    for number in range(3):
        inputs = events(nenv, number, training)
        frame = plan.frame(*inputs)
        replay(frame, inputs, training, slots)
        rows = inputs[0]
        frame.check_forces(rows.astype(np.float32), np.repeat(rows.any(1)[:, None], 2, axis=1).astype(np.float32))
        if previous is not None:
            with pytest.raises(ValueError, match='stale'):
                frame.stages[1].reads['searchold'].check(0, 0, previous)
        previous = frame.stages[1].writes['direction'].owner(0, 0)
        with pytest.raises(IndexError):
            frame.exit['qacc'].owner(nenv, 0)


@pytest.fixture(scope='module')
def plan():
    return build()


def test_repeated_frame_and_slot_reuse(plan):
    inputs = events(7, 0, False)
    first = plan.frame(*inputs)
    second = plan.frame(*inputs)
    old = first.stages[1].writes['direction']
    new = first.stages[3].writes['direction']
    assert old.slot == new.slot
    with pytest.raises(ValueError, match='stale'):
        new.check(0, 0, old.owner(0, 0))
    with pytest.raises(ValueError, match='stale'):
        second.stages[1].writes['direction'].check(0, 0, old.owner(0, 0))
    with pytest.raises(ValueError, match='stale'):
        first.stages[2].reads['searchold'].check(0, 0, old.owner(0, 0))


def test_replace_then_release_entire_batch(plan):
    rows = np.zeros((129, 4), bool)
    entry = np.ones(129, bool)
    stopped = np.zeros((3, 129), bool)
    rows[:, 1] = True
    first = plan.frame(rows, entry, stopped, stopped)
    rows[:, 1] = False
    rows[:, 2] = True
    second = plan.frame(rows, entry, stopped, stopped)
    rows.fill(False)
    entry.fill(False)
    third = plan.frame(rows, entry, stopped, stopped)
    previous = np.zeros((129, 4), np.float32)
    generalized = np.ones((129, 2), np.float32)
    for current, following, index in ((first, second, 1), (second, third, 2)):
        previous.fill(0)
        previous[:, index] = 7
        current.check_forces(previous, generalized)
        with pytest.raises(ValueError, match='efc_force'):
            following.check_forces(previous, generalized)
        with pytest.raises(IndexError):
            following.stages[1].reads['Jaref'].owner(128, index)
    assert third.exit['qfrc_constraint'].zero.all()
    assert all(not stage.writes['direction'].valid.any() for stage in third.stages[1:4])


def test_friction_offsets_and_side_swap():
    plan = build(body=BODY.replace('type="slide"', 'type="slide" frictionloss="1"'))
    assert plan.rows[0] == (ConstraintType.FRICTION_DOF, 0, 0)
    assert plan.rows[3:] == ((ConstraintType.LIMIT_JOINT, 1, 0), (ConstraintType.LIMIT_JOINT, 1, 1))
    stopped = np.zeros((3, 1), bool)
    for side in (0, 1, 0):
        rows = np.zeros((1, 5), bool)
        rows[0, [0, 3 + side]] = True
        frame = plan.frame(rows, [1], stopped, stopped)
        np.testing.assert_array_equal(frame.stages[1].reads['Jaref'].valid, rows)
        np.testing.assert_array_equal(frame.exit['efc_force'].zero, ~rows)


@pytest.mark.parametrize('stage,port,env,index', [(1, 'Jaref', 1, 0), (2, 'grad', 1, 0), (2, 'qLDiagInv', 1, 1),
                                                 (1, 'searchold', 3, 0), (1, 'efc_J', 0, 2), (1, 'Ma', 0, 2),
                                                 (1, 'grad', -1, 0), (1, 'qacc', 0, -1)])
def test_outside_range(plan, stage, port, env, index):
    frame = plan.frame(*events(7, 0, False))
    with pytest.raises(IndexError):
        frame.stages[stage].reads[port].owner(env, index)


@pytest.mark.parametrize('field,env,index', [('row', 3, 1), ('row', 0, 3), ('dof', 3, 0)])
def test_force_poison(plan, field, env, index):
    frame = plan.frame(*events(7, 0, False))
    row = np.zeros((7, 4), np.float32)
    dof = np.zeros((7, 2), np.float32)
    (row if field == 'row' else dof)[env, index] = 123
    with pytest.raises(ValueError, match='cleared force'):
        frame.check_forces(row, dof)


@pytest.mark.parametrize('body,nv', [(BODY.replace('range="-1 1"', ''), 2), ('', 0)])
def test_no_capacity(body, nv):
    plan = build(body=body)
    empty = np.empty((0, 129), bool)
    frame = plan.frame(np.empty((129, 0), bool), np.zeros(129, bool), empty, empty)
    assert len(frame.stages) == 1 and not plan.rows
    assert set(frame.exit) == ({'qacc', 'qfrc_constraint'} if nv else set())
    frame.check_forces(np.zeros((129, 0)), np.zeros((129, nv)))
    if nv:
        with pytest.raises(ValueError, match='qfrc_constraint'):
            frame.check_forces(np.zeros((129, 0)), np.ones((129, nv)))


@pytest.mark.parametrize('training', [True, False])
def test_zero_budget(training):
    plan = build(0, training)
    rows, entry, commit, keep = events(7, 0, training)
    frame = plan.frame(rows, entry, commit[:0], keep[:0])
    assert len(frame.stages) == (1 if training else 2)
    assert not frame.stages[0].writes['history'].valid.any()
    assert set(frame.exit) == PHYSICAL
    assert not frame.exit['qacc'].origin.any()
    np.testing.assert_array_equal(frame.exit['efc_force'].zero, ~rows)


@pytest.mark.parametrize('mask,index,value', [(1, 3, 1), (2, (1, 1), 1), (3, (2, 0), 1), (3, (0, 1), 1),
                                             (0, (0, 0), 2)])
def test_illegal_trace(plan, mask, index, value):
    inputs = [array.astype(np.int32) for array in events(7, 0, False)]
    inputs[mask][index] = value
    with pytest.raises(ValueError):
        plan.frame(*inputs)


def test_non_cg():
    with pytest.raises(NotImplementedError, match='CG'):
        build(solver='Newton')
