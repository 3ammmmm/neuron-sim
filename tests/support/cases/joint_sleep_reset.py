"""Indexed reset, two switchable fixed pairs and one sleep commit per tick."""

from copy import deepcopy
from typing import NamedTuple

import mujoco
import numpy as np

from neuron_sim.runtime import layout, loader
from neuron_sim.constraint.maximal.maxcoord_latch import reference as maxcoord_latch
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from neuron_sim.io.reset.indexed_reset_step.reference import indexed_reset_step
from neuron_sim.types import make_data_class
from tests.solver.sleep.test_sleep_step import batch

XML = '<mujoco><worldbody>' + 4 * '<body><freejoint/><geom size=".1"/></body>' + '</worldbody></mujoco>'
HISTORY = ('locked', 'ref_pos', 'ref_quat', 'quiet_time', 'sleeping')
History = make_data_class((*layout.table(None), *HISTORY))


class Operation(NamedTuple):
    step: int
    env_ids: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    lock: np.ndarray
    force: np.ndarray


class Frame(NamedTuple):
    operation: Operation
    transaction: dict
    expected: dict


def _poses(rng, rows, dtype, reset=False):
    pose = np.zeros((len(rows), 4, 7), dtype)
    pose[..., 0] = np.arange(4) * (0.5 if reset else 0.25)
    pose[..., 1] = rows[:, None] / 16
    pose[..., 2] = -1 if reset else 1
    quat = rng.standard_normal((len(rows), 4, 4))
    pose[..., 3:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    return pose


def initialize(nenv, seed=2980, dtype=np.float32):
    """Return the sleep model and initial body state. Both latches start open."""
    model, data = batch(dtype, nenv, nbody=4, nedge=2)
    rows = np.arange(nenv)
    pose = _poses(np.random.default_rng(seed), rows, dtype)
    data.xpos[:] = pose[..., :3]
    data.xquat[:] = pose[..., 3:]
    data.edges[:] = [(0, 1), (2, 3)]
    data.quiet_time[:] = ((rows[:, None] + np.arange(4) // 2) % 3) * model.dt
    return model, data


def operations(nenv, seed=2980, dtype=np.float32):
    """Request-order overrides, with an unsorted selection across the 128-row boundary."""
    rows = np.arange(nenv)
    boundary = min(128, nenv - 1)
    selected = np.array(list(dict.fromkeys((boundary, 0, max(0, boundary - 1)))), np.int32)
    rng = np.random.default_rng([seed, 1])
    for step in range(11):
        ids = selected if step == 3 else np.empty(0, np.int32)
        pose = _poses(rng, ids, dtype, reset=True)
        velocity = np.zeros((len(ids), 4, 6), dtype)
        velocity[..., 0] = [1 / 4, -1 / 8, 0, -1 / 8]
        lock = np.ones((nenv, 2), bool)
        lock[ids] = False
        force = np.zeros((nenv, 4, 6), dtype)
        if step == 2:
            force[rows, 2 * (rows % 2), 0] = 2
        if step >= 7:
            lock[rows % 2 == 0, 1] = False
        if step == 7:
            force[:, 3, 0] = -2
        if step == 8:
            force[rows % 2 == 1, 0, 0] = 2
        yield Operation(step, ids, pose.reshape(len(ids), 28), velocity.reshape(len(ids), 24), lock, force)


def _reset(host, data, history, op):
    raw = loader.make_data(host, data.nenv, data.dtype)
    raw.qpos[:] = np.concatenate((data.xpos, data.xquat), axis=2).reshape(data.nenv, -1)
    raw.qvel[:] = data.qvel.reshape(data.nenv, -1)
    raw.qacc_warmstart[:] = data.qacc_warmstart.reshape(data.nenv, -1)
    before = History(**vars(raw), **history, quiet_time=data.quiet_time, sleeping=data.sleeping)
    receipt = indexed_reset_step(host, before, op.env_ids, qpos=op.qpos, qvel=op.qvel, history_fields=HISTORY)
    after = receipt.data
    transaction = {name: getattr(after, name) for name in ('qpos', 'qvel', 'qacc_warmstart', *HISTORY)}
    transaction.update(selected=receipt.selected, request_index=receipt.request_index)
    pose = after.qpos.reshape(-1, 4, 7)
    restored = data.replace(xpos=pose[..., :3], xquat=pose[..., 3:], qvel=after.qvel.reshape(-1, 4, 6),
                            qacc_warmstart=after.qacc_warmstart.reshape(-1, 4, 6), quiet_time=after.quiet_time,
                            sleeping=after.sleeping, reset=receipt.selected)
    return transaction, restored, {name: transaction[name] for name in history}


def _project(model, data, history, lock):
    def pairs(array):
        return array.reshape(-1, 2, *array.shape[2:])

    quat = pairs(data.xquat)
    local = np.zeros_like(quat)
    local[..., 0] = 1
    previous = {name: value.reshape(-1, *value.shape[2:]) for name, value in history.items()}
    result = maxcoord_latch.run(pairs(data.xpos), quat, np.zeros_like(pairs(data.xpos)), local,
                                 pairs(data.qvel[..., :3]), pairs(data.qvel[..., 3:]), pairs(data.inv_inertia),
                                 pairs(data.inv_mass), lock.ravel(), 0, model.dt, **previous)
    joint = {name: value.reshape(data.nenv, 2, *value.shape[1:]) for name, value in result._asdict().items()}
    velocity = np.concatenate((result.velocity, result.omega), axis=2).reshape(data.qvel.shape)
    return joint, data.replace(valid=joint['locked'], qvel=velocity)


def frames(nenv, seed=2980, dtype=np.float32):
    """Yield detached transaction and post-commit records, independent of the device under test."""
    host = loader.put_model(mujoco.MjModel.from_xml_string(XML))
    model, data = initialize(nenv, seed, dtype)
    history = {}
    for op in operations(nenv, seed, dtype):
        transaction = {}
        if op.env_ids.size:
            transaction, data, history = _reset(host, data, history, op)
        joint, projected = _project(model, data, history, op.lock)
        history = {name: joint[name] for name in ('locked', 'ref_pos', 'ref_quat')}
        data = sleep_step.run(model, projected.replace(xfrc_applied=op.force))
        record = {name: getattr(data, name) for name in (*sleep_step.BINDING.writes, 'edges', 'valid')}
        record.update(joint, nactive=data.active.sum(axis=1, dtype=np.int32),
                      nasleep=data.sleeping.sum(axis=1, dtype=np.int32))
        yield deepcopy(Frame(op, transaction, record))


def solve_metrics(expected, impulse):
    live = ~expected['no_response']
    matrix = expected['response'][live].astype(float)
    rhs = -expected['relative_velocity'][live].astype(float)
    solution = impulse[live].astype(float)
    eps = 16 * np.finfo(impulse.dtype).eps
    condition = np.linalg.cond(matrix, np.inf)
    residual = np.matvec(matrix, solution) - rhs
    scale = np.matvec(abs(matrix), abs(solution)) + abs(rhs) + 1
    target = expected['impulse'][live].astype(float)
    forward = abs(solution - target) / (eps * condition[:, None] * (abs(target) + 1))
    return (condition.max(initial=0), (abs(residual) / (eps * scale)).max(initial=0), forward.max(initial=0))


def check_frame(frame, actual, *, transaction):
    """Check both boundaries, returning the worst floating-point error/bound ratio."""
    worst = 0.
    for observed, expected in ((transaction, frame.transaction), (actual, frame.expected)):
        assert observed.keys() == expected.keys(), observed.keys() ^ expected.keys()
        for name, target in expected.items():
            label = f'frame {frame.operation.step}: {name}'
            value = observed[name]
            assert value.shape == target.shape and value.dtype == target.dtype, label
            if target.dtype.kind != 'f' or observed is transaction or name == 'quiet_time':
                np.testing.assert_array_equal(value, target, strict=True, err_msg=label)
                continue
            if name == 'impulse':
                inactive = expected['no_response']
                np.testing.assert_array_equal(value[inactive], target[inactive], err_msg=label)
                _, residual, forward = solve_metrics(expected, value)
                assert residual <= 1 and forward <= 1, (label, residual, forward)
                worst = max(worst, residual, forward)
                continue
            if name in ('xpos', 'xquat', 'qvel', 'qacc_warmstart'):
                held = ~expected['active']
                np.testing.assert_array_equal(value[held], target[held], err_msg=label)
            bound = 16 * np.finfo(target.dtype).eps * (1 + abs(target.astype(float)))
            ratio = np.max(abs(value.astype(float) - target) / bound)
            assert ratio <= 1, (label, ratio)
            worst = max(worst, float(ratio))
    return worst
