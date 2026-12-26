"""A triangle and a three-node cable span the same support and free body."""

from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import reference as cable_rigid_coupling
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling.reference import cloth_rigid_coupling
from tests.support.cases.shared_rigid_exchange_reference import Body

DT = 1 / 16
ORIGIN = np.array([.25, -.5, .375])
WEIGHTS = np.array([[.625, .125, .25], [.125, .625, .25]])
ENDS = [0, 2]


def replay_inputs(nenv, dtype, cloth_radius=.25, cable_radius=.5):
    """Fresh entry state and four cloth masks; body 0 is the support."""
    def batch(values):
        return np.broadcast_to(np.asarray(values, dtype), (nenv, *np.shape(values))).copy()

    row = np.arange(nenv)
    center = batch([[-1, .25, 0], [1, .125, .25]])
    center[:, 1, 2] += row / 1024
    speed = batch([[0, 0, 0], [.125, -.125, .0625]])
    spin = batch([[0, 0, 0], [.25, .125, -.25]])
    body = Body(center, batch([[1, 0, 0, 0], [.5] * 4]), speed, spin, batch([2, 2]),
                batch([np.eye(3), np.diag([2, 3, 4])]), np.tile([True, False], (nenv, 1)))
    cloth = batch([[-.875, .5, 0], [.875, .5, .125], [0, .75, .5]])
    cable = batch([[0, 0, 0], [0, -.5, .375], [0, 0, 0]])
    cable[:, 1, 0] += row / 2048
    face_arm = batch([[0, cloth_radius, 0], [cloth_radius, 0, 0]])
    end_arm = batch([[0, 0, -cable_radius], [0, 0, 0], [0, -cable_radius, 0]])
    attached = np.ones((nenv, 2), bool)
    released = np.zeros_like(attached)
    released[:, 0] = row % 3 == 1
    released[:, 1] = row % 3 == 2
    masks = (attached, released, np.zeros_like(attached), attached.copy())
    return body, cloth, cable, face_arm, end_arm, masks


def _rotation(quat):
    result = np.empty((*quat.shape[:2], 3, 3))
    for index in np.ndindex(quat.shape[:2]):
        mujoco.mju_quat2Mat(result[index].ravel(), quat[index].astype(float))
    return result


def _apply(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _nodes(check, position, velocity, updated, kicks, impulse, moment, free=slice(None)):
    position, velocity = position[:, free], velocity[:, free]
    speed = velocity.astype(float) + kicks
    check(updated.velocity[:, free], speed)
    check(updated.position[:, free], position.astype(float) + DT * speed)
    delta = updated.velocity[:, free].astype(float) - velocity
    check(delta.sum(axis=1), -impulse.sum(axis=1))
    check(np.cross(position - ORIGIN, delta).sum(axis=1), -moment.sum(axis=1))


def _rigid(check, body, motion, rotation, linear, angular, end_arm, cable):
    fixed = body.fixed
    for field in ('xpos', 'xquat', 'velocity', 'omega'):
        assert getattr(motion, field).dtype == body.xpos.dtype
        np.testing.assert_array_equal(getattr(motion, field)[fixed], getattr(body, field)[fixed])
    world = rotation @ body.inertia @ rotation.swapaxes(-1, -2)
    old = body.omega.astype(float)
    gyro = DT * np.cross(old, _apply(world, old))
    speed = body.velocity + linear / body.mass[..., None]
    spin = old + np.linalg.solve(world, (angular - gyro)[..., None])[..., 0]
    quat = body.xquat.astype(float)
    for row in range(len(quat)):
        mujoco.mju_quatIntegrate(quat[row, 1], rotation[row, 1].T @ spin[row, 1], DT)
    speed[fixed] = body.velocity[fixed]
    spin[fixed] = old[fixed]
    center = body.xpos + DT * speed
    check(motion.velocity, speed, 'combined velocity')
    check(motion.omega, spin, 'combined spin')
    check(motion.xpos, center)
    check(motion.xquat, quat)
    change = body.mass[..., None] * (motion.velocity.astype(float) - body.velocity)
    turn = _apply(world, motion.omega.astype(float) - old) + gyro
    check(change[:, 1], linear[:, 1])
    check(turn[:, 1], angular[:, 1])
    arm = _apply(_rotation(quat), end_arm[:, ENDS])
    np.testing.assert_array_equal(cable.position[:, 0], (center + arm)[:, 0])
    np.testing.assert_array_equal(cable.velocity[:, 0], 0)
    check(cable.position[:, ENDS], center + arm)
    check(cable.velocity[:, ENDS], speed + np.cross(spin, arm))


def _bad_commit(commit, fault, released, previous):
    def submit(*args):
        force, torque = (field.copy() for field in args[6:8])
        for field, stale in zip((force, torque), previous, strict=True):
            if fault == 'clear':
                field[released] = 0
            else:
                field[released] += stale[released]
        return commit(*args[:6], force, torque, *args[8:])

    return submit


def _replay(inputs, fault=None):
    body, cloth, cable, face_arm, end_arm, masks = inputs
    dtype = body.xpos.dtype
    peak = 0.

    def check(actual, expected, label='exchange'):
        nonlocal peak
        assert actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + abs(expected))
        ratio = np.max(abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, f'{label}: {ratio=}'
        peak = max(peak, ratio)

    cloth_speed = np.zeros_like(cloth)
    cable_speed = np.zeros_like(cable)
    commit = maximal_free_motion.run
    for step, active in enumerate(masks):
        states = body.xpos, body.xquat, body.velocity, body.omega, body.mass, body.inertia
        face = cloth_rigid_coupling(
            cloth, cloth_speed, 1, *states, [[0, 1, 2, 0], [0, 1, 2, 1]], WEIGHTS,
            face_arm, 2, 0, DT, active=active, body_fixed=body.fixed,
        )
        loads = face.attachment
        if step == 0:
            previous = loads.anchor_force.copy(), loads.anchor_torque.copy()

        submit = _bad_commit(commit, fault, ~active, previous) if fault and step == 1 else commit
        with patch.object(maximal_free_motion, 'run', wraps=submit) as submitted:
            line = cable_rigid_coupling.run(
                cable, cable_speed, 1, np.array([[0, 1], [1, 2]]), .5, 2, 0, cable, 0, 0,
                [0, -1, 1], end_arm, *states, loads.anchor_force, loads.anchor_torque, 0, DT,
                body_fixed=body.fixed,
            )
            submitted.assert_called_once()
        rotation = _rotation(body.xquat)
        face_point = body.xpos + _apply(rotation, face_arm)
        end_point = body.xpos + _apply(rotation, end_arm[:, ENDS])
        face_kick = np.where(active[..., None], 2 * DT * (WEIGHTS @ cloth - face_point), 0.)
        edge = cable[:, 1:2] - end_point
        length = np.linalg.norm(edge, axis=-1, keepdims=True)
        assert np.all(length > .5)
        cable_kick = 2 * DT * (length - .5) * edge / length
        np.testing.assert_array_equal(np.linalg.norm(face_kick, axis=-1) > 0, active)
        assert np.all(np.linalg.norm(np.cross(end_point - body.xpos, cable_kick), axis=-1) > 0)
        check(line.cable.tension, 2 * (length[..., 0] - .5))
        check(line.cable.reaction[:, ENDS] * DT, -cable_kick)
        for field in (loads.anchor_force, loads.anchor_torque, loads.point_force):
            np.testing.assert_array_equal(field[~active], 0)
        if not active.any():
            np.testing.assert_array_equal(face.cloth.velocity, cloth_speed)
        linear = face_kick + cable_kick
        total = np.zeros_like(linear)
        for point, kick, force, torque in (
            (face_point, face_kick, loads.anchor_force, loads.anchor_torque),
            (end_point, cable_kick, line.body_force, line.body_torque),
        ):
            assert force.dtype == torque.dtype == dtype
            moment = np.cross(point - ORIGIN, kick)
            total += moment
            check(force * DT, kick)
            check(torque * DT, np.cross(point - body.xpos, kick))
            check(torque * DT + np.cross(body.xpos - ORIGIN, force * DT), moment)
        force, torque = submitted.call_args.args[6:8]
        check(force * DT, linear)
        check(torque * DT + np.cross(body.xpos - ORIGIN, force * DT), total)
        _nodes(check, cloth, cloth_speed, face.cloth, -WEIGHTS.T @ face_kick,
               face_kick, np.cross(face_point - ORIGIN, face_kick))
        _nodes(check, cable, cable_speed, line.cable, -cable_kick.sum(axis=1, keepdims=True),
               cable_kick, np.cross(end_point - ORIGIN, cable_kick), slice(1, 2))
        angular = total - np.cross(body.xpos - ORIGIN, linear)
        motion = line.body
        for state in (face.cloth, line.cable):
            assert state.velocity.dtype == state.position.dtype == dtype
        _rigid(check, body, motion, rotation, linear, angular, end_arm, line.cable)
        body = replace(body, xpos=motion.xpos, xquat=motion.xquat, velocity=motion.velocity, omega=motion.omega)
        cloth, cloth_speed = face.cloth.position, face.cloth.velocity
        cable, cable_speed = line.cable.position, line.cable.velocity


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('radii', [(.25, .5), (.625, .125), (0., .375)])
def test_release_reconnect(dtype, nenv, radii):
    _replay(replay_inputs(nenv, dtype, *radii))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fault', ['clear', 'stale'])
def test_reject_bad_release(dtype, fault):
    with pytest.raises(AssertionError, match='combined velocity'):
        _replay(replay_inputs(7, dtype), fault)
