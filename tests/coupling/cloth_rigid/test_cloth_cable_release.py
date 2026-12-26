"""Three shared-body commits with independent cloth and cable release."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.coupling.cable_rigid.cable_rigid_coupling.reference import run as cable_reference
from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling.reference import cloth_rigid_coupling as cloth_reference
from tests.cloth.seams import test_cloth_seam_attachment_release as seam_gate
from tests.coupling.cloth_rigid.test_cloth_cable_release_reference import DT, WEIGHTS, _apply, _rotation, replay_inputs
from tests.constraint.maximal.test_maximal_free_motion import _step as launch_motion

execute = seam_gate.execute
EDGES = np.array([[0, 1], [1, 2]])
BINDINGS = np.array([[0, 1, 2, 0], [0, 1, 2, 1]])
LIMIT = 16 * np.finfo(np.float32).eps
equal = np.testing.assert_array_equal


def _scene(count, moving, reverse, balanced):
    body, cloth, cable, face_arm, end_arm, _ = replay_inputs(count, np.float32)
    if balanced:
        body.xpos[:, 1] = 0
        body.xquat[:, 1] = [1, 0, 0, 0]
        body.velocity[:] = body.omega[:] = 0
        face_arm[:, 1] = [0, .25, 0]
        cable[:, 1] = [1, -.5, 0]
        cloth += ([-.5, .25, 0] - WEIGHTS[1] @ cloth)[:, None]
    order = [1 - moving, moving]
    body = replace(body, **{name: field[:, order] for name, field in vars(body).items()})
    ends = [moving, -1, 1 - moving] if reverse else [1 - moving, -1, moving]
    if reverse:
        cable, end_arm = cable[:, ::-1], end_arm[:, ::-1]
    state = body, cloth, np.zeros_like(cloth), cable, np.zeros_like(cable)
    return state, WEIGHTS[order], face_arm[:, order], end_arm, ends


def _exchange(state, weights, face_arm, end_arm, owners, active, run):
    from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import kernel as cable_rigid_coupling
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_coupling import kernel as cloth_rigid_coupling

    body, cloth, cloth_speed, cable, cable_speed = state
    common = dict(xpos=body.xpos, xquat=body.xquat, body_velocity=body.velocity, omega=body.omega,
                  inertia=body.inertia, body_fixed=body.fixed, dt=DT)
    face_args = dict(position=cloth, velocity=cloth_speed, mass=1., body_mass=body.mass, bindings=BINDINGS,
                     weights=weights, local_offset=face_arm, stiffness=2., damping=0., active=active, **common)
    face = run(cloth_rigid_coupling.cloth_rigid_coupling, **face_args) if run else cloth_reference(**face_args)
    line_args = dict(position=cable, velocity=cable_speed, inv_mass=1., edges=EDGES, rest_length=.5,
                     stiffness=2., damping=0., rest_position=cable, bending_stiffness=0., external_force=0.,
                     body_id=owners, anchor=end_arm, mass=body.mass, force=face.attachment.anchor_force,
                     torque=face.attachment.anchor_torque, gravity=0., **common)
    line = run(cable_rigid_coupling.run, **line_args) if run else cable_reference(**line_args)
    return face, line


def _motion(position, body, force, torque):
    from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion

    count, bodies = body.mass.shape
    inputs = dict(xpos=position, xquat=body.xquat, velocity=body.velocity, omega=body.omega,
                  mass=body.mass, inertia=body.inertia, force=force, torque=torque,
                  gravity=np.zeros((count, 3), np.float32), dt=np.full(count, DT, np.float32),
                  fixed=body.fixed, kinematic=np.zeros_like(body.fixed))
    return launch_motion(lambda kernel, args: kernel.simulate_batch(*args), maximal_free_motion.build(bodies), inputs)


def _advance(body, face, line, motion):
    updated = replace(body, xpos=motion.xpos, xquat=motion.xquat, velocity=motion.velocity, omega=motion.omega)
    return updated, face.cloth.position, face.cloth.velocity, line.cable.position, line.cable.velocity


def _loaded(*fields):
    for field in fields:
        assert np.all(np.linalg.norm(field, axis=-1) > LIMIT)


def _check_fields(check, actual, expected, label):
    for name in expected._fields:
        value, target = getattr(actual, name), getattr(expected, name)
        if isinstance(target, tuple):
            _check_fields(check, value, target, f'{label}.{name}')
        else:
            assert value.dtype == target.dtype == np.float32
            check(value, target, f'{label}.{name}')


def _impulses(check, state, motion, face, line, links, moving, tip):
    body, cloth, _, cable, _ = state
    weights, face_arm, end_arm, owners, active = links
    rotation = _rotation(body.xquat)
    arm = _apply(rotation, face_arm)
    cloth_load = np.where(active[..., None], 2 * (weights @ cloth - (body.xpos + arm)), 0.)
    check(face.cloth.total_force, -weights.T @ cloth_load, 'barycentric force')
    check(face.attachment.anchor_force, cloth_load, 'cloth load')
    radius = _apply(rotation[:, moving], end_arm[:, tip])
    bound = owners[:, tip, None] == moving
    point = np.where(bound, body.xpos[:, moving] + radius, cable[:, tip])
    edge = cable[:, 1] - point
    length = np.linalg.norm(edge, axis=-1, keepdims=True)
    assert np.all(length > .5)
    end_force = 2 * (length - .5) * edge / length
    check(line.cable.node_force[:, tip], end_force, 'end force')
    cable_load = np.where(bound, end_force, 0.)
    check(line.cable.reaction[:, tip], -cable_load, 'end reaction')
    force = cloth_load[:, moving] + cable_load
    torque = np.cross(arm[:, moving], cloth_load[:, moving]) + np.cross(radius, cable_load)
    check(face.attachment.anchor_torque[:, moving] + line.body_torque[:, moving], torque, 'net torque')
    world = rotation @ body.inertia @ rotation.swapaxes(-1, -2)
    spin = body.omega.astype(float)
    gyro = np.cross(spin, _apply(world, spin))
    angular = _apply(world, motion.omega.astype(float) - spin) + DT * gyro
    linear = body.mass[..., None] * (motion.velocity.astype(float) - body.velocity)
    check(angular[:, moving], DT * torque, 'angular impulse')
    check(linear[:, moving], DT * force, 'linear impulse')


def _replay(run, release, count, moving, reverse, balanced, fault=None):
    state, weights, face_arm, end_arm, ends = _scene(count, moving, reverse, balanced)
    reference = state
    tip = ends.index(moving)
    peak = 0.

    def check(actual, expected, label):
        nonlocal peak
        assert actual.shape == expected.shape
        ratio = np.max(abs(actual.astype(float) - expected) / (LIMIT * (1 + abs(expected.astype(float)))))
        assert ratio <= 1, f'{label}: frame={frame} ratio={ratio}'
        peak = max(peak, ratio)

    for frame in range(3):
        body = state[0]
        active = np.ones_like(body.fixed)
        owners = np.tile(ends, (count, 1))
        if frame and release == 'cloth':
            active[:, moving] = False
            active[::2, 1 - moving] = False
        if frame and release == 'cable':
            owners[:, tip] = -1
        links = weights, face_arm, end_arm, owners, active
        expected_face, expected_line = _exchange(reference, *links, None)
        face, line = _exchange(state, *links, run)
        _check_fields(check, face, expected_face, 'cloth')
        _check_fields(check, line, expected_line, 'cable')
        loads = face.attachment
        for field in (face.target_position, face.target_velocity, loads.point_position, loads.point_velocity,
                      loads.point_force, loads.anchor_force, loads.anchor_torque):
            equal(field[~active], 0)
        equal(face.cloth.total_force[~active.any(axis=1)], 0)
        equal(face.cloth.velocity[~active.any(axis=1)], state[2][~active.any(axis=1)])
        equal(face.cloth.reaction, 0)
        equal(loads.anchor_force, -loads.point_force)
        equal(line.cable.reaction[owners == -1], 0)
        equal(line.cable.velocity[:, 2 - tip], 0)
        equal(line.cable.position[:, 2 - tip], expected_line.cable.position[:, 2 - tip])
        _loaded(line.cable.node_force[:, tip], loads.point_force[active])
        if owners[0, tip] == -1:
            equal(line.body_force[:, moving], 0)
            equal(line.body_torque[:, moving], 0)
            _loaded(line.cable.velocity[:, tip] - state[4][:, tip])
        else:
            equal(line.cable.reaction[:, tip], -line.body_force[:, moving])
            _loaded(line.body_force[:, moving], line.body_torque[:, moving])
        if active[0, moving]:
            _loaded(loads.anchor_force[:, moving], loads.anchor_torque[:, moving])

        force = loads.anchor_force + line.body_force
        torque = loads.anchor_torque + line.body_torque
        if not frame:
            previous = ((loads.anchor_force, loads.anchor_torque) if release == 'cloth'
                        else (line.body_force, line.body_torque))
        if balanced and not frame:
            check(force[:, moving], np.zeros_like(force[:, moving]), 'balanced force')
        else:
            _loaded(force[:, moving])
        _loaded(torque[:, moving])
        if frame == 1 and fault:
            for field, stale in zip((force, torque), previous, strict=True):
                if fault == 'clear':
                    field[:, moving] = 0
                else:
                    field[:, moving] += stale[:, moving]
        motion = run(_motion, position=body.xpos, body=body, force=force, torque=torque)
        _check_fields(check, motion, expected_line.body, 'commit')
        for prediction in (motion, face.rigid, line.body):
            for name in ('xpos', 'xquat', 'velocity', 'omega'):
                equal(getattr(prediction, name)[body.fixed].view(np.uint32),
                      getattr(body, name)[body.fixed].view(np.uint32))
            equal(prediction.inv_mass[body.fixed], 0)
            equal(prediction.inv_inertia[body.fixed], 0)
        _impulses(check, state, motion, face, line, links, moving, tip)
        state = _advance(body, face, line, motion)
        reference = _advance(reference[0], expected_face, expected_line, expected_line.body)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('release', ['cloth', 'cable'])
@pytest.mark.parametrize('count,moving,reverse,balanced', [
    (1, 1, False, True), (7, 0, False, False), (7, 1, True, False), (129, 0, True, False),
])
def test_shared_release(execute, release, count, moving, reverse, balanced):
    _replay(execute, release, count, moving, reverse, balanced)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fault', ['clear', 'stale'])
@pytest.mark.parametrize('release', ['cloth', 'cable'])
def test_reject_bad_commit(execute, release, fault):
    with pytest.raises(AssertionError, match=r'commit.velocity: frame=1 ratio='):
        _replay(execute, release, 7, 1, False, False, fault)
