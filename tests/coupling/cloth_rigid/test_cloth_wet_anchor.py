"""Closed-form membrane loads and independently reconstructed moving anchors, then the kernel against the reference.

The kernel cases exercise every wet anchor port on both NKI execution paths.
"""

import inspect
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.cloth_rigid.cloth_wet_anchor import reference as numpy_ref
from neuron_sim.coupling.cloth_rigid.cloth_wet_anchor import static
from neuron_sim.coupling.cloth_rigid.cloth_wet_anchor.static import BINDING
from tests.support import compiled

equal = np.testing.assert_array_equal


def check(actual, expected, scale=None):
    reference = np.asarray(expected, np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(reference) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


def scene(dtype):
    return dict(
        reference=np.array([[0, 0], [1, 0], [0, 1]], dtype), faces=np.array([[0, 1, 2]]),
        moisture=np.ones((1, 1), dtype), alpha_warp=.5, alpha_weft=-.25, warp=4, weft=8, shear=2,
        position=np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype), velocity=np.zeros((1, 3, 3), dtype),
        mass=np.array([1, 2, 1], dtype), xpos=np.array([[[.5, 0, 0]]], dtype), xquat=np.array([[[1, 0, 0, 0]]], dtype),
        body_velocity=np.zeros((1, 1, 3), dtype), omega=np.zeros((1, 1, 3), dtype),
        body_mass=np.array([2], dtype), inertia=np.diag(np.array([1, 2, 3], dtype)),
        bindings=np.array([[0, 1, 2, 0]]), weights=np.array([[.25, .5, .25]], dtype),
        local_offset=np.array([[0, .25, 0]], dtype), stiffness=2, damping=.5, dt=.125,
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_binding(dtype):
    spec = inspect.signature(numpy_ref.cloth_wet_anchor)
    assert numpy_ref.BINDING is static.BINDING and static.STAGES == ()
    assert tuple(spec.parameters) == static.BINDING.reads
    args = spec.bind(**scene(dtype))
    args.apply_defaults()
    ports = dict(zip(static.BINDING.writes, numpy_ref.run(*args.args), strict=True))
    assert len(ports) == len(static.BINDING.writes)
    for name, field in ports.items():
        assert field.dtype == (np.bool_ if name == 'valid' else dtype)
    equal(ports['reference_metric'], [[[[2.25, 0], [0, .5625]]]])
    equal(ports['predicted_velocity'][0, 1], [.078125, 0, 0])
    equal(ports['position'], scene(dtype)['position'] + .125 * ports['velocity'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_restrained_swelling(dtype):
    data = scene(dtype)
    data['velocity'].fill(1)
    result = numpy_ref.cloth_wet_anchor(**data, fixed=True, external_force=[0, 0, 1])
    force = np.array([[[-1.25, .875, 0], [1.25, 0, 0], [0, -.875, 0]]])
    equal(result.wet.strain, [[[[-.625, 0], [0, .21875]]]])
    equal(result.wet.stress, [[[[-2.5, 0], [0, 1.75]]]])
    equal(result.wet.energy, [[(.625 * 2.5 + .21875 * 1.75) / 4]])
    equal(result.wet.face_force, force[:, None])
    equal(result.wet.reaction, -force)
    equal(result.cloth.reaction, -force - [0, 0, 1])
    equal(result.cloth.position, data['position'])
    equal(result.cloth.velocity, 0)
    equal(result.attachment.point_force, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_free_expansion(dtype):
    data = scene(dtype)
    data['position'] *= [1.5, .75, 1]
    result = numpy_ref.cloth_wet_anchor(**data, active=False)
    equal(result.wet.valid, True)
    equal(result.wet.stretch, [[[1.5, .75]]])
    equal(result.wet.energy, 0)
    equal(result.wet.node_force, 0)
    equal(result.cloth.position, data['position'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_prediction_before_spring(dtype):
    data = scene(dtype)
    result = numpy_ref.cloth_wet_anchor(**data, fixed=[True, False, False], external_force=[0, 0, 1])
    speed = np.array([[[0, 0, 0], [.078125, 0, .0625], [0, -.109375, .125]]])
    point_speed = speed[:, 1:2] / 2 + speed[:, 2:] / 4
    pull = -.75 * point_speed
    equal(result.predicted.velocity, speed)
    equal(result.attachment.point_velocity, point_speed)
    equal(result.attachment.point_force, pull)
    equal(result.cloth.reaction[0, 0], [1.25, -.875, -1] - pull[0, 0] / 4)
    final = speed + .125 * pull * np.array([0, .25, .25])[None, :, None]
    equal(result.cloth.velocity, final)
    equal(result.cloth.position, data['position'] + .125 * final)
    equal(result.rigid.velocity, -.0625 * pull)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_translation(dtype):
    data = scene(dtype)
    data['moisture'].fill(0)
    data['body_velocity'][0, 0, 1] = 2
    result = numpy_ref.cloth_wet_anchor(**data, body_force=[0, 0, 4], body_torque=[1, 0, 0])
    equal(result.target_velocity, [[[0, 2, 0]]])
    equal(result.attachment.point_force, [[[0, 1, 0]]])
    equal(result.attachment.anchor_force, [[[0, -1, 0]]])
    equal(result.rigid.velocity, [[[0, 1.9375, .25]]])
    equal(result.rigid.xpos, [[[.5, .2421875, .03125]]])
    equal(result.rigid.omega, [[[.125, 0, 0]]])


def feedback(data, result):
    data.update(position=result.cloth.position, velocity=result.cloth.velocity,
                xpos=result.rigid.xpos, xquat=result.rigid.xquat,
                body_velocity=result.rigid.velocity, omega=result.rigid.omega)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_moving_frames(dtype):
    data = scene(dtype)
    data.update(fixed=[True, False, True], alpha_weft=0, weights=[0, 1, 0], local_offset=0)
    data['xpos'][0, 0, 0] = 1
    length, center, speed, rate = 1., 1., 0., 0.
    for stretch in (1.5, 1.):
        data['moisture'].fill(2 * (stretch - 1))
        result = numpy_ref.cloth_wet_anchor(**data)
        internal = length * (stretch**2 - length**2)
        predicted = speed + internal / 16
        pull = 2 * (center - length - predicted / 8) + .5 * (rate - predicted)
        speed = predicted + pull / 16
        rate -= pull / 16
        length += speed / 8
        center += rate / 8
        check(result.wet.node_force[0, 1], [internal, 0, 0])
        check(result.attachment.point_force, [pull, 0, 0])
        check(result.cloth.position[0, 1], [length, 0, 0])
        check(result.cloth.velocity[0, 1], [speed, 0, 0])
        check(result.rigid.xpos, [center, 0, 0])
        check(result.rigid.velocity, [rate, 0, 0])
        feedback(data, result)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_release_and_reattach(dtype):
    data = scene(dtype)
    data.update(fixed=True, inertia=np.eye(3, dtype=dtype))
    data['xpos'][0, 0, 2] = .5
    first = numpy_ref.cloth_wet_anchor(**data)
    equal(first.attachment.anchor_torque, [[[-.25, 0, 0]]])
    feedback(data, first)
    data['moisture'].fill(0)
    released = numpy_ref.cloth_wet_anchor(**data, active=False)
    for field in released.attachment:
        equal(field, 0)
    equal(released.wet.node_force, 0)
    equal(released.rigid.velocity, [[[0, 0, -.0625]]])
    equal(released.rigid.omega, [[[-.03125, 0, 0]]])
    feedback(data, released)
    again = numpy_ref.cloth_wet_anchor(**data)
    angle = -.03125 * .25
    arm = np.array([0, .25 * np.cos(angle), .25 * np.sin(angle)])
    target = np.array([.5, 0, .5 - .0625 * .25]) + arm
    rate = np.array([0, 0, -.0625]) + np.cross([-.03125, 0, 0], arm)
    check(again.target_position, target)
    check(again.attachment.point_force, 2 * (target - [.5, .25, 0]) + .5 * rate)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_inactive_padding(dtype):
    data = scene(dtype)
    data.update(bindings=np.array([[-1, 8, 3, 7]]), weights=np.nan, local_offset=np.nan, stiffness=np.nan)
    result = numpy_ref.cloth_wet_anchor(**data, active=False)
    equal(result.target_position, 0)
    equal(result.target_velocity, 0)
    equal(result.cloth.velocity, result.predicted.velocity)
    with pytest.raises(IndexError):
        numpy_ref.cloth_wet_anchor(**data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_connections(dtype):
    data = scene(dtype)
    data.update(bindings=np.empty((0, 4), int), moisture=np.array([[np.nan]], dtype))
    result = numpy_ref.cloth_wet_anchor(**data)
    assert result.attachment.point_force.shape == (1, 0, 3)
    equal(result.wet.valid, False)
    equal(result.wet.reference_metric, 0)
    equal(result.cloth.position, data['position'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_batch(dtype):
    count = 129
    rng = np.random.default_rng(5904)
    data = scene(dtype)
    quat = rng.normal(size=(count, 2, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    square = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype)

    def vectors(size):
        return rng.uniform(-.5, .5, (count, size, 3)).astype(dtype)

    data.update(reference=square[:, :2], faces=np.array([[0, 1, 2], [3, 2, 1]]),
                moisture=rng.choice([0., .25, .5, 1.], (count, 2)).astype(dtype),
                position=np.tile(square, (count, 1, 1)), velocity=vectors(4), mass=np.array([1, 2, 1, 2], dtype),
                xpos=vectors(2), xquat=quat.astype(dtype), body_velocity=vectors(2), omega=vectors(2),
                body_mass=np.array([2, 3], dtype), bindings=np.array([[0, 1, 2, 1], [3, 2, 1, 1], [2, 1, 3, 0]]),
                weights=np.array([[.25, .5, .25], [.5, 0, .5], [0, .25, .75]], dtype), local_offset=vectors(3),
                active=rng.random((count, 3)) > .25, body_fixed=rng.random((count, 2)) < .15,
                dt=rng.uniform(.02, .08, count).astype(dtype))
    snapshot = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = numpy_ref.cloth_wet_anchor(**data)
    for key, original in snapshot.items():
        equal(data[key], original)
    for env, step in enumerate(data['dt'].astype(float)):
        internal = np.zeros((4, 3))
        for face, water in enumerate(data['moisture'][env].astype(float)):
            warp = (1 + .5 * water)**2
            weft = (1 - .25 * water)**2
            equal(result.wet.reference_metric[env, face], np.diag([warp, weft]))
            ends = (1 - 2 * face) * np.array([[warp - 1, 0, 0], [0, 2 * (weft - 1), 0]])
            corners = np.vstack((-ends.sum(axis=0), ends))
            equal(result.wet.face_force[env, face], corners)
            internal[data['faces'][face]] += corners
        speed = data['velocity'][env].astype(float) + step * internal / data['mass'][:, None]
        predicted = square + step * speed
        check(result.predicted.position[env], predicted)
        node = np.zeros_like(internal)
        force = np.zeros((2, 3))
        torque = np.zeros_like(force)
        for row, (*nodes, body) in enumerate(data['bindings']):
            if not data['active'][env, row]:
                equal(result.attachment.point_force[env, row], 0)
                continue
            arm = np.empty(3)
            mujoco.mju_rotVecQuat(arm, data['local_offset'][env, row], data['xquat'][env, body])
            target = data['xpos'][env, body] + arm
            rate = data['body_velocity'][env, body] + np.cross(data['omega'][env, body], arm)
            weights = data['weights'][row]
            pull = 2 * (target - weights @ predicted[nodes]) + .5 * (rate - weights @ speed[nodes])
            check(result.target_position[env, row], target)
            check(result.target_velocity[env, row], rate)
            check(result.attachment.point_force[env, row], pull)
            node[nodes] += weights[:, None] * pull
            force[body] -= pull
            for axis in range(3):
                second, third = (axis + 1) % 3, (axis + 2) % 3
                torque[body, axis] += arm[third] * pull[second] - arm[second] * pull[third]
        check(result.attachment.anchor_torque[env], torque)
        check(result.attachment.anchor_force[env], force)
        check(result.attachment.node_force[env], node)
        final = speed + step * node / data['mass'][:, None]
        check(result.cloth.velocity[env], final)
        check(result.cloth.position[env], square + step * final)
        for body in range(2):
            key = env, body
            rigid = result.rigid
            if data['body_fixed'][key]:
                for field, name in zip((rigid.velocity, rigid.omega, rigid.xpos, rigid.xquat),
                                       ('body_velocity', 'omega', 'xpos', 'xquat'), strict=True):
                    equal(field[key], data[name][key])
                continue
            rotation = np.empty(9)
            orientation = data['xquat'][key].astype(float)
            mujoco.mju_quat2Mat(rotation, orientation)
            rotation = rotation.reshape(3, 3)
            spin = rotation.T @ data['omega'][key]
            net = rotation.T @ torque[body] - np.cross(spin, data['inertia'] @ spin)
            updated = data['omega'][key] + step * (rotation @ np.linalg.solve(data['inertia'], net))
            mujoco.mju_quatIntegrate(orientation, rotation.T @ updated, step)
            linear = data['body_velocity'][key] + step * force[body] / data['body_mass'][body]
            check(rigid.velocity[key], linear)
            check(rigid.xpos[key], data['xpos'][key] + step * linear)
            check(rigid.omega[key], updated)
            check(rigid.xquat[key], orientation)
        if not data['body_fixed'][env].any():
            cloth_change = data['mass'] @ (result.cloth.velocity[env].astype(float) - data['velocity'][env])
            body_change = data['body_mass'] @ (rigid.velocity[env].astype(float) - data['body_velocity'][env])
            scale = step * (abs(node + internal).sum(0) + abs(force).sum(0))
            check((cloth_change + body_change).astype(dtype), 0, scale)


CASES = ('free', 'eccentric', 'shared', 'release', 'reattach', 'mixed', 'tail', 'fixed', 'padding',
         'empty', 'corners', 'disabled', 'single')


def _scene(case):
    count = 129 if case == 'tail' else (1 if case in ('free', 'eccentric') else 7)
    rng = np.random.default_rng(159)

    def vectors(rows):
        return rng.uniform(-.5, .5, (count, rows, 3)).astype(np.float32)

    square = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32)
    faces = np.array([[0, 1, 2], [3, 2, 1]])
    if case == 'single':
        return dict(reference=square[:3, :2], faces=faces[:1], moisture=np.ones((1, 1), np.float32),
                    alpha_warp=.5, alpha_weft=-.25, warp=4., weft=2., shear=1., position=square[None, :3],
                    velocity=np.zeros((1, 3, 3), np.float32), mass=1., xpos=np.array([[[0, .25, .5]]], np.float32),
                    xquat=np.array([[[1, 0, 0, 0]]], np.float32), body_velocity=np.zeros((1, 1, 3), np.float32),
                    omega=np.zeros((1, 1, 3), np.float32), body_mass=np.array([2], np.float32),
                    inertia=np.eye(3, dtype=np.float32), bindings=np.array([[0, 1, 2, 0]]), weights=[.25, .5, .25],
                    local_offset=[.5, 0, 0], stiffness=2., damping=.5, dt=.125, fixed=np.ones((1, 3), bool),
                    body_fixed=np.zeros((1, 1), bool), active=True)
    quat = rng.normal(size=(count, 2, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    active = np.ones((count, 3), bool)
    bindings = np.array([[0, 1, 2, 1], [3, 2, 1, 1], [2, 1, 3, 0]])
    water = rng.choice([0., .25, .5, 1.], (count, 2)).astype(np.float32)
    data = dict(reference=square[:, :2], faces=faces, moisture=water, alpha_warp=.5, alpha_weft=-.25,
                warp=4., weft=2., shear=1.5, position=np.tile(square, (count, 1, 1)), velocity=vectors(4),
                mass=np.array([1, 2, 1, 2], np.float32), xpos=vectors(2), xquat=quat.astype(np.float32),
                body_velocity=vectors(2), omega=vectors(2), body_mass=np.array([2, 3], np.float32),
                inertia=np.diag(np.array([1, 2, 3], np.float32)), bindings=bindings,
                weights=np.array([[.25, .5, .25], [.5, 0, .5], [0, .25, .75]], np.float32),
                local_offset=vectors(3), stiffness=2., damping=.5, dt=rng.uniform(.02, .08, count).astype(np.float32),
                active=active, fixed=np.zeros((count, 4), bool), body_fixed=np.zeros((count, 2), bool),
                external_force=vectors(4), body_force=vectors(2), body_torque=vectors(2))
    if case == 'free':
        active.fill(False)
        water.fill(1)
        data['position'] *= [1.5, .75, 1]
        data['velocity'].fill(0)
        data['external_force'].fill(0)
    elif case == 'eccentric':
        active[:, 1:] = False
        data['body_torque'].fill(0)
    elif case == 'shared':
        bindings[:, 3] = 0
    elif case == 'release':
        active[1::2, :2] = False
        active[-1] = False
    elif case in ('mixed', 'tail'):
        active[:] = rng.random(active.shape) > .35
        active[-1] = True
        water[-1] = [1.25, .125]
        data['position'] += .125 * vectors(4)
        data['position'][-1, 3, 2] += .25
        data['alpha_warp'] = rng.uniform(.1, .4, water.shape).astype(np.float32)
    elif case == 'fixed':
        data['fixed'][:, ::2] = True
        data['body_fixed'][::2, 1] = True
        data['mass'][::2] = 0
    elif case == 'padding':
        active[:, 1] = False
        bindings[1] = [-1, 8, -3, 17]
        data['weights'][1] = np.nan
        data['local_offset'][:, 1] = np.nan
        data['stiffness'] = [2., np.nan, 1.]
    elif case == 'empty':
        data.update(bindings=bindings[:0], active=False, weights=0., local_offset=0.)
    elif case == 'corners':
        data['reference'] = square[faces, :2]
        data['reference'][1, 1, 1] += .25
    elif case == 'disabled':
        data['enabled'] = np.array([False, True])
        water[:3, 1] = [np.nan, np.inf, -.5]
    return data


def _check(actual, expected, data):
    worst = (0., '')
    for name, got, want in zip(BINDING.writes, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if name == 'valid':
            np.testing.assert_array_equal(got, want)
            continue
        reference = want.astype(np.float64)
        ratio = np.abs(got - reference) / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference)))
        peak = float(ratio.max(initial=0))
        assert peak <= 1, (name, peak)
        worst = max(worst, (peak, name))
        if name in ('position', 'velocity', 'predicted_position', 'predicted_velocity'):
            mask = data['fixed']
        elif name in ('xquat', 'xpos', 'omega', 'body_velocity', 'inv_inertia', 'inv_mass'):
            mask = data['body_fixed']
        elif name in BINDING.writes[13:18]:
            mask = ~np.broadcast_to(data['active'], got.shape[:2])
        elif name in BINDING.writes[:6]:
            mask = ~expected[8]
        else:
            continue
        np.testing.assert_array_equal(got[mask], want[mask], err_msg=name)


def _inputs(data):
    bound = inspect.signature(numpy_ref.cloth_wet_anchor).bind(**data)
    bound.apply_defaults()
    return tuple(bound.arguments[key] for key in BINDING.reads)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_step(level, case, tmp_path):
    from neuron_sim.coupling.cloth_rigid.cloth_wet_anchor import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _scene(case)
    assert kernel.BINDING is numpy_ref.BINDING is BINDING
    program = kernel.build((data['position'].shape[1], len(data['faces']), max(1, len(data['bindings'])),
                            data['xpos'].shape[1], data['reference'].ndim == 3))
    assert program.reads == BINDING.reads and program.writes == BINDING.writes
    assert program.sbuf_peak <= 212984
    launches = 0

    def launch(current, *args):
        nonlocal launches
        assert current is program
        launches += 1
        if level == 'nki':
            outputs = current.simulate_batch(*args)
        else:
            compiler = compiled.namespace()
            folder = tmp_path / str(launches)
            folder.mkdir()
            neff, outputs = compiler['compile_trn2'](current.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert np.isin(outputs[8], (0., 1.)).all()
        return outputs

    frames = 3 if case == 'reattach' else 1
    for frame in range(frames):
        if frame:
            data['moisture'][:] = [.75, .25] if frame == 1 else [.125, 1.]
            data['active'][:, 0] = frame == 2
            data['bindings'][1] = [1, 3, 2, 0] if frame == 1 else [0, 2, 1, 1]
            data['faces'] = data['faces'][::-1]
        inputs = _inputs(data)
        expected = numpy_ref.run(*inputs)
        with simulator_only() if level == 'nki' else nullcontext():
            actual = kernel.run(*inputs, program=program, launch=launch)
        _check(actual, expected, data)
        result = dict(zip(BINDING.writes, actual, strict=True))
        if case == 'free':
            np.testing.assert_array_equal(result['internal_force'], 0.)
            np.testing.assert_array_equal(result['position'], data['position'])
        if case in ('eccentric', 'shared'):
            assert np.any(result['anchor_torque'])
        if case == 'shared':
            np.testing.assert_array_equal(result['anchor_force'][:, 1], 0.)
        if case == 'single':
            np.testing.assert_array_equal(result['point_force'], [[[0, 0, 1]]])
            np.testing.assert_array_equal(result['anchor_torque'], [[[0, .5, 0]]])
            np.testing.assert_array_equal(expected[BINDING.writes.index('omega')], [[[0, .0625, 0]]])
        for name in ('position', 'velocity', 'xpos', 'xquat', 'omega', 'body_velocity'):
            data[name] = result[name]
    assert launches == frames * (2 if case == 'tail' else 1)
