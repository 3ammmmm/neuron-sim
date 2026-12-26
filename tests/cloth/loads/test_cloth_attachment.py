"""Independent interpolation, virtual work and wrench checks for cloth attachments, then the kernel against the reference.

The kernel cases use two independent execution tiers for moving cloth attachments.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.loads.cloth_attachment.reference import cloth_attachment
from neuron_sim.cloth.loads.cloth_attachment.reference import cloth_attachment as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def triangle(dtype):
    position = np.array([[[1, 2, -1], [5, 2, 3], [1, 10, -1]]], dtype=dtype)
    velocity = np.array([[[2, 1, 0], [-2, 1, 4], [2, -3, 0]]], dtype=dtype)
    return position, velocity


@pytest.mark.parametrize('weights,point,speed', [
    ([0, 1, 0], [5, 2, 3], [-2, 1, 4]),
    ([0, .75, .25], [4, 4, 2], [-1, 0, 3]),
    ([.125, .25, .625], [2, 7, 0], [1, -1.5, 1]),
])
def test_material_point(dtype, weights, point, speed):
    position, velocity = triangle(dtype)
    origin = np.array([[[2, 3, 4]]], dtype=dtype)
    motion = np.array([[[1, 0, -1]]], dtype=dtype)
    result = cloth_attachment(position, velocity, [[0, 1, 2, 0]], weights, origin, motion, 2, 3)
    force = 2 * (origin - point) + 3 * (motion - speed)
    np.testing.assert_array_equal(result.point_position, [[point]])
    np.testing.assert_array_equal(result.point_velocity, [[speed]])
    np.testing.assert_array_equal(result.point_force, force)
    np.testing.assert_array_equal(result.node_force, np.array(weights)[:, None] * force)
    np.testing.assert_array_equal(result.anchor_force, -force)
    np.testing.assert_array_equal(result.anchor_torque, 0)


@pytest.mark.parametrize('stiffness,damping', [(2, 0), (0, 3), (2, 3), (0, 0)])
def test_virtual_work(dtype, stiffness, damping):
    position, velocity = triangle(dtype)
    origin = np.array([[[2, 3, -1]]], dtype=dtype)
    motion = np.array([[[0, 1, 2]]], dtype=dtype)
    arm = np.array([2, -1, 3], dtype=dtype)
    result = cloth_attachment(position, velocity, [[0, 1, 2, 0]], [.125, .25, .625], origin, motion,
                              stiffness, damping, offset=arm, angular_velocity=[0, 0, 2])
    force = stiffness * np.array([2, -5, 2]) + damping * np.array([1, 6.5, 1])
    np.testing.assert_array_equal(result.point_force, [[force]])
    cloth_moment = np.cross(position, result.node_force).sum(axis=1)
    anchor_moment = np.cross(origin, result.anchor_force) + result.anchor_torque
    np.testing.assert_array_equal(cloth_moment, [np.cross([2, 7, 0], force)])
    np.testing.assert_array_equal(anchor_moment, [[np.cross([4, 2, 2], -force)]])
    for variation in np.eye(15, dtype=dtype).reshape(15, 5, 3):
        first, second, third, shift, spin = variation
        material = first + (second - first) / 4 + 5 * (third - first) / 8
        expected = force @ (material - shift - np.cross(spin, arm))
        work = (result.node_force * variation[:3]).sum()
        work += result.anchor_force[0, 0] @ shift + result.anchor_torque[0, 0] @ spin
        assert work == expected


def test_reenable(dtype):
    position, velocity = triangle(dtype)
    origin, motion = position[:, :1].copy(), velocity[:, :1].copy()
    args = position, velocity, [[0, 1, 2, 0]], [1, 0, 0], origin, motion, 2, 3
    np.testing.assert_array_equal(cloth_attachment(*args).point_force, 0)
    origin += 2
    motion -= 1
    np.testing.assert_array_equal(cloth_attachment(*args).point_force, 1)
    for field in cloth_attachment(*args, active=False):
        np.testing.assert_array_equal(field, 0)
    position[:, 0] -= 3
    velocity[:, 0] += 2
    motion += 4
    result = cloth_attachment(*args)
    np.testing.assert_array_equal(result.node_force[:, 0], 13)
    np.testing.assert_array_equal(result.anchor_force, -13)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_faces(dtype, count):
    rng = np.random.default_rng(412)
    bindings = np.array([[0, 1, 2, 1], [0, 1, 2, 0], [2, 3, 1, 1], [0, 1, 2, 1]])
    shape = (count, len(bindings))

    def vectors(size):
        return rng.uniform(-1, 1, (count, size, 3)).astype(dtype)

    position, velocity = vectors(5), vectors(5)
    origin, motion, omega = vectors(3), vectors(3), vectors(3)
    arms = vectors(len(bindings))
    weights = rng.dirichlet([1, 2, 3], size=shape).astype(dtype)
    stiffness, damping = rng.random((2, *shape)).astype(dtype)
    active = rng.random(shape) > .3
    active[0] = True
    weights[~active] = stiffness[~active] = damping[~active] = arms[~active] = np.nan
    result = cloth_attachment(position, velocity, bindings, weights, origin, motion, stiffness, damping,
                              active, offset=arms, angular_velocity=omega)
    peak = 0.0
    for env in range(count):
        interpolation = np.zeros((len(bindings), 5))
        assignment = np.zeros((len(bindings), 3))
        force = np.zeros((len(bindings), 3))
        torque = np.zeros_like(force)
        for row in np.flatnonzero(active[env]):
            vertices, anchor = bindings[row, :3], bindings[row, 3]
            interpolation[row, vertices] = weights[env, row]
            assignment[row, anchor] = 1
            dx, dy, dz = arms[env, row].astype(float)
            skew = np.array([[0, -dz, dy], [dz, 0, -dx], [-dy, dx, 0]])
            target = origin[env, anchor].astype(float) + [dx, dy, dz]
            speed = motion[env, anchor] - skew @ omega[env, anchor]
            force[row] = stiffness[env, row] * (target - interpolation[row] @ position[env])
            force[row] += damping[env, row] * (speed - interpolation[row] @ velocity[env])
            torque[row] = -skew @ force[row]
        reference = (interpolation @ position[env], interpolation @ velocity[env], force,
                     interpolation.T @ force, -assignment.T @ force, assignment.T @ torque)
        scales = (*map(abs, reference[:3]), interpolation.T @ abs(force),
                  assignment.T @ abs(force), assignment.T @ abs(torque))
        for field, expected, scale in zip(result, reference, scales, strict=True):
            assert field.dtype == dtype
            actual = field[env].astype(float)
            np.testing.assert_array_equal(actual[scale == 0], expected[scale == 0])
            ratio = abs(actual - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
            assert np.all(ratio <= 1)
            peak = max(peak, ratio.max())


@pytest.mark.parametrize('binding,weights,stiffness,damping,error', [
    ([0, 1, 3, 0], [1, 0, 0], 1, 1, IndexError),
    ([0, 1, 2, -1], [1, 0, 0], 1, 1, IndexError),
    ([0, 1, 1, 0], [1, 0, 0], 1, 1, ValueError),
    ([0, 1, 2, 0], [-.5, .5, 1], 1, 1, ValueError),
    ([0, 1, 2, 0], [.5, .5, .5], 1, 1, ValueError),
    ([0, 1, 2, 0], [np.nan, 0, 0], 1, 1, ValueError),
    ([0, 1, 2, 0], [1, 0, 0], -1, 1, ValueError),
    ([0, 1, 2, 0], [1, 0, 0], 1, np.inf, ValueError),
])
def test_invalid_binding(dtype, binding, weights, stiffness, damping, error):
    position, velocity = triangle(dtype)
    args = position, velocity, [binding], weights, position[:, :1], velocity[:, :1], stiffness, damping
    with pytest.raises(error):
        cloth_attachment(*args)
    for field in cloth_attachment(*args, active=False):
        np.testing.assert_array_equal(field, 0)


def test_empty(dtype):
    position, velocity = triangle(dtype)
    result = cloth_attachment(position, velocity, np.empty((0, 4), int), np.empty((0, 3)),
                              position[:, :0], velocity[:, :0], 1, 1)
    assert result.point_force.shape == result.anchor_torque.shape == (1, 0, 3)
    np.testing.assert_array_equal(result.node_force, np.zeros_like(position))


CASES = ['vertex', 'edge', 'interior', 'position', 'velocity', 'toggle', 'rotation', 'shared', 'tail', 'padding']


def _case(case):
    nenv = 129 if case == 'tail' else (1 if case in ('vertex', 'edge', 'interior') else 7)
    rng = np.random.default_rng(112)

    def vectors(count):
        return rng.uniform(-1, 1, (nenv, count, 3)).astype(np.float32)

    bindings = np.array([[0, 1, 2, 0], [3, 2, 1, 1], [1, 4, 3, 0], [2, 0, 1, 0]])
    if nenv == 1:
        bindings = bindings[:1]
    rows = len(bindings)
    weights = rng.dirichlet([1, 2, 3], (nenv, rows)).astype(np.float32)
    data = dict(position=vectors(6), velocity=vectors(6), weights=weights,
                anchor_position=vectors(3), anchor_velocity=vectors(3),
                stiffness=rng.uniform(0.25, 3, (nenv, rows)).astype(np.float32),
                damping=rng.uniform(0.25, 2, (nenv, rows)).astype(np.float32),
                active=np.ones((nenv, rows), bool), offset=vectors(rows), angular_velocity=vectors(3))
    if case == 'vertex':
        weights[:] = [0, 1, 0]
        data['damping'].fill(0)
    if case == 'edge':
        weights[:] = [0.25, 0, 0.75]
        data['stiffness'].fill(0)
    if case in ('position', 'velocity', 'toggle', 'rotation'):
        for field in data.values():
            field[1:] = field[0]
        if case == 'toggle':
            data['active'][1, 0] = False
            data['active'][2] = False
        elif case == 'rotation':
            data['angular_velocity'][1, 0] += [1, -2, 3]
        else:
            data[case][1, 4] += [2, 0.5, -1]
    if case == 'tail':
        data['active'][:] = rng.random((nenv, rows)) > 0.4
        data['active'][-1] = True
        data['position'][-1, 2] += [2, 3, 4]
    if case == 'padding':
        data['active'][:, -1] = False
        for name in ('offset', 'weights', 'stiffness', 'damping'):
            data[name][:, -1] = np.nan
    return dict(bindings=bindings, **data)


def _check(case, data, actual):
    expected = numpy_ref(**data)
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        reference = want.astype(np.float64)
        ratio = (abs(got - reference) / (1 + abs(reference))).max() / (16 * np.finfo(np.float32).eps)
        assert ratio <= 1, (case, name, ratio)
        np.testing.assert_array_equal(got[want == 0], 0)
    if case in ('position', 'velocity', 'toggle', 'rotation'):
        for name in actual._fields:
            field = getattr(actual, name)
            changed = np.flatnonzero((field[0] != field[1]).any(axis=1))
            if name in ('point_position', 'point_velocity'):
                affected = [0] if case == 'toggle' else ([2] if name == 'point_' + case else [])
            elif case == 'rotation':
                affected = [0, 1, 2, 3, 4] if name == 'node_force' else ([0, 2, 3] if name == 'point_force' else [0])
            elif name == 'node_force':
                affected = [0, 1, 2] if case == 'toggle' else [1, 3, 4]
            else:
                affected = [2] if name == 'point_force' and case != 'toggle' else [0]
            np.testing.assert_array_equal(changed, affected, err_msg=name)
    if case == 'toggle':
        for field in actual:
            np.testing.assert_array_equal(field[2], 0)
    if case == 'vertex':
        np.testing.assert_array_equal(actual.point_position, data['position'][:, 1:2])
        np.testing.assert_array_equal(actual.node_force[:, 1], -actual.anchor_force[:, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.cloth.loads.cloth_attachment import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _case(case)
    with simulator_only():
        result = kernel.cloth_attachment(**data)
    _check(case, data, result)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path):
    from neuron_sim.cloth.loads.cloth_attachment import kernel

    data = _case(case)
    nenv, nnode, _ = data['position'].shape
    program = kernel.build(bindings=data['bindings'], nnode=nnode, nanchor=data['anchor_position'].shape[1])
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for batch, args in enumerate(program.batches(SimpleNamespace(nenv=nenv, **data))):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    actual = kernel.ClothAttachment(*(np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)))
    _check(case, data, actual)


@pytest.mark.simulator
def test_nki_broadcast_and_disabled_indices():
    from neuron_sim.cloth.loads.cloth_attachment import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _case('padding')
    data['bindings'][-1] = [-1, -1, -1, 100]
    data.update(weights=[0.25, 0.5, 0.25], offset=0., angular_velocity=0., stiffness=0., damping=2.)
    with simulator_only():
        result = kernel.cloth_attachment(**data, G=2)
    _check('padding', data, result)
    data['active'][1, -1] = True
    with pytest.raises(IndexError):
        kernel.cloth_attachment(**data)


@pytest.mark.simulator
def test_nki_empty():
    from neuron_sim.cloth.loads.cloth_attachment import kernel

    data = _case('vertex')
    data.update(bindings=np.empty((0, 4), int), weights=np.empty((0, 3)),
                active=True, stiffness=1, damping=0, offset=0.)
    for got, want in zip(kernel.cloth_attachment(**data), numpy_ref(**data), strict=True):
        np.testing.assert_array_equal(got, want, strict=True)


@pytest.mark.simulator
def test_nki_reuse():
    from neuron_sim.cloth.loads.cloth_attachment import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _case('shared')
    program = kernel.build(bindings=data['bindings'], nnode=6, nanchor=3)
    with patch.object(kernel, 'build', return_value=program):
        for enabled in (True, False, True):
            data['active'][3, 1] = enabled
            with simulator_only():
                result = kernel.cloth_attachment(**data)
            _check('shared', data, result)
            assert bool(result.point_force[3, 1].any()) == enabled
            data['offset'][3, 1] += [0.5, -1, 0]
            data['weights'][3, 1] = [0.2, 0.3, 0.5]
