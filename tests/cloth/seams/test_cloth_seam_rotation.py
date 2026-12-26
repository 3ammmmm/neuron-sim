"""Independent ray transport, virtual work and balance checks for cloth seams, then the kernel against the reference.

The kernel cases compare all seam outputs on the NKI and trn2 instruction simulators.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_seam_rotation.reference import cloth_seam_rotation
from neuron_sim.cloth.seams.cloth_seam_rotation.reference import cloth_seam_rotation as numpy_ref
from tests.support import compiled


def _check(actual, expected, scale=None):
    assert actual.shape == np.shape(expected)
    if actual.dtype == np.float64:
        np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-9)
    else:
        assert actual.dtype == np.float32
        bound = 16 * np.finfo(np.float32).eps * (1 + (np.abs(expected) if scale is None else scale))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1


def _unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _inner(first, second):
    return np.einsum('...i,...i->...', first, second)


def _rays(points):
    base, end, interior = np.moveaxis(points, -2, 0)
    tangent = _unit(end - base)
    arm = interior - base
    ray = _unit(arm - _inner(tangent, arm)[..., None] * tangent)
    ray[..., 1, :] *= -1
    first, second = np.moveaxis(tangent, -2, 0)
    second[_inner(first, second) < 0] *= -1
    left, right = np.moveaxis(ray, -2, 0)
    rot = np.cross(first, second)
    delta = np.cross(rot, left)
    moved = left + delta + np.cross(rot, delta) / (1 + _inner(first, second))[..., None]
    angle = np.arctan2(_inner(np.cross(moved, right), second), _inner(moved, right))
    return angle, tangent, np.cross(tangent, ray)


def _derivative(function, values, index):
    step = 1e-4
    shift = np.zeros_like(values)
    shift[index] = step
    small = function(values + shift) - function(values - shift)
    large = function(values + 2 * shift) - function(values - 2 * shift)
    return (8 * small - large) / (12 * step)


def _mesh(count, dtype, reverse):
    rng = np.random.default_rng(290)
    base = [[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0],
            [0, 0, .1], [1, .1, 0], [2, .2, 0], [0, -1, -.6], [1, -1, -.4], [2, -1, -.3]]
    position = (base + rng.uniform(-.06, .06, (count, 10, 3))).astype(dtype)
    velocity = rng.normal(0, .15, position.shape).astype(dtype)
    edges = np.array([[[[0, 1], [0, 1], [2, 3]], [[4, 5], [5, 6], [7, 8]]],
                      [[[0, 1], [0, 1], [2, 3]], [[4, 5], [5, 6], [8, 9]]]])
    coord = np.array([[[.05, .58, .3], [.1, .16, .6]], [[.41, .94, .7], [.82, .88, .4]]], dtype)
    if reverse:
        edges[:, 1] = edges[:, 1, :, ::-1]
        coord[:, 1] = 1 - coord[:, 1]
        edges[:, 1, :2] = edges[:, 1, 1::-1]
        coord[:, 1, :2] = coord[:, 1, 1::-1]
    return position, velocity, edges, coord


def _matrix(edges, coord, nodes):
    basis = np.eye(nodes)
    fraction = coord.astype(float)[..., None]
    return (1 - fraction) * basis[edges[..., 0]] + fraction * basis[edges[..., 1]]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('reverse', [False, True])
def test_material_frames(dtype, count, reverse):
    position, velocity, edges, coord = _mesh(count, dtype, reverse)
    target = np.linspace(-.2, .3, count, dtype=dtype)[:, None]
    stiffness = np.array([1.25, .75], dtype)
    damping = np.array([.25, .5], dtype)
    fixed = np.arange(10) % 3 == 0
    result = cloth_seam_rotation(position, velocity, edges, coord, target, stiffness, damping, fixed)
    assert all(value.dtype == dtype for value in result[:-1])
    assert result.valid.dtype == np.bool_ and result.valid.all()
    matrix = _matrix(edges, coord, 10)
    points = np.einsum('sijp,epk->esijk', matrix, position)
    speeds = np.einsum('sijp,epk->esijk', matrix, velocity)
    angle, tangent, normal = _rays(points)
    gradient = np.empty_like(points)
    for index in np.ndindex(2, 3, 3):
        gradient[(..., *index)] = _derivative(lambda state: _rays(state)[0], points, (..., *index))
    rate = (gradient * speeds).sum(axis=(2, 3, 4))
    error = angle - target
    force = -(stiffness * error + damping * rate)[..., None, None, None] * gradient
    moment = np.cross(points, force).sum(axis=3)
    loads = np.einsum('sijp,esijk->epk', matrix, force)
    scale = np.einsum('sijp,esijk->epk', matrix, abs(force))
    for actual, reference in zip(result[:8], (tangent, normal, angle, rate, .5 * stiffness * error**2,
                                             damping * rate**2, moment, force), strict=True):
        _check(actual, reference)
    _check(result.node_force, loads, scale)
    np.testing.assert_array_equal(result.reaction, np.where(fixed[:, None], -result.node_force, 0))


@pytest.mark.parametrize('reverse', [False, True])
def test_energy_gradient_and_reaction_moment(reverse):
    position, velocity, edges, coord = _mesh(7, np.float64, reverse)
    matrix = _matrix(edges, coord, 10)
    result = cloth_seam_rotation(position, velocity, edges, coord, -.4, 1.5, fixed=True)

    def energy(state):
        angle = _rays(np.einsum('sijp,epk->esijk', matrix, state))[0]
        return .75 * ((angle + .4)**2).sum(axis=1)

    for node, axis in np.ndindex(10, 3):
        index = (slice(None), node, axis)
        _check(result.node_force[index], -_derivative(energy, position, index))
    points = np.einsum('sijp,epk->esijk', matrix, position)
    _check(np.cross(points, result.point_force).sum(axis=3), result.moment)
    _check(result.moment[:, :, 0], -result.moment[:, :, 1])
    for side, nodes in enumerate((slice(0, 4), slice(4, 10))):
        reaction = result.reaction[:, nodes]
        _check(reaction.sum(axis=1), np.zeros((7, 3)))
        _check(np.cross(position[:, nodes], reaction).sum(axis=1), -result.moment[:, :, side].sum(axis=1))


def test_rigid_motion_and_damping_power():
    position, velocity, edges, coord = _mesh(7, np.float64, True)
    rotation, _ = np.linalg.qr(np.random.default_rng(29).normal(size=(7, 3, 3)))
    moved = position @ rotation + [3, -4, 1]
    rigid = np.cross([.5, -.4, .6], moved) + [1, 2, 3]
    base = cloth_seam_rotation(position, velocity, edges, coord, .2, 0, 2)
    result = cloth_seam_rotation(moved, velocity @ rotation + rigid, edges, coord, .2, 0, 2)
    _check(result.angle, base.angle)
    _check(result.angular_velocity, base.angular_velocity)
    _check(result.node_force, base.node_force @ rotation)
    _check((base.node_force * velocity).sum(axis=(1, 2)), -base.dissipation.sum(axis=1))
    still = cloth_seam_rotation(moved, rigid, edges, coord, stiffness=0, damping=2)
    _check(still.node_force, np.zeros_like(position))


def _hinge(angle, dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -np.cos(angle), -np.sin(angle)]]], dtype)
    indices = np.array([[[0, 1, 2], [1, 0, 3]]])
    return position, np.repeat(indices[..., None], 2, axis=-1)


@pytest.mark.parametrize('segments', [1, 2, 5])
@pytest.mark.parametrize('swap', [False, True])
def test_subdivision_and_side_order(segments, swap):
    position, edges = _hinge(.7, np.float32)
    row = np.zeros((segments + 1, 3), np.float32)
    row[:, 0] = np.linspace(0, 1, segments + 1)
    position = np.concatenate((position, row[None], row[None] + position[:, 3:4]), axis=1)
    last = 4 + segments
    edges[0, 1] = [[5, 4], [last, last - 1], [last + 1, last + 2]]
    coord = np.array([[[0, 0, 0], [.875, .125, .25]]], np.float32)
    if swap:
        edges, coord = edges[:, ::-1], coord[:, ::-1]
    result = cloth_seam_rotation(position, np.zeros_like(position), edges, coord, target_angle=.2, fixed=True)
    angle = -.7 if swap else .7
    _check(result.angle, np.array([[angle]]))
    for side, nodes in enumerate((slice(4), slice(4, None))):
        moment = np.cross(position[:, nodes].astype(float), result.reaction[:, nodes]).sum(axis=1)
        expected = (angle - .2) * (1 if side == swap else -1)
        _check(result.moment[:, 0, side ^ swap], np.array([[expected, 0, 0]]))
        np.testing.assert_allclose(moment, [[-expected, 0, 0]], rtol=0, atol=16 * np.finfo(np.float32).eps)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_across_cut(dtype, sign):
    previous = None
    target = dtype(sign * (np.pi - .2))
    for offset in [-.15, -.03, .08, .25]:
        position, edges = _hinge(sign * (np.pi + offset), dtype)
        velocity = np.zeros_like(position)
        velocity[:, 3] = np.cross([sign * .5, 0, 0], position[:, 3])
        result = cloth_seam_rotation(position, velocity, edges, 0, target, 1.5, .25, previous_angle=previous)
        previous = result.angle
        angle = sign * (np.pi + offset)
        torque = 1.5 * (angle - float(target)) + .125 * sign
        _check(result.angle, np.array([[angle]]))
        _check(result.angular_velocity, np.array([[.5 * sign]]))
        _check(result.moment, np.array([[[[torque, 0, 0], [-torque, 0, 0]]]]))
        _check(result.energy, np.array([[.75 * (angle - float(target))**2]]))
        _check(result.node_force[:, 2, 2], np.array([torque]))
        _check(result.node_force.sum(axis=1), np.zeros((1, 3)))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_release_and_collapsed_frames(dtype):
    position, edges = _hinge(.6, dtype)
    position = position.repeat(5, axis=0)
    position[1, 1] = position[1, 0]
    position[2, 2] = [2, 0, 0]
    position[3, 3] = [1, 0, 0]
    position[4] = np.nan
    with np.errstate(all='raise'):
        result = cloth_seam_rotation(position, np.ones_like(position), edges, .5, .2, 1, 1,
                                     active=(np.arange(5) < 4)[:, None], fixed=True)
    np.testing.assert_array_equal(result.valid[:, 0], [True, False, False, False, False])
    assert result.energy[0, 0] > 0
    for value in result[:-1]:
        np.testing.assert_array_equal(value[1:], 0)


def test_empty():
    position = np.zeros((7, 3, 3))
    result = cloth_seam_rotation(position, position, np.empty((0, 2, 3, 2), int), 0)
    assert result.moment.shape == (7, 0, 2, 3)
    np.testing.assert_array_equal(result.node_force, position)


LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=(pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)))
def launch(request, tmp_path_factory):
    from tests.support.kernel_contract_checks import simulator_only

    def run(program, *args):
        assert program.sbuf_peak <= 212984
        if request.param == 'nki':
            with simulator_only():
                outputs = program.simulate_batch(*args)
        else:
            tools = compiled.namespace()
            folder = tmp_path_factory.mktemp('rotation')
            neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        assert all(value.dtype == np.float32 for value in outputs[:-1])
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [-1, 0, 1]).all()
        return outputs

    return run


def _kernel_check(launch, inputs):
    from neuron_sim.cloth.seams.cloth_seam_rotation import kernel

    expected = numpy_ref(**inputs)
    result = kernel.cloth_seam_rotation(**inputs, launch=launch)
    assert result._fields == expected._fields
    np.testing.assert_array_equal(result.valid, expected.valid, strict=True)
    edges = inputs['edges']
    coord = np.broadcast_to(np.asarray(inputs['coordinate'], np.float32), edges.shape[:-1])
    weights = np.stack((1 - coord, coord), axis=-1)
    sums = np.zeros_like(expected.node_force, dtype=np.float64)
    terms = weights[..., None] * expected.point_force[..., None, :].astype(np.float64)
    np.add.at(sums, (slice(None), edges), np.abs(terms))
    ratios = {}
    for name in result._fields[:-1]:
        actual, target = getattr(result, name), getattr(expected, name)
        assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
        assert np.isfinite(actual).all()
        if name in ('node_force', 'reaction'):
            scale = sums
            np.testing.assert_array_equal(actual[~sums.any(axis=-1)], 0.)
        else:
            scale = np.abs(target.astype(np.float64))
            np.testing.assert_array_equal(actual[~expected.valid], 0.)
        error = np.abs(actual.astype(np.float64) - target)
        ratio = error / ((1 + scale) * LIMIT)
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1., (name, ratios[name], np.unravel_index(ratio.argmax(), ratio.shape))
    fixed = np.broadcast_to(inputs['fixed'], result.node_force.shape[:2])
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0.)
    return result


def _kernel_hinge(count):
    base = np.array([[0, 0, 0], [2, 0, 0], [.5, 1, 0], [1, -1, -.75]], np.float32)
    position = np.tile(base, (count, 1, 1))
    velocity = np.zeros_like(position)
    velocity[:, 3, 2] = -.5
    edges = np.repeat(np.array([[[0, 1, 2], [0, 1, 3]]])[..., None], 2, axis=-1)
    return dict(position=position, velocity=velocity, edges=edges, coordinate=0., target_angle=.125,
                stiffness=1.25, damping=.25, fixed=[True, False, True, False])


def test_signed_response(launch):
    result = _kernel_check(launch, _kernel_hinge(1))
    assert result.angle.item() > 0 and result.angular_velocity.item() > 0
    assert result.energy.item() > 0 and result.dissipation.item() > 0
    np.testing.assert_array_equal(result.moment[:, :, 0], -result.moment[:, :, 1])


def test_reversed_damping(launch):
    inputs = _kernel_hinge(7)
    inputs['edges'][:, 1, :2] = inputs['edges'][:, 1, 1::-1]
    inputs['velocity'][:, 3, 2] = np.arange(-3, 4) * .25
    inputs['stiffness'] = 0.
    result = _kernel_check(launch, inputs)
    np.testing.assert_array_equal(result.energy, 0.)
    np.testing.assert_array_equal(result.node_force, -result.node_force[::-1])
    assert result.dissipation[0, 0] > 0


def test_release_and_degeneracy(launch):
    inputs = _kernel_hinge(7)
    inputs['active'] = np.arange(7)[:, None] != 0
    inputs['position'][0] = np.nan
    inputs['position'][1, 1] = 0.
    inputs['position'][2, 2] = [1., 0., 0.]
    inputs['position'][3, 3] = [1., 0., 0.]
    inputs['velocity'][:4] = np.nan
    inputs['target_angle'] = np.where(np.arange(7)[:, None] < 4, np.nan, .25)
    result = _kernel_check(launch, inputs)
    np.testing.assert_array_equal(result.valid[:, 0], np.arange(7) >= 4)
    np.testing.assert_array_equal(result.node_force[:4], 0.)


def test_angle_history(launch):
    inputs = _kernel_hinge(7)
    inputs['position'][:, 3, 1] = 1.
    inputs['position'][:, 3, 2] = np.linspace(-.25, .25, 7)
    inputs['previous_angle'] = np.full((7, 1), 3 * np.pi, np.float32)
    inputs['target_angle'] = np.array([-17., 12., 0., 0., 2.**40, -3., 3.], np.float32)[:, None]
    result = _kernel_check(launch, inputs)
    assert np.all(np.diff(result.angle[:, 0]) > 0)
    assert result.moment[3, 0, 0, 0] > 0


@pytest.mark.simulator
def test_invalid_material(launch):
    from neuron_sim.cloth.seams.cloth_seam_rotation import kernel

    inputs = _kernel_hinge(7)
    inputs['damping'] = np.array([0., .1, .2, .3, .4, .5, -.1], np.float32)[:, None]
    with pytest.raises(ValueError, match='nonnegative'):
        numpy_ref(**inputs)
    with pytest.raises(ValueError, match='nonnegative'):
        kernel.cloth_seam_rotation(**inputs, launch=launch)


@pytest.mark.parametrize('count, reverse', [(7, True), (129, False)])
def test_nonmatching_shared_nodes(launch, count, reverse):
    rng = np.random.default_rng(129)
    base = [[0, 0, 0], [3, 0, 0], [.5, 1, .2], [2, 1.5, 0], [0, 0, .1], [1.5, .2, .1],
            [3, .1, 0], [.25, -1, -.5], [1.5, -1.5, 0], [2.75, -1, .2]]
    position = (base + rng.uniform(-.1, .1, (count, 10, 3))).astype(np.float32)
    edges = np.array([[[[0, 1], [0, 1], [2, 3]], [[4, 5], [5, 6], [7, 8]]],
                      [[[0, 1], [0, 1], [2, 3]], [[4, 5], [5, 6], [8, 9]]]])
    coordinate = np.array([[[0., .6, .25], [.1, .2, .4]], [[.4, 1., .75], [.8, .9, .6]]], np.float32)
    if reverse:
        edges[1, 1, :2] = edges[1, 1, 1::-1]
        coordinate[1, 1, :2] = coordinate[1, 1, 1::-1]
    inputs = dict(position=position, velocity=rng.normal(0, .2, position.shape).astype(np.float32),
                  edges=edges, coordinate=coordinate, fixed=rng.random((count, 10)) < .3,
                  active=rng.random((count, 2)) > .1, stiffness=[1.5, .75], damping=[.25, .5],
                  target_angle=rng.uniform(-.5, .5, (count, 2)).astype(np.float32))
    result = _kernel_check(launch, inputs)
    assert result.valid.all(axis=1).any() and np.any(result.reaction)
