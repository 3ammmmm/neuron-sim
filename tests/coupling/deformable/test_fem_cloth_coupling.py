"""Run the same material-point checks on NKI and on lowered trn2 instructions.

Independent dense transfer operators and exact material-point cases.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.deformable.fem_cloth_coupling.reference import fem_cloth_coupling as reference
from neuron_sim.coupling.deformable.fem_cloth_coupling.reference import fem_cloth_coupling
from tests.support import compiled as compile_support


@pytest.fixture(params=(pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)))
def level(request, monkeypatch):
    from neuron_sim.runtime.conv import Kernel

    if request.param == 'level2':
        compile_trn2 = compile_support.namespace()['compile_trn2']

        def compiled(program, *args):
            neff, outputs = compile_trn2(program.function, *args, simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

        monkeypatch.setattr(Kernel, 'simulate_batch', compiled)
    return request.param


def _fields(result):
    return (*result.fem, *result.cloth, *result[2:])


def _face(data):
    vertices = data['cloth_position'][:, data['cloth_nodes']]
    return np.cross(vertices[:, :, 1] - vertices[:, :, 0], vertices[:, :, 2] - vertices[:, :, 0])


def _check(data):
    from neuron_sim.coupling.deformable.fem_cloth_coupling import kernel as device

    normal = data['normal'] if data['normal'] is not None else _face(data)
    expected = reference(**dict(data, normal=normal))
    actual = device.fem_cloth_coupling(**data)
    worst = (0., '', 0)
    absolute = 0.
    for name, got, want in zip(device.BINDING.writes, _fields(actual), _fields(expected), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32, name
        assert np.isfinite(got).all(), name
        error = abs(got.astype(np.float64) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(want.astype(np.float64))))
        assert (ratio <= 1).all(), (name, ratio.max(), got, want)
        if ratio.size and ratio.max() > worst[0]:
            worst = float(ratio.max()), name, int(np.unravel_index(ratio.argmax(), ratio.shape)[0])
        absolute = max(absolute, float(error.max(initial=0)))
    for side in ('fem', 'cloth'):
        result = getattr(actual, side)
        fixed = np.broadcast_to(data.get(side + '_fixed', False), result.position.shape[:2])
        frozen = fixed | (np.asarray(data['dt']) == 0)
        for field in ('position', 'velocity'):
            np.testing.assert_array_equal(getattr(result, field)[frozen].view(np.uint32),
                                          data[side + '_' + field][frozen].view(np.uint32))
        np.testing.assert_array_equal(result.reaction[~fixed].view(np.uint32), 0)
        disabled = ~np.broadcast_to(data.get('active', True), actual.gap.shape[:2])
        for field in (*result[:3], *actual[2:]):
            np.testing.assert_array_equal(field[disabled].view(np.uint32), 0)
    return actual


@pytest.mark.parametrize('count', [7, 129])
def test_nonmatching_weights_and_shared_tets(level, count):
    data = scene(np.float32, count)
    data['normal'] *= np.array([1e-22, 1e20, 1., 3.], np.float32)[None, :, None]
    data['dt'][0] = 0
    data['fem_inv_mass'][0] = np.nan
    result = _check(data)
    assert not np.array_equal(result.cloth.position[0], result.cloth.position[-1])


def test_repeated_corners_and_disabled_padding(level):
    data = pair(np.float32)
    data.update(fem_nodes=[[0, 1, 2, 1], [-1] * 4], fem_weights=[[.25, .125, .25, .375], [np.nan] * 4],
                cloth_nodes=[[2, 0, 1], [90] * 3], active=[True, False], normal_stiffness=[5, np.nan],
                normal=[[0, 0, -4], [np.nan] * 3], fem_fixed=True, cloth_fixed=[False, True, False])
    result = _check(data)
    np.testing.assert_array_equal(result.fem.reaction, [[[-2.5, 0, -3], [-5, 0, -6], [-2.5, 0, -3]]])


@pytest.mark.parametrize('moving', [False, True], ids=['static', 'rigid_motion'])
def test_coincident_anchors(level, moving):
    data = pair(np.float32)
    data.update(cloth_position=np.array([[[1, 1, 0], [2, 2, 0], [3, -1, 0]]], np.float32), normal=None)
    for side in ('fem', 'cloth'):
        position = data[side + '_position']
        spin = np.cross(np.array([1, 2, -3], np.float32), position)
        data[side + '_velocity'] = spin + 2 if moving else np.zeros_like(position)
    result = _check(data)
    for field in (*result[2:], result.fem.node_force, result.cloth.node_force):
        np.testing.assert_array_equal(field, 0)


def test_current_face_two_frames(level):
    from neuron_sim.coupling.deformable.fem_cloth_coupling import kernel as device

    data = pair(np.float32)
    data['normal'] = None
    program = device.build(data['fem_nodes'], data['cloth_nodes'], 3, 3, derive_normal=True)
    with patch.object(device, 'build', return_value=program):
        old_axis = _face(data)
        first = _check(data)
        for side in ('fem', 'cloth'):
            data[side + '_position'] = getattr(first, side).position.copy()
            data[side + '_velocity'] = getattr(first, side).velocity.copy()
        data['cloth_position'][0, 1] += [0, 1, 3]
        data['fem_position'][0, 0] += [.5, 0, -.25]
        data['cloth_weights'] = [.5, .375, .125]
        second = _check(data)
    stale = reference(**dict(data, normal=old_axis))
    assert np.linalg.norm(stale.normal_force - second.normal_force) > 1
    assert not np.array_equal(first.fem.point_position, second.fem.point_position)


def test_rotated_world_frame(level):
    data = pair(np.float32)
    before = reference(**data)
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], np.float32)
    for name in ('fem_position', 'fem_velocity', 'cloth_position', 'cloth_velocity', 'normal'):
        data[name] = np.asarray(data[name], np.float32) @ rotation
    after = _check(data)
    for original, rotated in zip(_fields(before), _fields(after), strict=True):
        np.testing.assert_array_equal(rotated, original @ rotation)


def test_empty_ties_still_advance(level):
    data = pair(np.float32)
    data.update(fem_nodes=np.empty((0, 4), int), cloth_nodes=np.empty((0, 3), int), fem_weights=np.empty((0, 4)))
    result = _check(data)
    np.testing.assert_array_equal(result.cloth.velocity, data['cloth_velocity'])
    np.testing.assert_array_equal(result.cloth.position, data['cloth_position'] + data['dt'] * data['cloth_velocity'])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count):
    rng = np.random.default_rng(912)

    def field(*shape):
        return rng.uniform(-0.5, 0.5, (count, *shape)).astype(dtype)

    return dict(
        fem_position=field(8, 3), fem_velocity=field(8, 3),
        fem_nodes=np.array([[6, 2, 4, 0], [1, 4, 2, 5], [6, 2, 4, 0], [3, 5, 1, 2]]),
        fem_weights=np.array([[.1, .3, .2, .4], [0, .25, .75, 0], [0, 0, 0, 1], [.2, .1, .4, .3]], dtype),
        cloth_position=field(6, 3), cloth_velocity=field(6, 3),
        cloth_nodes=np.array([[2, 4, 1], [0, 1, 4], [4, 3, 0], [2, 4, 1]]),
        cloth_weights=rng.dirichlet([1, 2, 3], (count, 4)).astype(dtype),
        normal=field(4, 3), normal_stiffness=1.5 + field(4), tangent_stiffness=.75 + field(4),
        normal_damping=.625 + field(4), tangent_damping=1.25 + field(4),
        fem_inv_mass=1 + field(8), cloth_inv_mass=2 + field(6), dt=.0625 + field(1) / 16,
        fem_fixed=field(8) > .3, cloth_fixed=field(6) < -.3, active=field(4) > -.35,
    )


def dense_operator(data, side):
    count, size = data[side + '_position'].shape[:2]
    nodes = data[side + '_nodes']
    weights = np.broadcast_to(data[side + '_weights'], (count, *nodes.shape))
    matrix = np.zeros((count, len(nodes), size))
    for row, corners in enumerate(nodes):
        for slot, node in enumerate(corners):
            matrix[:, row, node] += weights[:, row, slot]
    return matrix * data['active'][..., None]


def check_dense(data):
    result = fem_cloth_coupling(**data)
    dtype = data['fem_position'].dtype
    ratios = []

    def check(actual, expected):
        assert actual.dtype == dtype and actual.shape == expected.shape
        bound = 16 * np.finfo(dtype).eps * (1 + abs(expected))
        ratio = abs(actual.astype(np.float64) - expected) / bound
        assert np.all(ratio <= 1), ratio.max()
        ratios.append(ratio.max())

    fem, cloth = (dense_operator(data, side) for side in ('fem', 'cloth'))
    gap = cloth @ data['cloth_position'] - fem @ data['fem_position']
    speed = cloth @ data['cloth_velocity'] - fem @ data['fem_velocity']
    check(result.gap, gap)
    check(result.relative_velocity, speed)
    axis = data['normal'].astype(np.float64)
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    projector = axis[..., :, None] @ axis[..., None, :]
    force = np.zeros_like(gap)
    for name, matrix in [('normal', projector), ('tangent', np.eye(3) - projector)]:
        displacement = (matrix @ gap[..., None])[..., 0]
        velocity = (matrix @ speed[..., None])[..., 0]
        load = data[name + '_stiffness'][..., None] * displacement + data[name + '_damping'][..., None] * velocity
        check(getattr(result, name + '_gap'), displacement)
        check(getattr(result, name + '_velocity'), velocity)
        check(getattr(result, name + '_force'), load)
        force += load

    for name, operator, point_force in [('fem', fem, force), ('cloth', cloth, -force)]:
        side = getattr(result, name)
        position, velocity = data[name + '_position'], data[name + '_velocity']
        fixed = data[name + '_fixed']
        check(side.point_position, operator @ position)
        check(side.point_velocity, operator @ velocity)
        check(side.point_force, point_force)
        load = operator.swapaxes(1, 2) @ point_force
        check(side.node_force, load)
        check(side.reaction, np.where(fixed[..., None], -load, 0))
        step = np.where(fixed, 0, data['dt']).astype(np.float64)[..., None]
        updated = velocity + step * (load * data[name + '_inv_mass'][..., None])
        check(side.velocity, updated)
        check(side.position, position + step * updated)
        assert_array_equal(side.velocity[fixed], velocity[fixed])
        assert_array_equal(side.position[fixed], position[fixed])
        assert_array_equal(side.reaction[~fixed], 0)
        assert_array_equal(side.point_force[~data['active']], 0)
        assert_array_equal(side.node_force[:, -1], 0)
    return result, max(ratios)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_dense_shared_nonmatching(dtype, count):
    data = scene(dtype, count)
    data['active'][0] = True
    result, ratio = check_dense(data)
    assert_array_equal(result.fem.point_force, -result.cloth.point_force)


def test_change_frame_and_withdraw(dtype):
    data = scene(dtype, 7)
    data['active'][:] = True
    first, ratio = check_dense(data)
    for name in ('fem', 'cloth'):
        side = getattr(first, name)
        data[name + '_position'] = side.position
        data[name + '_velocity'] = side.velocity
    data['active'][:, ::2] = False
    data['normal'] = np.roll(data['normal'], 1, axis=-1)
    data['dt'] *= 2
    second, next_ratio = check_dense(data)
    assert_array_equal(second.normal_force[:, ::2], 0)
    assert_array_equal(second.tangent_force[:, ::2], 0)
    data['active'][:] = False
    data['normal'][:] = np.nan
    data['fem_nodes'][:] = -1
    data['cloth_weights'][:] = np.nan
    last = fem_cloth_coupling(**data)
    for name in ('fem', 'cloth'):
        side = getattr(last, name)
        for field in side[:5]:
            assert_array_equal(field, 0)
        assert_array_equal(side.velocity, data[name + '_velocity'])
        step = np.where(data[name + '_fixed'], 0, data['dt'])
        assert_array_equal(side.position, data[name + '_position'] + step[..., None] * side.velocity)


def pair(dtype):
    vertices = np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0]]], dtype)
    return dict(
        fem_position=vertices, fem_velocity=np.zeros_like(vertices), fem_nodes=[[0, 1, 2]], fem_weights=[.25, .5, .25],
        cloth_position=vertices + np.array([1, -2, 3], dtype),
        cloth_velocity=np.full_like(vertices, [2, 1, -1]), cloth_nodes=[[2, 0, 1]], cloth_weights=[.25, .25, .5],
        normal=[0, 0, -4], normal_stiffness=5, tangent_stiffness=2, normal_damping=3, tangent_damping=4,
        fem_inv_mass=.5, cloth_inv_mass=2, dt=.125,
    )


@pytest.mark.parametrize('fixed', ['fem', 'cloth'])
def test_one_fixed_side(dtype, fixed):
    data = pair(dtype)
    data[fixed + '_fixed'] = True
    result = fem_cloth_coupling(**data)
    assert_array_equal(result.fem.point_position, [[[2, 1, 0]]])
    assert_array_equal(result.cloth.point_position, [[[3, -1, 3]]])
    assert_array_equal(result.normal_force, [[[0, 0, 12]]])
    assert_array_equal(result.tangent_force, [[[10, 0, 0]]])
    nodal = np.array([[[2.5, 0, 3], [5, 0, 6], [2.5, 0, 3]]], dtype)
    for name, load in [('fem', nodal), ('cloth', -nodal)]:
        side = getattr(result, name)
        assert_array_equal(side.node_force, load)
        assert_array_equal(side.reaction, -load if name == fixed else 0)
        step = 0 if name == fixed else .125
        expected = data[name + '_velocity'] + step * data[name + '_inv_mass'] * load
        assert_array_equal(side.velocity, expected)
        assert_array_equal(side.position, data[name + '_position'] + step * expected)


def test_common_rigid_motion(dtype):
    data = pair(dtype)
    data['cloth_position'] = np.array([[[1, 1, 0], [2, 2, 0], [3, -1, 0]]], dtype)
    for name in ('fem', 'cloth'):
        data[name + '_velocity'] = np.cross(np.array([1, 2, -3], dtype), data[name + '_position']) + 2
    result = fem_cloth_coupling(**data)
    for field in result[2:]:
        assert_array_equal(field, 0)
    for side in (result.fem, result.cloth):
        assert_array_equal(side.point_position, [[[2, 1, 0]]])
        assert_array_equal(side.node_force, 0)


def test_rotated_frame(dtype):
    data = pair(dtype)
    original = fem_cloth_coupling(**data)
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype)
    for field in ('fem_position', 'fem_velocity', 'cloth_position', 'cloth_velocity', 'normal'):
        data[field] = np.asarray(data[field], dtype) @ rotation
    rotated = fem_cloth_coupling(**data)
    for before, after in zip((*original.fem, *original.cloth, *original[2:]),
                             (*rotated.fem, *rotated.cloth, *rotated[2:]), strict=True):
        assert_array_equal(after, before @ rotation)


def test_repeated_node_and_padded_neighbor(dtype):
    data = pair(dtype)
    data.update(fem_nodes=[[0, 1, 2, 1], [-1] * 4], fem_weights=[.25, .125, .25, .375],
                cloth_nodes=[[2, 0, 1], [-1] * 3], active=[True, False], normal_stiffness=[5, np.nan])
    result = fem_cloth_coupling(**data)
    assert_array_equal(result.fem.point_force, [[[10, 0, 12], [0, 0, 0]]])
    assert_array_equal(result.fem.node_force, [[[2.5, 0, 3], [5, 0, 6], [2.5, 0, 3]]])
    assert_array_equal(result.cloth.node_force, -result.fem.node_force)


def test_damping_only_zero_step(dtype):
    data = pair(dtype)
    data.update(normal_stiffness=0, tangent_stiffness=0, dt=0)
    result = fem_cloth_coupling(**data)
    assert_array_equal(result.fem.point_force, [[[8, 4, -3]]])
    for name in ('fem', 'cloth'):
        side = getattr(result, name)
        assert_array_equal(side.position, data[name + '_position'])
        assert_array_equal(side.velocity, data[name + '_velocity'])


def test_empty_bindings(dtype):
    data = pair(dtype)
    data.update(fem_nodes=np.empty((0, 4), int), cloth_nodes=np.empty((0, 3), int), fem_weights=np.empty((0, 4)))
    result = fem_cloth_coupling(**data)
    assert result.gap.shape == (1, 0, 3)
    assert_array_equal(result.fem.node_force, 0)
    assert_array_equal(result.cloth.node_force, 0)
    assert_array_equal(result.cloth.position, data['cloth_position'] + .125 * data['cloth_velocity'])


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('normal', [0, 0, 0], ValueError), ('normal_damping', -1, ValueError),
    ('fem_nodes', [[-1, 1, 2]], IndexError), ('cloth_nodes', [[0, 3, 2]], IndexError),
    ('fem_weights', [.25, .25, .25], ValueError), ('cloth_weights', [0, np.nan, 1], ValueError),
])
def test_invalid_active_binding(dtype, field, value, error):
    data = pair(dtype)
    data[field] = value
    with pytest.raises(error):
        fem_cloth_coupling(**data)
