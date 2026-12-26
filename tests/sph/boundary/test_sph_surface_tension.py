"""Scalar and geometric checks of the SPH free-surface step.

Independently launch both simulators against the reference.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_density import reference as sph_density
from neuron_sim.sph.boundary.sph_surface_tension.reference import sph_surface_tension
from neuron_sim.sph.boundary.sph_surface_tension.reference import sph_surface_tension as numpy_ref
from tests.support import compiled

CASES = ('pair', 'empty', 'disabled', 'heterogeneous', 'mixed', 'directed', 'duplicate', 'support',
         'threshold', 'equal', 'below', 'withdrawn', 'stationary', 'invalid', 'nonfinite', 'tail')


def scene(dtype, points, nenv=1):
    pos = np.tile(np.asarray(points, dtype=dtype), (nenv, 1, 1))
    mass = np.ones(pos.shape[:2], dtype=dtype)
    ids = np.broadcast_to(np.arange(len(points)), (*mass.shape, len(points))).copy()
    return dict(pos=pos, vel=np.zeros_like(pos), mass=mass, density=mass.copy(), valid=mass.astype(bool),
                neighbor_id=ids, neighbor_valid=np.ones_like(ids, bool), smoothing_length=1,
                surface_tension=0.25, dt=0.125)


def scalar_step(data):
    """Evaluate directed rows component by component, using the dimensional Poly6 derivative."""
    pos = data['pos']
    dtype = pos.dtype.type
    radius = dtype(data['smoothing_length'])
    coefficient = dtype(1890 / (64 * math.pi)) / radius**9
    gradient = np.zeros_like(pos)
    normal = np.zeros_like(pos)
    curvature = np.zeros_like(data['mass'])
    surface = np.zeros_like(curvature, bool)
    force = np.zeros_like(pos)
    velocity = data['vel'].copy()
    position = pos.copy()
    for env, frame in enumerate(pos):
        step = data['dt'][env]
        rows = []
        for center, point in enumerate(frame):
            row = []
            for slot, other in enumerate(data['neighbor_id'][env, center]):
                if not data['neighbor_valid'][env, center, slot] or center == other:
                    continue
                offset = [frame[other, axis] - point[axis] for axis in range(3)]
                gap = radius**2 - sum(value * value for value in offset)
                if gap <= 0:
                    continue
                slope = coefficient * gap * gap * (data['mass'][env, other] / data['density'][env, other])
                contribution = [slope * value for value in offset]
                row.append((other, contribution))
                for axis in range(3):
                    gradient[env, center, axis] += contribution[axis]
            rows.append(row)
            length = dtype(math.sqrt(sum(value * value for value in gradient[env, center])))
            if length > 0:
                surface[env, center] = True
                for axis in range(3):
                    normal[env, center, axis] = gradient[env, center, axis] / length
        for center, row in enumerate(rows):
            for other, contribution in row:
                if surface[env, center] and surface[env, other]:
                    curvature[env, center] -= sum(
                        (normal[env, other, axis] - normal[env, center, axis]) * contribution[axis]
                        for axis in range(3))
            mass = data['mass'][env, center]
            volume = mass / data['density'][env, center]
            for axis in range(3):
                index = env, center, axis
                force[index] = data['surface_tension'] * volume * curvature[env, center] * gradient[index]
                velocity[index] += step * (force[index] / mass)
                position[index] += step * velocity[index]
    return dict(gradient=gradient, surface=surface, curvature=curvature, force=force, pos=position, vel=velocity)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_directed_rows(dtype, nenv):
    data = scene(dtype, [[0, 0, 0], [0.5, 0, 0], [0, 0.75, -0.25], [-0.5, 0, 0.25], [3, 0, 0]], nenv)
    data['smoothing_length'] = 2
    data['mass'][:] = [2, 1, 4, 0.5, 1]
    data['density'][:] = [4, 8, 2, 1, 2]
    data['vel'][:] = [0.5, 0.25, -0.125]
    data['pos'][:, 1, 1] = (np.arange(nenv) % 8) / 16
    data['dt'] = (1 + np.arange(nenv, dtype=dtype)) / 256
    ids = np.array([[3, 2, 1], [2, -1, 0], [0, 1, 4], [1, 0, -1], [-1, -1, -1]])
    data['neighbor_id'] = np.tile(ids, (nenv, 1, 1))
    data['neighbor_valid'] = data['neighbor_id'] >= 0
    expected = scalar_step(data)
    result = sph_surface_tension(**data)
    for field, values in expected.items():
        np.testing.assert_array_equal(result[field], values, strict=True, err_msg=field)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_flat_patch(dtype):
    data = scene(dtype, [[col, row, 0] for row in range(3) for col in range(5)])
    data['smoothing_length'] = 1.25
    result = sph_surface_tension(**data)
    assert result['surface'][0, 2]
    assert result['gradient'][0, 2, 1] > 0
    np.testing.assert_array_equal(result['gradient'][0, 2, [0, 2]], 0)
    assert result['curvature'][0, 2] == 0
    np.testing.assert_array_equal(result['force'][0, 2], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_octahedron(dtype):
    axes = np.eye(3) / 2
    data = scene(dtype, np.vstack(([0, 0, 0], axes, -axes)))
    data['neighbor_id'], data['neighbor_valid'], data['density'] = sph_density.run(
        data['pos'], data['mass'], data['valid'], 1)
    with np.errstate(all='raise'):
        result = sph_surface_tension(**data)
    np.testing.assert_array_equal(result['surface'], [[False] + [True] * 6])
    for field in ('gradient', 'curvature', 'force', 'vel', 'pos'):
        np.testing.assert_array_equal(result[field][0, 0], 0)
    assert np.all(result['curvature'][0, 1:] > 0)
    for field in ('gradient', 'force', 'vel'):
        vectors = result[field][0, 1:]
        assert np.all(np.sum(vectors * data['pos'][0, 1:], axis=1) < 0)
        np.testing.assert_array_equal(np.cross(vectors, data['pos'][0, 1:]), 0)
    assert np.all(np.linalg.norm(result['pos'][0, 1:], axis=1) < 0.5)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_concave_pair(dtype):
    data = scene(dtype, [[-0.25, 0, 0], [0.25, 0, 0], [-0.75, 0, 0], [0.75, 0, 0]])
    data['mass'][0, 2:] = 2
    data['neighbor_valid'][0, 2:] = False
    result = sph_surface_tension(**data)
    magnitude = dtype(945 / (32 * math.pi)) * 0.75 * 0.75 * 0.5
    np.testing.assert_array_equal(result['gradient'][0, :, 0], [-magnitude, magnitude, 0, 0])
    np.testing.assert_array_equal(result['curvature'][0], [-2 * magnitude, -2 * magnitude, 0, 0])
    assert result['force'][0, 0, 0] > 0 > result['force'][0, 1, 0]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rotation(dtype):
    data = scene(dtype, [[0, 0, 0], [0.5, 0.25, 0], [-0.25, 0.5, 0.25]])
    data['vel'][:] = [1, -2, 0.5]
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype)
    reference = sph_surface_tension(**data)
    assert np.any(reference['force'])
    for field in ('pos', 'vel'):
        data[field] = data[field] @ rotation
    rotated = sph_surface_tension(**data)
    for field in ('gradient', 'force', 'pos', 'vel'):
        np.testing.assert_array_equal(rotated[field], reference[field] @ rotation)
    for field in ('surface', 'curvature'):
        np.testing.assert_array_equal(rotated[field], reference[field])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('points', [[[0, 0, 0]], [[0, 0, 0]] * 2, [[0, 0, 0], [1, 0, 0], [3, 0, 0]]])
def test_zero_gradient(dtype, points):
    data = scene(dtype, points)
    with np.errstate(all='raise'):
        result = sph_surface_tension(**data)
    for field in ('gradient', 'surface', 'curvature', 'force', 'vel'):
        np.testing.assert_array_equal(result[field], 0)
    np.testing.assert_array_equal(result['pos'], data['pos'])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_threshold(dtype):
    data = scene(dtype, [[0, 0, 0], [0.5, 0, 0]])
    magnitude = dtype(945 / (32 * math.pi)) * 0.75 * 0.75 * 0.5
    result = sph_surface_tension(**data, gradient_threshold=magnitude)
    np.testing.assert_array_equal(result['gradient'][0, :, 0], [magnitude, -magnitude])
    np.testing.assert_array_equal(result['surface'], False)
    np.testing.assert_array_equal(result['force'], 0)
    result = sph_surface_tension(**data, gradient_threshold=np.nextafter(magnitude, dtype(0)))
    np.testing.assert_array_equal(result['curvature'], 2 * magnitude)
    np.testing.assert_array_equal(result['force'][0, :, 0], result['gradient'][0, :, 0] * (0.5 * magnitude))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('disabled', ['surface_tension', 'dt'])
def test_disabled(dtype, disabled):
    data = scene(dtype, [[0, 0, 0], [0.5, 0, 0]])
    data['vel'][:] = [1, -2, 3]
    data[disabled] = 0
    result = sph_surface_tension(**data)
    assert np.all(result['curvature'] > 0)
    assert bool(np.any(result['force'])) == (disabled == 'dt')
    np.testing.assert_array_equal(result['vel'], data['vel'])
    np.testing.assert_array_equal(result['pos'], data['pos'] + data['dt'] * data['vel'])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('field', 'value'), [('mass', 0), ('density', -1), ('density', np.nan), ('valid', False)])
def test_excluded_particle(dtype, field, value):
    data = scene(dtype, [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]])
    data[field][0, 2] = value
    data['vel'][0, 2] = 1
    with np.errstate(all='raise'):
        result = sph_surface_tension(**data)
    np.testing.assert_array_equal(result['surface'], [[True, True, False]])
    np.testing.assert_array_equal(result['force'][0, :, 1:], 0)
    assert result['force'][0, 0, 0] > 0
    for key in ('pos', 'vel'):
        np.testing.assert_array_equal(result[key][0, 2], data[key][0, 2])


def _scene(case):
    nenv = 129 if case == 'tail' else (1 if case in ('pair', 'empty') else 7)
    env = np.arange(nenv, dtype=np.float32)
    points = np.array([[0, 0, 0], [.5, 0, 0], [0, .375, 0], [0, 0, .25]], np.float32)
    pos = np.tile(points, (nenv, 1, 1))
    pos[:, 1, 1] = env / 512
    mass = np.ones(pos.shape[:2], np.float32)
    ids = np.tile(np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], np.int32), (nenv, 1, 1))
    flags = np.ones_like(ids, bool)
    data = dict(pos=pos, vel=np.full_like(pos, [.125, -.25, .5]), mass=mass, density=mass.copy(),
                neighbor_id=ids, neighbor_valid=flags, smoothing_length=1., surface_tension=.125,
                dt=(env + 1) / 1024, valid=np.ones_like(mass, bool))
    if case in ('pair', 'equal', 'below'):
        pos[:, 1, 1] = 0
        data.update(pos=pos[:, :2], vel=data['vel'][:, :2], mass=mass[:, :2], density=data['density'][:, :2],
                    valid=data['valid'][:, :2], neighbor_id=ids[:, :2, :1], neighbor_valid=flags[:, :2, :1])
        data['dt'] = .125
        slope = np.float32(945 / (32 * np.pi)) * .75 * .75 * .5
        if case == 'equal':
            data['gradient_threshold'] = slope
        elif case == 'below':
            data['gradient_threshold'] = np.nextafter(slope, np.float32(0))
    elif case == 'empty':
        data.update(neighbor_id=ids[:, :, :0], neighbor_valid=flags[:, :, :0])
    elif case == 'disabled':
        ids.fill(-123)
        flags.fill(False)
    elif case == 'heterogeneous':
        mass[:] = [.4, .75, 1.25, 2.5]
        data['density'][:] = [1.2, 1.5, 3.5, 2.75]
        data['smoothing_length'] = 1.15
    elif case == 'mixed':
        pos = np.tile(np.vstack((points, [[.5, 0, .5], [0, .5, .5]])), (nenv, 1, 1)).astype(np.float32)
        pos[1::2] = [[col / 4, row / 4, 0] for row in range(3) for col in range(2)]
        ids = np.tile([[1, 2, 3], [0, 2, 4], [0, 3, 5], [0, 4, 5], [1, 3, 5], [2, 3, 4]], (nenv, 1, 1))
        ids[1::2] = [[2, -1, -1], [3, -1, -1], [4, -1, -1], [5, -1, -1], [-1] * 3, [-1] * 3]
        mass = np.ones(pos.shape[:2], np.float32)
        data.update(pos=pos, vel=np.zeros_like(pos), mass=mass, density=mass.copy(), valid=mass > 0,
                    neighbor_id=ids, neighbor_valid=ids >= 0)
    elif case == 'directed':
        flags[:, 1] = False
        ids[:, 1] = -1
        flags[::2, 2, 1:] = False
        ids[1::2, 0] = [0, 3, 2]
    elif case == 'duplicate':
        ids[:, 0] = [1, 1, 2]
        ids[1::2, 1] = [0, 0, 0]
    elif case == 'support':
        pos[:, 1] = [1, 0, 0]
        pos[:, 2] = [0, 2, 0]
        pos[:, 3] = 0
    elif case == 'threshold':
        data['gradient_threshold'] = 5.5
    elif case == 'withdrawn':
        data['surface_tension'] = 0.
    elif case == 'stationary':
        data['dt'][::2] = 0
        data['dt'][1::2] *= -1
    elif case == 'invalid':
        mass[0, 1], mass[1, 2] = 0, -1
        data['density'][2:4, 0] = [0, -3]
        data['valid'][4:, 3] = False
    elif case == 'nonfinite':
        mass[0, 1], mass[1, 0] = np.nan, np.inf
        data['density'][2:4, 3] = [np.inf, np.nan]
        pos[4, 1, 2], pos[5, 2, 0] = np.nan, -np.inf
        data['vel'][6, 3, 1] = np.inf
    elif case == 'tail':
        mass[:, 2] += env / 256
        flags[1::3, 2] = False
        ids[-1, 0] = [2, 2, 3]
    return data


def _compiled(data, tmp_path):
    from neuron_sim.sph.boundary.sph_surface_tension import kernel

    compile_trn2 = compiled.namespace()['compile_trn2']
    physical = kernel.prepare(**data)
    leaf = kernel.build(count=physical.mass.shape[1], slots=physical.neighbor_id.shape[2])
    chunks = {name: [] for name in leaf.writes}
    for batch, args in enumerate(leaf.batches(physical)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        rows = min(128, physical.nenv - batch * 128)
        for name, tile in zip(leaf.writes, outputs, strict=True):
            scalar = name in ('surface', 'curvature')
            assert tile.shape == (128, 1, physical.mass.shape[1], 1 if scalar else 3)
            assert tile.dtype == (np.int32 if name == 'surface' else np.float32)
            if name == 'surface':
                assert np.isin(tile, [0, 1]).all()
                tile = tile.astype(bool)
            values = tile[:, 0, :, 0] if scalar else tile[:, 0]
            chunks[name].append(values[:rows])
            if rows < 128:
                assert_array_equal(values[rows:], np.broadcast_to(chunks[name][0][0], values[rows:].shape))
    return {name: np.concatenate(parts) for name, parts in chunks.items()}


@pytest.mark.simulator
@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_surface(level, case, tmp_path):
    from neuron_sim.sph.boundary.sph_surface_tension import kernel

    data = _scene(case)
    expected = numpy_ref(**data)
    actual = kernel.run(**data) if level == 'level1' else _compiled(data, tmp_path)
    assert actual.keys() == expected.keys()
    assert_array_equal(actual['surface'], expected['surface'], strict=True)
    for name in ('gradient', 'curvature', 'force', 'pos', 'vel'):
        value, target = actual[name], expected[name]
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        finite = np.isfinite(target)
        assert_array_equal(np.isfinite(value), finite)
        assert_array_equal(value[~finite], target[~finite])
        exact = target == 0
        if name in ('pos', 'vel'):
            exact |= target == data[name]
            exact |= (expected['force'] == 0) & finite
        assert_array_equal(value[exact], target[exact])
        error = np.zeros(target.shape, np.float64)
        reference = target[finite].astype(np.float64)
        error[finite] = np.abs(value[finite] - reference) / (1 + np.abs(reference))
        worst = np.unravel_index(error.argmax(), target.shape)
        summary = f'{error[worst]:.10e} {level} {case} {name} env={worst[0]} particle={worst[1]}'
        if len(worst) == 3:
            summary += f' axis={worst[2]}'
        assert error[worst] <= 16 * np.finfo(np.float32).eps, summary
    if case == 'mixed':
        assert actual['surface'][1, :4].all() and np.all(actual['curvature'][1] == 0)
        assert np.all(actual['curvature'][0] > 0)
    if case == 'withdrawn':
        assert actual['curvature'].any() and not actual['force'].any()
    if case == 'threshold':
        assert actual['surface'].any() and not actual['surface'].all()
    if case == 'pair':
        slope = np.float32(945 / (32 * np.pi)) * .75 * .75 * .5
        assert_array_equal(actual['gradient'][0, :2, 0], [slope, -slope])
        assert np.all(actual['force'][0, :2, 0] * [1, -1] > 0)
