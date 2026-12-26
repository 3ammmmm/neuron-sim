"""Independent centroid quadrature and energy differences for thermal folds.

Thermal hinge batches on NKI and the trn2 compiler's instruction simulator.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.thermal.cloth_thermal_bend.reference import cloth_thermal_bend
from neuron_sim.cloth.thermal.cloth_thermal_bend.reference import cloth_thermal_bend as numpy_ref
from tests.support import compiled

HINGE = np.array([[0, 1, 2, 3]])
LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, *, numerical=False, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    tolerance = 16 * np.finfo(actual.dtype).eps
    if numerical and actual.dtype == np.float64:
        tolerance = 32 * np.finfo(np.float64).eps ** 0.8
    bound = tolerance * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def _wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _angle(points):
    start, end, left, right = np.moveaxis(points, -2, 0)
    axis = end - start
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    radial = left - start
    radial -= (axis * radial).sum(axis=-1, keepdims=True) * axis
    opposite = start - right
    return np.arctan2((opposite * np.cross(axis, radial)).sum(axis=-1), (opposite * radial).sum(axis=-1))


def _verify(result, position, hinges, fixed, rest, curvature, thermal, stiffness):
    points = position[:, hinges].astype(np.float64)
    shape = points.shape[:2]
    assert all(field.dtype == position.dtype for field in result[:-1])
    assert all(field.shape == shape for field in (*result[:7], result.valid))
    assert result.valid.dtype == np.bool_ and result.valid.all()
    assert result.force.shape == points.shape
    assert result.node_force.shape == result.reaction.shape == position.shape
    np.testing.assert_array_equal(result.rest_angle, np.broadcast_to(rest, shape))
    target = _wrap(np.asarray(rest, dtype=np.float64) + thermal)
    stiffness = np.asarray(stiffness, dtype=np.float64)
    angle = _angle(points)
    _reference_check(result.curvature, curvature)
    _reference_check(result.thermal_angle, thermal)
    _reference_check(result.target_angle, target)
    _reference_check(result.angle, angle)
    _reference_check(result.moment, -stiffness * _wrap(angle - target))

    def energy(vertices):
        return 0.5 * stiffness * _wrap(_angle(vertices) - target) ** 2

    _reference_check(result.energy, energy(points))
    step = np.finfo(np.float64).eps ** 0.2
    forces = np.empty_like(points)
    for corner, component in np.ndindex(4, 3):
        delta = np.zeros((4, 3))
        delta[corner, component] = step
        near = energy(points - delta) - energy(points + delta)
        far = energy(points - 2 * delta) - energy(points + 2 * delta)
        forces[..., corner, component] = (8 * near - far) / (12 * step)
    _reference_check(result.force, forces, numerical=True)
    assembled = np.zeros(position.shape)
    scale = np.zeros_like(assembled)
    for row, indices in enumerate(hinges):
        for corner, node in enumerate(indices):
            assembled[:, node] += forces[:, row, corner]
            scale[:, node] += np.abs(forces[:, row, corner])
    _reference_check(result.node_force, assembled, numerical=True, scale=scale)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    _reference_check(result.reaction, np.where(fixed[..., None], -assembled, 0), numerical=True, scale=scale)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])


def _pair(dtype):
    reference = np.array([[0, 0], [2, 0], [0.25, 1], [1.5, -2]], dtype=dtype)
    position = np.array([[[0, 0, 0], [2, 0, 0], [0.5, 1.5, 0], [1.25, -1, -0.5]]], dtype=dtype)
    return reference, position, np.full((1, 4), 20, dtype=dtype)


@pytest.mark.parametrize(('direction', 'alpha'), [((1, 0), -0.125), ((0, 1), 0.25), ((3, 4), 0.115)])
@pytest.mark.parametrize('difference', [-2, 0, 2])
def test_material_direction(dtype, direction, alpha, difference):
    reference, position, bottom = _pair(dtype)
    along, across = direction
    rotation = np.array([[along, across], [-across, along]], dtype=dtype)
    reference = reference @ rotation
    fixed = [True, False, True, False]
    result = cloth_thermal_bend(reference, position, HINGE, bottom + difference, bottom, 2,
                                0.25, -0.125, 0.125, 1.5, fixed)
    curvature = alpha * difference / 2
    _verify(result, position, HINGE, fixed, 0.125, curvature, curvature * np.hypot(*direction), 1.5)


def test_hot_target_and_cooling(dtype):
    reference, position, bottom = _pair(dtype)
    position[0, 3, 1:] = [0, -1]
    history = np.array([[0.25]], dtype=dtype)
    alpha = dtype(np.pi / 2 - 0.25)
    for difference in (0, 1, -1, 0):
        result = cloth_thermal_bend(reference, position, HINGE, bottom + difference, bottom,
                                    1, 0, alpha, history, fixed=True)
        np.testing.assert_array_equal(history, [[0.25]])
        change = float(alpha) * difference
        _verify(result, position, HINGE, True, 0.25, change, change, 1)
        if difference == 1:
            for field in result[5:10]:
                np.testing.assert_array_equal(field, 0)
        history = result.rest_angle


def test_wrapped_target(dtype):
    reference, position, bottom = _pair(dtype)
    position[0, 3, 1:] = [1, -0.25]
    result = cloth_thermal_bend(reference, position, HINGE, bottom + 2, bottom, 0.5, 0, 0.125, 3)
    _verify(result, position, HINGE, False, 3, 0.5, 0.5, 1)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_hinges(dtype, count):
    reference = np.array([[0, 0], [2, 0.5], [0.25, 2], [1, -1], [2.5, 2], [-1, 1]], dtype=dtype)
    hinges = np.array([[0, 1, 2, 3], [1, 2, 0, 4], [2, 0, 1, 5]])
    rng = np.random.default_rng(4201)
    mesh = np.column_stack((reference, [0.1, -0.25, 0.45, 0.15, -0.5, 0.75]))
    position = (mesh + rng.uniform(-0.15, 0.15, (count, 6, 3))).astype(dtype)
    top, bottom = rng.uniform(15, 24, (2, count, 6)).astype(dtype)
    depth = rng.uniform(0.4, 1.2, (count, 3)).astype(dtype)
    rest = rng.uniform(-0.6, 0.6, (count, 3)).astype(dtype)
    original = rest.copy()
    spring = np.array([1.25, 0.75, 1.5], dtype=dtype)
    fixed = rng.random((count, 6)) < 0.4
    result = cloth_thermal_bend(reference, position, hinges, top, bottom, depth, 0.0625, -0.03125,
                                rest, spring, fixed)
    np.testing.assert_array_equal(rest, original)
    thermal = np.zeros((count, 3))
    width = np.zeros(3)
    uv = reference.astype(np.float64)
    gradient = top.astype(np.float64) - bottom.astype(np.float64)
    for row, (start, end, left, right) in enumerate(hinges):
        tangent = uv[end] - uv[start]
        angle = np.arctan2(tangent[1], tangent[0]) + np.pi / 2
        normal = np.array([np.cos(angle), np.sin(angle)])
        coefficient = normal @ np.diag([0.0625, -0.03125]) @ normal
        for tip in (left, right):
            face = [start, end, tip]
            span = abs((uv[face].mean(axis=0) - uv[start]) @ normal)
            width[row] += span
            thermal[:, row] += span * coefficient * gradient[:, face].mean(axis=1) / depth[:, row]
    _verify(result, position, hinges, fixed, original, thermal / width, thermal, spring)


@pytest.mark.parametrize('failure', ['edge', 'left', 'right', 'uv', 'inactive'])
def test_invalid_pair(dtype, failure):
    reference, position, bottom = _pair(dtype)
    if failure == 'uv':
        reference[3] = reference[0]
    elif failure != 'inactive':
        position[0, {'edge': 1, 'left': 2, 'right': 3}[failure]] = 0
    with np.errstate(all='raise'):
        result = cloth_thermal_bend(reference, position, HINGE, bottom + 3, bottom, 1, 1, 1,
                                    -0.75, fixed=True, active=failure != 'inactive')
    np.testing.assert_array_equal(result.rest_angle, [[-0.75]])
    np.testing.assert_array_equal(result.valid, [[False]])
    for field in result[1:-1]:
        np.testing.assert_array_equal(field, 0)


def test_mixed_rows(dtype):
    reference, position, bottom = _pair(dtype)
    position = np.repeat(position, 2, axis=0)
    position[1, 3] = position[1, 1]
    bottom = np.repeat(bottom, 2, axis=0)
    hinges = np.repeat(HINGE, 3, axis=0)
    result = cloth_thermal_bend(reference, position, hinges, bottom + 1, bottom, [1, 1, 0], 0, 0.25,
                                -0.125, [1, 0, 1], fixed=True, active=[True, True, False])
    np.testing.assert_array_equal(result.valid, [[True, True, False], [False, False, False]])
    np.testing.assert_array_equal(result.rest_angle, -0.125)
    for field in result[1:8]:
        np.testing.assert_array_equal(field[~result.valid], 0)
    for field in result[5:8]:
        np.testing.assert_array_equal(field[:, 1], 0)
    _reference_check(result.target_angle[0, :2], 0.125)
    _reference_check(result.moment[0, :1], 0.125 - np.arctan(0.5))
    np.testing.assert_array_equal(result.node_force, result.force[:, 0])
    np.testing.assert_array_equal(result.reaction, -result.node_force)


@pytest.mark.parametrize('depth', [0, -1, np.nan])
def test_bad_thickness(dtype, depth):
    reference, position, bottom = _pair(dtype)
    with pytest.raises(ValueError):
        cloth_thermal_bend(reference, position, HINGE, bottom, bottom, depth, 1, 1)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    def run(program, *args):
        assert program.sbuf_peak <= 212984
        if request.param == 'nki':
            outputs = program.simulate_batch(*args)
        else:
            tools = compiled.namespace()
            folder = tmp_path_factory.mktemp('thermal_bend')
            neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        assert all(value.dtype == np.float32 for value in outputs[:-1])
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [-1, 0, 1]).all()
        np.testing.assert_array_equal(outputs[0], args[7], strict=True)
        return outputs

    return run


def _mesh(count):
    reference = np.array([[0, 0], [2, 0], [.25, 1], [1.5, -2]], np.float32)
    position = np.array([[0, 0, 0], [2, 0, 0], [.5, 1.5, 0], [1.25, -1, -.5]], np.float32)
    bottom = np.full((count, 4), 20, np.float32)
    return dict(reference=reference, position=np.tile(position, (count, 1, 1)), hinges=np.array([[0, 1, 2, 3]]),
                temperature_top=bottom + 2, temperature_bottom=bottom, thickness=1., alpha_warp=-.0625,
                alpha_weft=.125, rest_angle=.25, stiffness=1.5, fixed=[True, False, True, False])


def _kernel_check(launch, inputs):
    from neuron_sim.cloth.thermal.cloth_thermal_bend import kernel

    expected = numpy_ref(**inputs)
    result = kernel.cloth_thermal_bend(**inputs, launch=launch)
    assert result._fields == expected._fields
    np.testing.assert_array_equal(result.valid, expected.valid, strict=True)
    np.testing.assert_array_equal(result.rest_angle, expected.rest_angle, strict=True)
    sums = np.zeros_like(expected.node_force, dtype=np.float64)
    np.add.at(sums, (slice(None), inputs['hinges']), np.abs(expected.force.astype(np.float64)))
    ratios = {}
    for name in expected._fields[1:-1]:
        actual, target = getattr(result, name), getattr(expected, name)
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        assert np.isfinite(actual).all()
        if name in ('node_force', 'reaction'):
            scale = sums
            np.testing.assert_array_equal(actual[sums == 0], 0.)
        else:
            scale = np.abs(target.astype(np.float64))
            np.testing.assert_array_equal(actual[~expected.valid], 0.)
        ratio = np.abs(actual.astype(np.float64) - target) / ((1 + scale) * LIMIT)
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1., (name, ratios[name], np.unravel_index(ratio.argmax(), ratio.shape))
    fixed = np.broadcast_to(inputs['fixed'], result.node_force.shape[:2])
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0.)
    return result


def test_isothermal(launch):
    inputs = _mesh(1)
    inputs['temperature_top'][:] = inputs['temperature_bottom']
    result = _kernel_check(launch, inputs)
    np.testing.assert_array_equal(result.target_angle, result.rest_angle)
    np.testing.assert_array_equal(result.thermal_angle, 0.)
    assert result.energy.item() > 0


def test_reverse_gradient(launch):
    inputs = _mesh(7)
    inputs['reference'] = inputs['reference'] @ np.array([[3, 4], [-4, 3]], np.float32)
    inputs['temperature_top'] += np.arange(-5, 2, dtype=np.float32)[:, None]
    result = _kernel_check(launch, inputs)
    np.testing.assert_array_equal(result.thermal_angle, -result.thermal_angle[::-1])
    assert result.curvature[0, 0] < 0 < result.curvature[-1, 0]


def test_angle_branches(launch):
    inputs = _mesh(7)
    inputs['rest_angle'] = np.array([3., -3.5, 15., -17., -np.pi, np.pi, 2.**50], np.float32)[:, None]
    inputs['temperature_top'][4:] = 20
    inputs['position'][1, 3, 1:] = [1., .25]
    inputs['position'][4:, 3, 1:] = [-1., 0.]
    result = _kernel_check(launch, inputs)
    np.testing.assert_array_equal(result.target_angle[4:6], np.float32(np.pi))
    assert result.target_angle[0, 0] < 0 < result.target_angle[1, 0]


def test_degenerate_and_inactive(launch):
    inputs = _mesh(7)
    inputs['reference'] = np.vstack((inputs['reference'], np.array([1., 0.], np.float32)))
    inputs['position'] = np.concatenate((inputs['position'], inputs['position'][:, 2:3]), axis=1)
    for name in ('temperature_top', 'temperature_bottom'):
        inputs[name] = np.pad(inputs[name], ((0, 0), (0, 1)))
    inputs.update(hinges=np.array([[0, 1, 2, 3], [0, 1, 4, 3], [0, 1, 3, 2]]), fixed=True,
                  active=[True, True, False], thickness=[1., 0., 0.], rest_angle=[-.25, .125, .75])
    position = inputs['position']
    position[0, 1] = position[0, 0]
    position[1, 2] = position[1, 1]
    position[2, 3] = position[2, 0]
    position[3, 2] = [1., 2.**-24, 0.]
    result = _kernel_check(launch, inputs)
    np.testing.assert_array_equal(result.valid[:, 0], np.arange(7) >= 4)
    assert not result.valid[:, 1:].any()


@pytest.mark.parametrize('count', [7, 129])
def test_shared_nodes(launch, count):
    rng = np.random.default_rng(4201)
    reference = np.array([[0, 0], [2, .5], [.25, 2], [1, -1], [2.5, 2], [-1, 1]], np.float32)
    hinges = np.array([[0, 1, 2, 3], [1, 2, 0, 4], [2, 0, 1, 5], [0, 1, 4, 3]])
    mesh = np.column_stack((reference, [.1, -.25, .45, .15, -.5, .75]))
    position = (mesh + rng.uniform(-.15, .15, (count, 6, 3))).astype(np.float32)
    top, bottom = rng.uniform(15, 24, (2, count, 6)).astype(np.float32)
    shape = count, len(hinges)
    inputs = dict(reference=reference, position=position, hinges=hinges, temperature_top=top,
                  temperature_bottom=bottom, thickness=rng.uniform(.4, 1.2, shape).astype(np.float32),
                  alpha_warp=rng.uniform(.02, .08, shape).astype(np.float32), alpha_weft=[-.03125, .1, .05, -.025],
                  rest_angle=rng.uniform(-.6, .6, shape).astype(np.float32), stiffness=[1.25, .75, 1.5, .5],
                  fixed=rng.random((count, 6)) < .4, active=rng.random(shape) > .1)
    result = _kernel_check(launch, inputs)
    assert not np.array_equal(result.node_force[-1], result.node_force[0])


def test_cooling_history(launch):
    inputs = _mesh(1)
    hot = _kernel_check(launch, inputs)
    assert hot.target_angle.item() == .5 and hot.rest_angle.item() == .25
    inputs.update(rest_angle=hot.rest_angle, temperature_top=inputs['temperature_bottom'])
    cooled = _kernel_check(launch, inputs)
    assert cooled.target_angle.item() == .25
    assert cooled.moment.item() != hot.moment.item()


@pytest.mark.simulator
@pytest.mark.compiled
def test_invalid_depth(launch):
    from neuron_sim.cloth.thermal.cloth_thermal_bend import kernel

    inputs = _mesh(1)
    inputs['thickness'] = -1.
    with pytest.raises(ValueError, match='positive thickness'):
        kernel.cloth_thermal_bend(**inputs, launch=launch)
