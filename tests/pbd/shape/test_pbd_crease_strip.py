"""Closed-form strips, independent radial angles and total-turn differences, then the nine committed fields
of the kernel compared on both NKI execution paths.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_crease_strip.reference import pbd_crease_strip
from neuron_sim.pbd.shape.pbd_crease_strip.reference import pbd_crease_strip as reference

CASES = ('plane', 'width', 'reverse', 'invalid', 'fixed', 'tail', 'seam', 'history', 'arc', 'half_turn', 'empty')


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected, difference=False):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    unit = 16 * np.finfo(actual.dtype).eps ** (0.8 if difference else 1)
    ratio = abs(actual.astype(float) - expected) / (unit * (1 + abs(expected)))
    assert ratio.max() <= 1, ratio.max()


def _bits(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _case(dtype, count=1, iterations=0):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0], [2, -1, 0]], dtype)
    position = np.tile(points, (count, 1, 1))
    return dict(timestep=0.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones((count, 5), dtype),
                width=np.tile(np.array([1, 3], dtype), (count, 1)), target_turn=np.full(count, 0.5, dtype),
                compliance=np.zeros(count, dtype), hinges=np.array([[0, 1, 2, 3], [3, 1, 0, 4]]),
                valid=np.ones((count, 5), bool), constraint_valid=np.ones((count, 2), bool), iterations=iterations)


def _angles(position, hinges):
    start, end, left, right = position[hinges].transpose(1, 0, 2)
    axis = end - start
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    radial = left - start
    radial -= (radial * axis).sum(axis=1, keepdims=True) * axis
    return np.arctan2(((start - right) * np.cross(axis, radial)).sum(axis=1),
                      ((start - right) * radial).sum(axis=1))


@pytest.mark.parametrize('turn', [-0.6, 0, 0.8])
def test_circular_arc(dtype, turn):
    segments = 6
    heading = turn * np.arange(segments)
    path = np.vstack(([0, 0], np.cumsum(np.stack((np.cos(heading), np.sin(heading)), axis=1), axis=0)))
    points = np.array([[axis, *point] for point in path for axis in (0, 1)], dtype)[None]
    rows = []
    for node in range(2, 2 * segments, 2):
        rows.append([node, node + 1, node - 1, node + 2])
        if node < 2 * segments - 2:
            rows.append([node + 1, node + 2, node, node + 3])
    width = np.zeros((1, len(rows)), dtype)
    width[:, ::2] = 2
    args = _case(dtype)
    args.update(position=points, velocity=np.zeros_like(points), acceleration=np.zeros_like(points),
                inv_mass=np.ones(points.shape[:2], dtype), valid=np.ones(points.shape[:2], bool),
                hinges=np.array(rows), width=width, constraint_valid=np.ones_like(width, bool),
                target_turn=np.array([(segments - 1) * turn], dtype))
    result = pbd_crease_strip(**args)
    _reference_check(result.angle, width.astype(float) * turn / 2)
    _reference_check(result.target_angle, width.astype(float) * turn / 2)
    _reference_check(result.total_angle, [(segments - 1) * turn])
    np.testing.assert_array_equal(result.active, width > 0)


@pytest.mark.parametrize('seed', [93, 190, 421])
def test_total_gradient(seed):
    args = _case(np.float64)
    points = args['position'][0]
    points += np.random.default_rng(seed).uniform(-0.12, 0.12, points.shape)
    result = pbd_crease_strip(**args)
    _reference_check(result.angle[0], _angles(points, args['hinges']))
    step = np.finfo(float).eps ** 0.2
    expected = np.empty_like(points)
    for index in np.ndindex(points.shape):
        shift = np.zeros_like(points)
        shift[index] = step
        samples = [_angles(points + factor * shift, args['hinges']).sum() for factor in (-2, -1, 1, 2)]
        expected[index] = (samples[0] - samples[3] + 8 * (samples[2] - samples[1])) / (12 * step)
    _reference_check(result.gradient[0], expected, difference=True)


@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_reverse(dtype, iterations):
    args = _case(dtype, iterations=iterations)
    args['position'][0, :, 2] = [0.2, -0.1, 0.4, 0.3, -0.2]
    forward = pbd_crease_strip(**args)
    args['hinges'] = args['hinges'][::-1][:, [0, 1, 3, 2]]
    args['width'] = args['width'][:, ::-1]
    args['target_turn'] *= -1
    reverse = pbd_crease_strip(**args)
    _reference_check(reverse.angle, -forward.angle[:, ::-1])
    _reference_check(reverse.target_angle, -forward.target_angle[:, ::-1])
    _reference_check(reverse.gradient, -forward.gradient)
    _reference_check(reverse.total_angle, -forward.total_angle)
    _reference_check(reverse.multiplier, -forward.multiplier)
    _reference_check(reverse.position, forward.position)
    _reference_check(reverse.velocity, forward.velocity)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_response(dtype, count):
    args = _case(dtype, count, 1)
    index = np.arange(count)
    args['width'][:, 0] = 1 + index % 5
    args['target_turn'][:] = (index - 11) / 128
    args['compliance'][:] = (index % 4) / 16
    args['inv_mass'][:] = [2, 0.5, 0, 3, 1]
    args['velocity'][:] = [0.25, 0, 0]
    args['acceleration'][:] = [-0.5, 0, 0]
    saved = {key: value.copy() for key, value in args.items() if isinstance(value, np.ndarray)}
    result = pbd_crease_strip(**args)
    for key, original in saved.items():
        _bits(args[key], original)
    for field in result[:-1]:
        assert field.dtype == dtype
    width = args['width'].astype(float)
    turn = args['target_turn'].astype(float)
    _reference_check(result.target_angle, turn[:, None] * width / width.sum(axis=1, keepdims=True))
    change = turn / (3 + 4 * args['compliance'].astype(float))
    expected = args['position'].astype(float)
    expected[:, 1, 2] = change
    expected[:, 4, 2] = -change
    _bits(result.predicted_position, args['position'])
    _bits(result.position[:, 2], args['position'][:, 2])
    _reference_check(result.multiplier, change)
    _reference_check(result.position, expected)
    _reference_check(result.velocity, 2 * (expected - args['position']))
    _reference_check(result.angle, np.array([_angles(points, args['hinges']) for points in expected]))


@pytest.mark.parametrize('rounds', [0, 1, 5])
@pytest.mark.parametrize('sign', [-1, 1])
def test_seam_replay(dtype, rounds, sign):
    args = _case(dtype, iterations=rounds)
    args['inv_mass'][:] = [0, 0, 2, 0, 0]
    args['position'][0, 2, 1:] = [-1, -sign * 0.125]
    args['target_turn'][:] = sign * 3.5
    args['compliance'][:] = 0.125
    args['constraint_valid'][0, 1] = False
    args['previous_angle'] = np.array([[sign * 3, np.nan]], dtype)
    result = pbd_crease_strip(**args)
    radial = np.array([-1, -sign * 0.125])
    accumulated = 0.0
    for _ in range(rounds):
        angle = sign * np.pi - np.arctan(radial[1] / radial[0])
        radius_sq = radial @ radial
        delta = (sign * 3.5 - angle - 0.5 * accumulated) / (2 / radius_sq + 0.5)
        accumulated += delta
        radial += 2 * delta * np.array([radial[1], -radial[0]]) / radius_sq
    expected = args['position'].astype(float)
    expected[0, 2, 1:] = radial
    _reference_check(result.position, expected)
    _reference_check(result.velocity, 2 * (expected - args['position']))
    _reference_check(result.multiplier, [accumulated])
    _reference_check(result.total_angle, [sign * np.pi - np.arctan(radial[1] / radial[0])])
    _bits(result.position[:, [0, 1, 3, 4]], args['position'][:, [0, 1, 3, 4]])


@pytest.mark.parametrize('softness', [0, 0.25])
def test_coupled_tips(dtype, softness):
    args = _case(dtype, iterations=4)
    args['compliance'][:] = softness
    args['inv_mass'][:] = [0, 0, 0.5, 0, 2]
    args['velocity'][0, 2, 2] = 0.5
    args['acceleration'][0, 4, 2] = -0.5
    result = pbd_crease_strip(**args)
    expected = args['position'].astype(float)
    expected[0, [2, 4], 2] = [0.25, -0.125]
    _bits(result.predicted_position, expected.astype(dtype))
    radii = np.array([1., 1.])
    heights = np.array([0.25, -0.125])
    masses = np.array([0.5, 2])
    accumulated = 0.0
    for _ in range(4):
        turns = -np.arctan2(heights, radii)
        response = masses / (radii**2 + heights**2)
        delta = (0.5 - turns.sum() - 4 * softness * accumulated) / (response.sum() + 4 * softness)
        accumulated += delta
        radii, heights = radii + response * delta * heights, heights - response * delta * radii
    expected[0, 2, 1] = radii[0]
    expected[0, 4, 0] = 1 + radii[1]
    expected[0, [2, 4], 2] = heights
    _reference_check(result.multiplier, [accumulated])
    _reference_check(result.angle[0], -np.arctan2(heights, radii))
    _reference_check(result.position, expected)
    _reference_check(result.velocity, 2 * (expected - args['position']))


def test_width_branch_and_history(dtype):
    args = _case(dtype, 2)
    args['width'][1] = [3, 1]
    args['target_turn'][:] = 2 * np.pi
    result = pbd_crease_strip(**args)
    _reference_check(result.angle, np.array([[0, 2 * np.pi], [2 * np.pi, 0]]))
    args['target_turn'][:] = 0
    resumed = pbd_crease_strip(**args, previous_angle=result.angle)
    _bits(resumed.angle, result.angle)
    _reference_check(resumed.total_angle, [2 * np.pi] * 2)


def test_mixed_invalid(dtype):
    args = _case(dtype, 7, 2)
    args['position'][0, 2] = args['position'][0, 0]
    args['position'][1, 1] = args['position'][1, 0]
    args['valid'][2, 4] = False
    args['inv_mass'][2, 4] = np.nan
    args['constraint_valid'][3, :] = False
    args['width'][3] = np.nan
    args['inv_mass'][4] = 0
    args['width'][5] = 0
    args['inv_mass'][6] = [1, 0, 0, 1, 0]
    result = pbd_crease_strip(**args)
    active = np.array([[0, 1], [0, 0], [1, 0], [0, 0], [1, 1], [0, 0], [1, 1]], bool)
    _bits(result.active, active)
    _reference_check(result.target_angle, [[0, .5], [0, 0], [.5, 0], [0, 0], [.125, .375], [0, 0], [.125, .375]])
    frozen = [1, 3, 4, 5, 6]
    _bits(result.position[frozen], args['position'][frozen])
    _bits(result.velocity[frozen], np.zeros_like(result.velocity[frozen]))
    _bits(result.multiplier[frozen], np.zeros(len(frozen), dtype))
    assert np.all(result.multiplier[[0, 2]] > 0)
    _bits(result.position[2, 4], np.zeros(3, dtype))
    assert all(np.isfinite(field).all() for field in result)


def test_empty_free_motion(dtype):
    args = _case(dtype, iterations=3)
    args.update(hinges=np.empty((0, 4), int), constraint_valid=np.empty((1, 0), bool), width=np.empty((1, 0), dtype))
    args['velocity'][:] = 1
    args['acceleration'][:] = 0.5
    result = pbd_crease_strip(**args)
    _bits(result.position, args['position'] + 0.625)
    _bits(result.velocity, np.full_like(result.position, 1.25))
    _bits(result.total_angle, np.zeros(1, dtype))
    _bits(result.gradient, np.zeros_like(result.position))
    assert result.angle.shape == (1, 0)


@pytest.mark.parametrize('field,value', [('width', -1), ('width', np.nan), ('compliance', -1),
                                         ('target_turn', np.inf), ('hinges', 5)])
def test_invalid_inputs(field, value):
    args = _case(np.float64)
    args[field].flat[0] = value
    with pytest.raises(ValueError):
        pbd_crease_strip(**args)


def _inputs(name):
    count = {'plane': 1, 'tail': 129, 'seam': 2}.get(name, 7)
    case = _case(np.float32, count, 0 if name == 'width' else 2)
    points = case['position']
    if name in ('width', 'history'):
        case['width'][1::2] = [3, 1]
        case['target_turn'][:] = 2 * np.pi
        case['compliance'][:] = 1
    elif name == 'half_turn':
        case['iterations'] = 0
        case['target_turn'][::2] = -np.pi
        case['target_turn'][1::2] = np.pi
        case['width'][:] = [4, 0]
    elif name == 'reverse':
        points[:, :, 2] = [.2, -.1, .4, .3, -.2]
        case['hinges'] = case['hinges'][::-1, [0, 1, 3, 2]]
        case['width'] = case['width'][:, ::-1]
        case['target_turn'] *= -1
    elif name == 'invalid':
        points[0, 2] = points[0, 0]
        points[1, 1] = points[1, 0]
        case['valid'][2, 4] = False
        points[2, 4] = np.nan
        case['inv_mass'][2, 4] = np.nan
        case['constraint_valid'][3] = False
        case['width'][3] = np.nan
        case['inv_mass'][4] = 0
        case['width'][5] = 0
        case['inv_mass'][6] = [1, 0, 0, 1, 0]
    elif name == 'fixed':
        case['inv_mass'][:] = [0, 0, .5, 0, 2]
        case['velocity'][:, :, 2] = .5
        case['acceleration'][:, 4, 2] = -.5
        case['compliance'][:] = .25
        points[:, 0, 0] = -0.
        case['iterations'] = 4
    elif name == 'tail':
        rng = np.random.default_rng(193)
        points += rng.uniform(-.12, .12, points.shape).astype(np.float32)
        case['velocity'][:] = rng.uniform(-.08, .08, points.shape)
        case['width'][:] = rng.uniform(.1, 3, (count, 2))
        case['target_turn'][:] = rng.uniform(-.6, .6, count)
        case['constraint_valid'][::3, 0] = False
        case['inv_mass'][::5, 1] = 0
        case['compliance'][:] = rng.uniform(0, .25, count)
    elif name == 'seam':
        case['inv_mass'][:] = [0, 0, 2, 0, 0]
        points[:, 2, 1:] = [[-1, -.125], [-1, .125]]
        case['target_turn'][:] = [3.5, -3.5]
        case['compliance'][:] = .125
        case['constraint_valid'][:, 1] = False
        case['previous_angle'] = np.array([[3, np.nan], [-3, np.nan]], np.float32)
    elif name == 'arc':
        heading = .3 * np.arange(5)
        path = np.vstack(([0, 0], np.cumsum(np.stack((np.cos(heading), np.sin(heading)), axis=1), axis=0)))
        points = np.array([[axis, *point] for point in path for axis in (0, 1)], np.float32)
        points = np.tile(points, (count, 1, 1))
        rows = []
        for node in range(2, 10, 2):
            rows.append([node, node + 1, node - 1, node + 2])
            if node < 8:
                rows.append([node + 1, node + 2, node, node + 3])
        widths = np.tile(np.array([1, 0, 2, 0, 3, 0, 4], np.float32), (count, 1))
        case.update(position=points, velocity=np.zeros_like(points), acceleration=np.zeros_like(points),
                    hinges=np.array(rows), valid=np.ones(points.shape[:2], bool), width=widths,
                    inv_mass=np.ones(points.shape[:2], np.float32), constraint_valid=np.ones_like(widths, bool))
    elif name == 'empty':
        case['hinges'] = case['hinges'][:0]
        for field in ('width', 'constraint_valid'):
            case[field] = case[field][:, :0]
        case['velocity'][:, 1, 0] = .25
    return case


def _kernel_check(case, actual, expected):
    stationary = ~case['valid'] | (case['inv_mass'] == 0)
    frozen = ~expected.active.any(axis=1) | stationary.all(axis=1)
    frozen |= (stationary | (expected.gradient == 0).all(axis=2)).all(axis=1) & (expected.multiplier == 0)
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if name == 'active':
            np.testing.assert_array_equal(result, target)
            continue
        if name in ('predicted_position', 'position', 'velocity'):
            assert result[stationary].tobytes() == target[stationary].tobytes()
        if name in ('position', 'velocity', 'multiplier'):
            assert result[frozen].tobytes() == target[frozen].tobytes()
        assert np.isfinite(result).all()
        difference = abs(result.astype(float) - target)
        ratio = difference / (16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float))))
        assert ratio.max(initial=0) <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))


def _exercise(name, launch):
    case = _inputs(name)
    reference_case = case.copy()
    for step, target in enumerate((None, .25, -.375) if name == 'history' else (None,)):
        if target is not None:
            case['target_turn'][:] = target
        expected = reference(**reference_case)
        actual = launch(case, step)
        _kernel_check(case, actual, expected)
        case.update(position=actual.position, velocity=actual.velocity, previous_angle=actual.angle)
        reference_case.update(position=expected.position, velocity=expected.velocity, previous_angle=expected.angle)


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name):
    from neuron_sim.pbd.shape.pbd_crease_strip import kernel
    from tests.support.kernel_contract_checks import simulator_only

    def launch(case, step):
        with simulator_only():
            return kernel.pbd_crease_strip(**case)

    _exercise(name, launch)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path, monkeypatch):
    from neuron_sim.pbd.shape.pbd_crease_strip import kernel

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support import compiled

    from tests.support.chip_probe import resources

    compile_neff = compiled._compile_bir_to_neff

    def with_stats(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    monkeypatch.setattr(compiled, '_compile_bir_to_neff', with_stats)

    def launch(case, step):
        count, particles = case['valid'].shape
        program, data = kernel.prepare(**case, G=(count + 127) // 128)
        args, = program.batches(data)
        folder = tmp_path / str(step)
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size
        stats = resources(folder)
        assert stats['sbuf_bytes_per_partition'] <= 212984
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        return kernel.unpack([outputs], count, particles, len(case['hinges']))

    _exercise(name, launch)
