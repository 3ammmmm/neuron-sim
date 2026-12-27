"""Analytic plane crossings and scalar radial projections for moving rings, then moving ring scenarios run
through both physical NKI execution paths.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_guide_ring.reference import pbd_guide_ring
from neuron_sim.pbd.chains.pbd_guide_ring.reference import pbd_guide_ring as reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    position = np.zeros((count, 7, 3), dtype)
    position[:, :5, 2] = [-2, -1, 0, 1, 2]
    position[:, 5:, 2] = -.25
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                radius=np.full((count, 1), .5, dtype), normal=np.tile(np.array([0, 0, 2], dtype), (count, 1, 1)),
                weights=np.tile(np.array([.25, .75], dtype), (count, 1, 1)), chains=np.arange(5)[None],
                guides=np.array([[5, 6]]), initial_segment=np.ones((count, 1), np.int32),
                valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones((count, 1), bool), iterations=1)


def _run(data):
    before = {key: field.copy() for key, field in data.items() if isinstance(field, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_guide_ring(**data)
    for key, snapshot in before.items():
        np.testing.assert_array_equal(data[key], snapshot, strict=True)
    for name, field in result._asdict().items():
        assert field.dtype == {'valid': bool, 'segment': np.int32, 'cursor': np.int32}.get(name, data['position'].dtype)
        assert np.isfinite(field).all()
    np.testing.assert_array_equal(result.valid, result.segment >= 0)
    np.testing.assert_array_equal(result.cursor[result.valid], result.segment[result.valid])
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    initial = np.where(data['valid'][..., None], data['position'], 0)
    for field in result.position, result.predicted_position:
        assert field[fixed].tobytes() == initial[fixed].tobytes()
    assert result.velocity[fixed].tobytes() == np.zeros_like(initial[fixed]).tobytes()
    return result


def _check(actual, expected):
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    ratio = abs(actual.astype(np.float64) - reference) / ((abs(reference) + 1) * 16 * np.finfo(actual.dtype).eps)
    assert ratio.max() <= 1, ratio.max()


@pytest.mark.parametrize('shift,seed,edge,fraction', [
    (0, 1, 1, .75), (.75, 1, 1, 0), (.75, 0, 0, 1), (-.25, 1, 1, 1),
    (-.25, 2, 2, 0), (-2, 0, 3, .75), (1.5, 3, 0, .25), (-2.25, 1, 3, 1), (1.75, 1, 0, 0),
])
def test_free_passage(dtype, shift, seed, edge, fraction):
    data = _case(dtype)
    data['position'][:, :5, 0] = .25
    data['initial_segment'][:] = seed
    data['velocity'][:, :5, 2] = 2 * shift
    result = _run(data)
    expected = data['position'] + .5 * data['velocity']
    np.testing.assert_array_equal(result.position, expected)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.reaction, 0)
    assert result.segment.item() == edge and result.parameter.item() == fraction
    np.testing.assert_array_equal(result.anchor[0, 0], [.25, 0, -.25])


def test_moving_plane_round_trip(dtype):
    data = _case(dtype)
    data['acceleration'][:, 5:, 2] = 1
    for shift, edge, fraction in [(1.5, 3, .25), (1, -1, 0), (-3, 1, .25), (-2, -1, 0), (3, 2, .25)]:
        data['velocity'][:, 5:, 2] = 2 * shift - .5
        result = _run(data)
        assert result.segment.item() == edge and result.parameter.item() == fraction
        if edge < 0:
            np.testing.assert_array_equal(result.cursor, data['initial_segment'])
            np.testing.assert_array_equal(result.anchor, 0)
        np.testing.assert_array_equal(result.reaction, 0)
        np.testing.assert_array_equal(result.position, result.predicted_position)
        data.update(position=result.position, initial_segment=result.cursor)


@pytest.mark.parametrize('seed,edge', [(0, 0), (1, 1), (2, 2), (3, -1)])
def test_fold_keeps_branch(dtype, seed, edge):
    data = _case(dtype)
    data['position'][0, :5, 2] = [-1, .5, -1, .5, .25]
    data['position'][0, :5, 0] = [4, 2, 0, 0, 0]
    data['initial_segment'][:] = seed
    data['iterations'] = 0
    result = _run(data)
    assert result.segment.item() == edge
    if edge >= 0:
        assert result.parameter.item() == .5
        assert result.anchor[0, 0, 0] == [3, 1, 0][edge]
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.reaction, 0)


def test_degenerate_and_recover(dtype):
    data = _case(dtype, 7)
    points = data['position']
    points[:, :5, 0] = 2
    points[0, 2] = points[0, 1]
    points[1:4, 2, 0] = 3
    points[1, 1:3, 2] = -.25
    points[2, 1:3, 2] = 0
    points[3, 1:3, 2] = -.25 + np.array([-1, 1]) * np.finfo(dtype).eps
    data['normal'][4] = 0
    data['constraint_valid'][5] = False
    data['radius'][5] = np.nan
    data['valid'][6, 5] = False
    points[6, 5] = np.nan
    result = _run(data)
    np.testing.assert_array_equal(result.segment, -1)
    np.testing.assert_array_equal(result.cursor, 1)
    for field in result.anchor, result.parameter, result.reaction, result.velocity:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.position, result.predicted_position)
    restored = _case(dtype, 7)
    restored['initial_segment'] = result.cursor
    restored['position'][:, :5, 0] = 2
    recovered = _run(restored)
    np.testing.assert_array_equal(recovered.segment, 1)
    assert (recovered.reaction[..., 0] > 0).all()


@pytest.mark.parametrize('radius', [0, .5, 1, 2])
def test_fixed_support_and_zero_response(dtype, radius):
    data = _case(dtype, 3)
    data['position'][:, :5, 0] = 1
    data['radius'][:] = radius
    data['inv_mass'][:] = 0
    data['inv_mass'][0, 1] = 2
    data['inv_mass'][1, 6] = 1
    result = _run(data)
    excess = max(1 - radius, 0)
    expected = data['position'].astype(float)
    expected[0, 1, 0] -= 4 * excess
    expected[1, 6, 0] += excess / .75
    _check(result.position, expected)
    _check(result.velocity, 2 * (expected - data['position']))
    force = np.zeros((3, 1, 2, 3))
    force[:, 0, :, 0] = excess * np.outer([32, 4 / .75**2, 0], [.25, .75])
    _check(result.reaction, force)
    np.testing.assert_array_equal(result.valid, True)
    np.testing.assert_array_equal(result.reaction[2], 0)
    if not excess:
        np.testing.assert_array_equal(result.position, data['position'])
        np.testing.assert_array_equal(result.reaction, 0)


@pytest.mark.parametrize('reverse', [False, True])
def test_migration_loads_only_new_ends(dtype, reverse):
    data = _case(dtype)
    data['position'][:, :5, 0] = 1.5
    data['position'][:, 5:, 2] = 1.5
    data['inv_mass'][:, 5:] = 0
    data['initial_segment'][:] = 3 if reverse else 0
    if reverse:
        data['chains'] = data['chains'][:, ::-1]
    result = _run(data)
    assert result.segment.item() == (0 if reverse else 3)
    assert result.parameter.item() == .5
    np.testing.assert_array_equal(result.position[0, :, 0], [1.5, 1.5, 1.5, .5, .5, 0, 0])
    np.testing.assert_array_equal(result.reaction[0, 0, :, 0], [2, 6])
    np.testing.assert_array_equal(result.anchor[0, 0], [.5, 0, 1.5])


def test_shallow_crossing(dtype):
    data = _case(dtype)
    height = 64 * np.finfo(dtype).eps
    data['position'][0, 1:3] = [[.5, 0, -height], [1.5, 0, height]]
    data['position'][0, 5:, 2] = 0
    data['inv_mass'][:, 5:] = 0
    result = _run(data)
    assert result.segment.item() == 1 and result.parameter.item() == .5
    np.testing.assert_array_equal(result.anchor[0, 0], [.5, 0, 0])
    np.testing.assert_array_equal(result.position[..., 2], data['position'][..., 2])


def test_shared_guide_and_final_readback(dtype):
    data = _case(dtype)
    data['position'][0, :4] = [[2, 0, -1], [2, 0, 1], [0, 0, -1], [0, 0, 1]]
    data['inv_mass'][:, :5] = 0
    for key in ('normal', 'radius', 'initial_segment', 'constraint_valid'):
        data[key] = data[key].repeat(2, axis=1)
    data['initial_segment'][:] = 0
    data.update(chains=np.array([[0, 1], [2, 3]]), guides=np.array([[5], [5]]),
                weights=np.ones((1, 2, 1), dtype), iterations=2)
    result = _run(data)
    assert result.position[0, 5, 0] == .5
    np.testing.assert_array_equal(result.reaction[0, :, 0, 0], [10, -8])
    np.testing.assert_array_equal(result.anchor[0], [[2, 0, -.25], [0, 0, -.25]])


def test_later_row_moves_first_plane(dtype):
    data = _case(dtype)
    data['position'][0, 3:5] = [[-1, 0, 1], [1, 0, 1]]
    data['inv_mass'][:, :5] = 0
    data.update(chains=np.array([[0, 1, 2], [3, 4, 2]]), guides=np.array([[5], [5]]),
                normal=np.array([[[0, 0, 1], [1, 0, 0]]], dtype), radius=np.full((1, 2), .5, dtype),
                initial_segment=np.array([[1, 0]]), weights=np.ones((1, 2, 1), dtype),
                constraint_valid=np.ones((1, 2), bool))
    result = _run(data)
    np.testing.assert_array_equal(result.segment, [[-1, 0]])
    np.testing.assert_array_equal(result.cursor, [[1, 0]])
    np.testing.assert_array_equal(result.reaction[0, :, 0, 2], [0, 3])
    assert result.position[0, 5, 2] == .5


def _scalar(data, env):
    initial = data['position'][env].astype(float)
    step = float(data['timestep'])
    predicted = initial + step * (data['velocity'][env].astype(float) + step * data['acceleration'][env].astype(float))
    axis = data['normal'][env, 0].astype(float)
    weights = data['weights'][env, 0].astype(float)
    center = weights @ predicted[5:]
    direction = predicted[2] - predicted[1]
    fraction = np.dot(center - predicted[1], axis) / np.dot(direction, axis)
    assert 0 < fraction < 1
    offset = predicted[1] + fraction * direction - center
    length = np.linalg.norm(offset)
    excess = max(0, length - float(data['radius'][env, 0]))
    gradient = np.array([0, fraction - 1, -fraction, 0, 0, *weights])
    mass = data['inv_mass'][env].astype(float)
    strength = excess / sum(weight * coeff**2 for weight, coeff in zip(mass, gradient, strict=True))
    projected = predicted.copy()
    force = np.zeros((2, 3))
    for component in range(3):
        change = strength * offset[component] / length
        projected[:, component] += change * gradient * mass
        force[:, component] = weights * change / step**2
    point = projected[1] + fraction * (projected[2] - projected[1])
    return predicted, projected, (projected - initial) / step, fraction, point, force


@pytest.mark.parametrize('random_pose', [False, True])
def test_angle_scan_and_uniform_rotations(dtype, random_pose):
    count = 129 if random_pose else 41
    rng = np.random.default_rng(85027)
    data = _case(dtype, count)
    angles = rng.uniform(-1, 1, count) if random_pose else np.linspace(-1.4, 1.4, count)
    for env, angle in enumerate(angles):
        axis = rng.normal(size=3) if random_pose else np.array([0., 0., 1.])
        axis /= np.linalg.norm(axis)
        side = np.cross(axis, rng.normal(size=3))
        side /= np.linalg.norm(side)
        direction = np.cos(angle) * axis + np.sin(angle) * side
        center = rng.uniform(-.5, .5, 3)
        crossing = center + rng.uniform(.25, 1) * side
        fraction = rng.uniform(.2, .8)
        data['position'][env, :5] = crossing + (np.arange(5)[:, None] - 1 - fraction) * direction
        data['position'][env, 5:] = center + np.array([[-.75], [.25]]) * np.cross(axis, side)
        data['normal'][env, 0] = axis * (-3 if env % 2 else 2)
    data['inv_mass'][:] = rng.uniform(.5, 2, (count, 7))
    data['velocity'][:] = rng.uniform(-.03, .03, (count, 7, 3))
    data['acceleration'][:] = rng.uniform(-.02, .02, (count, 7, 3))
    result = _run(data)
    np.testing.assert_array_equal(result.segment, 1)
    expected = [_scalar(data, env) for env in range(count)]
    fields = (result.predicted_position, result.position, result.velocity, result.parameter[:, 0],
              result.anchor[:, 0], result.reaction[:, 0])
    for actual, ref in zip(fields, zip(*expected, strict=True), strict=True):
        _check(actual, ref)


@pytest.mark.parametrize('key,value', [('iterations', -1), ('timestep', 0), ('initial_segment', 4),
                                       ('radius', -1), ('weights', .25), ('guides', 2)])
def test_invalid_input(dtype, key, value):
    data = _case(dtype)
    if isinstance(data[key], np.ndarray):
        data[key][:] = value
    else:
        data[key] = value
    with pytest.raises(ValueError):
        pbd_guide_ring(**data)


def _kernel_case(count=1):
    position = np.zeros((count, 6, 3), np.float32)
    position[:, :4, 0] = 1
    position[:, :4, 2] = [-1, 0, 1, 2]
    position[:, 4:, 2] = .25
    return dict(timestep=np.float32(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones((count, 6), np.float32),
                radius=np.full((count, 1), .5, np.float32), normal=np.tile(np.float32([0, 0, 2]), (count, 1, 1)),
                weights=np.tile(np.float32([.25, .75]), (count, 1, 1)), chains=np.arange(4)[None],
                guides=np.array([[4, 5]]), initial_segment=np.ones((count, 1), np.int32),
                valid=np.ones((count, 6), bool), constraint_valid=np.ones((count, 1), bool), iterations=1)


def _compiled(data, path):
    from neuron_sim.pbd.chains.pbd_guide_ring import kernel as ring

    compiler = compiled.fresh()
    count, particles = data['valid'].shape
    kernel = ring.build(particles, data['chains'], data['guides'], data['iterations'])
    assert kernel.sbuf_peak <= 212984
    inputs = SimpleNamespace(**data, nenv=count, original_position=data['position'], initial_velocity=data['velocity'],
                             particle_valid=data['valid'])
    inputs.timestep = np.broadcast_to(data['timestep'], (count, 3))
    batches = []
    for batch, args in enumerate(kernel.batches(inputs)):
        folder = path / str(batch)
        folder.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        batches.append(outputs)
    result = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        value = np.concatenate(parts)[:count, 0]
        if name in ('segment', 'parameter', 'valid', 'cursor'):
            value = value[..., 0]
        if name == 'valid':
            assert value.dtype == np.int32 and np.isin(value, (0, 1)).all()
            value = value.astype(bool)
        if name == 'reaction':
            value = value.reshape(*data['weights'].shape, 3)
        result.append(value)
    return ring.GuideRing(*result)


def _compare(data, actual, expected):
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    unchanged = (expected.position == expected.predicted_position).all(axis=(1, 2))
    worst = (0., '', 0)
    assert actual._fields == expected._fields
    for name, value, want in zip(actual._fields, actual, expected, strict=True):
        assert value.shape == want.shape and value.dtype == want.dtype, name
        if want.dtype != np.float32:
            np.testing.assert_array_equal(value, want, err_msg=name)
            continue
        assert np.isfinite(value).all(), name
        if name in ('position', 'predicted_position', 'velocity'):
            assert value[fixed].tobytes() == want[fixed].tobytes(), name
            assert value[unchanged].tobytes() == want[unchanged].tobytes(), name
        if name == 'reaction':
            unloaded = (want == 0).all(axis=(-1, -2))
            assert value[unloaded].tobytes() == want[unloaded].tobytes(), name
        if name in ('anchor', 'parameter'):
            assert value[~expected.valid].tobytes() == want[~expected.valid].tobytes(), name
        ratio = abs(value.astype(float) - want) / (16 * np.finfo(np.float32).eps * (1 + abs(want.astype(float))))
        worst = max(worst, (float(ratio.max()), name, int(ratio.reshape(len(value), -1).max(axis=1).argmax())))
    assert worst[0] <= 1, worst


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.runtime import executor

    from neuron_sim.pbd.chains.pbd_guide_ring import kernel as ring

    calls = 0

    def check(data):
        nonlocal calls
        calls += 1
        expected = reference(**data)
        if request.param == 'nki':
            with patch.object(executor, 'launch', wraps=executor.launch) as launched:
                actual = ring.pbd_guide_ring(**data)
            assert launched.call_count == (len(data['position']) + 127) // 128
        else:
            actual = _compiled(data, tmp_path / str(calls))
        _compare(data, actual, expected)
        return actual

    return check


def test_free_endpoint_migration(run):
    data = _kernel_case(7)
    data['radius'][:] = 2
    data['initial_segment'][:, 0] = [0, 1, 2, 0, 2, 0, 2]
    data['velocity'][:, :4, 2] = np.float32([.5, .5, -1.5, -1.5, .5, -3, 2])[:, None]
    result = run(data)
    np.testing.assert_array_equal(result.segment[:, 0], [0, 1, 2, 1, 1, 2, 0])
    np.testing.assert_array_equal(result.parameter[:, 0], [1, 0, 0, 1, 0, .75, .25])
    assert not result.reaction.any()


def test_radial_reverse(run):
    data = _kernel_case(2)
    data['normal'][1] *= -1
    data['initial_segment'][:, 0] = [2, 0]
    result = run(data)
    np.testing.assert_array_equal(result.position[0], result.position[1])
    np.testing.assert_array_equal(result.reaction[:, 0, :, 0], np.tile(np.float32([.4, 1.2]), (2, 1)))
    np.testing.assert_array_equal(result.position[:, [0, 3]], data['position'][:, [0, 3]])


def test_moving_plane(run):
    data = _kernel_case(3)
    data['velocity'][:, 4:, 2] = np.float32([2, -2, 6])[:, None]
    data['acceleration'][:, 5, 1] = 1
    result = run(data)
    np.testing.assert_array_equal(result.segment[:, 0], [2, 0, -1])
    assert result.reaction[0, 0, 1, 1] < 0


def test_degenerate_and_fold(run):
    data = _kernel_case(7)
    data['normal'][0] = 0
    data['position'][1, 2] = data['position'][1, 1]
    data['position'][2, 2] = [2, 0, 1.e-7]
    data['position'][3:, :4, 2] = [[-1, 0, -1, 1], [-1, 1, -1, 1], [-1, 1, -1, 1], [-1, 1, -1, 1]]
    data['initial_segment'][3:, 0] = [0, 0, 1, 2]
    result = run(data)
    np.testing.assert_array_equal(result.segment[:, 0], [-1, -1, -1, -1, 0, 1, 2])


def test_support_padding_and_disable(run):
    data = _kernel_case(5)
    data['inv_mass'][0, 4:] = 0
    data['inv_mass'][1] = 0
    data['valid'][2, 3] = False
    data['inv_mass'][2, 3] = np.nan
    data['position'][2, 3] = np.nan
    data['constraint_valid'][3] = False
    data['initial_segment'][3] = -7
    for name in ('weights', 'radius', 'normal'):
        data[name][3] = np.nan
    data['valid'][4, 4] = False
    result = run(data)
    np.testing.assert_array_equal(result.valid[:, 0], [True, True, False, False, False])
    assert result.reaction[0].any() and not result.reaction[1:].any()


def test_release_and_reacquire(run):
    data = _kernel_case()
    data['initial_segment'][:] = 0
    loaded = run(data)
    assert loaded.reaction.any() and loaded.cursor.item() == 1
    data.update(initial_segment=loaded.cursor, position=loaded.position.copy())
    data['position'][:, 4:, 2] = 3
    lost = run(data)
    assert not lost.valid.any() and not lost.reaction.any() and lost.cursor.item() == 1
    data.update(initial_segment=lost.cursor, position=lost.position.copy())
    data['position'][:, 4:, 2] = 1.75
    recovered = run(data)
    assert recovered.segment.item() == 2 and recovered.reaction.any()


def test_zero_sweeps(run):
    data = _kernel_case()
    data['iterations'] = 0
    data['initial_segment'][:] = 2
    result = run(data)
    assert result.segment.item() == 1 and not result.reaction.any()
    np.testing.assert_array_equal(result.anchor[0, 0], [1, 0, .25])


def test_shared_guide_readback(run):
    data = _kernel_case()
    data['position'][0, :4] = [[0, 0, -1], [0, 0, 0], [-1, 0, 1], [1, 0, 1]]
    data['position'][0, 4] = [0, 0, -.25]
    data['inv_mass'][0, :4] = 0
    data.update(chains=np.array([[0, 1], [2, 3]]), guides=np.array([[4], [4]]),
                weights=np.ones((1, 2, 1), np.float32), normal=np.float32([[[0, 0, 1], [1, 0, 0]]]),
                radius=np.full((1, 2), .5, np.float32), initial_segment=np.zeros((1, 2), np.int32),
                constraint_valid=np.ones((1, 2), bool), iterations=2)
    result = run(data)
    np.testing.assert_array_equal(result.segment, [[-1, 0]])
    np.testing.assert_array_equal(result.reaction[0, :, 0, 2], [0, 3])


def test_oblique_tail(run):
    data = _kernel_case(129)
    rng = np.random.default_rng(185)
    data['normal'][:, 0, :2] = rng.uniform(-.5, .5, (129, 2))
    data['initial_segment'][:, 0] = rng.integers(0, 3, 129)
    data['position'][:, 4:, 2] = rng.uniform(-.6, 1.6, (129, 1))
    data['velocity'][:] = rng.uniform(-.125, .125, (129, 6, 3))
    data['inv_mass'][:] = rng.uniform(.25, 1.5, (129, 6))
    data['normal'][-1] = 0
    result = run(data)
    assert set(result.segment[:, 0]) == {-1, 0, 1, 2}
    assert not result.valid[-1].any()
