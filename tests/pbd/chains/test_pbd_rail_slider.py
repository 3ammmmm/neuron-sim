"""Compare both NKI execution levels to the independent float32 rail solver.

Straight-rail closed forms and an independent float64 polyline solver.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_rail_slider.reference import pbd_rail_slider as reference
from neuron_sim.pbd.chains.pbd_rail_slider.reference import pbd_rail_slider
from tests.support import compiled


def _case(count):
    position = np.zeros((count, 6, 3), np.float32)
    position[:, 2:, 0] = [0, 1, 2, 3]
    position[:, :2] = [[.25, .5, -.125], [.75, -.25, .5]]
    mass = np.zeros((count, 6), np.float32)
    mass[:, 0] = 1
    return dict(timestep=np.float32(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=mass, material=np.array([[0, 1]]),
                rails=np.array([[2, 3, 4, 5]]), weights=np.tile(np.array([1, 0], np.float32), (count, 1, 1)),
                compliance=np.full((count, 1), .25, np.float32), valid=np.ones_like(mass, bool),
                constraint_valid=np.ones((count, 1), bool), iterations=2)


def _compiled(data, path):
    from neuron_sim.pbd.chains.pbd_rail_slider import kernel as slider

    compiler = compiled.fresh()
    count, particles = data['valid'].shape
    kernel = slider.build(particles, data['material'], data['rails'], data['iterations'])
    assert kernel.sbuf_peak <= 212984
    inputs = SimpleNamespace(**data, nenv=count, original_position=data['position'], initial_velocity=data['velocity'])
    inputs.timestep = np.broadcast_to(data['timestep'], (count, 3))
    batches = []
    for batch, args in enumerate(kernel.batches(inputs)):
        folder = path / str(batch)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    arrays = []
    for name, chunks in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        value = np.concatenate(chunks)[:count, 0]
        if name in ('segment', 'no_response'):
            assert value.dtype == np.int32
        if name in ('segment', 'no_response', 'parameter'):
            value = value[..., 0]
        if name == 'reaction':
            value = value.reshape(count, *data['rails'].shape, 3)
        if name == 'no_response':
            assert np.isin(value, [0, 1]).all()
            value = value.astype(bool)
        arrays.append(value)
    return slider.RailSlider(*arrays)


def _compare(data, actual, expected):
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    inactive = expected.no_response.all(axis=1)
    worst = (0., '', 0)
    for name, value in actual._asdict().items():
        want = getattr(expected, name)
        assert value.dtype == want.dtype and value.shape == want.shape
        if want.dtype != np.float32:
            np.testing.assert_array_equal(value, want, err_msg=name)
            continue
        assert np.isfinite(value).all()
        if name in ('position', 'predicted_position', 'velocity'):
            assert value[fixed].tobytes() == want[fixed].tobytes(), name
        assert value[inactive].tobytes() == want[inactive].tobytes(), name
        if name in ('reaction', 'multiplier'):
            assert value[expected.no_response].tobytes() == want[expected.no_response].tobytes(), name
        ratio = abs(value.astype(np.float64) - want) / (16 * np.finfo(np.float32).eps * (1 + abs(want.astype(float))))
        worst = max(worst, (ratio.max().item(), name, int(ratio.reshape(len(value), -1).max(axis=1).argmax())))
    assert worst[0] <= 1, worst


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.runtime import executor

    from neuron_sim.pbd.chains.pbd_rail_slider import kernel as slider

    def check(data):
        expected = reference(**data)
        if request.param == 'nki':
            with patch.object(executor, 'launch', wraps=executor.launch) as launched:
                actual = slider.pbd_rail_slider(**data)
            assert launched.call_count == (len(data['position']) + 127) // 128
        else:
            actual = _compiled(data, tmp_path)
        _compare(data, actual, expected)
        return actual
    return check


@pytest.mark.simulator
def test_vertex_migration(run):
    data = _case(7)
    data['position'][:, 0, 0] = [.25, .25, .25, 2.75, 2.75, 2.75, 2.75]
    data['velocity'][:, 0, 0] = [1.25, 1.5, 1.75, -1.25, -1.5, -1.75, -5]
    result = run(data)
    np.testing.assert_array_equal(result.segment[:, 0], [0, 1, 1, 2, 2, 1, 0])
    np.testing.assert_array_equal(result.parameter[:, 0], [.875, 0, .125, .125, 0, .875, .25])


@pytest.mark.simulator
def test_terminal_and_compliance(run):
    data = _case(1)
    data['velocity'][0, 0, 0] = 6
    data['acceleration'][0, 0, 0] = 1
    result = run(data)
    np.testing.assert_array_equal(result.position[0, 0], [3, .25, -.0625])
    np.testing.assert_array_equal(result.reaction[0, 0, -1], [2, 1, -.25])


@pytest.mark.simulator
def test_collapsed_segments(run):
    data = _case(5)
    data['position'][:, 2:, 0] = [[0, 0, 1, 2], [0, 1, 1, 2], [0, 1, 2, 2], [1, 1, 1, 1], [0, 0, 0, 1]]
    data['position'][:, 0, 0] = [-1, 1, 3, 1, .25]
    result = run(data)
    np.testing.assert_array_equal(result.segment[:, 0], [1, 2, 1, -1, 2])


@pytest.mark.simulator
def test_bend_and_tie(run):
    data = _case(4)
    data['position'][:, 4:] = [[1, 1, 0], [2, 1, 0]]
    data['position'][:, 0, :2] = [[1.25, -.5], [.75, .25], [1.25, .5], [1.25, 1.5]]
    result = run(data)
    np.testing.assert_array_equal(result.segment[:, 0], [1, 1, 1, 2])


@pytest.mark.simulator
def test_local_freeze_and_padding(run):
    data = _case(7)
    data['weights'][:] = [.75, .25]
    data['inv_mass'][1, :] = 0
    data['inv_mass'][2, [0, 2]] = [0, 1]
    data['constraint_valid'][3] = False
    data['weights'][3] = np.nan
    data['valid'][4, 5] = False
    data['position'][4, 5] = np.nan
    data['inv_mass'][4, 5] = np.nan
    data['valid'][5, 0] = False
    data['position'][6, 3, 1] = -0.
    result = run(data)
    np.testing.assert_array_equal(result.no_response[:, 0], [False, True, False, True, True, True, False])


@pytest.mark.simulator
@pytest.mark.parametrize('count', [129, 2048])
def test_moving_rail_tail(run, count):
    data = _case(count)
    rng = np.random.default_rng(127)
    data['position'][:, 0, 0] = rng.uniform(.1, 2.9, count)
    data['weights'][:] = [.875, .125]
    data['velocity'][:, 2:] = rng.uniform(-.25, .25, (count, 4, 3))
    data['acceleration'][:, 0] = rng.uniform(-.5, .5, (count, 3))
    data['inv_mass'][:, 2:] = [.5, 1, .25, .5]
    if count == 129:
        data['position'][-1, 0, 0] = 3.75
    result = run(data)
    assert set(result.segment[:, 0]) == {0, 1, 2}
    assert np.any(result.position[:, 2:] != result.predicted_position[:, 2:])


@pytest.mark.simulator
def test_ordered_shared_rows(run):
    data = _case(3)
    data.update(material=np.array([[0, 1], [1, 0]]), rails=np.array([[2, 3, 4, 5], [5, 4, 3, 2]]),
                weights=np.tile(np.array([[.75, .25], [.5, .5]], np.float32), (3, 1, 1)),
                compliance=np.full((3, 2), .125, np.float32), constraint_valid=np.ones((3, 2), bool))
    data['inv_mass'][:, 1:4] = [.5, 0, .25]
    data['constraint_valid'][1, 0] = False
    data['constraint_valid'][2, 1] = False
    run(data)


@pytest.mark.simulator
def test_zero_sweeps(run):
    data = _case(1)
    data['iterations'] = 0
    data['velocity'][0, 0, 0] = 4
    result = run(data)
    assert result.segment.item() == 2
    np.testing.assert_array_equal(result.position, result.predicted_position)
    assert not result.reaction.any()


@pytest.mark.simulator
def test_requery_after_crossing(run):
    data = _case(1)
    data['position'][0, 1] = [2.5, 0, 0]
    data.update(material=np.array([[0], [0]]), rails=np.array([[2, 3, 4, 5], [1, 1, 1, 5]]),
                weights=np.ones((1, 2, 1), np.float32), compliance=np.zeros((1, 2), np.float32),
                constraint_valid=np.ones((1, 2), bool))
    result = run(data)
    np.testing.assert_array_equal(result.segment, [[2, 2]])
    np.testing.assert_array_equal(result.reaction[0, 0, 0], [0, 1.5, -.375])
    np.testing.assert_array_equal(result.reaction[0, 1, 2], [-9, 0, 0])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, count=1):
    position = np.zeros((count, 6, 3), dtype)
    position[:, 2:, 0] = [0, 1, 2, 3]
    mass = np.zeros((count, 6), dtype)
    mass[:, 0] = 1
    return dict(timestep=dtype(.5), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=mass, material=np.array([[0, 1]]),
                rails=np.array([[2, 3, 4, 5]]), weights=np.tile(np.array([1, 0], dtype), (count, 1, 1)),
                compliance=np.zeros((count, 1), dtype), valid=np.ones_like(mass, bool),
                constraint_valid=np.ones((count, 1), bool), iterations=3)


def _run(data):
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        result = pbd_rail_slider(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value, strict=True)
    for name, field in result._asdict().items():
        assert field.dtype == {'segment': np.int32, 'no_response': bool}.get(name, data['position'].dtype)
        assert np.isfinite(field).all()
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    initial = np.where(data['valid'][..., None], data['position'], 0)
    for field in result.predicted_position, result.position:
        assert field[fixed].tobytes() == initial[fixed].tobytes()
    assert result.velocity[fixed].tobytes() == np.zeros_like(initial[fixed]).tobytes()
    return result


@pytest.mark.parametrize('rounds', [1, 4])
def test_free_tangent(dtype, rounds):
    data = _reference_case(dtype)
    data['iterations'] = rounds
    data['position'][0, 0] = [.25, 1, -2]
    data['velocity'][0, 0, 0] = 3
    data['acceleration'][0, 0, 0] = 2
    data['compliance'][:] = .25
    result = _run(data)
    np.testing.assert_array_equal(result.predicted_position[0, 0], [2.25, 1, -2])
    np.testing.assert_array_equal(result.position[0, 0], [2.25, .5, -1])
    np.testing.assert_array_equal(result.velocity[0, 0], [4, -1, 2])
    np.testing.assert_array_equal(result.multiplier[0, 0], [0, -.5, 1])
    np.testing.assert_array_equal(result.reaction[0, 0], [[0]*3, [0]*3, [0, 1.5, -3], [0, .5, -1]])
    assert result.segment.item() == 2 and result.parameter.item() == .25


@pytest.mark.parametrize('end,sign', [(0, -1), (3, 1)])
def test_stop_and_release(dtype, end, sign):
    data = _reference_case(dtype)
    data['compliance'][:] = .25
    data['position'][0, 0] = [end - sign * .25, 1, 0]
    data['velocity'][0, 0, 0] = sign * 1.5
    hit = _run(data)
    np.testing.assert_array_equal(hit.position[0, 0], [end, .5, 0])
    np.testing.assert_array_equal(hit.velocity[0, 0], [sign * .5, -1, 0])
    np.testing.assert_array_equal(hit.reaction[0, 0, end], [2 * sign, 2, 0])
    assert hit.parameter.item() == end / 3
    data['position'] = hit.position
    data['velocity'][0, 0, 0] = -sign
    released = _run(data)
    assert released.velocity[0, 0, 0] == -sign
    np.testing.assert_array_equal(released.reaction[..., 0], 0)


def test_round_trip(dtype):
    data = _reference_case(dtype)
    data['position'][0, 0, 0] = .25
    for speed, edge, fraction in [(5, 2, .75), (-4, 0, .75), (.5, 1, 0), (2, 2, 0), (-2, 1, 0)]:
        data['velocity'][0, 0, 0] = speed
        result = _run(data)
        assert result.segment.item() == edge and result.parameter.item() == fraction
        assert result.velocity[0, 0, 0] == speed
        np.testing.assert_array_equal(result.reaction, 0)
        data['position'] = result.position


@pytest.mark.parametrize('point,edge,target', [([1.25, .75, 1], 1, [1, .75, 0]),
                                               ([1.25, -.5, 0], 1, [1, 0, 0]),
                                               ([.75, .25, 0], 1, [1, .25, 0]),
                                               ([.25, .125, 0], 0, [.25, 0, 0])])
def test_bend(dtype, point, edge, target):
    data = _reference_case(dtype)
    data['position'][0, 4:] = [[1, 1, 0], [1, 2, 0]]
    data['position'][0, 0] = point
    result = _run(data)
    assert result.segment.item() == edge
    np.testing.assert_array_equal(result.position[0, 0], target)
    np.testing.assert_array_equal(result.anchor[0, 0], target)


@pytest.mark.parametrize('coords,expected', [([0, 0, 2, 2], 1), ([0, 1, 1, 2], 2), ([0, 0, 0, 0], -1)])
def test_zero_length(dtype, coords, expected):
    data = _reference_case(dtype)
    data['position'][0, 2:, 0] = coords
    data['position'][0, 0] = [3, 1, 0]
    result = _run(data)
    assert result.segment.item() == expected and result.no_response.item() == (expected == -1)
    np.testing.assert_array_equal(result.position[0, 0], [3, 1, 0] if expected == -1 else [2, 0, 0])
    if expected == -1:
        np.testing.assert_array_equal(result.reaction, 0)


def test_repeated_indices(dtype):
    data = _reference_case(dtype)
    data['rails'] = np.array([[2, 2, 3, 3, 4]], np.uint64)
    data['position'][0, 0] = [1, 1, 0]
    result = _run(data)
    assert result.segment.item() == 3 and result.parameter.item() == 0
    np.testing.assert_array_equal(result.reaction[0, 0, 3], [0, 4, 0])


def test_shared_material_migrates(dtype):
    data = _reference_case(dtype)
    data['position'][0, 0] = [.25, 1, 1]
    data['position'][0, 1] = [2.5, 0, 0]
    data['material'] = np.array([[0], [0]])
    data['rails'] = np.array([[2, 3, 4, 5], [1, 1, 1, 5]])
    data['weights'] = np.ones((1, 2, 1), dtype)
    data['compliance'] = np.zeros((1, 2), dtype)
    data['constraint_valid'] = np.ones((1, 2), bool)
    result = _run(data)
    np.testing.assert_array_equal(result.segment, [[2, 2]])
    np.testing.assert_array_equal(result.parameter, [[.5, 0]])
    np.testing.assert_array_equal(result.position[0, 0], [2.5, 0, 0])
    np.testing.assert_array_equal(result.reaction[0, 0, 0], [0, 3, 3])
    np.testing.assert_array_equal(result.reaction[0, 1, 2], [-9, 0, 0])


def test_inactive_and_fixed(dtype):
    data = _reference_case(dtype, 3)
    data['position'][:, 0] = [.5, 1, 0]
    data['valid'][0, 5] = False
    data['constraint_valid'][1] = False
    data['weights'][:2] = np.nan
    data['compliance'][:2] = np.nan
    data['inv_mass'][2] = 0
    result = _run(data)
    np.testing.assert_array_equal(result.segment[:, 0], [-1, -1, 0])
    assert result.no_response.all()
    assert result.position.tobytes() == result.predicted_position.tobytes()
    np.testing.assert_array_equal(result.reaction, 0)
    np.testing.assert_array_equal(result.multiplier, 0)


def _enumerate(point, vertices):
    candidates = []
    for index, (start, finish) in enumerate(zip(vertices[:-1], vertices[1:], strict=True)):
        length = np.linalg.norm(finish - start)
        if not length:
            continue
        direction = (finish - start) / length
        travel = (point - start) @ direction
        choices = [(0., start), (1., finish)]
        if 0 < travel < length:
            choices.append((travel / length, start + direction * travel))
        for fraction, target in choices:
            candidates.append((np.linalg.norm(point - target), -index, fraction, target, direction))
    _, negative, fraction, target, direction = min(candidates, key=lambda item: item[:2])
    return -negative, fraction, target, direction


def _reference(data, env):
    dt = float(data['timestep'])
    start, speed, accel, mass, weights, compliance = (data[key][env].astype(float) for key in (
        'position', 'velocity', 'acceleration', 'inv_mass', 'weights', 'compliance'))
    predicted = start + (mass > 0)[:, None] * dt * (speed + dt * accel)
    current = predicted.copy()
    material = np.zeros(len(start))
    material[data['material'][0]] = weights[0]
    rail = data['rails'][0]
    force = np.zeros((len(rail), 3))
    multiplier = np.zeros(3)
    for _ in range(data['iterations']):
        point = material @ current
        edge, fraction, target, axis = _enumerate(point, current[rail])
        basis = np.zeros(len(rail))
        basis[edge:edge + 2] = [1 - fraction, fraction]
        jacobian = material.copy()
        jacobian[rail] -= basis
        response = jacobian @ np.diag(mass) @ jacobian
        along = np.outer(axis, axis)
        end = (edge == 0 and fraction == 0) or (edge == len(rail) - 2 and fraction == 1)
        normal = np.eye(3) - along if end or 0 < fraction < 1 else np.eye(3)
        gap = point - target
        softness = compliance[0] / dt**2
        increment = normal @ (-gap - softness * multiplier) / (response + softness)
        multiplier += increment
        if end:
            increment -= along @ gap / response
        force -= np.outer(basis, increment) / dt**2
        current += np.diag(mass) @ np.outer(jacobian, increment)
    edge, fraction, target, _ = _enumerate(material @ current, current[rail])
    return predicted, current, (current - start) / dt, [edge], [fraction], [target], [multiplier], [force], [False]


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 4])
def test_moving_rail(dtype, count, rounds):
    data = _reference_case(dtype, count)
    rng = np.random.default_rng(27)
    data['iterations'] = rounds
    data['position'][:, 4:] = [[1, 1, .25], [2, 1, .5]]
    data['position'][:, :2] = np.array([[.4, -.35, .6], [1.2, .55, .6], [1.5, 1.3, .6],
                                        [-.4, .1, .5], [2.4, 1.2, .6]])[np.arange(count) % 5, None]
    data['position'][:, :2] += rng.uniform(-.06, .06, (count, 2, 3)).astype(dtype)
    data['velocity'][:] = rng.uniform(-.1, .1, (count, 6, 3))
    data['acceleration'][:] = rng.uniform(-.08, .08, (count, 6, 3))
    data['weights'][:] = [.25, .75]
    data['inv_mass'][:] = [1, 2, .25, .5, 0, .375]
    data['compliance'][:] = rng.uniform(.04, .2, (count, 1))
    result = _run(data)
    references = [_reference(data, env) for env in range(count)]
    maximum = 0.
    for actual, values in zip(result, zip(*references, strict=True), strict=True):
        expected = np.array(values)
        assert actual.shape == expected.shape
        if actual.dtype.kind != 'f':
            np.testing.assert_array_equal(actual, expected)
        else:
            ratio = abs(actual - expected) / (16 * np.finfo(dtype).eps * (abs(expected) + 1))
            maximum = max(maximum, ratio.max())
            assert ratio.max() <= 1, ratio.max()


@pytest.mark.parametrize('key,value', [('iterations', -1), ('timestep', 0), ('weights', .25),
                                       ('compliance', -1), ('rails', 6), ('inv_mass', np.inf)])
def test_invalid(dtype, key, value):
    data = _reference_case(dtype)
    if isinstance(data[key], np.ndarray):
        data[key][:] = value
    else:
        data[key] = value
    with pytest.raises(ValueError):
        pbd_rail_slider(**data)
