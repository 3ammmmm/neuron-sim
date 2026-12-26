import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_seam.reference import cloth_seam
from neuron_sim.cloth.seams.cloth_seam_friction_heat.reference import cloth_seam_friction_heat
from neuron_sim.cloth.seams.cloth_seam_friction_heat.reference import cloth_seam_friction_heat as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def stitch(dtype):
    return dict(
        point_velocity=np.array([[[[1, 2, 3], [5, 0, 11]]]], dtype),
        tangential_force=np.array([[[3, 2, 0]]], dtype),
        edges=[[[0, 1], [2, 3]]], coordinate=[[0.25, 0.5]],
        temperature=np.array([[10, 20, 30, 40, -0.0]], dtype),
        heat_capacity=[1, 2, 4, 8, 1], effusivity=[1, 3], dt=2, heat_fraction=0.5,
    )


@pytest.mark.parametrize('direction', [1, -1])
def test_tangential_not_normal(dtype, direction):
    data = stitch(dtype)
    data['point_velocity'] *= direction
    data['tangential_force'] *= direction
    result = cloth_seam_friction_heat(**data)
    np.testing.assert_array_equal(result.power, [[8]])
    np.testing.assert_array_equal(result.work, [[16]])
    np.testing.assert_array_equal(result.heat, [[8]])
    np.testing.assert_array_equal(result.side_heat, [[[2, 6]]])
    np.testing.assert_array_equal(result.node_heat, [[1.5, 0.5, 3, 3, 0]])
    np.testing.assert_array_equal(result.temperature, [[11.5, 20.25, 30.75, 40.375, 0]])
    assert np.signbit(result.temperature[0, -1])


@pytest.mark.parametrize('mode', ['comoving', 'normal_motion', 'driving', 'broken', 'stick', 'zero_force'])
def test_no_dissipation(dtype, mode):
    data = stitch(dtype)
    if mode == 'comoving':
        data['point_velocity'][:, :, 1] = data['point_velocity'][:, :, 0]
    elif mode == 'normal_motion':
        data['point_velocity'][:, :, 1] = [1, 2, 11]
    elif mode == 'driving':
        data['tangential_force'] *= -1
    elif mode == 'broken':
        data['active'] = False
    elif mode == 'stick':
        data['sliding'] = False
    else:
        data['tangential_force'].fill(0)
    before = data['temperature'].tobytes()
    result = cloth_seam_friction_heat(**data)
    for field in result[:-1]:
        np.testing.assert_array_equal(field, 0)
    assert result.temperature.tobytes() == before


@pytest.mark.parametrize(('dt', 'fraction', 'work'), [(0, 1, 0), (2, 0, 16)])
def test_no_conversion(dtype, dt, fraction, work):
    data = stitch(dtype)
    data.update(dt=dt, heat_fraction=fraction)
    result = cloth_seam_friction_heat(**data)
    np.testing.assert_array_equal(result.power, [[8]])
    np.testing.assert_array_equal(result.work, [[work]])
    for field in result[2:-1]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, data['temperature'])


def test_feedback_and_failure(dtype):
    data = stitch(dtype)
    initial = data['temperature'].copy()
    expected = initial.copy()
    for velocity, sides, active, deposit in [
        ([5, 0, 11], [1, 3], True, [1.5, 0.5, 3, 3, 0]),
        ([7, 1, 11], [1, 1], True, [6, 2, 4, 4, 0]),
        ([5, 0, 11], [0, 2], True, [0, 0, 4, 4, 0]),
        ([5, 0, 11], [1, 3], False, [0] * 5),
    ]:
        data['point_velocity'][:, :, 1] = velocity
        previous = data['temperature'].copy()
        data['effusivity'] = sides
        result = cloth_seam_friction_heat(**data, active=active)
        np.testing.assert_array_equal(data['temperature'], previous)
        np.testing.assert_array_equal(result.node_heat, [deposit])
        expected += np.array(deposit, dtype) / np.array(data['heat_capacity'], dtype)
        np.testing.assert_array_equal(result.temperature, expected)
        data['temperature'] = result.temperature
    assert ((result.temperature - initial) * data['heat_capacity']).sum() == 32


def integrate(velocity, force, edges, coordinate, temperature, capacity, sides, dt, fraction, enabled):
    power = np.zeros(enabled.shape)
    work = np.zeros_like(power)
    heat = np.zeros_like(power)
    pair = np.zeros(sides.shape)
    nodes = np.zeros(temperature.shape)
    for env, seam in zip(*np.nonzero(enabled), strict=True):
        rates = []
        for side, sign in enumerate((1, -1)):
            for axis in range(3):
                rates.append(sign * float(force[env, seam, axis]) * float(velocity[env, seam, side, axis]))
        power[env, seam] = max(0, -math.fsum(rates))
        work[env, seam] = power[env, seam] * float(dt[env, seam])
        heat[env, seam] = work[env, seam] * float(fraction[env, seam])
        left, right = map(float, sides[env, seam])
        first = heat[env, seam] * left / (left + right)
        pair[env, seam] = first, heat[env, seam] - first
        for side, (start, end) in enumerate(edges[seam]):
            last = pair[env, seam, side] * float(coordinate[seam, side])
            nodes[env, start] += pair[env, seam, side] - last
            nodes[env, end] += last
    return power, work, heat, pair, nodes, temperature.astype(float) + nodes / capacity


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_unequal_meshes(dtype, nenv):
    rng = np.random.default_rng(43)
    edges = np.array([[[0, 1], [3, 4]], [[0, 1], [4, 5]], [[1, 2], [5, 6]], [[1, 2], [6, 7]]])
    coordinate = np.array([[0, 0.3], [0.8, 0.2], [0.42, 1], [1, 0.65]], dtype)
    shape = (nenv, len(edges))
    velocity = rng.normal(size=(nenv, 9, 3)).astype(dtype)
    points = cloth_seam(np.zeros_like(velocity), velocity, edges, coordinate, 0, 0).point_velocity
    force = rng.normal(size=shape + (3,)).astype(dtype)
    temperature = rng.uniform(270, 310, (nenv, 9)).astype(dtype)
    capacity = rng.uniform(0.5, 4, temperature.shape).astype(dtype)
    sides = rng.uniform(0.1, 3, shape + (2,)).astype(dtype)
    dt = rng.uniform(0.1, 1, shape).astype(dtype)
    fraction = rng.random(shape).astype(dtype)
    active = rng.random(shape) > 0.2
    sliding = rng.random(shape) > 0.2
    active[0] = sliding[0] = True
    force[0] = points[0, :, 1] - points[0, :, 0]
    reference = integrate(points, force, edges, coordinate, temperature, capacity,
                          sides, dt, fraction, active & sliding)
    result = cloth_seam_friction_heat(points, force, edges, coordinate, temperature, capacity,
                                     sides, dt, active, sliding, fraction)
    maximum = 0.0
    for actual, expected in zip(result, reference, strict=True):
        assert actual.dtype == dtype and actual.shape == expected.shape
        ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
        assert np.all(ratio <= 1)
        maximum = max(maximum, ratio.max())
        np.testing.assert_array_equal(actual[expected == 0], 0)
    untouched = reference[4] == 0
    assert result.temperature[untouched].tobytes() == temperature[untouched].tobytes()
    total = reference[2].sum(axis=1)
    for energy in (result.node_heat, result.side_heat, result.heat):
        error = abs(energy.reshape(nenv, -1).sum(axis=1, dtype=float) - total)
        ratio = error / (16 * np.finfo(dtype).eps * (1 + total))
        assert np.all(ratio <= 1)
        maximum = max(maximum, ratio.max())


def test_empty(dtype):
    data = stitch(dtype)
    data.update(edges=np.empty((0, 2, 2), int), coordinate=0, point_velocity=np.empty((1, 0, 2, 3), dtype),
                tangential_force=np.empty((1, 0, 3), dtype))
    result = cloth_seam_friction_heat(**data)
    assert result.side_heat.shape == (1, 0, 2)
    np.testing.assert_array_equal(result.node_heat, np.zeros_like(data['temperature']))
    np.testing.assert_array_equal(result.temperature, data['temperature'])


@pytest.mark.parametrize(('key', 'value'), [('effusivity', [0, 0]), ('heat_capacity', 0), ('heat_fraction', 1.1),
                                          ('coordinate', -0.1), ('dt', -1)])
def test_invalid_parameters(dtype, key, value):
    data = stitch(dtype)
    data[key] = value
    with pytest.raises(ValueError):
        cloth_seam_friction_heat(**data)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.cloth.seams.cloth_seam_friction_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(**data):
            with simulator_only():
                return kernel.cloth_seam_friction_heat(**data)

        return simulate

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    launches = []

    def compiled(program, *args):
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        launches.append(neff)
        return outputs

    monkeypatch.setattr(kernel.Kernel, 'simulate_batch', compiled)

    def simulate(**data):
        before = len(launches)
        result = kernel.cloth_seam_friction_heat(**data)
        assert len(launches) - before == (len(data['temperature']) + 127) // 128
        return result

    return simulate


def _close(name, result, target):
    ref = np.asarray(target, np.float64)
    ratio = np.abs(result - ref) / ((1 + np.abs(ref)) * 16 * np.finfo(np.float32).eps)
    assert ratio.max() <= 1, name


def _check(run, data):
    reference = data.copy()
    velocity = data['point_velocity']
    if velocity.ndim == 3:
        reference['point_velocity'] = cloth_seam(
            np.zeros_like(velocity), velocity, data['edges'], data['coordinate'], 0., 0.,
        ).point_velocity
    expected = numpy_ref(**reference)
    initial = data['temperature'].copy()
    actual = run(**data)
    assert initial.tobytes() == data['temperature'].tobytes()
    assert actual._fields == expected._fields
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == np.float32
        assert np.isfinite(result).all()
        exact = expected.node_heat == 0 if name == 'temperature' else target == 0
        assert result[exact].tobytes() == target[exact].tobytes(), name
        _close(name, result, target)
    return actual


@pytest.mark.parametrize('mode', ['forward', 'reverse', 'driving', 'stick', 'broken', 'comoving'])
def test_applied_work(run, mode):
    data = stitch(np.float32)
    if mode == 'reverse':
        data['point_velocity'] *= -1
        data['tangential_force'] *= -1
    elif mode == 'driving':
        data['tangential_force'] *= -1
    elif mode in ('stick', 'broken'):
        data['sliding' if mode == 'stick' else 'active'] = False
        data['point_velocity'].fill(np.nan)
        data['tangential_force'].fill(np.inf)
    elif mode == 'comoving':
        data['point_velocity'][:, :, 1] = data['point_velocity'][:, :, 0]
    result = _check(run, data)
    if mode in ('forward', 'reverse'):
        np.testing.assert_array_equal(result.work, [[16]])
        np.testing.assert_array_equal(result.heat, [[8]])
        _close('node_heat', result.node_heat, [[1.5, .5, 3, 3, 0]])
    else:
        np.testing.assert_array_equal(result.node_heat, 0)


@pytest.mark.parametrize('field', ['dt', 'heat_fraction', 'tangential_force'])
def test_zero_source(run, field):
    data = stitch(np.float32)
    if field == 'tangential_force':
        data[field].fill(0)
    else:
        data[field] = 0.
    result = _check(run, data)
    np.testing.assert_array_equal(result.node_heat, 0)
    assert result.work.item() == (16 if field == 'heat_fraction' else 0)


def test_no_reuse_of_work(run):
    data = stitch(np.float32)
    first = _check(run, data)
    data.update(temperature=first.temperature, heat_fraction=.25, effusivity=[0, 1])
    data['point_velocity'][:, :, 1] = [7, 1, 11]
    second = _check(run, data)
    np.testing.assert_array_equal(second.work, [[32]])
    _close('node_heat', second.node_heat, [[0, 0, 4, 4, 0]])
    data.update(temperature=second.temperature, active=False)
    broken = _check(run, data)
    assert broken.temperature.tobytes() == second.temperature.tobytes()


@pytest.mark.parametrize('nenv', [7, 129])
def test_sample_shared_nodes(run, nenv):
    rng = np.random.default_rng(143)
    shape = (nenv, 4)
    edges = np.array([[[0, 1], [2, 3]], [[0, 4], [3, 2]], [[1, 4], [2, 5]], [[4, 3], [3, 5]]])
    coordinate = [[.25, .75], [1., .3], [.6, 0.], [.4, .9]]
    active = rng.random(shape) > .2
    sliding = rng.random(shape) > .25
    active[-1] = sliding[-1] = True
    velocity = rng.standard_normal((nenv, 7, 3), dtype=np.float32)
    force = rng.standard_normal((*shape, 3), dtype=np.float32)
    velocity[-1, :, 2] = np.arange(7)
    force[-1, 0] = [0, 0, 4]
    force[~active] = np.nan
    force[~sliding] = np.inf
    dt = rng.random(shape, dtype=np.float32)
    fraction = rng.random(shape, dtype=np.float32)
    dt[-1, 1] = fraction[-1, 2] = 0
    temperature = rng.uniform(5, 30, (nenv, 7)).astype(np.float32)
    temperature[:, -1] = -0.
    data = dict(point_velocity=velocity, tangential_force=force, edges=edges, coordinate=coordinate,
                temperature=temperature, heat_capacity=rng.uniform(.2, 8, temperature.shape),
                effusivity=rng.uniform(.1, 4, (*shape, 2)), dt=dt, active=active, sliding=sliding,
                heat_fraction=fraction)
    result = _check(run, data)
    assert result.power[-1, 0] == 10
    assert result.node_heat[-1, 0] > 0
