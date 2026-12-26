"""Independent distance-plasticity histories and ordered scalar projections, then the kernel against the reference.

The kernel cases compare independent plastic histories in both NKI execution modes.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
from neuron_sim.pbd.material.pbd_distance_plastic.reference import PlasticStep, pbd_distance_plastic
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, count=1):
    def rows(values):
        return np.repeat(np.array([values], dtype=dtype), count, axis=0)

    position = rows([[0, 0, 0], [1, 0, 0], [1, 2, 0], [1, 2, 1]])
    return dict(timestep=.5, position=position, predicted_position=position.copy(), inv_mass=rows([0, 1, .5, 2]),
                original_length=rows([1, 2, 1]), rest_length=rows([1, 2, 1]), compression=rows([.25, .125, .25]),
                stretch=rows([.125, .25, .25]), flow_rate=rows([1, .5, 3]), min_ratio=rows([.75, .5, .75]),
                max_ratio=rows([1.5, 2, 1.25]), compliance=rows([.125, 0, .25]),
                endpoints=np.array([[0, 1], [1, 2], [2, 3]]), valid=np.ones((count, 4), bool),
                constraint_valid=np.ones((count, 3), bool), iterations=4)


def _reference_exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _scalar(data, env, history, start):
    def field(name, index):
        return float(data[name][env, index])

    step = data['timestep']
    weights = list(map(float, data['inv_mass'][env]))
    points = [list(map(float, pred if mass else old))
              for pred, old, mass in zip(data['predicted_position'][env], start, weights, strict=True)]
    targets = list(history)
    edges = data['endpoints']
    for edge, (first, second) in enumerate(edges):
        distance = math.dist(points[first], points[second])
        rest = targets[edge]
        strain = distance / rest - 1
        if strain > field('stretch', edge):
            excess = strain - field('stretch', edge)
        elif strain < -field('compression', edge):
            excess = strain + field('compression', edge)
        else:
            continue
        original = field('original_length', edge)
        updated = rest * (1 + excess * min(1, step * field('flow_rate', edge)))
        targets[edge] = max(original * field('min_ratio', edge), min(original * field('max_ratio', edge), updated))

    impulse = [0.] * len(edges)
    for _ in range(data['iterations']):
        for edge, (first, second) in enumerate(edges):
            distance = math.dist(points[first], points[second])
            softness = field('compliance', edge) / step**2
            total = weights[first] + weights[second]
            updated = (total * impulse[edge] + targets[edge] - distance) / (total + softness)
            for axis in range(3):
                direction = (points[second][axis] - points[first][axis]) / distance
                movement = direction * (updated - impulse[edge])
                points[first][axis] -= weights[first] * movement
                points[second][axis] += weights[second] * movement
            impulse[edge] = updated
    velocity = [[(point[axis] - old[axis]) / step for axis in range(3)]
                for point, old in zip(points, start, strict=True)]
    return targets, points, velocity, impulse


@pytest.mark.parametrize('count', [1, 4, 129])
@pytest.mark.parametrize('rounds', [0, 1, 5])
def test_history(dtype, count, rounds):
    data = _reference_case(dtype, count)
    data['iterations'] = rounds
    data['flow_rate'][:, 0] += np.arange(count) / 512
    data['rest_length'][:, 1] = 1.875
    history = data['rest_length'].astype(float)
    start = data['position'].astype(float)
    peak = 0.
    for load in (1.625, 1.625, 1.625, 1.375, .625, .5, .875):
        data['predicted_position'][:, 1:] = [[load, .125, 0], [1, 2.875, .25], [1.25, 3, .875]]
        expected = tuple(map(np.array, zip(*(_scalar(data, env, history[env], start[env])
                                             for env in range(count)), strict=True)))
        history, start = expected[:2]
        result = pbd_distance_plastic(**data)
        _reference_exact(result.bad_env, np.zeros(count, bool))
        _reference_exact(result.position[:, 0], data['position'][:, 0])
        _reference_exact(result.velocity[:, 0], np.zeros((count, 3), dtype))
        for actual, target in zip(result[:-1], expected, strict=True):
            assert actual.dtype == dtype and actual.shape == target.shape
            ratio = abs(actual - target) / (16 * np.finfo(dtype).eps * (abs(target) + 1))
            assert np.all(ratio <= 1), ratio.max()
            peak = max(peak, ratio.max())
        data.update(position=result.position, rest_length=result.rest_length)


def test_unload_and_reverse(dtype):
    data = _reference_case(dtype)
    data['constraint_valid'][:, 1:] = False
    data['compliance'][:] = 0
    for load, target in ((1.625, 1.25), (1.625, 1.359375), (1.375, 1.359375),
                         (.25, .974609375), (.125, .75), (.75, .75)):
        data['predicted_position'][0, 1, 0] = load
        result = pbd_distance_plastic(**data)
        assert result.rest_length[0, 0] == target
        assert result.position[0, 1, 0] == target
        assert result.velocity[0, 1, 0] == 2 * (target - data['position'][0, 1, 0])
        assert result.multiplier[0, 0] == target - load
        data.update(position=result.position, rest_length=result.rest_length)


@pytest.mark.parametrize('rounds', [0, 1, 6])
def test_zero_flow_elastic(dtype, rounds):
    data = _reference_case(dtype, 4)
    data['flow_rate'].fill(0)
    data['iterations'] = rounds
    data['rest_length'][:, 1] = 2.25
    velocity = np.arange(48, dtype=dtype).reshape(4, 4, 3) / 16
    elastic = pbd_compliant_step(data['timestep'], data['position'], velocity, np.zeros_like(velocity),
                                 data['inv_mass'], data['rest_length'], data['compliance'], data['endpoints'],
                                 data['valid'], data['constraint_valid'], rounds, 1)
    data['predicted_position'] = elastic.predicted_position
    result = pbd_distance_plastic(**data)
    _reference_exact(result.rest_length, data['rest_length'])
    for actual, expected in zip(result[1:4], elastic[1:], strict=True):
        _reference_exact(actual, expected)


def test_reset_disable_and_padding(dtype):
    data = _reference_case(dtype, 4)
    data['rest_length'][:, 0] = 1.25
    data['rest_length'][:, 1] = 1.75
    data['constraint_valid'][:, 1:] = False
    data['constraint_valid'][2:, 0] = False
    data['predicted_position'][:, 1, 0] = 1.625
    data['valid'][:, 3] = False
    data['predicted_position'][:, 3] = np.nan
    data['constraint_valid'][:, 2] = True
    data['compliance'][:, 1:] = np.nan
    reset = np.zeros((4, 3), bool)
    reset[::2, 0] = True
    data['rest_length'][0, 0] = np.nan
    before = [array.tobytes() for array in data.values() if isinstance(array, np.ndarray)]
    result = pbd_distance_plastic(**data, reset=reset)
    assert not result.bad_env.any()
    _reference_exact(result.rest_length[:, 0], np.array([1.25, 1.359375, 1, 1.25], dtype))
    _reference_exact(result.rest_length[:, 1:], data['rest_length'][:, 1:])
    _reference_exact(result.position[2:, 1], data['predicted_position'][2:, 1])
    _reference_exact(result.multiplier[:, 1:], np.zeros((4, 2), dtype))
    for field in (result.position, result.velocity):
        _reference_exact(field[:, 3], np.zeros((4, 3), dtype))
    assert before == [array.tobytes() for array in data.values() if isinstance(array, np.ndarray)]


def test_slack_fixed_coincident_and_yield_limits(dtype):
    data = _reference_case(dtype, 6)
    data['constraint_valid'][:, 1:] = False
    data['predicted_position'][:, 1, 0] = [.25, 0, 8, .75, 1.125, 3]
    data['predicted_position'][0, 1, 2] = -0.
    data['position'][2, 1, 0] = 3
    data['inv_mass'][2, 1] = 0
    data['position'][:, 0, 1] = -0.
    data['predicted_position'][:, 0] = np.nan
    cable = np.zeros((6, 3), bool)
    cable[[0, 5], 0] = True
    result = pbd_distance_plastic(**data, tension_only=cable)
    assert not result.bad_env.any()
    _reference_exact(result.position[:, 0], data['position'][:, 0])
    _reference_exact(result.position[0, 1], data['predicted_position'][0, 1])
    _reference_exact(result.rest_length[:, 0], np.array([1, 1, 1, 1, 1, 1.5], dtype))
    _reference_exact(result.position[:3, 1, 0], np.array([.25, 0, 3], dtype))
    _reference_exact(result.multiplier[:3, 0], np.zeros(3, dtype))
    assert result.multiplier[3, 0] > 0 and result.multiplier[4, 0] < 0
    assert result.multiplier[5, 0] == -1


def test_slack_becomes_taut(dtype):
    data = _reference_case(dtype)
    data['constraint_valid'][0, 2] = False
    data['position'][0, 2] = [4, 0, 0]
    data['inv_mass'][0, 2] = 0
    data['predicted_position'][0, 1, 0] = .5
    data['flow_rate'][0, 1] = 0
    data['compliance'].fill(0)
    data['iterations'] = 2
    result = pbd_distance_plastic(**data, tension_only=np.array([[True, False, False]]))
    _reference_exact(result.rest_length, data['rest_length'])
    _reference_exact(result.multiplier, np.array([[-1, -2.5, 0]], dtype))
    assert result.position[0, 1, 0] == 2


def test_recovery_overflow_rolls_back_history(dtype):
    data = _reference_case(dtype, 4)
    data['position'][1, 1, 0] = np.finfo(dtype).max
    data['predicted_position'][:, 1, 0] = 2
    with np.errstate(all='raise'):
        result = pbd_distance_plastic(**data)
    _reference_exact(result.bad_env, np.array([False, True, False, False]))
    _reference_exact(result.rest_length[:, 0], np.array([1.4375, 1, 1.4375, 1.4375], dtype))
    for field in result[1:4]:
        _reference_exact(field[1], np.zeros_like(field[1]))


@pytest.mark.parametrize('field,value', [('inv_mass', -1), ('predicted_position', np.nan), ('compliance', np.inf),
                                         ('compression', 2), ('min_ratio', 1.1), ('rest_length', 0)])
def test_bad_row(dtype, field, value):
    data = _reference_case(dtype, 129)
    data['predicted_position'][:, 1, 0] = 2
    clean = pbd_distance_plastic(**data)
    data[field][64, 1] = value
    with np.errstate(all='raise'):
        result = pbd_distance_plastic(**data)
    _reference_exact(result.bad_env, np.arange(129) == 64)
    _reference_exact(result.rest_length[64], data['rest_length'][64])
    for array in result[1:4]:
        _reference_exact(array[64], np.zeros_like(array[64]))
    for actual, baseline in zip(result, clean, strict=True):
        _reference_exact(actual[~result.bad_env], baseline[~result.bad_env])


def test_empty(dtype):
    data = _reference_case(dtype)
    for key, array in data.items():
        if isinstance(array, np.ndarray) and array.shape == (1, 3):
            data[key] = array[:, :0]
    data['endpoints'] = data['endpoints'][:0]
    data['predicted_position'][0, 1, 0] = 3
    result = pbd_distance_plastic(**data)
    _reference_exact(result.position, data['predicted_position'])
    _reference_exact(result.velocity, (data['predicted_position'] - data['position']) * 2)
    assert result.multiplier.shape == result.rest_length.shape == (1, 0)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda kernel, args: kernel.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compile_trn2 = compiled_support.namespace()['compile_trn2']

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, results = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
        count = sum(int(parts[2]) for line in stats.splitlines()
                    if len(parts := line.split('│')) > 2 and parts[2].strip().isdigit())
        assert count > 0
        return results

    return compiled


def _kernel_case(nenv=7, rounds=3):
    rng = np.random.default_rng(153)
    position = rng.uniform(-.2, .2, (nenv, 3, 3)).astype(np.float32)
    position[:, :, 0] += [0, 1, 2]
    predicted = position.copy()
    predicted[:, :, 0] += [0, .7, .35]

    def edges(value):
        return np.full((nenv, 2), value, np.float32)

    return dict(timestep=np.float32(.25), iterations=rounds, endpoints=np.array([[0, 1], [1, 2]]),
                position=position, predicted_position=predicted, inv_mass=np.ones((nenv, 3), np.float32),
                original_length=edges(1.), rest_length=edges(1.), compression=edges(.1), stretch=edges(.15),
                flow_rate=edges(1.5), min_ratio=edges(.7), max_ratio=edges(1.4), compliance=edges(.02),
                valid=np.ones((nenv, 3), bool), constraint_valid=np.ones((nenv, 2), bool),
                tension_only=np.zeros((nenv, 2), bool), reset=np.zeros((nenv, 2), bool))


def _run(launch, kernel, data):
    nenv, particles = data['valid'].shape
    edges = len(data['endpoints'])
    frame = SimpleNamespace(nenv=nenv, **data)
    frame.timestep = np.broadcast_to(data['timestep'], (nenv, 3))
    batches = [launch(kernel, args) for args in kernel.batches(frame)]
    assert len(batches) == (nenv + 127) // 128
    values = {}
    shapes = dict(rest_length=(edges, 1), position=(particles, 3), velocity=(particles, 3),
                  multiplier=(edges, 1), bad_env=(1, 1))
    for name, parts in zip(kernel.output_names, zip(*batches, strict=True), strict=True):
        shape = shapes[name]
        for tile in parts:
            assert tile.shape == (128, 1, *shape)
            assert tile.dtype == (np.int32 if name == 'bad_env' else np.float32)
        array = np.concatenate(parts)[:nenv, 0]
        values[name] = array.reshape(nenv) if name == 'bad_env' else array.squeeze(-1) if shape[1] == 1 else array
    if not edges:
        values.update(rest_length=np.empty((nenv, 0), np.float32), multiplier=np.empty((nenv, 0), np.float32))
    return PlasticStep(**values)


def _kernel_exact(actual, expected):
    assert actual.tobytes() == expected.tobytes()


def _check(result, expected, data):
    np.testing.assert_array_equal(result.bad_env, expected.bad_env.astype(np.int32), strict=True)
    fixed = ~data['valid'] | (data['inv_mass'] == 0) | expected.bad_env[:, None]
    for name in ('position', 'velocity'):
        _kernel_exact(getattr(result, name)[fixed], getattr(expected, name)[fixed])
    inactive = ~data['constraint_valid'] | ~data['valid'][:, data['endpoints']].all(axis=2)
    inactive |= expected.bad_env[:, None]
    _kernel_exact(result.rest_length[inactive], expected.rest_length[inactive])
    _kernel_exact(result.multiplier[inactive], expected.multiplier[inactive])
    for name in expected._fields[:-1]:
        actual, reference = getattr(result, name), getattr(expected, name)
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(np.isfinite(actual), finite)
        np.testing.assert_array_equal(actual[~finite], reference[~finite])
        if not actual.size:
            continue
        target = reference.astype(np.float64)
        ratio = np.zeros_like(target)
        ratio[finite] = np.abs(actual[finite] - target[finite]) / ((1 + np.abs(target[finite])) * 16
                                                                 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1, name


def _step(launch, data):
    from neuron_sim.pbd.material.pbd_distance_plastic.kernel import build
    kernel = build(data['endpoints'], data['valid'].shape[1], data['iterations'])
    result = _run(launch, kernel, data)
    _check(result, pbd_distance_plastic(**data), data)
    return result


@pytest.mark.parametrize(('nenv', 'rounds'), [(1, 0), (7, 1), (129, 4)])
def test_shared_nodes(launch, nenv, rounds):
    data = _kernel_case(nenv, rounds)
    data['inv_mass'][:, 0] = 0
    data['inv_mass'][:, 2] = .375
    data['flow_rate'][:, 0] = np.linspace(.5, 6., nenv)
    data['compliance'][::2, 1] = 0
    result = _step(launch, data)
    assert result.rest_length[0, 0] > 1
    if not rounds:
        _kernel_exact(result.position, data['predicted_position'])
        _kernel_exact(result.multiplier, np.zeros_like(result.multiplier))


@pytest.mark.simulator
def test_switch_unload_and_material(launch):
    from neuron_sim.pbd.material.pbd_distance_plastic.kernel import build
    data = _kernel_case(1)
    data['position'].fill(0)
    data['inv_mass'][0, 0] = 0
    data['constraint_valid'][0, 1] = False
    kernel = build(data['endpoints'], 3, data['iterations'])
    reference = data.copy()
    history = []
    for index, (distance, rate) in enumerate(((2., 2.), (1.4, 1.), (1.35, 3.), (.5, 2.), (.9, 0.))):
        data['predicted_position'].fill(0)
        data['predicted_position'][0, 1, 0] = distance
        data['flow_rate'].fill(rate)
        data['compliance'].fill(.01 * index)
        expected = pbd_distance_plastic(**reference)
        result = _run(launch, kernel, data)
        _check(result, expected, data)
        history.append(result.rest_length[0, 0])
        if index == 1:
            stale = _run(launch, kernel, dict(data, rest_length=data['original_length']))
            with pytest.raises(AssertionError, match='rest_length'):
                _check(stale, expected, data)
        data.update(position=result.position, rest_length=result.rest_length)
        reference.update(position=expected.position, rest_length=expected.rest_length)
    assert history[0] == history[1] == history[2] > history[3] == history[4]


def test_local_reset(launch):
    data = _kernel_case()
    data['rest_length'].fill(1.25)
    data['reset'][::2, 0] = True
    data['reset'][1, 1] = True
    data['rest_length'][1, 1] = np.nan
    data['constraint_valid'][:, 0] = False
    data['original_length'][::2, 0] = .875
    result = _step(launch, data)
    assert not result.bad_env.any()
    np.testing.assert_array_equal(result.rest_length[:, 0], [.875, 1.25, .875, 1.25, .875, 1.25, .875])


def test_cables_and_bounds(launch):
    data = _kernel_case()
    data['tension_only'][:, 1] = True
    data['flow_rate'].fill(12.)
    data['predicted_position'][:, 1, 0] = 2.1
    data['constraint_valid'][0, 0] = False
    data['predicted_position'][1, 2, 0] = 4.5
    data['tension_only'][2, 1] = False
    result = _step(launch, data)
    assert result.multiplier[0, 1] == 0 and result.multiplier[1, 1] < 0
    assert result.rest_length[1, 1] == np.float32(1.4) and result.rest_length[2, 1] == np.float32(.7)


def test_padding_fixed_and_coincident(launch):
    data = _kernel_case()
    data['valid'][0, 1] = False
    data['inv_mass'][0, 1] = np.nan
    data['position'][0, 1] = np.nan
    data['inv_mass'][1, :] = 0
    data['predicted_position'][1, :] = np.nan
    data['predicted_position'][2, :] = 1
    data['constraint_valid'][3, :] = False
    data['flow_rate'][3, :] = np.nan
    data['rest_length'][3, 0] = np.nan
    result = _step(launch, data)
    assert not result.bad_env.any()
    _kernel_exact(result.rest_length[:4], data['rest_length'][:4])
    _kernel_exact(result.multiplier[:4], np.zeros((4, 2), np.float32))
    _kernel_exact(result.position[2:4], data['predicted_position'][2:4])


def test_bad_row_rollback(launch):
    data = _kernel_case(9)
    data['inv_mass'][0, 1] = -1
    data['predicted_position'][1, 2] = np.inf
    data['compression'][2, 1] = 1.1
    data['rest_length'][3, 0] = np.nan
    data['compliance'][4, 1] = -1
    data['stretch'][5, 0] = np.inf
    data['constraint_valid'][6, 1] = False
    data['reset'][6, 1] = True
    data['original_length'][6, 1] = 0
    data['max_ratio'][7, 1] = .99
    result = _step(launch, data)
    np.testing.assert_array_equal(result.bad_env, np.arange(9) < 8)
    _kernel_exact(result.rest_length[:8], data['rest_length'][:8])


def test_zero_flow_reversed_edges(launch):
    data = _kernel_case(7, 5)
    data['endpoints'] = np.array([[2, 1], [1, 0]])
    data['flow_rate'].fill(0)
    data['timestep'] = np.float32(.3)
    data['rest_length'][:, 1] = .8125
    result = _step(launch, data)
    _kernel_exact(result.rest_length, data['rest_length'])


def test_empty_edges(launch):
    data = _kernel_case()
    data['endpoints'] = data['endpoints'][:0]
    for key, value in data.items():
        if np.shape(value) == (7, 2):
            data[key] = value[:, :0]
    result = _step(launch, data)
    _kernel_exact(result.position, data['predicted_position'])
    assert result.rest_length.shape == result.multiplier.shape == (7, 0)


@pytest.mark.simulator
def test_rebind_fields(launch):
    from neuron_sim.pbd.material.pbd_distance_plastic.kernel import build
    data = _kernel_case()
    kernel = build(data['endpoints'], 3, data['iterations'])
    first = _run(launch, kernel, data)
    initial = pbd_distance_plastic(**data)
    _check(first, initial, data)
    data.update(position=first.position, rest_length=first.rest_length, timestep=np.float32(.375))
    data['reset'][::2, 0] = True
    data['constraint_valid'][::3, 0] = False
    data['valid'][1, 2] = False
    data['tension_only'][:, 1] = True
    data['compression'].fill(.25)
    data['stretch'].fill(.05)
    data['flow_rate'].fill(.5)
    data['original_length'][:, 0] = 1.125
    data['inv_mass'][:, 2] = .25
    data['predicted_position'][:, 1, 0] -= .9
    reference = dict(data, position=initial.position, rest_length=initial.rest_length)
    result = _run(launch, kernel, data)
    _check(result, pbd_distance_plastic(**reference), data)
    assert result.rest_length[0, 0] == 1.125
