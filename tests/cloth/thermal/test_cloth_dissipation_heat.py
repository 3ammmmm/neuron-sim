"""Closed-form membrane power, heat balance and thermal metric checks.

Two-level checks of the kernel against the reference and independent heat balances.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.cloth.thermal.cloth_dissipation_heat.reference import cloth_dissipation_heat
from neuron_sim.cloth.thermal.cloth_dissipation_heat.reference import cloth_dissipation_heat as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def sample(dtype):
    return dict(
        reference=np.array([[0, 0], [2, 0], [0, 3]], dtype),
        position=np.array([[[0, 0, 0], [4, 0, 0], [0, 3, 0]]], dtype),
        velocity=np.zeros((1, 3, 3), dtype), faces=np.array([[0, 1, 2]]),
        temperature=np.array([[4, 6, 8]], dtype), heat_capacity=[1, 2, 4], dt=0.5,
        warp=2, weft=4, shear=6, reference_temperature=6, alpha_warp=1/8, alpha_weft=-1/32,
    )


@pytest.mark.parametrize('ends,rate,power', [
    ([[2, 0, 0], [0, 0, 0]], [2, 0, 0], [24, 0, 0]),
    ([[-2, 0, 0], [0, 0, 0]], [-2, 0, 0], [24, 0, 0]),
    ([[0, 0, 0], [0, 6, 0]], [0, 2, 0], [0, 48, 0]),
    ([[0, 0, 0], [3, 0, 0]], [0, 0, 2], [0, 0, 72]),
    ([[0, -2, 0], [3, 0, 0]], [0, 0, 1], [0, 0, 18]),
])
def test_single_face(dtype, ends, rate, power):
    data = sample(dtype)
    data['velocity'][0, 1:] = ends
    result = cloth_dissipation_heat(**data)
    assert_array_equal(result.strain_rate, [[rate]])
    assert_array_equal(result.power, [[power]])
    heat = sum(power) / 2
    assert_array_equal(result.face_heat, [[heat]])
    assert_array_equal(result.node_heat, [[heat / 3] * 3])
    delta = result.temperature - data['temperature']
    assert_array_equal(delta * data['heat_capacity'], [[heat / 3] * 3])
    assert_array_equal(delta @ data['heat_capacity'], [heat])


@pytest.mark.parametrize('spin', [[0, 0, 0], [2, -3, 1]])
def test_rigid_motion(dtype, spin):
    data = sample(dtype)
    data['position'][0] = [[1, 2, 4], [5, -2, 6], [4, 8, 1]]
    data['velocity'][:] = np.cross(spin, data['position']) + [2, -4, 1]
    result = cloth_dissipation_heat(**data)
    assert_array_equal(result.strain_rate, 0)
    assert_array_equal(result.power, 0)
    assert_array_equal(result.node_heat, 0)
    assert_array_equal(result.temperature, data['temperature'])


def test_exchange_axes(dtype):
    data = sample(dtype)
    data['velocity'][0, 1:] = [[1, 2, 0], [0, -6, 0]]
    original = cloth_dissipation_heat(**data)
    data.update(reference=data['reference'][:, ::-1], warp=4, weft=2, alpha_warp=-1/32, alpha_weft=1/8)
    swapped = cloth_dissipation_heat(**data)
    assert_array_equal(swapped.strain_rate, [[[-2, 1, 1]]])
    assert_array_equal(swapped.power, [[[48, 6, 18]]])
    assert_array_equal(swapped.temperature, original.temperature)
    assert_array_equal(swapped.reference_metric, original.reference_metric)


@pytest.mark.parametrize('mode', ['zero viscosity', 'zero time', 'inactive', 'collinear', 'zero edge', 'collapse'])
def test_no_heat(dtype, mode):
    data = sample(dtype)
    data['velocity'][0, 1:] = [[1, 2, 0], [0, -6, 0]]
    if mode == 'zero viscosity':
        data.update(warp=0, weft=0, shear=0)
    elif mode == 'zero time':
        data.update(dt=0)
    elif mode == 'inactive':
        data.update(active=False, warp=np.nan)
    elif mode == 'collinear':
        data['reference'][2] = [3, 0]
    elif mode == 'zero edge':
        data['reference'][1] = 0
    else:
        data['position'][:] = 0
    result = cloth_dissipation_heat(**data)
    valid = mode in ('zero viscosity', 'zero time', 'collapse')
    assert_array_equal(result.valid, [[valid]])
    assert_array_equal(result.face_heat, 0)
    assert_array_equal(result.node_heat, 0)
    assert_array_equal(result.temperature, [[4, 6, 8]])
    assert_array_equal(result.reference_metric, [[[[4, 0], [0, 9]]]] if valid else 0)
    assert_array_equal(result.power, [[[6, 48, 18]]] if mode == 'zero time' else 0)


def test_two_steps(dtype):
    data = sample(dtype)
    data['velocity'][0, 1, 0] = 2
    data['heat_capacity'] = [1, 2, 4/3]
    for step in (1, 2):
        result = cloth_dissipation_heat(**data)
        assert_array_equal(result.temperature, [[4 + 4*step, 6 + 2*step, 8 + 3*step]])
        assert_array_equal(result.face_temperature, [[6 + 3*step]])
        length = 2 * (1 + 3*step/8)
        width = 3 * (1 - 3*step/32)
        assert_array_equal(result.reference_metric, [[[[length**2, 0], [0, width**2]]]])
        data['temperature'] = result.temperature


def test_shared_heat_balance(dtype):
    data = sample(dtype)
    data.update(
        reference=np.array([[0, 0], [2, 0], [0, 3], [4, 3]], dtype),
        faces=np.array([[0, 1, 2], [2, 1, 3]]),
        position=np.array([[[0, 0, 0], [2, 0, 0], [0, 3, 0], [4, 3, 0]]], dtype),
        velocity=np.array([[[0, 0, 0], [4, 0, 0], [0, 0, 0], [8, 0, 0]]], dtype),
        temperature=np.array([[1, 2, 3, 4]], dtype), heat_capacity=[1, 2, 4, 8], warp=[2, 4],
    )
    result = cloth_dissipation_heat(**data)
    assert_array_equal(result.face_heat, [[12, 48]])
    assert_array_equal(result.node_heat, [[4, 20, 20, 16]])
    assert_array_equal(result.temperature, [[5, 12, 8, 6]])
    stored = (result.temperature - data['temperature']) @ data['heat_capacity']
    assert_array_equal(stored, [0.5 * (3 * 2 + 6 * 4) * 2**2])


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert ratio.max() <= 1
    return ratio.max()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_edge(dtype, count):
    uv = np.array([[0, 0], [2, 0], [0, 2], [4, 2], [6, 6]], dtype)
    faces = np.array([[0, 1, 2], [2, 1, 3]])
    position = np.broadcast_to(uv[:, [0, 1, 0]], (count, 5, 3))
    rng = np.random.default_rng(33)
    velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
    initial = rng.uniform(1, 2, (count, 5)).astype(dtype)
    capacity = rng.uniform(1, 4, initial.shape).astype(dtype)
    dt = rng.uniform(0.1, 0.5, count).astype(dtype)
    active = np.ones((count, 2), bool)
    active[1::3, 1] = False
    result = cloth_dissipation_heat(
        uv[faces], position, velocity, faces, initial.copy(), capacity, dt, warp=[2, 3], weft=[4, 1], shear=[1, 2],
        reference_temperature=[1, 2], alpha_warp=1/16, alpha_weft=-1/32, active=active,
    )
    assert_array_equal(result.valid, active, strict=True)
    origin, right, top, far, _ = velocity.astype(np.float64).transpose(1, 0, 2)
    horizontal = np.stack(((right - origin)/2, (far - top)/4), axis=1)
    vertical = np.stack(((top - origin)/2, (top - right)/2 + horizontal[:, 1]), axis=1)
    rates = np.stack((horizontal[..., 0] + horizontal[..., 2], vertical[..., 1],
                      vertical[..., 0] + vertical[..., 2] + horizontal[..., 1]), axis=-1) * active[..., None]
    power = rates**2 * [[4, 8, 2], [12, 4, 8]]
    heat = power.sum(axis=-1) * dt[:, None]
    nodes = heat @ np.array([[1, 1, 1, 0, 0], [0, 1, 1, 1, 0]]) / 3
    updated = initial + nodes / capacity
    mean = np.stack((updated[:, :3].sum(axis=1), updated[:, 1:4].sum(axis=1)), axis=1) / 3
    stretch = (1 + (mean - [1, 2])[..., None] * [1/16, -1/32]) * active[..., None]
    warp, weft = (stretch**2).transpose(2, 0, 1)
    metric = np.zeros((count, 2, 2, 2))
    metric[:, 0, 0, 0] = 4 * warp[:, 0]
    metric[:, 0, 1, 1] = 4 * weft[:, 0]
    metric[:, 1, 0, 0] = 4 * (warp[:, 1] + weft[:, 1])
    metric[:, 1, 1, 1] = 16 * warp[:, 1]
    metric[:, 1, 0, 1] = metric[:, 1, 1, 0] = 8 * warp[:, 1]
    expected = (rates, power, heat, nodes, updated, mean * active, stretch, metric)
    for actual, ref in zip(result[:-1], expected, strict=True):
        check(actual, ref, dtype)
    assert_array_equal(result.temperature[:, 4], initial[:, 4])
    assert_array_equal(result.node_heat[:, 4], 0)


@pytest.mark.parametrize('field,value', [('warp', -1), ('shear', np.inf), ('heat_capacity', 0),
                                         ('dt', -1), ('reference_temperature', 14)])
def test_invalid_material(dtype, field, value):
    data = sample(dtype)
    data[field] = value
    with pytest.raises(ValueError):
        cloth_dissipation_heat(**data)


CASES = ('shear', 'exchange', 'rigid', 'zero', 'shared', 'masked', 'collapsed', 'oblique', 'tail', 'runtime')
FACES = np.array([[0, 1, 2], [2, 1, 3]])


def _data(case, count=None):
    data = sample(np.float32)
    data['velocity'][0, 1:] = [[1, 2, 0], [0, -6, 0]]
    if case == 'shear':
        data['velocity'][0, 1:] = [[0, 0, 0], [3, 0, 0]]
    elif case == 'exchange':
        data.update(reference=data['reference'][:, ::-1], warp=4, weft=2, alpha_warp=-1/32, alpha_weft=1/8)
    elif case == 'rigid':
        data['position'][0] = [[1, 2, 4], [5, -2, 6], [4, 8, 1]]
        data['velocity'][:] = np.cross([2, -3, 1], data['position']) + [2, -4, 1]
    elif case == 'zero':
        data.update(warp=0, weft=0, shear=0)
    elif case == 'collapsed':
        data['position'][:] = 0
    else:
        uv = np.array([[0, 0], [2, 0], [0, 3], [4, 3], [6, 6]], np.float32)
        count = count or {'tail': 129, 'shared': 1}.get(case, 7)
        position = np.zeros((count, 5, 3), np.float32)
        position[:, :, :2] = uv
        rng = np.random.default_rng(133)
        data.update(reference=uv, faces=FACES, position=position,
                    velocity=rng.uniform(-1, 1, position.shape).astype(np.float32),
                    temperature=rng.uniform(1, 4, (count, 5)).astype(np.float32),
                    heat_capacity=rng.uniform(1, 4, (count, 5)).astype(np.float32),
                    dt=rng.uniform(0.1, 0.5, count).astype(np.float32),
                    warp=rng.uniform(1, 3, (count, 2)), weft=[2, 5], shear=rng.uniform(1, 5, (count, 1)),
                    reference_temperature=[2, 3], alpha_warp=[0.04, 0.01], alpha_weft=-0.02,
                    active=np.ones((count, 2), bool))
        if case == 'shared':
            data['velocity'][:] = 0
            data['velocity'][0, :, 0] = 2 * uv[:, 0]
            data.update(dt=0.5, warp=[2, 4], heat_capacity=[1, 2, 4, 8, 1])
        elif case == 'masked':
            data['active'][::2, 0] = False
            data['warp'][::2, 0] = np.nan
            data['reference'] = uv[FACES]
            data['reference'][1, 2] = data['reference'][1, 0]
        elif case == 'oblique':
            data['reference'] = uv[FACES] @ np.array([[1, 0.25], [-0.5, 1]], np.float32)
            position += rng.uniform(-0.5, 0.5, position.shape).astype(np.float32)
        elif case == 'runtime':
            data['velocity'][1:3] = data['velocity'][0]
            data['warp'][:3] = [[1, 2], [3, 4], [1, 2]]
            data['velocity'][2] *= -2
            data['dt'][3] = 0
        else:
            data['active'][1::3, 1] = False
            position[:, :, 2] = rng.uniform(-1, 1, (count, 5))
    return data


def _check(case, result, expected):
    for name, actual, want in zip(expected._fields, result, expected, strict=True):
        assert actual.shape == want.shape and actual.dtype == want.dtype, name
        if want.dtype == np.bool_:
            assert_array_equal(actual, want)
        else:
            bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(want.astype(np.float64)))
            ratio = np.abs(actual.astype(np.float64) - want) / bound
            worst = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio.max() <= 1, (name, worst, actual[worst], want[worst])
    if case == 'shear':
        assert_array_equal(result.strain_rate, [[[0, 0, 2]]])
        assert_array_equal(result.power, [[[0, 0, 72]]])
    elif case == 'exchange':
        assert_array_equal(result.power, [[[48, 6, 18]]])
    elif case == 'shared':
        assert_array_equal(result.face_heat, [[12, 48]])
        assert_array_equal(result.node_heat, [[4, 20, 20, 16, 0]])
    elif case in ('rigid', 'zero', 'collapsed'):
        assert_array_equal(result.node_heat, 0)
        assert_array_equal(result.valid, True)
    elif case == 'runtime':
        assert_array_equal(result.strain_rate[0], result.strain_rate[1])
        assert (result.power[1, :, 0] > result.power[0, :, 0]).all()
        assert_array_equal(result.strain_rate[2], -2 * result.strain_rate[0])
        assert_array_equal(result.node_heat[3], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.cloth.thermal.cloth_dissipation_heat import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _data(case)
    with simulator_only():
        result = kernel.cloth_dissipation_heat(**data)
    _check(case, result, numpy_ref(**data))


@pytest.fixture(scope='module')
def programs():
    from neuron_sim.cloth.thermal.cloth_dissipation_heat import kernel

    return {1: kernel.build(), 2: kernel.build(faces=FACES, vertices=5)}


def _compiled(data, program, tmp_path):
    from neuron_sim.cloth.thermal.cloth_dissipation_heat import kernel

    compile_trn2 = compiled.namespace()['compile_trn2']
    inputs = kernel._prepare(**data)
    batches = []
    for index, args in enumerate(program.batches(inputs)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    arrays = [np.concatenate(parts)[:inputs.nenv, 0] for parts in zip(*batches, strict=True)]
    rate, power, heat, node, updated, mean, stretch, metric, valid = arrays
    return kernel.ClothDissipationHeat(rate, power, heat[..., 0], node[..., 0], updated[..., 0], mean[..., 0],
                                       stretch, metric.reshape(*inputs.active.shape, 2, 2), valid[..., 0].astype(bool))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, programs, tmp_path):
    data = _data(case)
    result = _compiled(data, programs[len(data['faces'])], tmp_path)
    _check(case, result, numpy_ref(**data))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_lost_contribution(level, monkeypatch, tmp_path):
    from neuron_sim.cloth.thermal.cloth_dissipation_heat import kernel
    from neuron_sim.runtime.conv import scatter_static
    from tests.support.kernel_contract_checks import simulator_only

    data = _data('shared')
    monkeypatch.setattr(kernel, 'scatter_add_static', scatter_static)
    if level == 'nki':
        with simulator_only():
            result = kernel.cloth_dissipation_heat(**data)
    else:
        result = _compiled(data, kernel.build(faces=FACES, vertices=5), tmp_path)
    assert_array_equal(result.node_heat, [[4, 16, 4, 16, 0]])
    expected = numpy_ref(**data)
    with pytest.raises(AssertionError, match='node_heat'):
        _check('shared', result, expected)
