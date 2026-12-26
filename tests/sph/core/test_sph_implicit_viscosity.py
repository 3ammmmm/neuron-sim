"""Dense velocity-space replay independent of the sparse impulse iteration.

Check both NKI and the compiled trn2 program against the reference.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.core.sph_implicit_viscosity.reference import sph_implicit_viscosity
from tests.support import compiled as compiled_support


def scene(environments=1, dtype=np.float64):
    def batch(values, kind=dtype):
        array = np.asarray(values, kind)
        return np.broadcast_to(array, (environments, *array.shape)).copy()

    return dict(vel=batch([[2, 0, -1], [-1, 3, 0], [0, -2, 2], [1, 1, 1], [0, 1, 2], [-1, 0, 1]]),
                mass=batch([1, 2, 4, 0, 0, 0]), valid=batch([True] * 6, bool),
                pair=batch([[0, 1], [0, 2], [1, 3], [4, 1], [2, 5]], int), pair_valid=batch([True] * 5, bool),
                weight=batch([1, 2, 1, 1, 1]), wall_id=batch([-1, -1, -1, 0, 0, 1], int),
                nwall=2, dt=0.5, iterations=4)


def dense(data, env):
    initial = data['vel'][env].astype(float)
    mass = data['mass'][env, :3].astype(float)
    step = np.broadcast_to(data['dt'], (len(data['vel']),))[env].item()
    edges = data['pair'][env]
    incidence = np.zeros((len(edges), len(initial)))
    for index, (first, second) in enumerate(edges):
        if data['pair_valid'][env, index]:
            incidence[index, first] = 1
            incidence[index, second] = -1
    drag = np.diag(data['weight'][env].astype(float))
    laplace = incidence.T @ drag @ incidence
    matrix = np.diag(mass) + step * laplace[:3, :3]
    rhs = mass[:, None] * initial[:3] - step * laplace[:3, 3:] @ initial[3:]
    exact = np.linalg.solve(matrix, rhs)
    alpha = 1 / (1 + 2 * step * max(laplace.diagonal()[:3] / mass))
    velocity = initial.copy()
    history = np.zeros((data['iterations'], *initial.shape))
    average = np.zeros_like(velocity)
    impulse = np.zeros_like(initial)
    exchange = np.zeros((len(edges), 3))
    for residual in history:
        average = (1 - alpha) * average + alpha * velocity
        exchange = -step * drag @ incidence @ average
        impulse[:3] = incidence[:, :3].T @ exchange
        velocity[:3] = initial[:3] + impulse[:3] / mass[:, None]
        force = -incidence.T @ (drag @ (incidence @ velocity))
        residual[:3] = step * force[:3] - mass[:, None] * (velocity[:3] - initial[:3])
    reaction = np.zeros((2, 3))
    for node in range(3, 6):
        reaction[data['wall_id'][env, node]] -= laplace[node] @ average
    return dict(vel=velocity, impulse=impulse, residual=history, pair_impulse=exchange, wall_force=reaction), exact


@pytest.mark.parametrize('iterations', [0, 1, 2, 5, 8])
@pytest.mark.parametrize('scale', [1, 5])
def test_dense_replay(iterations, scale):
    data = scene()
    data['iterations'] = iterations
    data['weight'] *= scale
    expected, exact = dense(data, 0)
    result = sph_implicit_viscosity(**data)
    for key, reference in expected.items():
        np.testing.assert_array_equal(result[key], reference[None], strict=True)
    if iterations:
        assert np.linalg.norm(result['vel'][0, :3] - exact) < np.linalg.norm(data['vel'][0, :3] - exact)
    first, second, third, fourth, fifth = result['pair_impulse'][0]
    np.testing.assert_array_equal(result['impulse'][0, :3],
                                  [first + second, -first + third - fourth, -second + fifth])
    np.testing.assert_array_equal(data['dt'] * result['wall_force'][0], [fourth - third, -fifth])


def test_synchronous_velocity_system():
    data = scene()
    matrix = np.array([[2.5, -0.5, -1], [-0.5, 3.5, 0], [-1, 0, 5.5]])
    mass = np.diag([1., 2., 4.])
    velocity = data['vel'][0, :3].copy()
    rhs = mass @ velocity
    rhs[1] += 0.5 * (data['vel'][0, 3] + data['vel'][0, 4])
    rhs[2] += 0.5 * data['vel'][0, 5]
    result = sph_implicit_viscosity(**data)
    for residual in result['residual'][0]:
        velocity += np.linalg.solve(mass, rhs - matrix @ velocity) / 4
        np.testing.assert_array_equal(residual[:3], rhs - matrix @ velocity)
    np.testing.assert_array_equal(result['vel'][0, :3], velocity)
    np.testing.assert_array_equal(result['impulse'].sum(1), -data['dt'] * result['wall_force'].sum(1))


def test_direct_solution_diagnostic():
    data = scene()
    data['iterations'] = 160
    _, exact = dense(data, 0)
    result = sph_implicit_viscosity(**data)
    error = np.linalg.norm(result['vel'][0, :3] - exact)
    assert error < np.finfo(float).eps * np.linalg.norm(data['vel'])
    assert np.linalg.norm(result['residual'][0, -1]) < np.finfo(float).eps * np.linalg.norm(data['vel'])


def test_float32_environments():
    rng = np.random.default_rng(36)
    data = scene(129, np.float32)
    data['vel'][:] = rng.normal(size=data['vel'].shape)
    data['mass'][:, :3] = rng.uniform(0.25, 4, (129, 3))
    data['weight'][:] = rng.uniform(0, 3, (129, 5))
    data['pair_valid'][:] = rng.random((129, 5)) > 0.2
    data['dt'] = rng.uniform(0.01, 1, 129).astype(np.float32)
    data['iterations'] = 9
    result = sph_implicit_viscosity(**data)
    references = [dense(data, env)[0] for env in range(129)]
    for key, actual in result.items():
        expected = np.stack([ref[key] for ref in references])
        assert actual.dtype == np.float32 and actual.shape == expected.shape
        ratio = np.abs(actual - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1
    np.testing.assert_array_equal(result['vel'][:, 3:], data['vel'][:, 3:])
    assert not result['pair_impulse'][~data['pair_valid']].any()


@pytest.mark.parametrize('weight', [2**-12, 1, 2**14])
def test_two_body_dissipation(weight):
    data = scene()
    data['wall_id'].fill(-1)
    data['mass'].fill(1)
    data.update(nwall=0, iterations=1, pair=data['pair'][:, :1], pair_valid=data['pair_valid'][:, :1],
                weight=np.array([[weight]]))
    result = sph_implicit_viscosity(**data)
    relative = data['vel'][0, 1] - data['vel'][0, 0]
    expected = (0.5 * weight) / (1 + weight) * relative
    np.testing.assert_array_equal(result['impulse'][0, :2], [expected, -expected])
    assert np.sum(result['vel'] ** 2) < np.sum(data['vel'] ** 2)
    assert result['wall_force'].shape == (1, 0, 3)


@pytest.mark.parametrize('mode', ['uniform', 'empty', 'disabled', 'zero_weight', 'zero_dt', 'wall_only'])
def test_no_response(mode):
    data = scene(7, np.float32)
    if mode == 'uniform':
        data['vel'][:] = [1.25, -3, 2]
    elif mode == 'empty':
        for key in ('pair', 'pair_valid', 'weight'):
            data[key] = data[key][:, :0]
    elif mode == 'disabled':
        data['pair_valid'].fill(False)
        data['pair'].fill(-99)
        data['weight'].fill(np.nan)
    elif mode == 'zero_weight':
        data['weight'].fill(0)
    elif mode == 'zero_dt':
        data['dt'] = 0
    else:
        data['wall_id'][:, :3] = 0
    original = data['vel'].copy()
    result = sph_implicit_viscosity(**data)
    np.testing.assert_array_equal(result.pop('vel'), original, strict=True)
    for value in result.values():
        assert not value.any()


def test_invalid_node_repeated_and_reversed_edges():
    data = scene()
    data['valid'][0, 2] = False
    data['vel'][0, 2] = np.nan
    data['pair'][0, 1] = [1, 0]
    result = sph_implicit_viscosity(**data)
    np.testing.assert_array_equal(result['pair_impulse'][0, 1], -2 * result['pair_impulse'][0, 0])
    assert not result['impulse'][0, 2].any()
    assert np.isnan(result['vel'][0, 2]).all()
    assert not result['wall_force'][0, 1].any()
    assert np.isfinite(result['residual']).all()


@pytest.mark.parametrize(('field', 'value'), [('weight', -1), ('mass', 0), ('wall_id', 2), ('pair', [1, 1]),
                                             ('pair', [-1, 2]), ('weight', np.inf)])
def test_bad_slot(field, value):
    data = scene()
    data[field][0, 0] = value
    with pytest.raises(ValueError):
        sph_implicit_viscosity(**data)


@pytest.fixture(params=['mixed', 'viscous', 'moving', 'masked', 'isolated', 'tail'])
def case(request):
    kind = request.param
    nenv = {'mixed': 1, 'tail': 129}.get(kind, 7)
    rng = np.random.default_rng(136)
    vel = rng.normal(size=(nenv, 6, 3)).astype(np.float32)
    mass = rng.uniform(0.25, 4, (nenv, 6)).astype(np.float32)
    valid = np.ones_like(mass, bool)
    wall_id = np.tile(np.array([-1, -1, -1, 0, 0, 1], np.int32), (nenv, 1))
    mass[:, 3:] = 0
    pair = np.tile(np.array([[0, 1], [2, 0], [1, 3], [4, 1], [2, 5]], np.int32), (nenv, 1, 1))
    weight = rng.uniform(0.1, 3, (nenv, 5)).astype(np.float32)
    enabled = np.ones_like(weight, bool)
    step = rng.uniform(0.05, 0.7, nenv).astype(np.float32)
    if kind == 'viscous':
        weight *= 128
        pair[:, 1] = [0, 1]
    elif kind == 'moving':
        wall_id[::2, 4:] = [1, 0]
        vel[:, 3:] += np.arange(nenv)[:, None, None]
        pair[:, 0] = [3, 4]
    elif kind == 'masked':
        enabled[:, 0] = False
        pair[:, 0] = [-10, 200]
        weight[:, 0] = np.nan
        valid[:, 2] = False
        vel[:, 2] = np.nan
        mass[:, 2] = np.nan
        step[::2] = 0
    elif kind == 'isolated':
        weight[:, [1, 4]] = 0
        weight[::2] = 0
        enabled[1] = False
    elif kind == 'tail':
        enabled[:] = rng.random(enabled.shape) > 0.2
        pair[1::2] = pair[1::2, :, ::-1].copy()
        pair[-1] = [[5, 0], [1, 2], [0, 2], [2, 4], [0, 3]]
        enabled[-1] = True
    return dict(vel=vel, mass=mass, valid=valid, pair=pair, pair_valid=enabled, weight=weight,
                wall_id=wall_id, nwall=2, dt=step)


def _residual_scale(case, rounds):
    """Sum magnitudes of individual dt F edge terms and inertia at each reference iterate."""
    fluid = case['valid'] & (case['wall_id'] == -1)
    env, slot = np.nonzero(case['pair_valid'])
    first, second = case['pair'][env, slot].T
    used = case['valid'][env, first] & case['valid'][env, second] & (fluid[env, first] | fluid[env, second])
    env, slot = env[used], slot[used]
    left, right = (env, first[used]), (env, second[used])
    coupling = case['dt'][env] * case['weight'][env, slot]
    scales = []
    for iteration in range(1, rounds + 1):
        velocity = sph_implicit_viscosity(**case, iterations=iteration)['vel']
        scale = np.zeros_like(velocity, dtype=np.float64)
        scale[fluid] = np.abs(case['mass'][fluid, None] * (velocity[fluid] - case['vel'][fluid]))
        terms = np.abs(coupling[:, None] * (velocity[right] - velocity[left]))
        np.add.at(scale, left, terms)
        np.add.at(scale, right, terms)
        scales.append(iteration * (scale + 1))
    return np.stack(scales, axis=1)


def _check(actual, case, rounds):
    expected = sph_implicit_viscosity(**case, iterations=rounds)
    assert actual.keys() == expected.keys()
    for name, reference in expected.items():
        value = actual[name]
        assert value.dtype == np.float32 and value.shape == reference.shape
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        zeros = reference == 0
        np.testing.assert_array_equal(value[zeros].view(np.uint32), reference[zeros].view(np.uint32))
        scale = _residual_scale(case, rounds) if name == 'residual' else 1 + np.abs(reference.astype(np.float64))
        error = np.abs(value[finite].astype(np.float64) - reference[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * scale[finite])
        assert ratio.max(initial=0) <= 1, name
    fixed = ~case['valid'] | (case['wall_id'] != -1)
    np.testing.assert_array_equal(actual['vel'][fixed].view(np.uint32), case['vel'][fixed].view(np.uint32))
    unchanged = (expected['vel'] == case['vel']).all(axis=-1) & (expected['impulse'] == 0).all(axis=-1)
    np.testing.assert_array_equal(actual['vel'][unchanged].view(np.uint32), expected['vel'][unchanged].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize('rounds', [1, 4])
def test_nki(case, rounds):
    from neuron_sim.sph.core.sph_implicit_viscosity import kernel as viscosity
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        actual = viscosity.run(**case, iterations=rounds)
    _check(actual, case, rounds)


@pytest.mark.simulator
@pytest.mark.parametrize('count,slots,rounds', [(0, 0, 2), (1, 0, 3), (2, 1, 0)])
def test_nki_empty(count, slots, rounds):
    from neuron_sim.sph.core.sph_implicit_viscosity import kernel as viscosity
    from tests.support import kernel_contract_checks as _testing

    data = dict(vel=np.ones((7, count, 3), np.float32), mass=np.ones((7, count), np.float32),
                valid=np.ones((7, count), bool), pair=np.tile(np.array([0, 1], np.int32), (7, slots, 1)),
                pair_valid=np.ones((7, slots), bool), weight=np.ones((7, slots), np.float32),
                wall_id=np.full((7, count), -1, np.int32), nwall=0, dt=0.5, iterations=rounds)
    with _testing.simulator_only():
        actual = viscosity.run(**data)
    for name, expected in sph_implicit_viscosity(**data).items():
        np.testing.assert_array_equal(actual[name], expected, strict=True)


@pytest.mark.compiled
@pytest.mark.parametrize('rounds', [1, 4])
def test_trn2(case, rounds, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_implicit_viscosity import kernel as viscosity

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.fresh()
    nenv, count = case['mass'].shape
    kernel = viscosity.build(count, case['pair'].shape[1], case['nwall'], rounds)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    data = SimpleNamespace(nenv=nenv, **case)
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    actual = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        assert all(part.shape[:2] == (128, 1) for part in parts)
        actual[name] = np.concatenate(parts)[:nenv, 0]
    actual['residual'] = actual['residual'].reshape(nenv, rounds, count, 3)
    _check(actual, case, rounds)
