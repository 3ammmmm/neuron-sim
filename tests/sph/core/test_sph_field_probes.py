"""Independent particle enumeration and analytic tests for moving SPH probes.

Moving probes: compare both NKI execution paths with the float32 reference.
"""

import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_field_probes.reference import run
from neuron_sim.sph.core.sph_field_probes.reference import run as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def cloud(dtype, envs=1, particles=13, probes=5):
    rng = np.random.default_rng(610)
    shape = (envs, particles)
    return dict(pos=rng.uniform(-1, 1, (*shape, 3)).astype(dtype),
                valid=rng.random(shape) > .2, mass=rng.uniform(.1, 2, shape).astype(dtype),
                density=rng.uniform(.5, 4, shape).astype(dtype),
                vel=rng.normal(size=(*shape, 3)).astype(dtype),
                temperature=rng.uniform(250, 400, shape).astype(dtype),
                concentration=rng.random((*shape, 2)).astype(dtype),
                probe_pos=rng.uniform(-.5, .5, (envs, probes, 3)).astype(dtype),
                radius=rng.uniform(.75, 2, (envs, probes)).astype(dtype))


def enumerate_fields(pos, mass, density, valid, probe_pos, radius, **fields):
    shape = probe_pos.shape[:2]
    radii = np.broadcast_to(radius, shape)
    samples = {'density': density, **fields}
    expected = {}
    for name, field in samples.items():
        prefix = '' if name == 'density' else name + '_'
        expected[name] = np.zeros(shape + field.shape[2:])
        axes = field.shape[2:] if name == 'concentration' else ()
        expected[prefix + 'support'] = np.zeros(shape + axes)
        expected[prefix + 'valid'] = np.zeros(shape + axes, bool)

    for env, probe in np.ndindex(shape):
        center = probe_pos[env, probe]
        length = float(radii[env, probe])
        if not (0 < length < math.inf and np.isfinite(center).all()):
            continue
        neighbors = []
        for particle, point in enumerate(pos[env]):
            amount = float(mass[env, particle])
            rho = float(density[env, particle])
            if not valid[env, particle] or not (0 < amount < math.inf and 0 < rho < math.inf):
                continue
            squared = math.fsum((float(coord) - float(origin))**2 for coord, origin in zip(point, center, strict=True))
            if squared < length**2:
                kernel = 315 * (length**2 - squared)**3 / (64 * math.pi * length**9)
                neighbors.append((particle, kernel * amount / rho))
        for name, field in samples.items():
            prefix = '' if name == 'density' else name + '_'
            for component in np.ndindex(field.shape[2:]):
                terms = []
                weights = []
                for particle, weight in neighbors:
                    value = field[env, particle]
                    if name == 'vel' and not np.isfinite(value).all():
                        continue
                    scalar = float(value[component])
                    if math.isfinite(scalar):
                        weights.append(weight)
                        terms.append(weight * scalar)
                total = math.fsum(weights)
                if total:
                    index = (env, probe) + component
                    slot = (env, probe) if name == 'vel' else index
                    expected[prefix + 'support'][slot] = total
                    expected[prefix + 'valid'][slot] = True
                    expected[name][index] = math.fsum(terms) / total
    return expected


def check(data):
    actual = run(**data)
    expected = enumerate_fields(**data)
    dtype = data['pos'].dtype
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        assert value.dtype == dtype
        np.testing.assert_array_equal(value[target == 0], 0)
        ratio = abs(value.astype(float) - target) / (16 * np.finfo(dtype).eps * (abs(target) + 1))
        peak = ratio.max(initial=0)
        assert peak <= 1, (name, peak)
    return actual


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_cloud(dtype, envs):
    data = cloud(dtype, envs)
    for array in data.values():
        array.flags.writeable = False
    result = check(data)
    for value in result.values():
        assert not any(np.shares_memory(value, source) for source in data.values())


def test_constant_fields(dtype):
    data = cloud(dtype, 7)
    data['radius'] = 4
    data['vel'][:] = [-2, 0, 4]
    data['temperature'][:] = 320
    data['concentration'][:] = [.25, .5]
    data['density'][:] = 8
    assert check(data)['valid'].all()


def test_symmetric_field(dtype):
    data = cloud(dtype, particles=2, probes=1)
    data['valid'][:] = True
    data['pos'][:] = [[-.25, .5, 0], [.25, -.5, 0]]
    data['probe_pos'][:] = 0
    data['radius'] = 1
    data['mass'][:] = [1, 3]
    data['density'][:] = [2, 6]
    data['vel'][:] = [[1, 2, -3], [-1, -2, 3]]
    result = check(data)
    np.testing.assert_array_equal(result['vel'], 0)
    assert result['density'].item() == 4


def test_coincident_volume_weights(dtype):
    data = cloud(dtype, particles=2, probes=1)
    data['valid'][:] = True
    data['pos'][:] = data['probe_pos']
    data['radius'] = 1
    data['mass'][:] = [1, 1]
    data['density'][:] = [1, 3]
    data['temperature'][:] = [100, 300]
    result = check(data)
    assert result['valid'].item()
    np.testing.assert_array_equal(result['temperature'], 150)


def test_support_edge(dtype):
    data = cloud(dtype, particles=1, probes=303)
    data['valid'][:] = True
    data['pos'][:] = 0
    data['probe_pos'][:] = [0, 0, 1]
    radii = np.linspace(.25, 1.75, 303, dtype=dtype)
    radii[150:153] = [np.nextafter(dtype(1), dtype(0)), 1, np.nextafter(dtype(1), dtype(2))]
    data['radius'] = radii
    near = abs(radii**2 - 1) < 16 * np.finfo(dtype).eps * (radii**2 + 1)
    assert near.sum() <= .01 * radii.size
    result = check(data)
    np.testing.assert_array_equal(result['valid'][0], radii > 1)
    assert result['support'][0, 152] > 0


def test_move_and_permute(dtype):
    data = cloud(dtype, 7)
    before = check(data)
    order = [4, 2, 0, 3, 1]
    for name in ('radius', 'probe_pos'):
        data[name] = data[name][:, order]
    after = check(data)
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value[:, order])
    data['probe_pos'][:, 1] += 10
    moved = check(data)
    assert after['valid'][:, 1].any() and not moved['valid'][:, 1].any()


@pytest.mark.parametrize('absent', [
    ('vel',), ('temperature', 'concentration'), ('vel', 'temperature', 'concentration'),
])
def test_optional_fields(dtype, absent):
    data = cloud(dtype)
    for name in absent:
        del data[name]
    check(data)


def test_partial_samples(dtype):
    data = cloud(dtype, particles=3)
    data['radius'] = 4
    data['valid'][:] = True
    data['vel'][0, 0, 2] = np.inf
    data['temperature'][:] = np.nan
    data['concentration'][0, :2, 0] = np.nan
    data['concentration'][0, 2, 1] = np.nan
    result = check(data)
    assert result['valid'].all() and not result['temperature_valid'].any()
    data['concentration'] = data['concentration'][..., 0]
    check(data)


def test_bad_particles_and_probes(dtype):
    data = cloud(dtype, particles=8, probes=5)
    data['valid'][:] = True
    data['valid'][0, 0] = False
    data['mass'][0, 1:4] = [0, -1, np.inf]
    data['density'][0, 4:6] = [np.nan, 0]
    data['pos'][0, 6, 0] = np.nan
    data['radius'] = [4, 0, -1, np.inf, 4]
    data['probe_pos'][0, 4, 1] = np.inf
    with np.errstate(all='raise'):
        result = check(data)
    np.testing.assert_array_equal(result['valid'], [[True, False, False, False, False]])


@pytest.mark.parametrize(('particles', 'probes'), [(0, 3), (4, 0), (9, 5)])
def test_empty_domain(dtype, particles, probes):
    data = cloud(dtype, 7, particles, probes)
    data['valid'][:] = False
    assert not check(data)['valid'].any()


def _cloud(envs=1, count=11, probes=5):
    rng = np.random.default_rng(161)
    shape = (envs, count)
    return dict(pos=rng.uniform(-1, 1, (*shape, 3)).astype('f'), mass=rng.uniform(.2, 3, shape).astype('f'),
                density=rng.uniform(.5, 5, shape).astype('f'), valid=rng.random(shape) > .15,
                probe_pos=rng.uniform(-.5, .5, (envs, probes, 3)).astype('f'),
                radius=rng.uniform(.7, 2, (envs, probes)).astype('f'), vel=rng.normal(size=(*shape, 3)).astype('f'),
                temperature=rng.uniform(260, 370, shape).astype('f'),
                concentration=rng.random((*shape, 2), dtype=np.float32))


def _compare(actual, expected):
    assert actual.keys() == expected.keys()
    worst = (0., '', 0)
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target)
            continue
        ref = target.astype(np.float64)
        ratio = abs(value - ref) / (16 * np.finfo(np.float32).eps * (abs(ref) + 1))
        index = np.unravel_index(ratio.argmax(), target.shape)
        assert ratio[index] <= 1, (name, index, value[index], target[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        support = 'support' if name == 'density' else name + '_support'
        if support in expected:
            np.testing.assert_array_equal(value[expected[support] == 0], 0.)
        elif name.endswith('support'):
            np.testing.assert_array_equal(value[target == 0], 0.)


@pytest.fixture(params=['nki', 'trn2'])
def kernel_check(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_field_probes import kernel as device
    from tests.support import kernel_contract_checks as _testing

    launches = 0

    def compiled(kernel, args):
        nonlocal launches
        from tests.support import compiled

        folder = tmp_path / str(launches)
        folder.mkdir()
        launches += 1
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        return outputs

    def execute(state, kernel=None):
        before = {name: np.copy(value) for name, value in state.items()}
        expected = reference(**state)
        previous = launches
        sim = request.param == 'nki'
        with _testing.simulator_only() if sim else nullcontext():
            actual = device.run(**state, kernel=kernel, launch=None if sim else compiled)
        if not sim:
            assert launches - previous == (len(state['pos']) + 127) // 128
        for name, value in before.items():
            np.testing.assert_array_equal(state[name], value)
        _compare(actual, expected)
        return actual

    return execute


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('envs', [1, 7, 129])
def test_kernel_cloud(kernel_check, envs):
    kernel_check(_cloud(envs))


@pytest.mark.simulator
@pytest.mark.compiled
def test_moving_same_build(kernel_check):
    from neuron_sim.sph.core.sph_field_probes import kernel as device

    state = _cloud(7, count=6, probes=3)
    state['valid'][:] = True
    state['probe_pos'][:] = state['pos'][:, :3]
    state['radius'] = .2
    kernel = device.build(count=6, probes=3, channels=2)
    first = kernel_check(state, kernel)
    state['probe_pos'][:] = state['pos'][:, 3:]
    moved = kernel_check(state, kernel)
    state['radius'] = np.array([.6, 1.7, 3.], np.float32)
    wider = kernel_check(state, kernel)
    assert np.any(moved['density'] != first['density'])
    assert np.any(moved['vel'] != wider['vel'])


@pytest.mark.simulator
@pytest.mark.compiled
def test_coincident_volume(kernel_check):
    state = _cloud(count=2, probes=1)
    state['valid'][:] = True
    state['pos'][:] = state['probe_pos'][:] = 0
    state['radius'] = 1
    state['density'][:] = [1, 4]
    state['mass'][:] = [1, 4]
    state['temperature'][:] = [300, 360]
    result = kernel_check(state)
    np.testing.assert_allclose(result['density'], 2.5, rtol=16 * np.finfo(np.float32).eps)
    np.testing.assert_allclose(result['temperature'], 330, rtol=16 * np.finfo(np.float32).eps)


@pytest.mark.simulator
@pytest.mark.compiled
def test_partial_fields(kernel_check):
    state = _cloud(3)
    state['radius'] = 3
    state['valid'][:] = True
    state['vel'][0, :, 1] = np.inf
    state['vel'][1, ::2, 2] = np.nan
    state['temperature'][1] = -np.inf
    state['concentration'][:, ::2, 0] = np.nan
    state['concentration'][2, :, 1] = np.inf
    result = kernel_check(state)
    assert result['valid'].all() and not result['vel_valid'][0].any()
    assert not result['temperature_valid'][1].any()
    assert result['concentration_valid'][2, :, 0].all() and not result['concentration_valid'][2, :, 1].any()


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_and_disabled(kernel_check):
    state = _cloud(4, probes=7)
    state['valid'][0] = False
    state['pos'][1, ::2, 0] = np.inf
    state['density'][1, 1::2] = 0
    state['mass'][2, :4] = [0, -2, np.inf, np.nan]
    state['density'][2, 4:7] = [np.nan, -3, np.inf]
    state['probe_pos'][:, 0] = 100
    state['probe_pos'][:, 1, 2] = np.nan
    state['radius'] = [3, 3, 0, -1, np.inf, np.nan, 3]
    result = kernel_check(state)
    assert not result['valid'][:2].any() and not result['valid'][:, :-1].any()
    assert result['valid'][-1, -1]


@pytest.mark.simulator
@pytest.mark.compiled
def test_strict_edge(kernel_check):
    state = _cloud(count=1, probes=3)
    state['pos'][:] = 0
    state['valid'][:] = True
    state['probe_pos'][:] = [1, 0, 0]
    state['radius'] = np.array([np.nextafter(np.float32(1), 0), 1, np.nextafter(np.float32(1), 2)])
    result = kernel_check(state)
    np.testing.assert_array_equal(result['valid'], [[False, False, True]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_scalar_concentration(kernel_check):
    state = _cloud(7)
    del state['vel'], state['temperature']
    state['concentration'] = state['concentration'][..., 0]
    state['concentration'][::2, 1::2] = np.nan
    kernel_check(state)


@pytest.mark.simulator
@pytest.mark.compiled
def test_density_only(kernel_check):
    state = _cloud(2)
    for name in ('vel', 'temperature', 'concentration'):
        del state[name]
    kernel_check(state)
