"""Independent scalar quadrature and probe-coordinate derivative checks.

Dynamic Poly6 snapshots on the NKI and compiled trn2 simulators.
"""

import inspect
import math

import numpy as np
import pytest

from neuron_sim.sph.core.sph_multiscale_probe import static
from neuron_sim.sph.core.sph_multiscale_probe import reference as numpy_ref
from neuron_sim.sph.core.sph_multiscale_probe.static import BINDING
from tests.render.export.test_render_basis_exchange import compile_replay


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def cloud(dtype, envs=1, count=11, probes=4):
    rng = np.random.default_rng(710)
    shape = (envs, count)
    return dict(pos=rng.uniform(-.6, .6, (*shape, 3)).astype(dtype),
                mass=rng.uniform(.2, 2, shape).astype(dtype),
                density=rng.uniform(.5, 3, shape).astype(dtype),
                valid=rng.random(shape) > .15,
                smoothing_length=rng.uniform(.35, 1.5, shape).astype(dtype),
                field=rng.uniform(-1, 1, (*shape, 4)).astype(dtype),
                probe_pos=rng.uniform(-.25, .25, (envs, probes, 3)).astype(dtype),
                radius=rng.uniform(.6, 1.25, (envs, probes)).astype(dtype))


def reference(pos, mass, density, valid, smoothing_length, field, probe_pos, radius):
    shape = probe_pos.shape[:2]
    lengths = np.broadcast_to(smoothing_length, mass.shape)
    radii = np.broadcast_to(radius, shape)
    support = np.zeros(shape)
    value = np.zeros((*shape, field.shape[-1]))
    gradient = np.zeros((*value.shape, 3))
    for env, probe in np.ndindex(shape):
        center = probe_pos[env, probe].astype(float)
        reach = float(radii[env, probe])
        if not (np.isfinite(center).all() and 0 < reach < math.inf):
            continue
        terms = []
        for index in range(pos.shape[1]):
            point = pos[env, index].astype(float)
            sample = field[env, index].astype(float)
            size = float(lengths[env, index])
            amount = float(mass[env, index])
            rho = float(density[env, index])
            if not valid[env, index] or not np.isfinite([*point, *sample]).all():
                continue
            if not all(0 < number < math.inf for number in (size, amount, rho)):
                continue
            distance = math.dist(point, center)
            if distance >= size and distance >= reach:
                continue
            length = max(size, reach)
            gap = length**2 - distance**2
            weight = 315 * amount * gap**3 / (64 * math.pi * rho * length**9)
            terms.append((weight, weight * 6 * (point - center) / gap, sample))
        if not terms:
            continue
        total = math.fsum(term[0] for term in terms)
        derivative = sum(term[1] for term in terms)
        support[env, probe] = total
        for channel in range(field.shape[-1]):
            value[env, probe, channel] = math.fsum(weight * sample[channel] for weight, _, sample in terms) / total
            for axis in range(3):
                gradient[env, probe, channel, axis] = math.fsum(
                    sample[channel] * (slope[axis] * total - weight * derivative[axis]) / total**2
                    for weight, slope, sample in terms)
    return dict(value=value, gradient=gradient, support=support, probe_valid=support > 0)


def check(actual, expected, dtype):
    assert actual.keys() == expected.keys()
    np.testing.assert_array_equal(actual['probe_valid'], expected['probe_valid'], strict=True)
    for name in ('support', 'value', 'gradient'):
        result, target = actual[name], expected[name].astype(float)
        assert result.dtype == dtype and result.shape == target.shape
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[~expected['probe_valid']], 0)
        bound = (16 if dtype == np.float32 else 128) * np.finfo(dtype).eps * (1 + abs(target))
        ratio = np.max(abs(result.astype(float) - target) / bound, initial=0.)
        assert ratio <= 1, (name, ratio)


def verify(data):
    result = numpy_ref.run(**data)
    check(result, reference(**data), data['pos'].dtype.type)
    return result


def test_binding():
    assert numpy_ref.BINDING is static.BINDING
    assert static.STAGES == () and static.BINDING.segment == 'sph_multiscale_probe'
    assert tuple(inspect.signature(numpy_ref.run).parameters) == static.BINDING.reads
    assert tuple(numpy_ref.run(**cloud(np.float64))) == static.BINDING.writes


@pytest.mark.parametrize('name', ['pos', 'field', 'probe_pos', 'mass', 'radius', 'smoothing_length'])
def test_mismatched_axes(name):
    data = cloud(np.float64, envs=7)
    data[name] = data[name][:-1]
    with pytest.raises(ValueError):
        numpy_ref.run(**data)


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_batches(dtype, envs):
    data = cloud(dtype, envs)
    for array in data.values():
        array.flags.writeable = False
    verify(data)
    verify({name: array[::-1, ::-1] for name, array in data.items()})


def test_constant_normalization(dtype):
    data = cloud(dtype)
    data['field'][:] = [5, -2, 1, .25]
    result = verify(data)
    assert result['probe_valid'].all()
    np.testing.assert_array_equal(result['gradient'], 0)
    shifted = dict(data, probe_pos=data['probe_pos'] + dtype(.01))
    assert not np.array_equal(reference(**shifted)['support'], result['support'])


def test_linear_recovery(dtype):
    data = cloud(dtype, count=6, probes=1)
    data['pos'][0] = np.vstack((np.eye(3), -np.eye(3)))
    data['probe_pos'].fill(0)
    data['valid'].fill(True)
    matrix = np.array([[1, 2, -3], [-2, 0, 1]], dtype=dtype)
    data.update(mass=np.ones((1, 6), dtype), density=np.ones((1, 6), dtype),
                radius=dtype(np.sqrt(3)), smoothing_length=.5, field=data['pos'] @ matrix.T + 2)
    result = verify(data)
    np.testing.assert_array_equal(result['value'], 2)
    np.testing.assert_allclose(result['gradient'][0, 0], matrix, rtol=16 * np.finfo(dtype).eps, atol=0)


def test_volume_not_equal_weights(dtype):
    data = cloud(dtype, count=2, probes=1)
    data['valid'][:] = True
    data['pos'][:] = data['probe_pos']
    data['mass'][:] = [1, 3]
    data['density'][:] = [2, 1]
    data.update(smoothing_length=1, radius=1, field=np.array([[[0, 7], [7, 0]]], dtype))
    result = verify(data)
    np.testing.assert_allclose(result['value'][0, 0], [6, 1], rtol=16 * np.finfo(dtype).eps, atol=0)
    np.testing.assert_array_equal(result['gradient'], 0)


def test_split_and_permute(dtype):
    data = cloud(dtype)
    data['valid'][:] = True
    data['pos'][0, 0] = 0
    expected = reference(**data)
    verify(data)
    data['mass'][0, 0] /= 2
    order = [0, *range(10, -1, -1)]
    for name in ('pos', 'field', 'mass', 'density', 'valid', 'smoothing_length'):
        data[name] = data[name][:, order]
    check(numpy_ref.run(**data), expected, dtype)


def test_moving_support(dtype):
    data = cloud(dtype, count=2, probes=1)
    data['pos'][:] = [[1, 0, 0], [0, 1.25, 0]]
    data['probe_pos'].fill(0)
    data['valid'][:] = True
    data['radius'][:] = 1
    data['smoothing_length'][:] = [.5, 1.25]
    assert not verify(data)['probe_valid'].item()
    data['smoothing_length'][0, 1] = 1.5
    np.testing.assert_array_equal(verify(data)['value'][0, 0], data['field'][0, 1])
    data['radius'][:] = 1.125
    assert verify(data)['gradient'].any()
    data['pos'][0, 1, 1] = 2
    np.testing.assert_array_equal(verify(data)['value'][0, 0], data['field'][0, 0])
    data['probe_pos'][0, 0, 0] = -.5
    assert not verify(data)['probe_valid'].item()


@pytest.mark.parametrize('count,probes', [(0, 3), (3, 0), (3, 4)])
def test_empty(dtype, count, probes):
    data = cloud(dtype, count=count, probes=probes)
    data['valid'].fill(False)
    assert not verify(data)['probe_valid'].any()


def test_invalid_rows(dtype):
    data = cloud(dtype, count=9)
    data['valid'][:] = True
    data['valid'][0, 0] = False
    data['mass'][0, 1:3] = [0, np.nan]
    data['density'][0, 3:5] = [-1, np.inf]
    data['smoothing_length'][0, 5] = 0
    data['pos'][0, 6, 0] = np.inf
    data['field'][0, 7, 2] = np.nan
    data['pos'][0, 8] = 0
    data['radius'][0, :2] = [0, np.nan]
    data['probe_pos'][0, 2, 1] = np.inf
    with np.errstate(all='raise'):
        result = verify(data)
    np.testing.assert_array_equal(result['probe_valid'], [[False, False, False, True]])
    np.testing.assert_array_equal(result['value'][0, 3], data['field'][0, 8])


def test_gradient_by_difference(dtype):
    data = cloud(dtype, envs=7)
    data['radius'][:] = 2
    data['smoothing_length'][:, ::2] = 2.5
    result = verify(data)
    step = np.finfo(float).eps ** .2
    for axis in range(3):
        shift = np.eye(3)[axis] * step
        samples = [reference(**dict(data, probe_pos=data['probe_pos'] + offset * shift))['value']
                   for offset in (-2, -1, 1, 2)]
        difference = (samples[0] - 8 * samples[1] + 8 * samples[2] - samples[3]) / (12 * step)
        tolerance = 16 * (np.finfo(dtype).eps if dtype == np.float32 else step**4)
        np.testing.assert_allclose(result['gradient'][..., axis], difference, rtol=tolerance, atol=tolerance)


LIMIT = 16 * np.finfo(np.float32).eps


def _check(actual, expected):
    assert tuple(actual) == tuple(expected) == BINDING.writes
    np.testing.assert_array_equal(actual['probe_valid'], expected['probe_valid'], strict=True)
    for key in ('value', 'gradient', 'support'):
        result, target = actual[key], expected[key]
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        np.testing.assert_array_equal(result[~expected['probe_valid']], 0.)
        reference = target.astype(np.float64)
        error = abs(result - reference)
        ratio = (error / (LIMIT * (abs(reference) + 1))).max(initial=0.)
        assert ratio <= 1, key


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def sample(request, tmp_path_factory):
    from neuron_sim.sph.core.sph_multiscale_probe import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    assert device.BINDING is BINDING
    graphs = {}

    def execute(data, group=1):
        expected = numpy_ref.run(**data)
        frame = device._pack(**data)
        count, probes, channels = frame.mass.shape[1], frame.radius.shape[1], frame.field.shape[2]
        key = group, count, probes, channels
        if key not in graphs:
            kernel = device.build(G=group, count=count, probes=probes, channels=channels)
            assert (kernel.reads, kernel.writes) == (BINDING.reads, BINDING.writes)
            replay = None
            if request.param == 'trn2':
                _, replay = compile_replay(kernel, frame, tmp_path_factory.mktemp('probe'))
            graphs[key] = kernel, replay
        kernel, replay = graphs[key]
        if request.param == 'nki':
            with simulator_only():
                actual = device.run(**data, kernel=kernel)
        else:
            chunks = [replay(*args) for args in kernel.batches(frame)]
            width = 128 * group
            assert len(chunks) == (frame.nenv + width - 1) // width
            actual = {}
            for key, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
                raw = np.concatenate(parts).reshape(-1, *expected[key].shape[1:])[:frame.nenv]
                if key == 'probe_valid':
                    assert raw.dtype == np.int32 and np.isin(raw, (0, 1)).all()
                    raw = raw.astype(bool)
                actual[key] = raw
        _check(actual, expected)
        return actual

    return execute


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('envs', [1, 7, 129])
def test_mixed_resolutions(sample, envs):
    sample(cloud(np.float32, envs))


@pytest.mark.simulator
@pytest.mark.compiled
def test_grouped_tail(sample):
    data = cloud(np.float32, 257, count=3, probes=1)
    data['field'] = data['field'][:, :, :2]
    sample(data, group=2)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', BINDING.reads)
def test_dynamic_port(sample, name):
    data = cloud(np.float32, 7)
    before = sample(data)
    if name == 'valid':
        data[name] = ~data[name]
    elif name in ('pos', 'probe_pos', 'field'):
        data[name] += np.float32(.125)
    else:
        data[name][:, ::2] *= np.float32(1.25)
    after = sample(data)
    assert not np.array_equal(before['value'], after['value'])


@pytest.mark.simulator
@pytest.mark.compiled
def test_volume(sample):
    data = cloud(np.float32)
    data['valid'][:] = False
    data['valid'][:, :2] = True
    data['pos'].fill(0)
    data['probe_pos'].fill(0)
    data['mass'][0, :2] = [1, 3]
    data['density'][0, :2] = [2, 1]
    data['field'][0, :2] = [[0, 7, -7, 3], [7, 0, 0, 3]]
    data.update(radius=1., smoothing_length=1.)
    result = sample(data)
    np.testing.assert_allclose(result['value'][0, 0], [6, 1, -1, 3], rtol=LIMIT, atol=0)
    np.testing.assert_array_equal(result['gradient'], 0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_constant_field(sample):
    data = cloud(np.float32, 7)
    data['field'][:] = [5, -12, 0, 10000]
    result = sample(data)
    np.testing.assert_array_equal(result['gradient'], 0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_boundary_and_motion(sample):
    data = cloud(np.float32)
    data['valid'][:] = False
    data['valid'][0, :2] = True
    data['pos'][0, :2] = [[1, 0, 0], [0, 1.25, 0]]
    data['probe_pos'].fill(0)
    data['radius'].fill(1.)
    data['smoothing_length'][0, :2] = [.5, 1.25]
    assert not sample(data)['probe_valid'].any()
    data['smoothing_length'][0, 1] = 1.5
    np.testing.assert_array_equal(sample(data)['value'][0, 0], data['field'][0, 1])
    data['radius'][:] = 1.125
    assert sample(data)['gradient'].any()
    data['pos'][0, 1, 1] = 2
    np.testing.assert_array_equal(sample(data)['value'][0, 0], data['field'][0, 0])
    data['probe_pos'][:, :, 0] = -.5
    assert not sample(data)['probe_valid'].any()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('change', ['split', 'permutation'])
def test_invariance(sample, change):
    data = cloud(np.float32, 7)
    data['valid'][:] = True
    data['valid'][:, -1] = False
    data['pos'][:, 0] = 0
    baseline = numpy_ref.run(**data)
    sample(data)
    for key in ('pos', 'mass', 'density', 'smoothing_length', 'valid', 'field'):
        if change == 'split':
            if key == 'mass':
                data[key][:, 0] *= .5
            data[key][:, -1] = data[key][:, 0]
        else:
            data[key] = data[key][:, ::-1]
    _check(sample(data), baseline)


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_invalid_rows(sample):
    data = cloud(np.float32, 7)
    data['valid'][:] = True
    data['valid'][0, 0] = False
    data['mass'][0, 1:3] = [0, np.nan]
    data['density'][0, 3:5] = [-1, np.inf]
    data['smoothing_length'][0, 5:7] = [0, np.nan]
    data['pos'][0, 7, 0] = np.inf
    data['field'][0, 8, 3] = np.nan
    data['field'][0, 9, 0] = -np.inf
    data['pos'][0, 10] = 0
    data['radius'][0, :2] = [0, np.nan]
    data['probe_pos'][0, 2, 1] = np.inf
    data['valid'][1] = False
    result = sample(data)
    np.testing.assert_array_equal(result['probe_valid'][0], [False, False, False, True])
    np.testing.assert_array_equal(result['value'][0, 3], data['field'][0, 10])
    assert not result['probe_valid'][1].any()
