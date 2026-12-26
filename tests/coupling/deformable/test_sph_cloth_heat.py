"""Moving material samples and synchronous two-sided reservoir exchange.

Execute the same moving-mesh cases at both CPU verification levels.

Independent dense temperature solve and interface energy ledger.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_cloth_heat.static import BINDING, STAGES
from neuron_sim.coupling.deformable.sph_cloth_heat.reference import sph_cloth_heat
from neuron_sim.coupling.deformable.sph_cloth_heat import reference as numpy_ref
from tests.coupling.deformable.test_sph_cloth_heat_reference import scene as kernel_scene
from tests.support import compiled as compiled_support


def _build(fields, group=1):
    from neuron_sim.coupling.deformable.sph_cloth_heat import kernel as device

    kernel = device.build(count=fields['pos'].shape[1], node_count=fields['node_pos'].shape[1],
                          triangles=fields['triangles'], sample_face=fields['sample_face'],
                          barycentric=fields['barycentric'], iterations=fields['iterations'], G=group)
    assert device.BINDING is BINDING
    assert (kernel.reads, kernel.writes) == (BINDING.reads, BINDING.writes)
    return kernel


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda kernel, *args: kernel.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled_support.fresh()

    def compiled(kernel, *args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _compare(fields, actual, expected):
    assert actual.keys() == expected.keys()
    corners = abs(expected['corner_heat'].astype(float))
    particle = corners.sum(axis=(2, 3))
    incident = np.zeros_like(expected['node_heat'], dtype=float)
    for sample, triple in enumerate(fields['triangles'][fields['sample_face']]):
        for corner, vertex in enumerate(triple):
            incident[:, vertex] += corners[:, :, sample, corner].sum(axis=1)
    power = np.zeros_like(expected['heat_rate'], dtype=float)
    step = fields['dt'][:, None, None]
    np.divide(corners.sum(axis=3), step, out=power, where=step > 0)
    supply = sum(abs(expected[key].astype(float)).sum(axis=1) for key in ('fixed_heat', 'particle_fixed_heat'))
    sums = dict(heat=particle, node_heat=incident, heat_rate=power, external_heat=supply,
                fixed_heat=np.where(fields['fixed'], incident, 0.),
                particle_fixed_heat=np.where(fields['particle_fixed'], particle, 0.))
    frozen = dict(temperature=fields['particle_fixed'] | ~fields['valid'] | (particle == 0),
                  node_temperature=fields['fixed'] | (incident == 0))
    worst = (0., '', ())
    for name, reference in expected.items():
        value = actual[name]
        assert value.shape == reference.shape and value.dtype == reference.dtype, name
        if name == 'bad_env':
            np.testing.assert_array_equal(value, reference)
            continue
        if name in frozen:
            mask = frozen[name]
            np.testing.assert_array_equal(value[mask].view(np.uint32), fields[name][mask].view(np.uint32))
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        if name in ('weight', 'corner_heat', 'heat_rate', 'fixed_heat', 'particle_fixed_heat', 'sample_area'):
            np.testing.assert_array_equal(value[reference == 0], 0.)
        scale = abs(reference.astype(float)) + 1
        if name in sums:
            scale = max(1, fields['iterations']) * (sums[name] + 1)
        ratios = np.zeros_like(scale)
        ratios[finite] = abs(value[finite].astype(float) - reference[finite]) / (16 * np.finfo(np.float32).eps
                                                                               * scale[finite])
        index = np.unravel_index(ratios.argmax(), ratios.shape)
        assert ratios[index] <= 1, (name, index, value[index], reference[index], ratios[index])
        worst = max(worst, (float(ratios[index]), name, tuple(map(int, index))))


def _frame(fields, launch, kernel=None):
    if kernel is None:
        kernel = _build(fields)
    expected = sph_cloth_heat(**fields)
    actual = {name: np.empty_like(value) for name, value in expected.items()}
    width = 128 * kernel.G
    data = SimpleNamespace(nenv=len(fields['pos']), **fields)
    for batch, args in enumerate(kernel.batches(data)):
        for name, output in zip(kernel.writes, launch(kernel, *args), strict=True):
            assert output.shape[:2] == (128, kernel.G)
            assert output.dtype == (np.int32 if name == 'bad_env' else np.float32)
            if name == 'bad_env':
                assert np.isin(output, (0, 1)).all()
            chunk = actual[name][batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, *chunk.shape[1:])[:len(chunk)]
    _compare(fields, actual, expected)
    return actual


@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_shared_vertices(launch, iterations):
    fields = scene(np.float32)
    fields['iterations'] = iterations
    result = _frame(fields, launch)
    assert result['sample_area'][0, 0] == result['sample_area'][0, 2] > 0
    if iterations:
        assert result['heat'][0, 0] > 0 > result['heat'][0, 1]
    else:
        assert not result['corner_heat'].any()


def test_mixed_reservoirs(launch):
    fields = scene(np.float32, 7)
    fields['fixed'][::2, 1:3] = True
    fields['particle_fixed'][1:, 0] = True
    fields['node_heat_capacity'][fields['fixed']] = np.nan
    fields['heat_capacity'][fields['particle_fixed']] = np.inf
    fields['heat_capacity'][:, 1] = np.geomspace(.125, 8, 7)
    fields['resistance'][:] = np.linspace(.3, 2, 7)
    result = _frame(fields, launch)
    assert not result['bad_env'].any()
    assert result['particle_fixed_heat'][2, 0] and result['fixed_heat'][2, 1]


def test_all_prescribed(launch):
    fields = scene(np.float32, 3)
    fields['fixed'][:] = fields['particle_fixed'][:] = True
    fields['heat_capacity'][:] = fields['node_heat_capacity'][:] = 0
    fields['dt'][:] = [0, .25, 2]
    result = _frame(fields, launch)
    assert not result['heat'][0].any() and result['heat'][1:].any()


def test_degenerate(launch):
    fields = scene(np.float32, 3)
    fields['node_pos'][0] = 0
    fields['node_pos'][1, 0] = fields['node_pos'][1, 1]
    fields['node_pos'][2, 3] = fields['node_pos'][2, 2]
    result = _frame(fields, launch)
    np.testing.assert_array_equal(result['sample_area'] > 0, [[0, 0, 0], [0, 1, 0], [1, 0, 1]])


def test_invalid_and_disabled(launch):
    fields = scene(np.float32, 9)
    fields['valid'][1, 0] = False
    fields['temperature'][1, 0] = fields['pos'][1, 0, 1] = np.nan
    fields['heat_capacity'][2, 0] = 0
    fields['node_heat_capacity'][3, 2] = np.inf
    fields['dt'][4] = -.1
    fields['node_pos'][5, 2, 2] = np.nan
    fields['smoothing_length'][6] = 0
    fields['resistance'][7] = np.nan
    fields['temperature'][8, 1] = np.inf
    result = _frame(fields, launch)
    np.testing.assert_array_equal(result['bad_env'], np.arange(9) >= 2)


def test_dynamic_frames(launch):
    fields = scene(np.float32, 5)
    kernel = _build(fields)
    previous = None
    for frame, height in enumerate((0., .75, -.5)):
        fields['node_pos'][:, 1, 2] = height
        fields['pos'][:, 0, 0] = (0., 3., .5)[frame]
        fields['smoothing_length'][:] = (1., .25, 2.)[frame]
        fields['fixed'][:, 2] = frame == 1
        fields['particle_fixed'][:, 1] = frame == 2
        fields['node_heat_capacity'][:, 0] = frame + .25
        result = _frame(fields, launch, kernel)
        assert bool(result['weight'][0, 0, 0]) == (frame != 1)
        assert not np.array_equal(previous, result['sample_area'])
        previous = result['sample_area']
        for name in ('temperature', 'node_temperature'):
            fields[name] = result[name]


def test_support_boundary(launch):
    fields = scene(np.float32, 3)
    fields['pos'][:, 0] = [.25, .375, 1.]
    fields['smoothing_length'][:] = [.75, 1., 1.25]
    result = _frame(fields, launch, _build(fields, group=2))
    np.testing.assert_array_equal(result['weight'][:, 0, 0] > 0, [False, False, True])


def _random_scene(count):
    rng = np.random.default_rng(160060)
    fields = scene(np.float32, count)
    for name in ('pos', 'node_pos'):
        fields[name] += rng.uniform(-.25, .25, fields[name].shape)
    for name in ('particle_fixed', 'fixed'):
        fields[name][:] = rng.random(fields[name].shape) < .35
    fields['dt'][:] = rng.uniform(.05, 1., count)
    fields['smoothing_length'][:] = rng.uniform(.5, 2., count)
    fields['valid'][::3, 1] = False
    return fields


def test_tail(launch):
    result = _frame(_random_scene(129), launch)
    assert not np.array_equal(result['heat'][0], result['heat'][128])


@pytest.mark.simulator
def test_nki_broadcast():
    from neuron_sim.coupling.deformable.sph_cloth_heat import kernel as device

    fields = scene(np.float32, 7)
    fields['particle_fixed'] = np.array([True, False])
    _compare(fields, device.run(**fields), sph_cloth_heat(**fields))


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['missing_node', 'double_exchange', 'tail_replay'])
def test_nki_rejects_fault(monkeypatch, fault):
    from neuron_sim.coupling.deformable.sph_cloth_heat import kernel as device

    fields = _random_scene(129 if fault == 'tail_replay' else 3)
    scatter = device.scatter_add_static

    def corrupt(context, total, indices, values):
        if fault == 'missing_node' and total.shape[0] == fields['node_pos'].shape[1]:
            scatter(context, total, indices[:-1], values.rows(0, len(indices) - 1))
        else:
            scatter(context, total, indices, values)
            if fault == 'double_exchange' and total.shape[0] == fields['pos'].shape[1]:
                scatter(context, total, indices, values)

    monkeypatch.setattr(device, 'scatter_add_static', corrupt)
    kernel = _build(fields)
    first = None

    def launch(kernel, *args):
        nonlocal first
        if first is None:
            first = args
        return kernel.simulate_batch(*(first if fault == 'tail_replay' else args))

    with pytest.raises(AssertionError, match='sample_pos|heat|temperature'):
        _frame(fields, launch, kernel)


BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.coupling.deformable.sph_cloth_heat import kernel as device

    fields = kernel_scene(np.float32)
    return device.build(count=3, node_count=4, triangles=fields['triangles'], sample_face=fields['sample_face'],
                        barycentric=fields['barycentric'])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def single_launch(request, tmp_path, monkeypatch, kernel):
    if request.param == 'nki':
        return kernel.simulate_batch
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled_support.fresh()

    def compiled(*args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _single_compare(fields, actual, expected, frame=1):
    assert actual.keys() == expected.keys()
    corners = np.abs(expected['corner_heat'].astype(float))
    incident = np.zeros_like(expected['node_heat'], dtype=float)
    nodes = fields['triangles'][fields['sample_face']]
    for sample, triple in enumerate(nodes):
        for corner, vertex in enumerate(triple):
            incident[:, vertex] += corners[:, :, sample, corner].sum(axis=1)
    power = np.zeros_like(expected['heat_rate'], dtype=float)
    step = fields['dt'][:, None, None]
    np.divide(corners.sum(axis=3), step, out=power, where=step > 0)
    scales = dict(heat=corners.sum(axis=(2, 3)), heat_rate=power, node_heat=incident,
                  fixed_heat=np.where(fields['fixed'], incident, 0.),
                  external_heat=np.abs(expected['fixed_heat'].astype(float)).sum(axis=1))
    frozen = {'temperature': ~fields['valid'] | (expected['heat'] == 0),
              'node_temperature': fields['fixed'] | (expected['node_heat'] == 0)}
    for name, mask in frozen.items():
        np.testing.assert_array_equal(actual[name][mask].view(np.uint32), fields[name][mask].view(np.uint32))
    worst = (0., '', ())
    for name, reference in expected.items():
        result = actual[name]
        assert result.shape == reference.shape and result.dtype == reference.dtype, name
        if name == 'bad_env':
            np.testing.assert_array_equal(result, reference)
            continue
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(result[~finite], reference[~finite])
        if name in ('weight', 'corner_heat', 'fixed_heat', 'heat_rate'):
            np.testing.assert_array_equal(result[reference == 0], 0.)
        scale = frame * (scales[name] + 1) if name in scales else np.abs(reference.astype(float)) + 1
        ratios = np.zeros_like(scale)
        ratios[finite] = np.abs(result[finite].astype(float) - reference[finite]) / (BOUND * scale[finite])
        index = np.unravel_index(ratios.argmax(), ratios.shape)
        assert ratios[index] <= 1, (name, index, result[index], reference[index], ratios[index])
        worst = max(worst, (float(ratios[index]), name, tuple(map(int, index))))
    return worst


def _single_frame(kernel, launch, fields, frame=1):
    expected = sph_cloth_heat(**fields)
    nenv = len(fields['pos'])
    actual = {name: np.empty_like(value) for name, value in expected.items()}
    width = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
        outputs = launch(*args)
        for name, output in zip(kernel.writes, outputs, strict=True):
            assert output.dtype == (np.int32 if name == 'bad_env' else np.float32)
            assert output.shape[:2] == (128, kernel.G)
            if name == 'bad_env':
                assert np.isin(output, [0, 1]).all()
            chunk = actual[name][batch * width:(batch + 1) * width]
            chunk[:] = output.reshape(width, *chunk.shape[1:])[:len(chunk)]
    _single_compare(fields, actual, expected, frame)
    return actual


def test_isothermal(kernel, single_launch):
    fields = kernel_scene(np.float32)
    fields['temperature'][:] = fields['node_temperature'][:] = 27
    result = _single_frame(kernel, single_launch, fields)
    assert result['weight'].max() > 0
    assert not result['corner_heat'].any()


def test_single_shared_vertices(kernel, single_launch):
    fields = kernel_scene(np.float32, 7)
    fields['dt'][:] = [0, 1e-7, .01, .5, 3, 8, 1e4]
    fields['resistance'][:] = np.linspace(.2, 1.5, 7)
    result = _single_frame(kernel, single_launch, fields)
    assert np.all(result['weight'] > 0)
    assert np.all(result['node_heat'][1:, 1:3] != 0)
    assert not result['heat_rate'][0].any()


def test_reservoirs(kernel, single_launch):
    fields = kernel_scene(np.float32, 3)
    fields['fixed'][:] = [[True, False, True, False], [False, True, False, False], [True] * 4]
    fields['node_heat_capacity'][fields['fixed']] = np.nan
    result = _single_frame(kernel, single_launch, fields)
    assert np.all(result['external_heat'] != 0)
    np.testing.assert_array_equal(result['node_temperature'][fields['fixed']],
                                  fields['node_temperature'][fields['fixed']])


def test_inactive_and_bad(kernel, single_launch):
    fields = kernel_scene(np.float32, 8)
    fields['valid'][:2, 1] = False
    fields['valid'][1] = False
    fields['pos'][:2, 1] = np.nan
    fields['heat_capacity'][:2, 1] = -1
    fields['node_pos'][2] = 0
    fields['node_heat_capacity'][3, 0] = 0
    fields['resistance'][4] = np.inf
    fields['smoothing_length'][5] = -1
    fields['node_pos'][6, 1, 0] = np.nan
    fields['dt'][7] = -.1
    result = _single_frame(kernel, single_launch, fields)
    np.testing.assert_array_equal(result['bad_env'], np.arange(8) >= 3)
    assert not result['weight'][1:].any()


def test_moving_frames(kernel, single_launch):
    fields = kernel_scene(np.float32, 5)
    previous_area = None
    for frame, height in enumerate((0., .7, -.25), 1):
        fields['node_pos'][:, 1, 2] = height
        fields['pos'][:, 0, 0] = 3 if frame == 2 else 0
        fields['fixed'][:, 2] = frame == 2
        fields['heat_capacity'][:, 1] = frame + .5
        result = _single_frame(kernel, single_launch, fields, frame)
        assert bool(result['weight'][0, 0, 0]) == (frame != 2)
        if previous_area is not None:
            assert not np.array_equal(previous_area, result['sample_area'])
        previous_area = result['sample_area']
        for name in ('temperature', 'node_temperature'):
            fields[name] = result[name]


def test_single_tail(kernel, single_launch):
    fields = kernel_scene(np.float32, 129)
    fields['node_pos'][:, 3, 2] = np.linspace(-.5, .75, 129)
    fields['smoothing_length'][:] = np.linspace(.6, 2.35, 129)
    fields['temperature'][:, 0] = np.arange(129) * .25
    fields['valid'][::3, 1] = False
    fields['fixed'][::4, 3] = True
    result = _single_frame(kernel, single_launch, fields)
    assert result['heat'][0, 0] > 0 > result['heat'][-1, 0]


@pytest.mark.simulator
def test_nki_array_interface():
    from neuron_sim.coupling.deformable.sph_cloth_heat import kernel as device

    fields = kernel_scene(np.float32, 5)
    _single_compare(fields, device.run(**fields, G=2), sph_cloth_heat(**fields))
    fields['sample_face'] = np.empty(0, int)
    fields['barycentric'] = np.empty((0, 3), np.float32)
    expected = sph_cloth_heat(**fields)
    for name, value in device.run(**fields).items():
        np.testing.assert_array_equal(value, expected[name])


@pytest.mark.simulator
def test_nki_two_capacities():
    from neuron_sim.coupling.deformable.sph_cloth_heat import kernel as device

    fields = kernel_scene(np.float32)
    for name in device.BINDING.reads[:4]:
        fields[name] = fields[name][:, :1]
    for name in ('triangles', 'sample_face', 'barycentric'):
        fields[name] = fields[name][:1]
    fields.update(resistance=1., smoothing_length=1., dt=1.)
    result = device.run(**fields)
    heat = (28 - 12) * -np.expm1(-(1 / 2 + 1 / 3)) / (1 / 2 + 1 / 3)
    for name, expected in (('heat', heat), ('node_heat', -heat), ('temperature', 12 + heat / 2),
                           ('node_temperature', 28 - heat / 3)):
        assert abs(result[name][0, 0] - expected) <= BOUND * (abs(expected) + 1), name


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    def batch(values):
        return np.repeat(np.array([values], dtype), count, axis=0)

    return dict(pos=batch([[.25, .25, .125], [1.25, .75, -.25]]), temperature=batch([2, 7]),
                heat_capacity=batch([1, 2]), valid=np.ones((count, 2), bool),
                node_pos=batch([[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, .5]]),
                node_temperature=batch([8, 3, 5, 1]), node_heat_capacity=batch([3, 1, .5, 2]),
                fixed=np.zeros((count, 4), bool), particle_fixed=np.zeros((count, 2), bool),
                triangles=np.array([[0, 1, 2], [1, 3, 2]]), sample_face=np.array([0, 1, 0]),
                barycentric=batch([[.5, .125, .375], [.25, .5, .25], [.25, .5, .25]])[0],
                resistance=batch(.75), smoothing_length=batch(1.5), dt=batch(.5), iterations=5)


def dense(data, env):
    def row(name):
        return data[name][env].astype(float)

    points, pos = row('node_pos'), row('pos')
    faces, bary = data['sample_face'], data['barycentric'].astype(float)
    corners = data['triangles'][faces]
    samples = bary[:, None, :] @ points[corners]
    area = []
    for face, vertices in zip(faces, corners, strict=True):
        edges = points[vertices[1:]] - points[vertices[0]]
        area.append(np.sqrt(np.linalg.det(edges @ edges.T)) / (2 * list(faces).count(face)))
    area = np.array(area)
    samples = samples[:, 0]
    weight = np.zeros((len(pos), len(faces)))
    initial = np.r_[row('temperature'), row('node_temperature')]
    capacity = np.r_[row('heat_capacity'), row('node_heat_capacity')]
    fixed = np.r_[data['particle_fixed'][env], data['fixed'][env]]
    incidence = np.zeros((len(initial), weight.size * 3))
    for particle, point in enumerate(pos):
        for sample, location in enumerate(samples):
            distance = np.linalg.norm(point - location)
            if data['valid'][env, particle] and distance < row('smoothing_length'):
                weight[particle, sample] = area[sample] * (1 - (distance / row('smoothing_length'))**2)**2
            for corner, node in enumerate(corners[sample]):
                column = (particle * len(samples) + sample) * 3 + corner
                incidence[particle, column] = 1
                incidence[len(pos) + node, column] = -1

    step = row('dt')
    edge = (weight[..., None] * bary * step / row('resistance')).ravel()
    inverse = np.divide(1, capacity, where=~fixed, out=np.zeros_like(capacity))
    laplacian = (incidence * edge) @ incidence.T
    system = np.eye(len(initial)) + inverse[:, None] * laplacian
    alpha = 1 / (2 * system.diagonal().max() - 1)
    history = []
    state = initial.copy()
    for _ in range(data['iterations']):
        history.append(state)
        state = state + alpha * (initial - system @ state)
    average = sum((alpha * (1 - alpha)**age * previous for age, previous in enumerate(reversed(history))),
                  np.zeros_like(initial))
    both = abs(incidence).T @ fixed == 2
    exchange = -edge * (incidence.T @ average)
    if history:
        exchange[both] = -edge[both] * (incidence[:, both].T @ initial)
    gain = incidence @ exchange
    magnitude = abs(incidence) @ abs(exchange)
    reservoir = np.where(fixed, gain, 0)
    corner_heat = exchange.reshape(*weight.shape, 3)
    power = corner_heat.sum(-1) / step if step else np.zeros_like(weight)
    split = len(pos)
    expected = dict(sample_pos=samples, sample_area=area, weight=weight, corner_heat=corner_heat,
                    heat_rate=power, heat=gain[:split], node_heat=gain[split:], temperature=state[:split],
                    node_temperature=state[split:], fixed_heat=reservoir[split:],
                    particle_fixed_heat=reservoir[:split], external_heat=-reservoir.sum())
    scales = dict(heat=magnitude[:split], node_heat=magnitude[split:], fixed_heat=magnitude[split:],
                  particle_fixed_heat=magnitude[:split], external_heat=abs(reservoir).sum(),
                  heat_rate=abs(corner_heat).sum(-1) / step if step else abs(power))
    return expected, scales, fixed, capacity, initial


def check(data):
    dtype = data['pos'].dtype
    with np.errstate(all='raise'):
        result = numpy_ref.sph_cloth_heat(**data)
    assert numpy_ref.BINDING is BINDING and STAGES == ()
    assert tuple(result) == BINDING.writes
    assert set(data) - {'triangles', 'sample_face', 'barycentric', 'iterations'} == set(BINDING.reads)
    assert result['bad_env'].dtype == bool and not result['bad_env'].any()
    bound = 16 * np.finfo(dtype).eps
    rounds = max(1, data['iterations'])
    peak = 0.
    for env in range(len(data['pos'])):
        expected, scales, fixed, capacity, initial = dense(data, env)
        for name, target in expected.items():
            actual = result[name][env]
            assert actual.dtype == dtype and actual.shape == target.shape
            if name in ('weight', 'corner_heat', 'particle_fixed_heat', 'fixed_heat'):
                assert not np.any(actual[target == 0])
            limit = bound * (rounds * (1 + scales[name]) if name in scales else 1 + abs(target))
            ratio = np.max(abs(actual.astype(float) - target) / limit, initial=0)
            assert ratio <= 1, (env, name, ratio)
            peak = max(peak, ratio)
        final = np.r_[result['temperature'][env], result['node_temperature'][env]]
        np.testing.assert_array_equal(final[fixed], initial[fixed])
        free = ~fixed
        stored = capacity[free] @ (final[free].astype(float) - initial[free])
        terms = capacity[free] @ (abs(initial[free]) + abs(np.r_[expected['temperature'],
                                                               expected['node_temperature']][free]))
        error = abs(stored - result['external_heat'][env])
        ratio = error / (bound * rounds * (1 + terms + scales['external_heat']))
        assert ratio <= 1
        peak = max(peak, ratio)
    return result


@pytest.mark.parametrize('iterations', [0, 1, 2, 7])
def test_shared(dtype, iterations):
    data = scene(dtype)
    data['iterations'] = iterations
    data['fixed'][0, 1] = data['particle_fixed'][0, 1] = True
    data['node_heat_capacity'][0, 1] = data['heat_capacity'][0, 1] = 0
    check(data)


def test_single_pair(dtype):
    data = scene(dtype)
    for name in ('pos', 'temperature', 'valid', 'heat_capacity', 'particle_fixed'):
        data[name] = data[name][:, :1]
    data['triangles'] = data['triangles'][:1]
    data['sample_face'] = np.array([0])
    data['barycentric'] = np.array([[1, 0, 0]], dtype)
    data['pos'][:] = 0
    data['resistance'][:] = data['node_heat_capacity'][0, 0] = 1
    result = check(data)
    assert result['heat'][0, 0] == 1.5
    np.testing.assert_array_equal(result['node_heat'], [[-1.5, 0, 0, 0]])


@pytest.mark.parametrize('mode', ['equal', 'collapsed', 'outside', 'invalid', 'zero_dt', 'held'])
def test_no_temperature_change(dtype, mode):
    data = scene(dtype)
    if mode == 'equal':
        data['temperature'][:] = data['node_temperature'][:] = 4
    elif mode == 'collapsed':
        data['node_pos'][:, :, 1:] = 0
    elif mode == 'outside':
        data['pos'] += 5
    elif mode == 'invalid':
        data['valid'][:] = False
    elif mode == 'zero_dt':
        data['dt'][:] = 0
    else:
        data['particle_fixed'][:] = data['fixed'][:] = True
    result = check(data)
    for name in ('temperature', 'node_temperature'):
        assert result[name].tobytes() == data[name].tobytes()
    assert bool(result['corner_heat'].any()) == (mode == 'held')


def test_reversed_winding(dtype):
    data = scene(dtype)
    original = check(data)
    for name in ('triangles', 'barycentric'):
        data[name] = data[name][:, ::-1]
    flipped = check(data)
    for name in ('temperature', 'node_temperature', 'weight'):
        np.testing.assert_array_equal(flipped[name], original[name])


def test_deforming_frames(dtype):
    data = scene(dtype)
    data['triangles'] = data['triangles'][:1]
    data['sample_face'] = np.array([0, 0, 0])
    for stretch, supported in [(2, True), (32, False), (1, True)]:
        data['node_pos'][0, 1, 0] = stretch
        result = check(data)
        assert bool(result['weight'].any()) == supported
        assert bool(result['heat'].any()) == supported
        for name in ('temperature', 'node_temperature'):
            if not supported:
                np.testing.assert_array_equal(result[name], data[name])
            data[name] = result[name]


def test_random_tail(dtype):
    rng = np.random.default_rng(60036)
    data = scene(dtype, 129)
    for name in ('pos', 'node_pos'):
        data[name] += rng.uniform(-.25, .25, data[name].shape)
    for name in ('particle_fixed', 'fixed', 'valid'):
        data[name][:] = rng.random(data[name].shape) < (.8 if name == 'valid' else .3)
    data['dt'][:] = rng.uniform(.1, .9, 129)
    check(data)


@pytest.mark.parametrize('iterations', [-1, True, 1.5])
def test_invalid_iterations(dtype, iterations):
    data = scene(dtype)
    data['iterations'] = iterations
    with pytest.raises(ValueError, match='iterations'):
        numpy_ref.sph_cloth_heat(**data)
