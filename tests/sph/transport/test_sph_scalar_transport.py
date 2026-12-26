"""Analytic and independent directed-edge checks for passive SPH transport.

The kernel cases run two independent execution levels against the float32 reference.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_scalar_transport.reference import run
from neuron_sim.sph.transport.sph_scalar_transport import reference
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def case(request):
    dtype = request.param
    return dict(pos=np.array([[[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]]], dtype),
                mass=np.array([[1, 2, 4]], dtype), density=np.array([[1, 2, 1]], dtype),
                concentration=np.array([[[0.75, 0.25], [0.25, 0.75], [0, 1]]], dtype),
                smoothing_length=1., diffusivity=math.pi / 45, dt=0.25, valid=np.ones((1, 3), bool),
                pair=np.array([[[0, 1], [2, 0], [-1, 99]]]), pair_valid=np.array([[True, True, False]]),
                fixed=np.zeros((1, 3), bool))


def enumerate_edges(pos, mass, density, concentration, smoothing_length, diffusivity, dt, valid,
                    pair, pair_valid, fixed, cumulative_exchange=None):
    updated = concentration.astype(float)
    net = np.zeros_like(updated)
    absolute = np.zeros_like(updated)
    pairs = np.zeros((*pair.shape, updated.shape[2]))
    steps = np.broadcast_to(dt, (len(pos),))
    radius = float(smoothing_length)
    for env, slots in enumerate(pair):
        for channel, coefficient in enumerate(np.broadcast_to(diffusivity, (updated.shape[2],))):
            values = updated[env, :, channel]
            incoming = np.zeros(len(values))
            outgoing = np.zeros(len(values))
            edges = []
            for slot, (first, second) in enumerate(slots):
                if not pair_valid[env, slot] or not (valid[env, first] and valid[env, second]):
                    continue
                if fixed[env, first] and fixed[env, second]:
                    continue
                donor, receiver = sorted((first, second), key=values.__getitem__, reverse=True)
                delta = pos[env, donor].astype(float) - pos[env, receiver]
                squared = 0.
                for component in delta:
                    squared += component * component
                distance = math.sqrt(squared)
                if distance >= radius or values[donor] == values[receiver]:
                    continue
                laplace = 45 / math.pi / radius**6 * (radius - distance)
                specific = sum(1 / float(density[env, node]) for node in (donor, receiver)) / 2
                weight = float(mass[env, donor]) * float(mass[env, receiver]) * specific
                amount = float(steps[env]) * weight * laplace * float(coefficient) * (values[donor] - values[receiver])
                outgoing[donor] += amount
                incoming[receiver] += amount
                edges.append((slot, donor, receiver, amount))
            for slot, donor, receiver, amount in edges:
                if not amount:
                    continue
                factors = [1.]
                if not fixed[env, donor]:
                    factors.append(mass[env, donor] * values[donor] / outgoing[donor])
                if not fixed[env, receiver]:
                    factors.append(mass[env, receiver] * (1 - values[receiver]) / incoming[receiver])
                transfer = amount * min(factors)
                for side, node in enumerate(pair[env, slot]):
                    signed = transfer if node == receiver else -transfer
                    pairs[env, slot, side, channel] = signed
                    net[env, node, channel] += signed
                    absolute[env, node, channel] += transfer
            for node in range(len(values)):
                if not fixed[env, node] and net[env, node, channel]:
                    value = values[node] + net[env, node, channel] / mass[env, node]
                    values[node] = max(0., min(1., value))
    history = 0 if cumulative_exchange is None else cumulative_exchange
    supply = -(net * fixed[..., None]).sum(axis=1)
    return dict(concentration=updated, exchange=net, cumulative_exchange=history + net,
                pair_exchange=pairs, boundary_exchange=supply), absolute


def compare(name, actual, target, scale=None, iteration=1):
    assert actual.shape == target.shape
    if actual.dtype == np.float64:
        np.testing.assert_array_equal(actual, target)
        return
    size = abs(target) if scale is None else scale
    bound = 16 * np.finfo(np.float32).eps * iteration * (size + 1)
    ratio = np.max(abs(actual.astype(float) - target) / bound, initial=0.)
    assert ratio <= 1


def check(case, reference=None, iteration=1):
    inputs = case if reference is None else reference
    expected, absolute = enumerate_edges(**inputs)
    with np.errstate(all='raise'):
        result = run(**case)
    fixed = case['fixed']
    scales = dict(exchange=absolute, cumulative_exchange=absolute + abs(inputs.get('cumulative_exchange', 0)),
                  boundary_exchange=(absolute * fixed[..., None]).sum(axis=1))
    for name, target in expected.items():
        assert result[name].dtype == case['pos'].dtype
        compare(name, result[name], target, scales.get(name), iteration if name in scales else 1)
    pairs = result['pair_exchange']
    np.testing.assert_array_equal(pairs[:, :, 0], -pairs[:, :, 1])
    np.testing.assert_array_equal(pairs[~case['pair_valid']], 0)
    field = result['concentration']
    assert np.all((field >= 0) & (field <= 1))
    static = fixed | ~case['valid']
    assert field[static].tobytes() == case['concentration'][static].tobytes()
    return result, expected


def test_two_particle(case):
    case['pair_valid'][0, 1] = False
    result, _ = check(case)
    amount = 0.25 * 1.5 * 0.5 * 0.5
    compare('analytic', result['pair_exchange'][0, 0, 0], np.array([-amount, amount]))
    compare('analytic', result['concentration'][0, :2],
            np.array([[0.75 - amount, 0.25 + amount], [0.25 + amount / 2, 0.75 - amount / 2]]))


@pytest.mark.parametrize('mode', ['constant', 'empty', 'zero_dt', 'zero_diffusion', 'outside', 'disabled', 'fixed'])
def test_no_response(case, mode):
    if mode == 'constant':
        case['concentration'][:] = [0.25, 0.625]
    elif mode == 'empty':
        case['pair'] = case['pair'][:, :0]
        case['pair_valid'] = case['pair_valid'][:, :0]
    elif mode == 'zero_dt':
        case['dt'] = 0
    elif mode == 'zero_diffusion':
        case['diffusivity'] = 0
    elif mode == 'outside':
        case['pos'][0, 1:, 2] = [2, 3]
        case['pos'][0, 1] = [1, 0, 0]
    elif mode == 'disabled':
        case['valid'][0, 0] = False
    else:
        case['fixed'][:] = True
    case['cumulative_exchange'] = case['concentration'].copy()
    result, _ = check(case)
    for name in ('concentration', 'cumulative_exchange'):
        assert result[name].tobytes() == case[name].tobytes()
    for name in ('exchange', 'pair_exchange', 'boundary_exchange'):
        np.testing.assert_array_equal(result[name], 0)


def test_competing_neighbors(case):
    case['pos'].fill(0)
    case['mass'].fill(1)
    case['density'].fill(1)
    case['concentration'][0] = [[1, 0], [0, 1], [0, 1]]
    case['dt'] = 4
    result, _ = check(case)
    compare('split', result['concentration'][0], np.array([[0, 1], [0.5, 0.5], [0.5, 0.5]]))
    np.testing.assert_array_equal(result['exchange'].sum(axis=1), 0)


def test_joint_limits(case):
    case['pos'].fill(0)
    case['density'].fill(1)
    case['concentration'] = np.array([[[1], [0], [0.5]]], case['pos'].dtype)
    case['pair'][0, 2] = [2, 1]
    case['pair_valid'][:] = True
    case.update(smoothing_length=2., dt=128.)
    result, _ = check(case)
    compare('joint', result['pair_exchange'][0, :, 0, 0], np.array([-0.5, 0.5, -4 / 3]))
    compare('joint', result['concentration'][0, :, 0], np.array([0., 11 / 12, 7 / 24]))


def test_reservoir(case):
    case['fixed'][0, 0] = True
    case['dt'] = 16
    result, _ = check(case)
    compare('supply', result['boundary_exchange'], np.array([[5.5, -5.5]]))
    compare('free', result['concentration'][0, 1:], np.array([[1., 0.], [1., 0.]]))


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_cloud(case, environments):
    rng = np.random.default_rng(25)
    dtype = case['pos'].dtype
    shape = (environments, 8)
    pos = rng.uniform(-0.6, 0.6, (*shape, 3)).astype(dtype)
    valid = rng.random(shape) > 0.1
    neighbors = sph_cell_neighbors(pos, valid, [-1, -1, -1], 0.5, 1., 28)
    case.update(pos=pos, valid=valid, fixed=rng.random(shape) < 0.25, pair=neighbors.pair,
                pair_valid=neighbors.pair_valid, mass=rng.uniform(0.25, 3, shape).astype(dtype),
                density=rng.uniform(0.5, 2, shape).astype(dtype), dt=rng.uniform(0, 1, environments).astype(dtype),
                concentration=rng.random((*shape, 3)).astype(dtype), diffusivity=[0., 0.03125, 0.5])
    snapshots = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    result, _ = check(case)
    np.testing.assert_array_equal(result['concentration'][..., 0], case['concentration'][..., 0])
    for key, snapshot in snapshots.items():
        assert snapshot.tobytes() == case[key].tobytes()


@pytest.mark.parametrize('boundary', [False, True])
def test_continuous_balance(case, boundary):
    case['fixed'][0, 1] = boundary
    case['pair'][0, 2] = [1, 0]
    case['pair_valid'][:] = True
    case['dt'] = 0.125
    reference = case.copy()
    free_mass = (case['mass'] * ~case['fixed'])[..., None]
    initial = (case['concentration'] * free_mass).sum(axis=1)
    for iteration in range(1, 9):
        result, expected = check(case, reference, iteration)
        current = (result['concentration'] * free_mass).sum(axis=1)
        supply = -expected['cumulative_exchange'][:, case['fixed'][0]].sum(axis=1)
        compare('balance', current, initial.astype(float) + supply, initial.astype(float) + abs(supply), iteration)
        for key in ('concentration', 'cumulative_exchange'):
            case[key] = result[key]
            reference[key] = expected[key]


@pytest.mark.parametrize(('key', 'value'), [('mass', 0), ('density', np.inf), ('pos', np.nan)])
def test_invalid_particle(case, key, value):
    case[key][0, 0] = value
    with np.errstate(all='raise'):
        result = run(**case)
    np.testing.assert_array_equal(result['concentration'], case['concentration'])
    np.testing.assert_array_equal(result['pair_exchange'], 0)


@pytest.mark.parametrize(('key', 'value'), [('smoothing_length', 0), ('dt', -1), ('diffusivity', np.nan),
                                            ('pair', [[[0, 0], [1, 2], [0, 1]]]), ('fixed', [True])])
def test_invalid_input(case, key, value):
    case[key] = value
    with pytest.raises(ValueError):
        run(**case)


def _case(kind, nenv):
    rng = np.random.default_rng(125)
    channels = 1 if kind == 'single' else 3
    pos = rng.uniform(-.25, .25, (nenv, 4, 3)).astype(np.float32)
    field = rng.uniform(.05, .95, (nenv, 4, channels)).astype(np.float32)
    mass = rng.uniform(.5, 2, (nenv, 4)).astype(np.float32)
    density = rng.uniform(.7, 1.6, mass.shape).astype(np.float32)
    fixed = np.zeros_like(mass, bool)
    valid = np.ones_like(fixed)
    pair = np.tile(np.array([[0, 1], [2, 0], [1, 2], [3, 0]], np.int32), (nenv, 1, 1))
    enabled = np.ones(pair.shape[:2], bool)
    step = rng.uniform(.01, .04, nenv).astype(np.float32)
    coefficient = .12 if channels == 1 else [.14, .03, .08]
    if kind == 'single':
        pair, enabled = pair[:, :1], enabled[:, :1]
    elif kind == 'competition':
        field[:] = [[1, 0, .5], [0, 1, .2], [0, 1, .8], [0, 1, .5]]
        mass[:] = [.25, 2, 1, 3]
        step[:] = 10
    elif kind == 'boundary':
        fixed[:, :2] = True
        field[:, 0] = [1, 0, .5]
        step[:] = 2
    elif kind == 'tail':
        pair[1::2] = pair[1::2, ::-1, ::-1]
        enabled[::3, 2] = False
        fixed[-1, 0] = True
        pair[-1, 1] = [3, 2]
    elif kind == 'partial':
        valid[0, 1] = False
        density[1, 2] = np.inf
        mass[2, 0] = -1
        pos[3, 2, 1] = np.nan
        density[4, 0] = 0
        mass[5, 3] = np.nan
        pos[6, 0] = 2
        pair[:, 3] = [-1, 98]
        enabled[:, 3] = False
    elif kind == 'repeat':
        pos[:, 0] = pos[:, 1]
        pair[:, 2:] = [[0, 1], [1, 0]]
        step[:] = 1
    elif kind == 'zero':
        coefficient = 0.
    elif kind == 'steps':
        fixed[:, 2] = True
        coefficient = [0., .1, .25]
        step[0] = 0
    return dict(pos=pos, mass=mass, density=density, concentration=field, smoothing_length=.95,
                diffusivity=coefficient, dt=step, valid=valid, pair=pair, pair_valid=enabled, fixed=fixed,
                cumulative_exchange=rng.normal(size=field.shape).astype(np.float32))


@pytest.fixture
def compiler(monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    return compiled.fresh()


def _compiled(inputs, compiler, folder):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.transport.sph_scalar_transport import kernel as device

    data = device._pack(**inputs)
    nenv, count, channels = data.concentration.shape
    slots = data.pair.shape[1]
    kernel = device.build(count, slots, channels)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        stats = compiler.instruction_counts(artifacts)
        assert Path(neff).stat().st_size and stats['TENSOR_REDUCE'] > 0
        chunks.append(outputs)
    field = (count, channels)
    shapes = (field, (slots, 2, channels), field, field, (channels,))
    return {name: np.concatenate(arrays).reshape(-1, *shape)[:nenv]
            for name, shape, arrays in zip(kernel.writes, shapes, zip(*chunks, strict=True), strict=True)}


def _compare(inputs, actual, expected, iteration):
    assert actual.keys() == expected.keys()
    absolute = np.zeros_like(expected['exchange'], np.float64)
    env, slot = np.nonzero(inputs['pair_valid'])
    np.add.at(absolute, (env[:, None], inputs['pair'][env, slot]), abs(expected['pair_exchange'][env, slot]))
    fixed = inputs['fixed']
    sums = dict(exchange=absolute, cumulative_exchange=absolute + abs(inputs['cumulative_exchange']),
                boundary_exchange=np.where(fixed[..., None], abs(expected['exchange']), 0.).sum(axis=1))
    for name, target in expected.items():
        result = actual[name]
        assert result.dtype == target.dtype == np.float32 and result.shape == target.shape
        scale = sums.get(name, abs(target.astype(float)))
        bound = 16 * np.finfo(np.float32).eps * (iteration if name in sums else 1) * (1 + scale)
        ratio = np.max(abs(result.astype(float) - target) / bound, initial=0.)
        assert ratio <= 1, name
    transfers = actual['pair_exchange']
    np.testing.assert_array_equal(transfers[:, :, 0], -transfers[:, :, 1])
    np.testing.assert_array_equal(transfers[expected['pair_exchange'] == 0], 0.)
    disabled = ~inputs['pair_valid']
    assert transfers[disabled].tobytes() == expected['pair_exchange'][disabled].tobytes()
    unchanged = (expected['exchange'] == 0) | fixed[..., None]
    for name, mask in [('concentration', unchanged), ('cumulative_exchange', expected['exchange'] == 0)]:
        assert actual[name][mask].tobytes() == inputs[name][mask].tobytes()
    assert np.all((actual['concentration'] >= 0) & (actual['concentration'] <= 1))


@pytest.mark.parametrize('kind,nenv', [('single', 1), ('competition', 7), ('boundary', 7), ('tail', 129),
                                      ('partial', 7), ('repeat', 1), ('zero', 7), ('steps', 7)])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.simulator
@pytest.mark.compiled
def test_transport(level, kind, nenv, tmp_path, compiler, monkeypatch):
    from neuron_sim.sph.transport.sph_scalar_transport import kernel as device

    inputs = _case(kind, nenv)
    control = {name: np.copy(value) for name, value in inputs.items()}
    for iteration in range(1, 5 if kind == 'steps' else 2):
        expected = reference.run(**control)
        with monkeypatch.context() as patch:
            patch.setattr(reference, 'run', lambda *args, **kwargs: pytest.fail('device called reference'))
            if level == 'nki':
                actual = device.run(**inputs)
            else:
                actual = _compiled(inputs, compiler, tmp_path / str(iteration))
        _compare(control, actual, expected, iteration)
        if kind == 'boundary':
            assert np.any(actual['boundary_exchange'] > 0) and np.any(actual['boundary_exchange'] < 0)
        for name in ('concentration', 'cumulative_exchange'):
            inputs[name] = actual[name]
            control[name] = expected[name]


@pytest.mark.simulator
def test_nki_reject_one_sided_limiter(monkeypatch):
    from neuron_sim.sph.transport.sph_scalar_transport import kernel as device

    inputs = _case('competition', 7)
    expected = reference.run(**inputs)
    original = device._vector

    def one_sided(cx, op, dst, source, other=None):
        if op == 'minimum':
            cx.issue('copy', dst, source)
            return dst
        return original(cx, op, dst, source, other)

    monkeypatch.setattr(device, '_vector', one_sided)
    actual = device.run(**inputs)
    with pytest.raises(AssertionError, match='concentration'):
        _compare(inputs, actual, expected, 1)


@pytest.mark.simulator
def test_nki_empty_neighbors():
    from neuron_sim.sph.transport.sph_scalar_transport import kernel as device

    inputs = _case('zero', 7)
    inputs.pop('fixed')
    inputs.pop('cumulative_exchange')
    inputs.update(pair=inputs['pair'][:, :0], pair_valid=inputs['pair_valid'][:, :0], diffusivity=.5)
    actual = device.run(**inputs, G=2)
    for name, target in reference.run(**inputs).items():
        np.testing.assert_array_equal(actual[name], target, strict=True)
