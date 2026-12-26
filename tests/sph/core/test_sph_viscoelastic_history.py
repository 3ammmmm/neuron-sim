"""Closed-form checks for the split SPH polymer update.

Compare both executions of the resident polymer step with independent reference trajectories.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_viscoelastic_history.reference import sph_viscoelastic_history
from neuron_sim.sph.core.sph_viscoelastic_history.reference import sph_viscoelastic_history as reference
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, reference):
    reference = np.asarray(reference, dtype=np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(reference))
    ratio = abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


def _scene(dtype, count=1, size=4):
    shape = (count, size)
    pos = np.broadcast_to(np.vstack((np.zeros(3), np.eye(3)))[:size], (*shape, 3)).astype(dtype)
    ends = np.array(list(combinations(range(size), 2)), dtype=np.int32).reshape(-1, 2)
    pair = np.tile(ends, (count, 1, 1))
    return dict(pos=pos, vel=np.zeros_like(pos), mass=np.ones(shape, dtype), density=np.ones(shape, dtype),
                valid=np.ones(shape, bool), pair=pair, pair_valid=np.ones(pair.shape[:2], bool),
                grad_i=pos[:, ends[:, 1]] - pos[:, ends[:, 0]],
                conformation=np.broadcast_to(np.eye(3), (*shape, 3, 3)).astype(dtype),
                material=np.zeros(shape, np.int32), history_material=np.zeros(shape, np.int32),
                modulus=1.5, relaxation_time=0.5, dt=0.25)


def _run(data):
    result = sph_viscoelastic_history(**data)
    for name, field in result.items():
        if name != 'history_material':
            assert field.dtype == data['pos'].dtype
    for field in (result['conformation'], result['stress']):
        np.testing.assert_array_equal(field, field.swapaxes(-1, -2))
    assert (np.linalg.eigvalsh(result['conformation']) > 0).all()
    np.testing.assert_array_equal(result['pair_force'][:, :, 0], -result['pair_force'][:, :, 1])
    return result


@pytest.mark.parametrize('step', [0, 0.125, 100])
def test_isolated_relaxation(dtype, step):
    data = _scene(dtype, size=1)
    data['dt'] = step
    initial = np.array([[2, 0.5, 0], [0.5, 1, 0], [0, 0, 0.75]])
    data['conformation'][:] = initial
    result = _run(data)
    decay = np.exp(-2 * step)
    _check(result['conformation'], np.eye(3) + decay * (initial - np.eye(3)))
    _check(result['stress'], 1.5 * decay * (initial - 1.25 * np.eye(3)))
    for name in ('gradient', 'force', 'vel'):
        np.testing.assert_array_equal(result[name], 0)
    np.testing.assert_array_equal(data['conformation'][0, 0], initial)


def test_shear_129_environments(dtype):
    data = _scene(dtype, 129)
    rate = np.arange(-64, 65) / 32
    step = np.arange(129) / 256
    data['dt'] = step.astype(dtype)
    data['vel'][:] = [1, -2, 3]
    data['vel'][:, 2, 0] += rate.astype(dtype)
    result = _run(data)
    for env, shear in enumerate(rate):
        strain = shear * step[env]
        change = np.exp(-2 * step[env]) * np.array([[strain**2, strain, 0], [strain, 0, 0], [0, 0, 0]])
        stress = 1.5 * change - 0.5 * change[0, 0] * np.eye(3)
        _check(result['gradient'][env], [[0, shear, 0], [0, 0, 0], [0, 0, 0]])
        _check(result['conformation'][env], np.eye(3) + change)
        _check(result['stress'][env], stress)
        edges = 2 * data['grad_i'][env] @ stress
        _check(result['pair_force'][env, :, 0], edges)
        force = 2 * (1 - 4 * data['pos'][env]) @ stress
        _check(result['force'][env], force)
        _check(result['vel'][env], data['vel'][env] + step[env] * force)


@pytest.mark.parametrize('speed', [-3.0, 1.0])
def test_rigid_rotation(dtype, speed):
    data = _scene(dtype)
    spin = np.array([[0, -speed, 0], [speed, 0, 0], [0, 0, 0]])
    data['vel'][:] = data['pos'] @ spin.T
    data['conformation'][0, 0] = np.diag([2, 1, 1])
    result = _run(data)
    direction = [np.cos(speed / 4), np.sin(speed / 4), 0]
    _check(result['gradient'], spin)
    _check(result['conformation'][0, 0], np.eye(3) + np.exp(-0.5) * np.outer(direction, direction))
    _check(result['conformation'][0, 1:], np.eye(3))
    _check(result['stress'][0, 1:], 0)


def test_repeated_extension_with_anisotropic_history(dtype):
    data = _scene(dtype)
    rates = np.array([-1, -0.5, 1.5])
    initial = np.array([[2, 0.25, 0.5], [0.25, 1, 0], [0.5, 0, 1]])
    data['conformation'][:] = initial
    data['vel'][:] = data['pos'] * rates
    data['modulus'] = 0
    data['dt'] = 0.125
    multiplier = np.exp((rates[:, None] + rates[None, :] - 2) / 8)
    for frame in range(1, 5):
        result = _run(data)
        source = sum(multiplier**power for power in range(frame)) * (1 - np.exp(-0.25))
        _check(result['conformation'], multiplier**frame * initial + source * np.eye(3))
        np.testing.assert_array_equal(result['stress'], 0)
        np.testing.assert_array_equal(result['vel'], data['vel'])
        data['conformation'] = result['conformation']


def test_multiframe_new_stress_feedback(dtype):
    data = _scene(dtype, size=2)
    data['mass'][:] = [2, 3]
    data['density'][:] = [1, 2]
    data['modulus'] = np.array([[0.5, 2]], dtype)
    data['relaxation_time'] = np.array([[0.5, 1]], dtype)
    data['conformation'][0, 0] = np.diag([2, 1, 1])
    data['conformation'][0, 1, 0, 1] = data['conformation'][0, 1, 1, 0] = 0.5
    for frame in range(1, 9):
        result = _run(data)
        decay = np.exp(-np.array([0.5, 0.25]) * frame)
        force = np.array([2 * decay[0], 1.5 * decay[1], 0])
        impulse = 0.25 * np.array([2, 1.5]) * (1 - decay) / np.expm1([0.5, 0.25])
        _check(result['pair_force'][0, 0], [force, -force])
        _check(result['force'][0], [force, -force])
        _check(result['vel'][0], np.outer([0.5, -1 / 3], [*impulse, 0]))
        _check(result['vel'][0].T @ data['mass'][0], 0)
        np.testing.assert_array_equal(result['gradient'], 0)
        for name in ('vel', 'history_material', 'conformation'):
            data[name] = result[name]


def test_material_switch_and_reactivation(dtype):
    data = _scene(dtype)
    data['conformation'][:, :3] = np.nan
    data['conformation'][:, 3] *= 2
    data['material'][:] = [3, 0, -1, 0]
    data['valid'][0, 1] = False
    data['vel'][0, 1] = [-0.0, 2, 4]
    result = _run(data)
    np.testing.assert_array_equal(result['history_material'], [[3, -1, -1, 0]])
    np.testing.assert_array_equal(result['conformation'][0, :3], np.tile(np.eye(3), (3, 1, 1)))
    _check(result['conformation'][0, 3], (1 + np.exp(-0.5)) * np.eye(3))
    np.testing.assert_array_equal(result['force'], 0)
    assert result['vel'].tobytes() == data['vel'].tobytes()
    data['history_material'] = result['history_material']
    data['conformation'] = result['conformation']
    data['valid'][:] = True
    data['material'][:] = 0
    data['vel'][:] = 0
    data['vel'][0, 2, 0] = 1
    restarted = _run(data)
    _check(restarted['conformation'][0, :3], np.eye(3) + np.exp(-0.5) * np.array(
        [[0.0625, 0.25, 0], [0.25, 0, 0], [0, 0, 0]]))


def test_reversed_and_disabled_slots(dtype):
    data = _scene(dtype, size=3)
    data['pair'][0] = [[1, 0], [-7, 99], [1, 2]]
    data['pair_valid'][0, 1] = False
    data['grad_i'][0, 0] *= -1
    data['grad_i'][0, 1] = np.nan
    data['density'][0, 2] = 0
    data['conformation'][0, 0] = np.diag([3, 1, 2])
    result = _run(data)
    _check(result['pair_force'][0, 0, 0], [-1.5 * np.exp(-0.5), 0, 0])
    np.testing.assert_array_equal(result['pair_force'][0, 1:], 0)
    np.testing.assert_array_equal(result['history_material'], [[0, 0, -1]])


@pytest.mark.parametrize('bad', [np.diag([1, 0, 1]), np.diag([1, -1, 1]), np.triu(np.ones((3, 3))),
                                 np.full((3, 3), np.nan)])
def test_reject_illegal_carried_tensor(dtype, bad):
    data = _scene(dtype)
    data['conformation'][0, 1] = bad
    with pytest.raises(ValueError, match='conformation'):
        sph_viscoelastic_history(**data)


@pytest.mark.parametrize(('field', 'bad'), [('dt', -1), ('relaxation_time', 0), ('modulus', np.inf)])
def test_reject_invalid_parameters(field, bad):
    data = _scene(np.float64)
    data[field] = bad
    with pytest.raises(ValueError):
        sph_viscoelastic_history(**data)


def _kernel_scene(kind, nenv):
    def repeat(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], nenv, axis=0)

    pos = repeat([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    pair = repeat(list(combinations(range(4), 2)), np.int32)
    grad = pos[:, pair[0, :, 1]] - pos[:, pair[0, :, 0]]
    data = dict(pos=pos, vel=np.zeros_like(pos), mass=repeat([1, 1, 1, 1]), density=repeat([1, 1, 1, 1]),
                valid=repeat([1, 1, 1, 1], bool), pair=pair, pair_valid=repeat([1] * 6, bool), grad_i=grad,
                conformation=np.tile(np.eye(3, dtype=np.float32), (nenv, 4, 1, 1)),
                history_material=repeat([0, 1, 2, 3], np.int32), material=repeat([0, 1, 2, 3], np.int32),
                modulus=1.5, relaxation_time=.5, dt=.125)
    if kind != 'shear':
        data['conformation'][:, 0] = [[1.5, .25, 0], [.25, 1, 0], [0, 0, .75]]
    if kind == 'shear':
        data['vel'][:, 2, 0] = np.linspace(-2, 2, nenv)
        data['dt'] = np.arange(nenv, dtype=np.float32) / 256
    elif kind == 'rotation':
        data['vel'][:, 1, 1] = 3
        data['vel'][:, 2, 0] = -3
        data['dt'] = .25
    elif kind in ('switch', 'feedback'):
        data['vel'][:] = pos * [.25, -.5, .125]
        data['mass'][:] = [1, 2, 1.5, 1]
        data['density'][:] = [2, 2, 3, 2]
        data['relaxation_time'] = repeat([.125, .5, 1, 2])
        data['modulus'] = repeat([1, .5, 1.25, 2])
        data['material'][::2, 1] = 42
        data['conformation'][::2, 1] = np.nan
        if kind == 'switch':
            data['material'][0, 0] = 2**24 + 1
            data['history_material'][0, 0] = 2**24
    elif kind == 'skew':
        data['vel'][:] = [[.25, 0, .5], [.5, .25, 0], [0, .75, .25], [-.25, 0, -.5]]
        data['grad_i'][:] = grad @ np.array([[1, .25, 0], [0, 1, -.25], [.125, 0, 1]], np.float32)
        data['grad_i'][1] *= 2.**-24
        data['mass'][:] = [1, .5, 2, 1]
        data['density'][:] = [2, 1, 2, 1]
    elif kind == 'weighted':
        for name in ('pos', 'vel', 'mass', 'density', 'valid', 'conformation', 'material', 'history_material'):
            data[name] = np.concatenate((data[name], data[name][:, -1:]), axis=1)
        data['pos'][:, 4] = [.5, .25, .5]
        data['vel'][:, 4] = [.5, -.25, .75]
        data['mass'][:, 4] = [1, 2, 3]
        data['density'][:, 4] = [2, 2, 1]
        ends = repeat(list(combinations(range(5), 2)), np.int32)
        ends[1] = ends[1, ::-1, ::-1].copy()
        data['pair'] = ends
        data['pair_valid'] = np.ones(ends.shape[:2], bool)
        batch = np.arange(nenv)[:, None]
        data['grad_i'] = data['pos'][batch, ends[..., 1]] - data['pos'][batch, ends[..., 0]]
    elif kind == 'inactive':
        data['valid'][0, 3] = False
        data['material'][1, 3] = -1
        data['density'][2, 3] = 0
        data['mass'][3, 3] = np.inf
        data['pos'][4, 3, 1] = np.nan
        data['vel'][5, 3, 0] = np.nan
        data['vel'][:, 1, 2] = .25
        data['pair_valid'][:, 4] = False
        data['pair'][:, 4] = [-3, 99]
        data['grad_i'][:, 5] = np.nan
        data['pair'][::2, 0] = [1, 0]
        data['grad_i'][::2, 0] *= -1
        data['pair'][:, 3] = [0, 1]
        data['grad_i'][:, 3] = [.25, 0, 0]
    elif kind == 'isolated':
        for name in ('pair', 'pair_valid', 'grad_i'):
            data[name] = data[name][:, :0]
        data['dt'] = np.array([0, .125, 100], np.float32)
        data['vel'][:] = -0.
    return data


def _compare(actual, expected, data, frame):
    assert actual.keys() == expected.keys()
    terms = np.zeros_like(expected['force'], dtype=np.float64)
    env, slot = np.nonzero(data['pair_valid'])
    np.add.at(terms, (env[:, None], data['pair'][env, slot]), abs(expected['pair_force'][env, slot]))
    inactive = expected['history_material'] == -1
    fixed = inactive | (expected['force'] == 0).all(axis=-1) | (np.asarray(data['dt']).reshape(-1, 1) == 0)
    for name, target in expected.items():
        value = actual[name]
        assert value.dtype == target.dtype and value.shape == target.shape
        if name == 'history_material':
            np.testing.assert_array_equal(value, target)
            continue
        assert value.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        error = abs(value[finite].astype(float) - target[finite])
        scale = terms if name == 'force' else abs(target.astype(float))
        bound = 16 * np.finfo(np.float32).eps * (1 + scale[finite]) * (frame if name == 'force' else 1)
        ratio = np.max(error / bound, initial=0.)
        assert ratio <= 1, name
        if name == 'vel':
            mask = fixed
            target = data['vel']
        elif name == 'pair_force':
            mask = ~data['pair_valid'] | ~np.isfinite(data['grad_i']).all(axis=-1)
            mask[env, slot] |= inactive[env[:, None], data['pair'][env, slot]].any(axis=1)
        elif name == 'gradient':
            mask = (target == 0).all(axis=(-2, -1))
        else:
            mask = inactive
        np.testing.assert_array_equal(value[mask].view(np.uint32), target[mask].view(np.uint32), err_msg=name)
    np.testing.assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])
    np.testing.assert_array_equal(actual['conformation'], actual['conformation'].swapaxes(-1, -2))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize(('kind', 'nenv', 'frames'), [
    ('rest', 1, 1), ('shear', 129, 1), ('rotation', 3, 1), ('switch', 7, 3),
    ('feedback', 1, 3), ('inactive', 7, 1), ('isolated', 3, 1), ('skew', 2, 1),
    ('weighted', 3, 1),
])
def test_history(kind, nenv, frames, level, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.core.sph_viscoelastic_history import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    data = _kernel_scene(kind, nenv)
    baseline = data.copy()
    kernel = device.build(data['pos'].shape[1], max(1, data['pair'].shape[1]))
    assert kernel.instructions['DMA'] == 21 and 0 < kernel.sbuf_peak <= CAPACITY
    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compiler = compiled_support.namespace()
    calls = 0

    def launch(*args):
        nonlocal calls
        calls += 1
        if level == 'nki':
            with simulator_only():
                return kernel.simulate_batch(*args)
        folder = tmp_path / str(calls)
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    for frame in range(1, frames + 1):
        if kind == 'switch' and frame > 1:
            data['valid'][::2, 2] = frame == 3
            data['material'][:, 0] = 7
            data['modulus'][:, 1] *= .5
            data['relaxation_time'][:, 3] *= 2
            data['pair_valid'][1::2, 4] = frame == 3
        expected = reference(**baseline)
        actual = device.run_frame(kernel, *device._pack(**data), launch)
        _compare(actual, expected, data, frame)
        for name in ('conformation', 'history_material', 'vel'):
            baseline[name] = expected[name]
            data[name] = actual[name]
    assert calls == frames * ((nenv + 127) // 128)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['lost_history', 'single_end'])
def test_nki_detects_fault(monkeypatch, fault):
    from neuron_sim.sph.core.sph_viscoelastic_history import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    data = _kernel_scene('rest', 1)
    expected = reference(**data)
    if fault == 'lost_history':
        transport = device._transport

        def reset(cx, gradient, active):
            history = cx.fields['history_material']
            cx.issue('fill', history, history, -1)
            return transport(cx, gradient, active)

        monkeypatch.setattr(device, '_transport', reset)
    else:
        scatter = device._scatter

        def omit(cx, ordinal, contributions):
            return scatter(cx, ordinal, contributions[:1] if contributions[0].shape[1] == 3 else contributions)

        monkeypatch.setattr(device, '_scatter', omit)
    with simulator_only():
        wrong = device.sph_viscoelastic_history(**data)
    with pytest.raises(AssertionError, match='conformation' if fault == 'lost_history' else 'force'):
        _compare(wrong, expected, data, 1)
