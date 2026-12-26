"""Compare every SPH event and controller commit with the float32 reference recurrence."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_flux_control.reference import sph_flux_control
from neuron_sim.sph.boundary.sph_flux_control.reference import sph_flux_control as reference
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype, nenv=1, count=1):
    start = np.zeros((nenv, count, 3), dtype)
    start[..., 0] = -1
    return dict(start=start, end=-start, valid=np.ones(start.shape[:2], bool), mass=np.ones(start.shape[:2], dtype),
                center=[[0, 0, 0]], normal=[[1, 0, 0]], radius=[1], target=0, dt=0.5, frame=0,
                applied_mass=0, lower=-8, upper=8, kp=0.5, ki=0.25)


def _events(data):
    owners = np.full(data['valid'].shape, -1, np.int64)
    signs = np.zeros_like(owners, dtype=np.int8)
    total = np.zeros((len(owners), len(data['radius'])))
    for env, slot in zip(*np.nonzero(data['valid']), strict=True):
        start = data['start'][env, slot].astype(float)
        delta = data['end'][env, slot] - start
        events = []
        for port, radius in enumerate(data['radius']):
            center, normal = data['center'][port], data['normal'][port]
            speed = np.dot(normal, delta)
            if not speed:
                continue
            time = np.dot(normal, center - start) / speed
            if not (0 <= time < 1 if speed > 0 else 0 < time <= 1):
                continue
            if np.linalg.norm(start + delta * time - center) <= radius:
                events.append((time, port, 1 if speed > 0 else -1))
        if events:
            _, port, sign = min(events)
            owners[env, slot], signs[env, slot] = port, sign
            total[env, port] += sign * float(data['mass'][env, slot])
    return owners, signs, total


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    if dtype == np.float64:
        np.testing.assert_array_equal(actual, expected)
        return 0
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1)
    return ratio.max(initial=0)


def test_unique_crossing(dtype):
    data = _reference_case(dtype, count=8)
    data.update(center=[[1, 0, 0], [0, 0, 0], [0, 0, 0]], normal=[[1, 0, 0], [2, 0, 0], [1, 0, 0]],
                radius=[1, 1, 1], mass=np.arange(1, 9, dtype=dtype)[None])
    data['start'][0] = [[-2, 0, 0], [2, 0, 0], [-1, 2, 0], [-1, 0, 0], [-1, 2, 0], [-1, 0, 0],
                        [-2, 0, 0], [np.nan] * 3]
    data['end'][0] = [[2, 0, 0], [-2, 0, 0], [2, -2, 0], [2, 4, 0], [2, 2, 0], [-1, 1, 0],
                      [-1, 0, 0], [np.inf] * 3]
    data['valid'][0, -1] = False
    data['mass'][0, -1] = np.nan
    result = sph_flux_control(**data)
    np.testing.assert_array_equal(result['owner'], [[1, 0, 1, -1, -1, -1, -1, -1]])
    np.testing.assert_array_equal(result['direction'], [[1, -1, 1, 0, 0, 0, 0, 0]])
    np.testing.assert_array_equal(result['net_mass'], [[-2, 4, 0]])
    np.testing.assert_array_equal(result['flux'], [[-4, 8, 0]])


def test_plane_endpoints(dtype):
    data = _reference_case(dtype, count=129)
    data['start'][0, 1:, 0] = -2
    data['end'][0, 1:, 0] = -1
    history = None
    for frame, (start, end, sign) in enumerate([(-1, 0, 0), (0, 1, 1), (1, 0, -1), (0, -1, 0)]):
        data['start'][0, 0, 0], data['end'][0, 0, 0] = start, end
        data['frame'] = frame
        result = sph_flux_control(**data, history=history)
        history = result['history']
        np.testing.assert_array_equal(result['net_mass'], [[sign]])
    np.testing.assert_array_equal(history['deficit'], [[0]])


@pytest.mark.parametrize('scenario', ['steady', 'step', 'reverse', 'release', 'shortfall'])
def test_recurrence(dtype, scenario):
    data = _reference_case(dtype)
    data.update(lower=-3, upper=3)
    targets, transfers, executed = {
        'steady': ([2] * 5, [1] * 5, None),
        'step': ([0, 2, 2, 2, 2], [0, 0, 0.5, 1, 1.5], None),
        'reverse': ([2, -1, -2, -2, 0], [1, 0.5, -0.5, -1, -1], None),
        'release': ([10, 10, 1, -10, -10, -1], [0] * 6, None),
        'shortfall': ([1, 1, 1, -1, -1, -1], [0] * 6, [0, 0.5, 0, 0, -0.25, -0.5]),
    }[scenario]
    history = None
    deficit = integral = request = 0.
    for frame, (target, transfer) in enumerate(zip(targets, transfers, strict=True)):
        applied = request if executed is None else executed[frame]
        data.update(frame=frame, target=target, applied_mass=applied)
        data['valid'][:] = transfer != 0
        data['mass'][:] = abs(transfer)
        data['start'][..., 0] = -np.sign(transfer)
        data['end'][..., 0] = np.sign(transfer)
        result = sph_flux_control(**data, history=history)
        history = result['history']
        error = target / 2 - transfer
        deficit += error
        change = 0 if (request - applied) * error > 0 else error
        raw = target / 2 + error / 2 + (integral + change) / 4
        request = min(3, max(-3, raw))
        if (raw - request) * change <= 0:
            integral += change
        for key, expected in [('deficit', deficit), ('integral', integral), ('request', request)]:
            _check(history[key], np.array([[expected]]), dtype)
        _check(result['requested_mass'], np.array([[request]]), dtype)
        _check(result['flux'], np.array([[transfer * 2]]), dtype)


def test_frame_replay_and_reset(dtype):
    data = _reference_case(dtype, 129)
    data.update(frame=6, target=3)
    old = sph_flux_control(**data)['history']
    saved = {name: field.copy() for name, field in old.items()}
    index = np.arange(129) % 4
    data.update(frame=np.choose(index, [6, 4, 7, 8]), reset=index == 3, target=-2, applied_mass=old['request'])
    result = sph_flux_control(**data, history=old)
    for name in old:
        np.testing.assert_array_equal(old[name], saved[name])
    np.testing.assert_array_equal(result['updated'], index == 2)
    np.testing.assert_array_equal(result['owner'][:, 0], np.where(index == 2, 0, -1))
    np.testing.assert_array_equal(result['net_mass'][:, 0], (index == 2).astype(dtype))
    state = result['history']
    np.testing.assert_array_equal(state['frame'], np.choose(index, [6, 6, 7, -1]))
    for key in ('deficit', 'integral'):
        np.testing.assert_array_equal(state[key][:, 0], np.choose(index, [0.5, 0.5, -1.5, 0]))
    np.testing.assert_array_equal(result['requested_mass'][:, 0], np.choose(index, [1.875, 1.875, -2.375, 0]))
    data.update(frame=0, reset=False)
    restarted = sph_flux_control(**data, history=state)
    np.testing.assert_array_equal(restarted['updated'], index == 3)
    np.testing.assert_array_equal(restarted['history']['integral'][index == 3], -2)


def test_oblique_ports(dtype):
    rng = np.random.default_rng(45)
    data = _reference_case(dtype, 129, 17)
    data.update(center=[[0, 0, 0], [1, 0, -1]], normal=[[1, 1, 0], [0, -1, 1]], radius=[2, 1.5],
                target=[0.25, -0.75], dt=np.resize([0.25, 0.5, 1.], 129), lower=[-4, -2], upper=[2, 5])
    for key in ('start', 'end'):
        data[key][:] = rng.uniform(-3, 3, data[key].shape)
    data['mass'][:] = rng.uniform(0.1, 1.5, data['mass'].shape)
    data['valid'][:] = rng.random(data['mass'].shape) > 0.2
    if dtype == np.float64:
        data['mass'][:] = np.round(data['mass'] * 16) / 16
    owner, direction, total = _events(data)
    result = sph_flux_control(**data)
    np.testing.assert_array_equal(result['owner'], owner)
    np.testing.assert_array_equal(result['direction'], direction)
    desired = data['dt'][:, None] * data['target']
    error = desired - total
    raw = desired + 0.75 * error
    request = np.clip(raw, data['lower'], data['upper'])
    integral = np.where((raw - request) * error > 0, 0, error)
    _check(result['flux'], total / data['dt'][:, None], dtype)
    _check(result['net_mass'], total, dtype)
    _check(result['requested_mass'], request, dtype)
    _check(result['history']['deficit'], error, dtype)
    _check(result['history']['integral'], integral, dtype)


def test_empty_ports(dtype):
    data = _reference_case(dtype, 7)
    data.update(center=np.empty((0, 3)), normal=np.empty((0, 3)), radius=[])
    result = sph_flux_control(**data)
    for key in ('net_mass', 'flux', 'requested_mass'):
        assert result[key].shape == (7, 0)
    np.testing.assert_array_equal(result['owner'], -1)


def test_empty_tracks(dtype):
    data = _reference_case(dtype, 7, 0)
    data.update(target=2)
    result = sph_flux_control(**data)
    np.testing.assert_array_equal(result['flux'], 0)
    np.testing.assert_array_equal(result['requested_mass'], 1.75)


def test_independent_execution(dtype):
    data = _reference_case(dtype, count=2)
    data.update(center=[[0, 0, 0], [0, 3, 0]], normal=[[1, 0, 0], [-1, 0, 0]], radius=[1, 1],
                target=[3, -3], lower=[-2, -4], upper=[4, 2])
    data['start'][0, 1, 1] = data['end'][0, 1, 1] = 3
    history = sph_flux_control(**data)['history']
    np.testing.assert_array_equal(history['request'], [[1.875, -1.875]])
    for frame, applied, expected in [(1, [1, -1.875], [0.5, -1]), (2, [1.875, -1], [1, -1])]:
        data.update(frame=frame, applied_mass=applied)
        result = sph_flux_control(**data, history=history)
        history = result['history']
        np.testing.assert_array_equal(history['deficit'], [[0.5 * (frame + 1), -0.5 * (frame + 1)]])
        np.testing.assert_array_equal(history['integral'], [expected])
        np.testing.assert_array_equal(result['requested_mass'], [[1.75 + expected[0] / 4, -1.75 + expected[1] / 4]])


@pytest.mark.parametrize('invalid', [dict(dt=0), dict(normal=[[0, 0, 0]]), dict(lower=9), dict(mass=[[-1]])])
def test_invalid(dtype, invalid):
    with pytest.raises(ValueError):
        sph_flux_control(**(_reference_case(dtype) | invalid))


def _step(nenv, frame=0):
    start = np.tile(np.array([[-2, .1, .2], [2, .3, .1], [-2, 2, 0], [-1, .1, 0], [1, 0, 0]], np.float32),
                    (nenv, 1, 1))
    end = start.copy()
    end[:, :, 0] = [2, -2, 2, -.25, -1]
    mass = np.arange(1, nenv + 1, dtype=np.float32)[:, None] * np.array([.125, .5, 1, .25, 2], np.float32)
    valid = np.ones_like(mass, bool)
    valid[:, -1] = False
    start[:, -1] = np.nan
    mass[:, -1] = np.nan
    return dict(start=start, end=end, mass=mass, valid=valid, center=[[0, 0, 0]], normal=[[1, 0, 0]], radius=[1],
                target=.75, dt=.3, frame=frame, applied_mass=0., lower=-100., upper=100., kp=.3, ki=.2)


def _kernel_case(name, nenv):
    step = _step(nenv)
    history = None
    steps = [step]
    if name == 'reverse':
        step['valid'][:, 0] = False
    elif name == 'ports':
        step.update(center=[[.7, 0, 0], [-.5, 0, 0], [0, 2, 0]], normal=[[2, 0, 0], [-1, 0, 0], [1, .2, 0]],
                    radius=[1, 1, .75], target=[1., -.25, 2.])
    elif name == 'empty':
        for key in ('start', 'end', 'mass', 'valid'):
            step[key] = step[key][:, :0]
    elif name == 'release':
        step.update(target=8., upper=.5)
        steps.append(dict(step, target=-2., frame=1, applied_mass=.5, upper=4.))
    elif name == 'reset':
        steps.extend([dict(step, frame=1, reset=np.arange(nenv) % 2 == 0), dict(step, frame=0)])
    elif name == 'feedback':
        steps.extend([dict(step, frame=1, applied_mass=-.25), dict(step, frame=2, target=-5., applied_mass=0.)])
    elif name == 'frames':
        last = np.array([0, 2**22 - 1, 2**44 - 1, 2**60, 2**60 + 2, 4, 2**63 - 1], np.int64)
        history = dict(frame=last, deficit=np.full((nenv, 1), -.5, np.float32),
                       integral=np.full((nenv, 1), .125, np.float32), request=np.full((nenv, 1), -.2, np.float32))
        step.update(frame=last + [0, 1, 1, 1, -1, 2, 0], applied_mass=.1)
    elif name == 'tail':
        step['valid'][::3, 1] = False
        step.update(dt=np.linspace(.11, .73, nenv, dtype=np.float32), target=np.arange(nenv)[:, None] * .1)
    elif name == 'moving':
        step.update(normal=[[.7, .25, -.15]])
        steps.append(dict(step, frame=1, center=[[.5, 2, 0]], normal=[[-2, 0, 0]], applied_mass=2.))
    elif name == 'rim':
        start = np.tile(np.array([-2, .25, 0], np.float32), (1, 257, 1))
        end = start.copy()
        end[:, :, 0] = -1
        start[0, :3] = [[-1, 1, 0], [0, .5, 0], [-1, -1, 0]]
        end[0, :3] = [[1, 1, 0], [1, .5, 0], [1, 1, 0]]
        step.update(start=start, end=end, mass=np.ones((1, 257), np.float32), valid=np.ones((1, 257), bool),
                    center=[[0, 0, 0], [0, 0, 0]], normal=[[1, 0, 0], [0, -1, 0]], radius=[1, .5])
    return steps, history


def _compare(result, expected):
    assert result.keys() == expected.keys()
    for name, value in expected.items():
        actual = result[name]
        if name == 'history':
            _compare(actual, value)
        elif value.dtype != np.float32:
            np.testing.assert_array_equal(actual, value, strict=True, err_msg=name)
        else:
            assert actual.shape == value.shape and actual.dtype == value.dtype
            ref = value.astype(np.float64)
            ratio = np.abs(actual - ref) / ((1 + np.abs(ref)) * 16 * np.finfo(np.float32).eps)
            assert np.all(ratio <= 1), name


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,nenv', [('reverse', 1), ('ports', 7), ('empty', 3), ('release', 1), ('reset', 7),
                                       ('feedback', 3), ('frames', 7), ('tail', 129), ('moving', 5), ('rim', 1)])
def test_flux(level, name, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sph.boundary.sph_flux_control import kernel as sph_flux_control

    steps, history = _kernel_case(name, nenv)
    calls = []

    def launch(kernel, *args):
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        directory = tmp_path / str(len(calls))
        calls.append(kernel.segment)
        if level == 'nki':
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compiler = compiled.namespace()
        directory.mkdir()
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(directory),
                                                simulate_compiled=True)
        stats = compiler['instruction_counts'](directory)
        assert Path(neff).stat().st_size and stats['TENSOR_REDUCE'] >= len(steps)
        return outputs

    results = sph_flux_control.run_steps(steps, history, launch=launch)
    assert calls == ['sph_flux_control'] * ((nenv + 127) // 128)
    for step, result in zip(steps, results, strict=True):
        expected = reference(**step, history=history)
        _compare(result, expected)
        inactive = ~expected['updated']
        for key in ('integral', 'deficit', 'request'):
            np.testing.assert_array_equal(result['history'][key][inactive], expected['history'][key][inactive])
        history = expected['history']
