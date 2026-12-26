"""Small dense end-state systems and independent bounded face solutions, then the kernel rebound and fed back its
own committed state."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_coupled_antiwindup import reference as controller
from neuron_sim.actuation.pd.pd_coupled_antiwindup import reference as numpy_ref


def _case(dtype, arms, nenv=1, **changes):
    moment = np.broadcast_to(arms, (nenv, *np.shape(arms))).astype(dtype)
    scale = 1 + np.arange(nenv) % 8 / 16
    data = dict(inertia=scale[:, None, None] * [[2, -0.5], [-0.5, 1.5]], actuator_moment=moment,
                qpos=[0.25, -0.125], qvel=[-0.25, 0.5], target_qpos=[1, -0.75], target_qvel=[0.5, 0],
                kp=[4, 2], kd=[1, 1.5], timestep=scale / 16, qfrc_applied=[0.5, -0.25],
                integral=0.25, ki=2, backcalc=3, available=True, reset=False, weight=1,
                force_min=-0.5, force_max=0.75)
    data.update(changes)
    for name, value in data.items():
        if name in ('inertia', 'actuator_moment'):
            shape = np.shape(value)
        elif name in ('timestep', 'backcalc'):
            shape = (nenv,)
        elif name in ('qpos', 'qvel', 'target_qpos', 'target_qvel', 'kp', 'kd', 'qfrc_applied'):
            shape = (nenv, 2)
        else:
            shape = moment.shape[:2]
        data[name] = np.broadcast_to(value, shape).astype(bool if name in ('available', 'reset') else dtype)
    return data


def _faces(arms, target, params):
    lower = np.where(params['available'], params['force_min'], 0)
    upper = np.where(params['available'], params['force_max'], 0)
    weight = params['weight']
    candidates = []
    for face in product(*[(lo, None, hi) if lo != hi else (lo,) for lo, hi in zip(lower, upper, strict=True)]):
        free = np.array([value is None for value in face], bool)
        force = np.array([0 if value is None else value for value in face], float)
        if free.any():
            scale = np.sqrt(weight[free])
            rhs = target - arms.T @ force
            force[free] = np.linalg.lstsq(arms[free].T / scale, rhs, rcond=None)[0] / scale
        if np.all((lower <= force) & (force <= upper)):
            candidates.append((np.linalg.norm(target - arms.T @ force), weight @ force**2, force))
    best = min(item[0] for item in candidates)
    tie = 16 * np.finfo(float).eps * (1 + np.linalg.norm(target))
    return min((item for item in candidates if item[0] <= best + tie), key=lambda item: item[1])[2]


def _reference(params):
    mass, dt = params['inertia'], params['timestep']
    pos, vel, goal = params['qpos'], params['qvel'], params['target_qpos']
    kp, kd, load = params['kp'], params['kd'], params['qfrc_applied']
    arms = np.where(params['available'][:, None], params['actuator_moment'], 0)
    history = np.where(params['reset'], 0, params['integral'])
    active = params['available'] & ~params['reset'] & (params['ki'] > 0)
    basis = arms[active]
    identity = np.eye(2)
    zero = np.zeros_like(identity)
    system = np.block([[identity, -dt * identity, zero], [zero, mass, -dt * identity],
                       [np.diag(kp), np.diag(kd), identity]])
    rhs = np.concatenate((pos, mass @ vel + dt * load,
                          kp * goal + kd * params['target_qvel'] + basis.T @ history[active]))
    target = np.linalg.solve(system, rhs)[-2:]
    force = _faces(arms, target, params)
    actual = arms.T @ force
    acc = np.linalg.solve(mass, actual + load)
    error = goal - pos - dt * vel - dt**2 * acc
    if active.any():
        raw = params['ki'][active] * (basis @ error)
        projected = basis @ np.linalg.lstsq(basis, raw, rcond=None)[0]
        recovery = np.linalg.lstsq(basis.T, actual - target, rcond=None)[0]
        history[active] += dt * (projected + params['backcalc'] * recovery)
    return target, force, actual, target - actual, acc, dt * acc, history


def _reference_check(data, reference=None):
    dtype = data['inertia'].dtype
    before = {key: value.copy() for key, value in data.items()}
    result = controller.step(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
    if reference is None:
        reference = data
    rows = [_reference({key: value[env].astype(float) if value.dtype != bool else value[env]
                        for key, value in reference.items()}) for env in range(len(data['inertia']))]
    expected = tuple(map(np.stack, zip(*rows, strict=True)))
    ratios = []
    for field, value, truth in zip(result._fields, result, expected, strict=True):
        assert value.shape == truth.shape and value.dtype == dtype
        bound = 16 * np.finfo(dtype).eps * (1 + abs(truth))
        ratio = np.max(abs(value.astype(float) - truth) / bound, initial=0)
        assert ratio <= 1, (field, ratio, value, truth)
        ratios.append(ratio)
    held = (~data['available'] | (data['ki'] == 0) | ~data['actuator_moment'].any(axis=2)) & ~data['reset']
    np.testing.assert_array_equal(result.next_integral[held], data['integral'][held])
    np.testing.assert_array_equal(result.next_integral[data['reset']], 0)
    np.testing.assert_array_equal(result.actuator_force[~data['available']], 0)
    fixed = data['available'] & ((expected[1] == data['force_min']) | (expected[1] == data['force_max']))
    np.testing.assert_array_equal(result.actuator_force[fixed], expected[1][fixed])
    return result, expected


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('arms,options', [
    ([[1, 2], [1, -1]], {}),
    ([[1, -1], [1, 1]], dict(force_min=-8, force_max=8)),
    ([[1, 1], [1, 1], [1, -1]], dict(weight=[1, 2, 1], ki=[1, 3, 2], force_max=[0.125, 2, 1])),
    ([[1, 1], [1, 1], [1, -1]], dict(weight=[1, 2, 1], force_max=4)),
    ([[1, -1], [1, 2]], dict(ki=[0, 2], integral=[99, -0.5])),
    ([[1, 1], [1, -1]], dict(ki=0, integral=[-100, 200])),
    ([[0, 0], [1, -1]], dict(integral=[8, 0.5])),
    ([[1, 1], [1, -1]], dict(available=False, force_min=1, force_max=2)),
    ([[1, 1], [1, -1]], dict(reset=[[True, False]], integral=[12, 0.5])),
    ([[1, 1], [1, -1]], dict(force_min=[0.125, -0.25], force_max=[0.125, -0.25])),
    ([[1, 1]], dict(backcalc=0)),
])
def test_reference_transmission(dtype, arms, options):
    _reference_check(_case(dtype, arms, **options))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('second', [0, 1])
def test_cross_axis_recovery(dtype, second):
    data = _case(dtype, [[1, 1], [1, -1]], kp=0, kd=0, timestep=0.25, integral=[2, second],
                 target_qpos=0, qpos=0, qvel=0, qfrc_applied=0, force_min=0, force_max=0, backcalc=2)
    result, _ = _reference_check(data)
    np.testing.assert_array_equal(result.unmet, [[2 + second, 2 - second]])
    truth = np.array([[1, 0.5 * second]])
    ratio = np.max(abs(result.next_integral - truth) / (16 * np.finfo(dtype).eps * (1 + truth)))
    assert ratio <= 1


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_unreachable_error(dtype):
    data = _case(dtype, [[1, 1]], inertia=np.eye(2)[None], kp=4, kd=0, qpos=0, qvel=0,
                 target_qpos=[1, -1], qfrc_applied=0, integral=0, timestep=0.25, force_min=0, force_max=0)
    result, _ = _reference_check(data)
    np.testing.assert_array_equal(result.qacc, 0)
    np.testing.assert_array_equal(result.next_integral, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mixed_batch(dtype):
    index = np.arange(129)
    data = _case(dtype, [[1, -1], [1, 1]], 129, available=np.stack((index % 3 != 1, index % 5 != 2), axis=1),
                 reset=np.stack((index % 7 == 1, index % 4 == 0), axis=1), ki=[1, 3], backcalc=1 + index % 4,
                 integral=np.stack((index / 256, -index / 128), axis=1))
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_environment_reset(dtype):
    data = _case(dtype, [[1, 1], [1, -1]], 7, available=[False, True], integral=[2, 1])
    clear = np.arange(7) % 2 == 0
    data['reset'][:] = clear[:, None]
    result, _ = _reference_check(data)
    data['reset'] = clear
    repeated = controller.step(**data)
    for value, truth in zip(repeated, result, strict=True):
        np.testing.assert_array_equal(value, truth)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_no_actuators(dtype):
    _reference_check(_case(dtype, np.empty((0, 2))))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reference_release(dtype):
    data = _case(dtype, [[1, -1], [1, 1]], backcalc=2, timestep=0.0625, integral=[0.5, -0.25])
    reference = {key: value.astype(float) if value.dtype != bool else value for key, value in data.items()}
    for frame in range(12):
        if frame == 8:
            for values in (data, reference):
                values['force_min'].fill(-8)
                values['force_max'].fill(8)
                values['target_qpos'].fill(0)
        result, expected = _reference_check(data, reference)
        if frame < 8:
            assert result.actuator_force[0, 0] == data['force_max'][0, 0]
        else:
            assert np.all(abs(result.actuator_force) < 8)
        for values, outputs in ((data, result), (reference, expected)):
            values['qvel'] += outputs[5]
            values['qpos'] += values['timestep'][:, None] * values['qvel']
            values['integral'] = outputs[6]


def _compiled(program, batch, folder):
    from nki import _config

    from tests.support import compiled

    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, result = compile_trn2(program.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    work = folder / 'sg00'
    colored, = work.glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(colored.read_text())['functions']
    counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
    assert counts['DMA'] == program.instructions['DMA']
    return result


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.pd_coupled_antiwindup import kernel

    programs = {}

    def launch(values):
        data = kernel.bind(**values)
        nenv, nu, nv = values['actuator_moment'].shape
        if (nv, nu) not in programs:
            program = kernel.build(nv=nv, nu=nu)
            assert 0 < program.sbuf_peak <= _conv.CAPACITY
            programs[nv, nu] = program
        program = programs[nv, nu]
        if request.param == 'nki':
            result = program.simulate(data)
            return kernel.Result(*(getattr(result, name) for name in program.writes))
        chunks = [_compiled(program, batch, tmp_path_factory.mktemp(f'pd{nv}_{nu}'))
                  for batch in program.batches(data)]
        assert len(chunks) == (nenv + 127) // 128
        fields = {}
        for name, parts in zip(program.output_names, zip(*chunks, strict=True), strict=True):
            for part in parts:
                assert part.dtype == np.float32 and part.shape == (128, 1, getattr(data, name).shape[1], 1)
            fields[name] = np.concatenate(parts)[:nenv, 0, :, 0]
        return kernel.Result(*(fields.get(name, np.empty((nenv, 0), np.float32)) for name in program.writes))

    return launch


def _kernel_check(run, values, reference=None):
    expected = numpy_ref.step(**(values if reference is None else reference))
    actual = run(values)
    ratios = {}
    for name, value, truth in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == truth.shape and value.dtype == truth.dtype == np.float32
        np.testing.assert_array_equal(np.isfinite(value), np.isfinite(truth))
        finite = np.isfinite(truth)
        np.testing.assert_array_equal(value[~finite], truth[~finite])
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(truth[finite].astype(float)))
        ratios[name] = np.max(abs(value[finite].astype(float) - truth[finite]) / bound, initial=0.)
        assert ratios[name] <= 1, (name, ratios[name], value, truth)
    reset = np.asarray(values['reset'])
    if reset.ndim == 1:
        reset = np.broadcast_to(reset[:, None], values['integral'].shape)
    held = (~values['available'] | (values['ki'] == 0) | ~values['actuator_moment'].any(axis=2)) & ~reset
    np.testing.assert_array_equal(actual.next_integral[held], values['integral'][held])
    np.testing.assert_array_equal(actual.next_integral[reset], 0)
    fixed = (~values['available'] | (expected.actuator_force == values['force_min'])
             | (expected.actuator_force == values['force_max']))
    np.testing.assert_array_equal(actual.actuator_force[fixed], expected.actuator_force[fixed])
    return actual, expected


@pytest.mark.parametrize('arms,options', [
    ([[1, 2], [1, -1]], {}),
    ([[1, -1], [1, 1]], dict(ki=0, integral=[-100, 200])),
    ([[1, -1], [1, 2]], dict(ki=[0, 2], integral=[99, -0.5])),
    ([[1, 1], [1, -1]], dict(force_min=-np.inf, force_max=np.inf)),
    ([[0, 0], [1, -1]], dict(integral=[8, 0.5])),
    ([[1, 1], [1, -1]], dict(available=False, force_min=1, force_max=2)),
    ([[1, 1], [1, -1]], dict(reset=[[True, False]], integral=[12, 0.5])),
    ([[1, 1], [1, 1], [1, -1]], dict(weight=[1, 2, 1], ki=[1, 3, 2], force_max=[0.125, 2, 1])),
    ([[1, 1], [1, 1], [1, -1]], dict(weight=[1, 2, 1], force_max=4)),
    (np.empty((0, 2)), {}),
])
def test_kernel_transmission(run, arms, options):
    _kernel_check(run, _case(np.float32, arms, **options))


def test_disabled_nonfinite(run):
    values = _case(np.float32, [[np.nan, np.nan], [1, -1]], 7, available=[False, True],
                   weight=[np.nan, 1], ki=[np.nan, 2], force_min=[np.nan, -0.5], force_max=[np.nan, 0.75],
                   integral=[np.nan, 0.1])
    _kernel_check(run, values)


def test_three_axes(run):
    values = dict(inertia=np.array([[[2, 0.25, 0], [0.25, 3, 0.5], [0, 0.5, 1.5]]], np.float32),
                  actuator_moment=np.array([[[1, 1, 0], [0, 1, 1], [1, 0, 1]]], np.float32),
                  qpos=[0.25, -0.5, 0], qvel=[0.25, 0, -0.5], target_qpos=[1, 0, -0.5], target_qvel=[-0.5, 0.25, 0],
                  kp=[2, 4, 2], kd=[1, 1, 2], timestep=0.125, integral=np.array([[-0.5, 1, 0]], np.float32),
                  ki=np.array([[1, 2, 3]], np.float32), backcalc=2, force_min=-0.25, force_max=0.5,
                  reset=np.array([[False, True, False]]), available=np.ones((1, 3), bool))
    actual, _ = _kernel_check(run, values)
    np.testing.assert_array_equal(actual.actuator_force, [[0.5, 0.5, -0.25]])


def test_cross_axis(run):
    values = _case(np.float32, [[1, 1], [1, -1]], kp=0, kd=0, timestep=0.25, integral=[2, 1],
                   target_qpos=0, qpos=0, qvel=0, qfrc_applied=0, force_min=0, force_max=0, backcalc=2)
    actual, _ = _kernel_check(run, values)
    np.testing.assert_array_equal(actual.unmet, [[3, 1]])
    np.testing.assert_array_equal(actual.next_integral, [[1, 0.5]])


def test_unreachable(run):
    values = _case(np.float32, [[1, 1]], inertia=np.eye(2)[None], kp=4, kd=0, qpos=0, qvel=0,
                   target_qpos=[1, -1], qfrc_applied=0, integral=0, timestep=0.25, force_min=0, force_max=0)
    actual, _ = _kernel_check(run, values)
    np.testing.assert_array_equal(actual.next_integral, 0)
    np.testing.assert_array_equal(actual.qacc, 0)


@pytest.mark.parametrize('nenv', [7, 129])
def test_dynamic(run, nenv):
    index = np.arange(nenv)
    values = _case(np.float32, [[1, -1], [1, 1]], nenv, ki=[1, 3], backcalc=1 + index % 4,
                   integral=np.stack((index / 256, -index / 128), axis=1))
    reference = values.copy()
    for frame in range(3):
        phase = index + frame
        moment = values['actuator_moment'].copy()
        moment[:, 0, 1] = np.where(phase % 3, -1, 1)
        moment[:, 1, 0] = 1 + (phase % 2) * 0.5
        moment[phase % 11 == 0, 1] = 0
        available = np.stack((phase % 3 != 1, phase % 5 != 2), axis=1)
        reset = np.stack((phase % 7 == 1, phase % 4 == 0), axis=1) if frame != 1 else phase % 5 == 1
        for state in (values, reference):
            state.update(actuator_moment=moment, available=available, reset=reset)
        actual, expected = _kernel_check(run, values, reference)
        values['integral'], reference['integral'] = actual.next_integral, expected.next_integral


def test_kernel_release(run):
    values = _case(np.float32, [[1, -1], [1, 1]], backcalc=2, timestep=0.0625, integral=[0.5, -0.25])
    reference = {name: value.copy() for name, value in values.items()}
    for frame in range(12):
        if frame == 8:
            for state in (values, reference):
                state['force_min'].fill(-8)
                state['force_max'].fill(8)
                state['target_qpos'].fill(0)
        actual, expected = _kernel_check(run, values, reference)
        if frame < 8:
            assert actual.actuator_force[0, 0] == values['force_max'][0, 0]
        else:
            assert np.all(abs(actual.actuator_force) < 8)
        for state, result in ((values, actual), (reference, expected)):
            state['qvel'] += result.delta_qvel
            state['qpos'] += state['timestep'][:, None] * state['qvel']
            state['integral'] = result.next_integral
