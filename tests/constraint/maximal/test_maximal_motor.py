"""Dense virtual-work reference for maximal-coordinate velocity motors, then the kernel against the reference.

The kernel cases run shared motor trajectories with level-one NKI execution checks and through trn2 compiler
simulation.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_motor.reference import MotorResult, run
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _inputs(dtype, hinge, count=1):
    def tile(value):
        return np.broadcast_to(value, (count,) + np.shape(value)).astype(dtype)

    return dict(xpos=tile(np.zeros((2, 3))), xquat=tile([[1, 0, 0, 0]] * 2),
                local_anchor=tile(np.zeros((2, 3))), velocity=tile(np.zeros((2, 3))),
                omega=tile(np.zeros((2, 3))), inv_inertia=tile([np.eye(3)] * 2),
                inv_mass=tile([1, 1]), local_axis=tile([0, 0, 1]), hinge=np.full(count, hinge, bool),
                limits=tile([-1, 1]), reference=tile(0), target_speed=tile(1), max_force=tile(8),
                dt=tile(0.125), valid=np.ones(count, bool), impulse=tile(0))


def _rotate(vector, quat):
    result = np.empty(3)
    mujoco.mju_rotVecQuat(result, vector, quat)
    return result


def _reference(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
               limits, reference, target_speed, max_force, dt, valid, impulse):
    axis = _rotate(local_axis, xquat[0])
    arms = [_rotate(anchor, quat) for anchor, quat in zip(local_anchor, xquat, strict=True)]
    separation = (xpos[1] + arms[1]) - (xpos[0] + arms[0])
    if hinge:
        inverse_base, relative = np.empty(4), np.empty(4)
        mujoco.mju_negQuat(inverse_base, xquat[0])
        mujoco.mju_mulQuat(relative, inverse_base, xquat[1])
        angle = 2 * math.atan2(relative[1:] @ local_axis, relative[0])
        coordinate = angle + math.tau * math.floor((reference - angle) / math.tau + 0.5)
    else:
        coordinate = separation @ axis

    def rate(unit):
        first, spin0, second, spin1 = unit.reshape(4, 3)
        if hinge:
            return axis @ (spin1 - spin0)
        start = first + np.cross(spin0, arms[0])
        end = second + np.cross(spin1, arms[1])
        return axis @ (end - start) + np.cross(spin0, axis) @ separation

    jac = np.array([rate(unit) for unit in np.eye(12)])
    inverse = np.zeros((12, 12))
    for body, start in enumerate((0, 6)):
        inverse[start:start + 3, start:start + 3] = np.eye(3) * inv_mass[body]
        inverse[start + 3:start + 6, start + 3:start + 6] = inv_inertia[body]
    twist = np.hstack((velocity, omega)).ravel()
    speed = jac @ twist
    response = jac @ inverse @ jac
    lower, upper = bool(valid and coordinate <= limits[0]), bool(valid and coordinate >= limits[1])
    disabled = not valid or response <= 0
    budget = max_force * dt if valid else 0.0
    delta = total = 0.0
    if not disabled:
        minimum = (0 if lower else -budget) - impulse
        maximum = (0 if upper else budget) - impulse
        delta = min(maximum, max(minimum, (target_speed - speed) / response))
        total = impulse + delta
    updated = twist + inverse @ (jac * delta)
    work = (jac * delta) @ ((updated + twist) / 2)
    return dict(coordinate=coordinate, speed=speed, active=[lower, upper], response=response,
                budget=budget, impulse=total, delta=delta, work=work, velocity=updated.reshape(2, 6)[:, :3],
                omega=updated.reshape(2, 6)[:, 3:], no_response=disabled)


def _check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    rows = [_reference(**{key: value[index].astype(float) for key, value in inputs.items()})
            for index in range(len(inputs['valid']))]
    with np.errstate(all='raise'):
        result = run(**inputs)
    for key, value in before.items():
        np.testing.assert_array_equal(inputs[key], value, strict=True)
    dtype = inputs['xpos'].dtype
    peak = 0.0
    for key, actual in result._asdict().items():
        expected = np.asarray([row[key] for row in rows])
        assert actual.shape == expected.shape
        if expected.dtype == np.bool_:
            np.testing.assert_array_equal(actual, expected, strict=True)
            continue
        assert actual.dtype == dtype
        scale = np.abs(expected)
        if key == 'delta':
            scale = np.abs([row['impulse'] for row in rows]) + np.abs(inputs['impulse'].astype(float))
        ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
        assert np.max(ratio) <= 1, (key, np.max(ratio), np.argmax(ratio))
        peak = max(peak, np.max(ratio))
    fixed = (inputs['inv_mass'] == 0) & ~inputs['inv_inertia'].any(axis=(-1, -2))
    unchanged = fixed | result.no_response[:, None]
    for key in ('velocity', 'omega'):
        assert getattr(result, key)[unchanged].tobytes() == inputs[key][unchanged].tobytes()
    for value in (result.impulse, result.delta, result.work):
        assert not value[result.no_response].any()
    return result


@pytest.mark.parametrize('hinge', [False, True])
@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('depth', [0, 0.25])
def test_exit_stop(dtype, hinge, side, depth):
    inputs = _inputs(dtype, hinge, 2)
    inputs['limits'][:, int(side > 0)] = -side * depth
    inputs['target_speed'][:] = [side, -side]
    result = _check(inputs)
    assert result.active[:, int(side > 0)].all()
    np.testing.assert_array_equal(result.delta, [0, -side * 0.5])


@pytest.mark.parametrize('hinge', [False, True])
def test_release_and_brake(dtype, hinge):
    inputs = _inputs(dtype, hinge, 4)
    inputs['limits'][0] = [0, 0]
    inputs['limits'][1] = [0, 1]
    inputs['impulse'][:] = [0.5, -0.5, 0, 0]
    inputs['omega' if hinge else 'velocity'][:, 1, 2] = [1, -1, 2, 1]
    inputs['target_speed'][:] = [4, -3, 0, 1]
    result = _check(inputs)
    np.testing.assert_array_equal(result.delta, [-0.5, 0.5, -1, 0])
    np.testing.assert_array_equal(result.work, [-0.25, -0.25, -1, 0])


def test_eccentric_slide(dtype):
    inputs = _inputs(dtype, False)
    inputs['xpos'][0, 1, 0] = 1
    inputs['local_anchor'][0, :, 0] = [-1, 1]
    inputs['omega'][0, 0, 1] = 1
    inputs['target_speed'][:] = 5.5
    result = _check(inputs)
    assert result.speed.item() == 2 and result.response.item() == 7
    np.testing.assert_array_equal(result.omega[0, :, 1], [2, -0.5])


@pytest.mark.parametrize('hinge', [True, False])
@pytest.mark.parametrize('saturated', [False, True])
def test_shared_body_budget_reversal(dtype, hinge, saturated):
    inputs = _inputs(dtype, hinge)
    field = 'omega' if hinge else 'velocity'
    state = np.zeros((3, 3), dtype=dtype)
    totals = np.zeros(2, dtype=dtype)
    if saturated:
        targets = (8, 8, -8, -8)
        changes = [(1, 1), (0, 0), (-2, -2), (0, 0)]
    else:
        targets = (1, 1)
        changes = [(0.5, 0.75), (0.375, 0.1875)]
    for target, expected in zip(targets, changes, strict=True):
        for joint in range(2):
            pair = slice(joint, joint + 2)
            inputs[field] = state[None, pair].copy()
            inputs['impulse'][0] = totals[joint]
            inputs['target_speed'][0] = target
            result = _check(inputs)
            assert result.delta.item() == expected[joint]
            totals[joint] = result.impulse[0]
            state[pair] = getattr(result, field)[0]
    final = [1, 0, -1] if saturated else [-0.875, -0.0625, 0.9375]
    np.testing.assert_array_equal(state[:, 2], final)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_mixed_dense(dtype, count):
    rng = np.random.default_rng(1603)
    inputs = _inputs(dtype, False, count)
    inputs['hinge'][::2] = True
    for key in ('xpos', 'local_anchor', 'velocity', 'omega', 'target_speed', 'impulse'):
        inputs[key][:] = rng.uniform(-0.5, 0.5, inputs[key].shape)
    for key in ('xquat', 'local_axis'):
        values = rng.normal(size=inputs[key].shape)
        inputs[key][:] = values / np.linalg.norm(values, axis=-1, keepdims=True)
    factors = rng.uniform(-0.5, 0.5, inputs['inv_inertia'].shape)
    inputs['inv_inertia'][:] = np.eye(3) + factors @ factors.swapaxes(-1, -2)
    inputs['inv_mass'][:] = rng.uniform(0.5, 2, (count, 2))
    inputs['reference'][::4] = math.tau
    inputs['dt'][:] = rng.uniform(0.0625, 0.25, count)
    inputs['max_force'][:] = rng.uniform(0, 8, count)
    for key in ('inv_mass', 'inv_inertia'):
        inputs[key][1::7, 0] = 0
        inputs[key][2::7, 1] = 0
        inputs[key][3::7] = 0
    inputs['valid'][4::7] = False
    inputs['velocity'][4::7, 0, 0] = -0.0
    inputs['max_force'][5::7] = 0
    _check(inputs)


def test_twist_branch_and_sign(dtype):
    inputs = _inputs(dtype, True, 2)
    inputs['xquat'][:, 1] = [math.cos(1.75), 0, 0, math.sin(1.75)]
    inputs['xquat'][1, 1] *= -1
    inputs['reference'][:] = 3
    inputs['limits'][:] = [3, 3.25]
    result = _check(inputs)
    assert result.active[:, 1].all() and not result.delta.any()


@pytest.mark.parametrize('key,value', [('dt', 0), ('max_force', -1), ('limits', [1, -1])])
def test_invalid_motor(dtype, key, value):
    inputs = _inputs(dtype, True)
    inputs[key][:] = value
    with pytest.raises(ValueError):
        run(**inputs)


TOL = 16 * np.finfo(np.float32).eps
CASES = [('mixed', count) for count in (1, 7, 129)] + [
    (kind, hinge) for kind in ('lower', 'upper', 'locked', 'budget', 'fixed', 'brake', 'geometry', 'shared')
    for hinge in (False, True)
]


def _mixed(count):
    data = _inputs(np.float32, False, count)
    rng = np.random.default_rng(116)
    data['hinge'][::2] = True
    for name in ('xpos', 'local_anchor', 'velocity', 'omega', 'target_speed', 'impulse'):
        data[name][:] = rng.uniform(-.5, .5, data[name].shape)
    for name in ('xquat', 'local_axis'):
        values = rng.normal(size=data[name].shape)
        data[name][:] = values / np.linalg.norm(values, axis=-1, keepdims=True)
    factors = rng.uniform(-.5, .5, data['inv_inertia'].shape)
    data['inv_inertia'][:] = np.eye(3) + factors @ factors.swapaxes(-1, -2)
    data['inv_mass'][:] = rng.uniform(.5, 2, (count, 2))
    data['reference'][:] = rng.uniform(-7, 7, count)
    data['max_force'][:] = rng.uniform(0, 8, count)
    data['dt'][:] = rng.uniform(.0625, .25, count)
    for name in ('inv_mass', 'inv_inertia'):
        data[name][1::7, 0] = 0
        data[name][2::7, 1] = 0
        data[name][3::7] = 0
    data['valid'][4::7] = False
    data['max_force'][5::7] = 0
    if count >= 129:
        data['limits'][-1] = [-10, 10]
        data['target_speed'][-1] = -8
        data['max_force'][-1] = 3
    return data


def _compare(actual, expected, inputs, iteration):
    fixed = (inputs['inv_mass'] == 0) & ~inputs['inv_inertia'].any(axis=(-1, -2))
    unchanged = fixed | expected.no_response[:, None]
    peak = (0., '', 0)
    for name, value, target in zip(MotorResult._fields, actual, expected, strict=True):
        assert value.shape == target.shape
        if target.dtype == bool:
            assert value.dtype == np.int32
            np.testing.assert_array_equal(value, target.astype(np.int32), strict=True)
            continue
        assert value.dtype == target.dtype == np.float32
        if name in ('velocity', 'omega'):
            assert value[unchanged].tobytes() == inputs[name][unchanged].tobytes()
        if name in ('impulse', 'delta', 'work'):
            np.testing.assert_array_equal(value[expected.no_response], 0)
        reference = target.astype(np.float64)
        scale = 1 + abs(reference)
        if name == 'delta':
            previous = np.where(expected.no_response, 0, inputs['impulse']).astype(np.float64)
            scale = iteration * (1 + abs(previous) + abs(expected.impulse.astype(np.float64)))
        ratio = abs(value - reference) / (TOL * scale)
        env = int(np.unravel_index(ratio.argmax(), ratio.shape)[0])
        assert ratio.max() <= 1, (name, env, value[env], target[env], ratio.max())
        peak = max(peak, (float(ratio.max()), name, env))


def checked(kernel, launch, data, reference=None, iteration=1):
    count = len(data['valid'])
    ports = SimpleNamespace(nenv=count, **data)
    batches = [launch(kernel, args) for args in kernel.batches(ports)]
    assert len(batches) == (count + 128 * kernel.G - 1) // (128 * kernel.G)
    expected = run(**(data if reference is None else reference))
    fields = []
    for tiles, target in zip(zip(*batches, strict=True), expected, strict=True):
        tail = {1: (1, 1), 2: (1, 2), 3: (2, 3)}[target.ndim]
        for tile in tiles:
            assert tile.shape == (128, kernel.G, *tail)
        fields.append(np.concatenate(tiles).reshape(-1, *target.shape[1:])[:count])
    actual = MotorResult(*fields)
    _compare(actual, expected, data if reference is None else reference, iteration)
    return actual, expected


def _shared(kernel, launch, hinge):
    field = 'omega' if hinge else 'velocity'
    states = [np.zeros((2, 3, 3), np.float32) for _ in range(2)]
    totals = [np.zeros((2, 2), np.float32) for _ in range(2)]
    data = _inputs(np.float32, hinge, 2)
    for iteration, target in enumerate((8, 8, -8, -8), 1):
        data['target_speed'][:] = [target, 1]
        for joint in range(2):
            pair = slice(joint, joint + 2)
            inputs = [dict(data, impulse=total[:, joint].copy(), **{field: state[:, pair].copy()})
                      for state, total in zip(states, totals, strict=True)]
            results = checked(kernel, launch, *inputs, iteration)
            assert results[0].delta[0] == (1, 0, -2, 0)[iteration - 1]
            for state, total, result in zip(states, totals, results, strict=True):
                state[:, pair] = getattr(result, field)
                total[:, joint] = result.impulse
    np.testing.assert_array_equal(states[0][0, :, 2], [1, 0, -1])


def exercise(kernel, launch, kind, option):
    if kind == 'mixed':
        return checked(kernel, launch, _mixed(option))
    if kind == 'shared':
        return _shared(kernel, launch, option)
    data = _inputs(np.float32, option, 7)
    field = 'omega' if option else 'velocity'
    if kind == 'geometry':
        if option:
            data['xquat'][:, 1] = [np.cos(1.75), 0, 0, np.sin(1.75)]
            data['xquat'][1::2, 1] *= -1
            data['reference'][:] = 3
            data['limits'][:] = [3, 3.25]
            data['xquat'][-1, 1] = [0, 0, 0, 1]
            data['reference'][-1] = 0
            result, _ = checked(kernel, launch, data)
            assert result.active[:-1, 1].all() and result.active[-1].sum() == 0
            assert result.coordinate[-1] == np.float32(np.pi)
        else:
            data['xpos'][:, 1, 0] = 1
            data['local_anchor'][:, :, 0] = [-1, 1]
            data['omega'][:, 0, 1] = 1
            data['target_speed'][:] = 5.5
            result, _ = checked(kernel, launch, data)
            np.testing.assert_array_equal(result.speed, 2)
            np.testing.assert_array_equal(result.response, 7)
    elif kind == 'budget':
        data['max_force'][:] = [0, .5, 1, 2, 4, 8, 16]
        data['dt'][-1] = .25
        data['target_speed'][:] = 16
        result, _ = checked(kernel, launch, data)
        np.testing.assert_array_equal(result.impulse, [0, .0625, .125, .25, .5, 1, 4])
    elif kind == 'fixed':
        for name in ('inv_mass', 'inv_inertia'):
            data[name][0, 0] = data[name][1, 1] = 0
            data[name][2] = 0
        data['valid'][3] = False
        data['impulse'][:] = .75
        data[field][:, :, 0] = -0.
        result, _ = checked(kernel, launch, data)
        np.testing.assert_array_equal(result.no_response, [0, 0, 1, 1, 0, 0, 0])
    elif kind == 'brake':
        data[field][:, 1, 2] = np.arange(-3, 4)
        data['target_speed'][:] = 0
        result, _ = checked(kernel, launch, data)
        assert (result.work <= 0).all() and result.work[-1] == -2
    else:
        side = 1 if kind == 'upper' else -1
        data['target_speed'][:] = side * 8
        data['impulse'][:] = side * .5
        data[field][:, 1, 2] = side
        if kind == 'locked':
            data['limits'][:] = 0
        else:
            data['limits'][:, int(side > 0)] = -side * np.arange(7) / 16
            data['target_speed'][1::2] *= -1
        result, _ = checked(kernel, launch, data)
        assert result.delta[0] == -side * .5 and result.work[0] == -.25
        assert result.active[:, int(side > 0)].all()
        assert result.impulse[1] == (0 if kind == 'locked' else -side)


def simulate(kernel, args):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate_batch(*args)


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.constraint.maximal.maximal_motor import kernel as maximal_motor
    from neuron_sim.runtime import conv as _conv

    result = maximal_motor.build()
    assert result.writes == MotorResult._fields
    assert 0 < result.sbuf_peak <= _conv.CAPACITY
    return result


@pytest.mark.simulator
@pytest.mark.parametrize(('kind', 'option'), CASES)
def test_motor(kernel, kind, option):
    exercise(kernel, simulate, kind, option)


@pytest.mark.simulator
def test_runtime_switch_and_tail(kernel):
    data = _mixed(129)
    before, _ = checked(kernel, simulate, data)
    data['hinge'][-1] = False
    data['target_speed'][-1] = 8
    after, _ = checked(kernel, simulate, data)
    for first, second in zip(before, after, strict=True):
        assert first[:-1].tobytes() == second[:-1].tobytes()
    assert before.impulse[-1] < 0 < after.impulse[-1]


@pytest.mark.simulator
def test_grouped():
    from neuron_sim.constraint.maximal.maximal_motor import kernel as maximal_motor

    checked(maximal_motor.build(G=2), simulate, _mixed(129))


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.constraint.maximal.maximal_motor import kernel as maximal_motor
    from neuron_sim.runtime import conv as _conv

    kernel = maximal_motor.build()
    tools = compiled_support.namespace()
    folder = tmp_path_factory.mktemp('motor')
    work = folder / 'sg00'

    def compile_once(program, args):
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['DMA'] == program.instructions['DMA']
        return outputs

    checked(kernel, compile_once, _mixed(128))
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    command = [driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
               '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}']
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(program, args):
        assert program is kernel
        for name, array in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', array)
        for path in paths:
            path.unlink()
        subprocess.run(command, cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return kernel, replay


@pytest.mark.compiled
@pytest.mark.parametrize(('kind', 'option'), CASES)
def test_compiled(compiled, kind, option):
    exercise(*compiled, kind, option)
