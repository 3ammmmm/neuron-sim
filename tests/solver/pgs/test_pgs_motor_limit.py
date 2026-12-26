"""Closed forms and independent scalar elimination for motor/stop PGS.

Run identical motor/stop frames on both simulation levels.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_motor_limit.reference import pgs_motor_limit
from neuron_sim.solver.pgs.pgs_motor_limit.reference import pgs_motor_limit as reference
from tests.support.chip_probe import resources
from tests.constraint.core.test_efc_jac import compile_program

CASES = [
    ('competition', 1, 1, (0, 0), 2),
    ('switch', 1, 1, (0,), 3),
    ('fixed', 7, 2, (1, 0), 1),
    ('mixed', 7, 3, (2, 0, 2, 1), 3),
    ('tail', 129, 2, (1, 0, 1), 2),
    ('stops', 7, 2, (), 3),
    ('zero', 7, 1, (0,), 0),
]


def _single(dtype, position, speed, targets, torques, rounds, response=1, enabled=None):
    count = len(targets)
    if enabled is None:
        enabled = [True] * (count + 2)
    return pgs_motor_limit(
        np.array([[position]], dtype), np.array([[speed]], dtype), np.array([[response]], dtype),
        np.zeros(count, int), np.array([targets], dtype), np.array([torques], dtype),
        np.array([[[-1, 1]]], dtype), np.array([enabled], bool), 0.25, rounds,
    )


def _exact(result, impulse, speed, work, dtype):
    for actual, expected in zip(result, (impulse, np.not_equal(impulse, 0), [speed], work), strict=True):
        kind = bool if actual is result.active else dtype
        np.testing.assert_array_equal(actual, np.array([expected], kind), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rounds, impulse, speed, work', [
    (0, [0, 0], 0, [0, 0]),
    (1, [2, -2], 0, [2, -2]),
    (2, [3, -2], 1, [2.5, -2]),
    (7, [3, -2], 1, [2.5, -2]),
])
def test_competing_motors(dtype, rounds, impulse, speed, work):
    result = _single(dtype, 0, 0, [2, -1], [12, 8], rounds)
    _exact(result, [*impulse, 0, 0], speed, work, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('rounds, motor, stop, work', [(1, 2, 1, 2), (2, 3, 2, 3.5), (5, 3, 2, 3.5)])
def test_stop_competes_for_budget(dtype, direction, rounds, motor, stop, work):
    result = _single(dtype, direction * 0.75, 0, [2 * direction], [12], rounds)
    stops = [stop, 0] if direction < 0 else [0, -stop]
    _exact(result, [motor * direction, *stops], direction, [work], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('position, speed, expected, impulse', [
    (-1, -2, 0, [1, 0]), (1, 2, 0, [0, -1]),
    (-1, 2, 2, [0, 0]), (1, -2, -2, [0, 0]),
    (1.25, 0, -1, [0, -0.5]), (-1.25, 2, 2, [0, 0]),
    (0, 4, 4, [0, 0]), (0, -6, -4, [1, 0]),
])
def test_unilateral(dtype, position, speed, expected, impulse):
    _exact(_single(dtype, position, speed, [], [], 3, 2), impulse, expected, [], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_release_and_switch_frames(dtype):
    first = _single(dtype, 1, 0, [2], [4], 3)
    _exact(first, [1, 0, -1], 0, [0.5], dtype)
    second = _single(dtype, 1, first.qvel.item(), [-2], [8], 3)
    _exact(second, [-2, 0, 0], -2, [2], dtype)
    position = 1 + 0.25 * second.qvel.item()
    for _ in range(3):
        moving = _single(dtype, position, -2, [-2], [8], 3)
        _exact(moving, [0, 0, 0], -2, [0], dtype)
        position += 0.25 * moving.qvel.item()
    _exact(_single(dtype, position, -2, [-2], [8], 3), [-2, 4, 0], 0, [2], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_and_fixed(dtype):
    with np.errstate(all='raise'):
        fixed = _single(dtype, 1, 3, [-4], [16], 4, 0)
        _exact(fixed, [0, 0, 0], 3, [0], dtype)
        masked = _single(dtype, 1, 3, [np.nan, 2, 5], [np.nan, 4, 0], 4, 2, [0, 1, 1, 1, 0])
        _exact(masked, [0, -0.5, 0, 0, 0], 2, [0, -1.25, 0], dtype)


def _speed(free, response, impulses, rows, exclude=None):
    return free + response * sum(impulses[index] for index in rows if index != exclude)


def _replay(qpos, qvel, inv_inertia, motor_axis, target, torque_limit, limits, enabled, dt, iterations):
    nenv, naxis = qvel.shape
    impulse = np.zeros(enabled.shape)
    velocity = qvel.astype(float)
    work = np.zeros(target.shape)
    magnitudes = np.zeros_like(work)
    thresholds = 0
    decisions = 0
    for env in range(nenv):
        step = float(dt[env])
        for axis in range(naxis):
            response = float(inv_inertia[env, axis])
            if response <= 0:
                continue
            free = float(qvel[env, axis])
            motors = np.flatnonzero(motor_axis == axis).tolist()
            low = len(motor_axis) + 2 * axis
            rows = [*motors, low, low + 1]

            state = (free, response, impulse[env], rows)
            for _ in range(iterations):
                for row in rows:
                    if not enabled[env, row]:
                        continue
                    other = _speed(*state, row)
                    decisions += 1
                    if row in motors:
                        before = _speed(*state)
                        cap = float(torque_limit[env, row]) * step
                        required = (float(target[env, row]) - other) / response
                        thresholds += abs(required) < 16 * np.finfo(np.float32).eps
                        impulse[env, row] = min(cap, max(-cap, required))
                        energy = (_speed(*state) ** 2 - before ** 2) / (2 * response)
                        work[env, row] += energy
                        magnitudes[env, row] += abs(energy)
                    else:
                        end = float(qpos[env, axis]) + step * other
                        gap = float(limits[env, axis, row - low]) - end
                        thresholds += abs(gap / (step * response)) < 16 * np.finfo(np.float32).eps
                        correction = max(0, gap) if row == low else min(0, gap)
                        impulse[env, row] = correction / (step * response)
            velocity[env, axis] = _speed(*state)
    if qvel.dtype == np.float32:
        assert 100 * thresholds <= decisions
    return impulse, velocity, work, magnitudes


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('rounds', [0, 1, 2, 3, 5])
def test_scalar_replay(dtype, nenv, rounds):
    rng = np.random.default_rng(9307)
    axes = np.array([2, 0, 2, 1, 0])

    def sample(width):
        values = rng.uniform(-1, 1, (nenv, width))
        if dtype == np.float64:
            values = np.round(values * 32) / 32
        return values.astype(dtype)

    qpos, qvel = sample(3), 3 * sample(3)
    response = rng.choice([0, 0.5, 1, 2], (nenv, 3)).astype(dtype)
    target, torque = 4 * sample(5), 8 * abs(sample(5))
    limits = np.stack((-abs(sample(3)), abs(sample(3))), axis=-1)
    enabled = rng.random((nenv, 11)) > 0.2
    enabled[::7] = False
    enabled[-1] = True
    response[-1] = [2, 1, 0.5]
    dt = rng.choice([0.125, 0.25, 0.5], nenv).astype(dtype)
    args = (qpos, qvel, response, axes, target, torque, limits, enabled, dt)
    for array in args:
        array.flags.writeable = False
    expected, speed, work, terms = _replay(*args, rounds)
    result = pgs_motor_limit(*args, rounds)
    np.testing.assert_array_equal(result.active, expected != 0, strict=True)
    fixed = response == 0
    blocked = ~enabled | np.concatenate((fixed[:, axes], np.repeat(fixed, 2, axis=1)), axis=1)
    np.testing.assert_array_equal(result.impulse[blocked], 0)
    np.testing.assert_array_equal(result.work[blocked[:, :5]], 0)
    np.testing.assert_array_equal(result.qvel[fixed], qvel[fixed])
    for name, actual, want in [('impulse', result.impulse, expected), ('qvel', result.qvel, speed),
                                    ('work', result.work, work)]:
        assert actual.dtype == dtype and actual.shape == want.shape
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, want)
        else:
            scale = max(1, rounds) * (terms + 1) if name == 'work' else abs(want) + 1
            ratio = abs(actual.astype(float) - want) / (16 * np.finfo(np.float32).eps * scale)
            assert ratio.max() <= 1


def _frame(case, nenv, naxis, axes):
    rng = np.random.default_rng(193)
    motors = len(axes)

    def sample(width, low, high):
        return rng.uniform(low, high, (nenv, width)).astype(np.float32)

    data = SimpleNamespace(
        nenv=nenv, qpos=sample(naxis, -1.2, 1.2), qvel=sample(naxis, -2, 2),
        inv_inertia=sample(naxis, .6, 2), target=sample(motors, -3, 3), torque_limit=sample(motors, 1, 9),
        limits=np.stack((sample(naxis, -1, -.5), sample(naxis, .5, 1)), axis=-1),
        enabled=rng.random((nenv, motors + 2 * naxis)) > .2, dt=sample(1, .15, .4).ravel(),
    )
    if case in ('competition', 'switch'):
        data.qpos[:], data.qvel[:], data.inv_inertia[:] = int(case == 'switch'), 0, 1
        data.limits[:], data.enabled[:], data.dt[:] = [-1, 1], True, .25
        data.target[:], data.torque_limit[:] = ([2, -1], [12, 8]) if motors == 2 else ([2], [8])
    if case == 'fixed':
        data.inv_inertia[::2, 1] = 0
        data.enabled[1, 1] = False
        data.target[1, 1] = data.torque_limit[1, 1] = np.nan
        data.torque_limit[3, 0] = 0
    if case == 'tail':
        data.enabled[-1] = True
        data.target[-1, 0] = 5
    return data


def _check(data, axes, rounds, actual):
    args = (data.qpos, data.qvel, data.inv_inertia, axes, data.target, data.torque_limit,
            data.limits, data.enabled, data.dt)
    expected = reference(*args, rounds)
    motors = len(axes)
    indices = axes + tuple(axis for axis in range(data.qvel.shape[1]) for _ in range(2))
    response = data.inv_inertia[:, indices]
    live = data.enabled & (response > 0)
    goals = np.concatenate((data.target, ((data.limits - data.qpos[..., None]) /
                            data.dt[:, None, None]).reshape(data.nenv, -1)), axis=1)
    bound = 16 * np.finfo(np.float32).eps
    terms = np.zeros_like(data.target, np.float64)
    previous = reference(*args, 0)
    thresholds = 0
    for step in range(1, rounds + 1):
        current = expected if step == rounds else reference(*args, step)
        speed = previous.qvel.copy()
        for row, axis in enumerate(indices):
            diagonal = np.where(live[:, row], response[:, row], 1)
            trial = previous.impulse[:, row] + (goals[:, row] - speed[:, axis]) / diagonal
            thresholds += np.count_nonzero(live[:, row] & (abs(trial) < bound))
            delta = current.impulse[:, row] - previous.impulse[:, row]
            updated = speed[:, axis] + diagonal * delta
            if row < motors:
                terms[:, row] += abs(delta * (speed[:, axis] + updated) * .5)
            speed[:, axis] = updated
        previous = current
    decisions = rounds * np.count_nonzero(live)
    assert 100 * thresholds <= decisions
    impulse, active, velocity, work = actual
    np.testing.assert_array_equal(active, expected.active.astype(np.int32), strict=True)
    np.testing.assert_array_equal(active, impulse != 0)
    for got, want, mask in ((impulse, expected.impulse, ~live), (work, expected.work, ~live[:, :motors]),
                            (velocity, expected.qvel, data.inv_inertia == 0)):
        np.testing.assert_array_equal(got[mask].view(np.uint32), want[mask].view(np.uint32))
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        if name == 'active':
            continue
        scale = max(rounds, 1) * (terms + 1) if name == 'work' else abs(want.astype(np.float64)) + 1
        ratio = (abs(got.astype(np.float64) - want) / (bound * scale)).max(initial=0.)
        assert ratio <= 1, name


def _compiled(kernel, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    work = folder / 'sg00'
    if not work.exists():
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            outputs, seconds, counts = compile_program(kernel, args, folder)
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['DMA'] <= kernel.instructions['DMA']
        return outputs

    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    for index, array in enumerate(args):
        np.save(work / f'arg{index}.npy', array)
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.output_names))]
    for path in paths:
        path.unlink()
    subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                    '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                   cwd=work, check=True)
    return tuple(np.load(path) for path in paths)


def _run(kernel, data, folder):
    from tests.support import kernel_contract_checks as _testing

    batches = []
    for args in kernel.batches(data):
        if folder is None:
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            outputs = _compiled(kernel, args, folder)
        widths = (data.enabled.shape[1], data.enabled.shape[1], data.qvel.shape[1], data.target.shape[1])
        assert len(outputs) == len(kernel.output_names)
        for slot, output in enumerate(outputs):
            assert output.shape == (128, kernel.G, 1, widths[slot])
            assert output.dtype == (np.int32 if slot == 1 else np.float32)
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    result = tuple(np.concatenate(parts)[:data.nenv, 0, 0] for parts in zip(*batches, strict=True))
    return result if data.target.shape[1] else (*result, np.empty_like(data.target))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,naxis,axes,rounds', CASES)
def test_frames(tmp_path, level, case, nenv, naxis, axes, rounds):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_motor_limit import kernel as pgs_motor_limit

    kernel = pgs_motor_limit.build(naxis=naxis, motor_axis=axes, iterations=rounds)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    data = _frame(case, nenv, naxis, axes)

    def run():
        actual = _run(kernel, data, tmp_path if level == 'trn2' else None)
        _check(data, axes, rounds, actual)
        return actual

    first = run()
    if case == 'competition':
        np.testing.assert_array_equal(first[3][0], [2.5, -2])
    if case == 'switch':
        np.testing.assert_array_equal(first[1][0], [1, 0, 1])
        data.target[:] = -2
        released = run()
        np.testing.assert_array_equal(released[1][0], [1, 0, 0])
        assert released[2].item() == -2
        data.qpos[:] = -1
        switched = run()
        np.testing.assert_array_equal(switched[1][0], [1, 1, 0])
        data.enabled[:, 1] = False
        data.dt[:] = .125
        unblocked = run()
        np.testing.assert_array_equal(unblocked[0][0], [-1, 0, 0])
        assert unblocked[2].item() == -1
    if case == 'tail':
        data.target[-1, 0] = -5
        changed = run()
        for before, after in zip(first, changed, strict=True):
            np.testing.assert_array_equal(before[:-1], after[:-1])
        assert first[0][-1, 0] > 0 > changed[0][-1, 0]
