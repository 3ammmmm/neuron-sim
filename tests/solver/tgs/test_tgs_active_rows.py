"""Analytic transitions and a scalar remove-and-resolve spatial replay.

Two independent execution levels for the complete active-row history.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_active_rows.reference import tgs_active_rows
from neuron_sim.solver.tgs.tgs_active_rows.reference import tgs_active_rows as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _scene(dtype, count=1, slots=1, steps=1, scans=3):
    bodies = (count, 3)
    rows = (count, slots)
    quat = np.zeros((*bodies, 4), dtype)
    quat[..., 0] = 1
    mass = np.ones(bodies, dtype)
    mass[:, 0] = 0
    return dict(xpos=np.zeros((*bodies, 3), dtype), xquat=quat, linear=np.zeros((*bodies, 3), dtype),
                angular=np.zeros((*bodies, 3), dtype), inv_mass=mass,
                inv_inertia=mass[..., None, None] * np.eye(3, dtype=dtype),
                body=np.tile(np.array([[0, 1], [2, 1], [2, 0]])[:slots], (count, 1, 1)),
                normal=np.tile(np.array([1, 0, 0], dtype), (*rows, 1)), anchor=np.zeros((*rows, 2, 3), dtype),
                gap0=np.zeros(rows, dtype), valid=np.ones(rows, bool), old_impulse=np.zeros(rows, dtype),
                timestep=steps * 0.5, substeps=steps, iterations=scans)


def _matrix(quat):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, quat)
    return result.reshape(3, 3)


def _replay(data, env):
    steps = data['substeps']
    duration = data['timestep'] / steps
    pos, quat, linear, angular, mass, inertia, normal, anchor, gap0, old = (
        data[key][env].astype(float) for key in ('xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia',
                                                'normal', 'anchor', 'gap0', 'old_impulse')
    )
    velocity = np.column_stack((linear, angular)).ravel()
    weight = np.zeros((velocity.size, velocity.size))
    for index, value in enumerate(mass):
        start = 6 * index
        weight[start:start+3, start:start+3] = np.eye(3) * value
        weight[start+3:start+6, start+3:start+6] = inertia[index]
    gap, predicted, impulse, delta = np.zeros((4, len(old), steps))
    active = np.zeros_like(gap, bool)
    initial = {}
    state = []
    for step in range(steps):
        for key, offset in [('delta_linear', 0), ('delta_angular', 3)]:
            if key in data:
                velocity.reshape(-1, 6)[:, offset:offset+3] += data[key][env, :, step]
        operators = {}
        for slot in np.flatnonzero(data['valid'][env]):
            jac = np.zeros_like(velocity)
            distance = 0.
            for side, index in enumerate(data['body'][env, slot]):
                lever = _matrix(quat[index]) @ anchor[slot, side]
                direction = (2 * side - 1) * normal[slot]
                distance += direction @ (pos[index] + lever)
                start = 6 * index
                jac[start:start+3] = direction
                jac[start+3:start+6] = np.cross(lever, direction)
            gap[slot, step] = gap0[slot] + (distance - initial.setdefault(slot, distance))
            update = weight @ jac
            response = jac @ update
            operators[slot] = jac, update, response
            if step == 0 and response > 0:
                impulse[slot, step] = old[slot]
        delta[:, step] = -impulse[:, step]
        for _ in range(data['iterations']):
            for slot, (jac, update, response) in operators.items():
                velocity -= update * impulse[slot, step]
                speed = jac @ velocity
                target = -gap[slot, step] / duration
                predicted[slot, step] = duration * (speed - target)
                active[slot, step] = response > 0 and speed <= target
                total = max(0., (target - speed) / response) if response > 0 else 0.
                velocity += update * total
                impulse[slot, step] = total
        delta[:, step] += impulse[:, step]
        linear, angular = np.split(velocity.reshape(-1, 6), 2, axis=1)
        pos += duration * linear
        for index, spin in enumerate(angular):
            mujoco.mju_quatIntegrate(quat[index], _matrix(quat[index]).T @ spin, duration)
        state.append((pos.copy(), quat.copy(), linear.copy(), angular.copy()))
    return gap, predicted, active, impulse, delta, *(np.stack(values, axis=1) for values in zip(*state, strict=True))


def _reference_check(data):
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = tgs_active_rows(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
    dtype = data['xpos'].dtype
    expected = [_replay(data, env) for env in range(len(data['body']))]
    peak = (0., '')
    for name, actual, values in zip(result._fields, result, zip(*expected, strict=True), strict=True):
        reference = np.stack(values)
        assert actual.shape == reference.shape
        if name == 'active':
            assert actual.dtype == np.bool_
            np.testing.assert_array_equal(actual, reference)
            continue
        assert actual.dtype == dtype
        if name == 'predicted_gap' and dtype == np.float32:
            live = reference[data['valid']]
            near = np.count_nonzero(np.abs(live) < 16 * np.finfo(dtype).eps)
            assert near <= live.size * 0.01
        ratio = np.abs(actual - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, (float(ratio.max(initial=0)), name))
    fixed = data['inv_mass'] == 0
    for name in ('xpos', 'xquat', 'linear', 'angular'):
        actual = getattr(result, name)[fixed]
        np.testing.assert_array_equal(actual, np.broadcast_to(data[name][fixed, None], actual.shape))
    for field in result[:5]:
        np.testing.assert_array_equal(field[~data['valid']], 0)
    return result


@pytest.mark.parametrize('gap,speed,expected', [(1, -1, 0), (0.25, -2, 1.5), (-0.5, 0.25, 0.75),
                                               (-0.25, 1, 0), (0, -1, 1), (0, 2, 0)])
def test_prediction(dtype, gap, speed, expected):
    data = _scene(dtype)
    data['gap0'][:] = gap
    data['linear'][0, 1, 0] = speed
    result = _reference_check(data)
    np.testing.assert_array_equal(result.predicted_gap, gap + speed / 2)
    np.testing.assert_array_equal(result.active, expected > 0)
    np.testing.assert_array_equal(result.impulse, expected)
    np.testing.assert_array_equal(result.linear[0, 1, 0], [speed + expected, 0, 0])


def test_exact_touch():
    data = _scene(np.float64)
    data['gap0'][:] = 0.5
    data['linear'][0, 1, 0] = -1
    result = _reference_check(data)
    np.testing.assert_array_equal(result.active, True)
    np.testing.assert_array_equal(result.impulse, 0)


@pytest.mark.parametrize('scans', [1, 4])
def test_reentry(dtype, scans):
    data = _scene(dtype, steps=6, scans=scans)
    data['gap0'][:] = 0.75
    data['linear'][0, 1, 0] = -1
    data['delta_linear'] = np.zeros((1, 3, 6, 3), dtype)
    data['delta_linear'][0, 1, :, 0] = [0, 0, -1, 1, -3, -1]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.gap[0, 0], [0.75, 0.25, 0, 0, 0.5, 0])
    np.testing.assert_array_equal(result.active[0, 0], [False, True, True, False, True, True])
    np.testing.assert_array_equal(result.impulse[0, 0], [0, 0.5, 1.5, 0, 1, 2])
    np.testing.assert_array_equal(result.linear[0, 1, :, 0], [-1, -0.5, 0, 1, -1, 0])


@pytest.mark.parametrize('speed,total', [(1, 0), (-2, 0.5), (-6, 1.5)])
def test_reference_old_eccentric(dtype, speed, total):
    data = _scene(dtype)
    data['body'][0, 0] = [1, 2]
    data['anchor'][0, 0, :, 1] = [1, -1]
    data['old_impulse'][:] = 1
    data['linear'][0, 1:, 0] = [-1, speed + 1]
    data['angular'][0, 1:, 2] = 1
    result = _reference_check(data)
    np.testing.assert_array_equal(result.impulse, total)
    np.testing.assert_array_equal(result.delta_impulse, total - 1)
    np.testing.assert_array_equal(result.linear[0, 1:, 0, 0], [-total, speed + total])
    np.testing.assert_array_equal(result.angular[0, 1:, 0, 2], total)


@pytest.mark.parametrize('scans,totals', [(1, [1, 1.5]), (2, [0, 2]), (5, [0, 2])])
def test_reference_shared_release(dtype, scans, totals):
    data = _scene(dtype, slots=2, scans=scans)
    data['linear'][0, 1:, 0] = [-1, 3]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.impulse[0, :, 0], totals)
    np.testing.assert_array_equal(result.active[0, :, 0], [scans == 1, True])
    np.testing.assert_array_equal(result.linear[0, 1:, 0, 0], [-1 + sum(totals), 3 - totals[1]])


def test_same_sweep_activation(dtype):
    data = _scene(dtype, slots=2, scans=1)
    data['body'][0, 1] = [1, 2]
    data['linear'][0, 1:, 0] = [-2, -1]
    result = _reference_check(data)
    np.testing.assert_array_equal(result.predicted_gap[0, :, 0], [-1, -0.5])
    np.testing.assert_array_equal(result.impulse[0, :, 0], [2, 0.5])
    np.testing.assert_array_equal(result.linear[0, 1:, 0, 0], -0.5)


def test_reference_rotating_anchor(dtype):
    data = _scene(dtype, steps=2)
    data['anchor'][0, 0, 1, 1] = 1
    data['gap0'][:] = 0.25
    data['angular'][0, 1, 2] = 1.5
    data['delta_angular'] = np.zeros((1, 3, 2, 3), dtype)
    data['delta_angular'][0, 1, 1, 2] = -2
    result = _reference_check(data)
    np.testing.assert_array_equal(result.active[0, 0], [True, False])
    np.testing.assert_array_equal(result.impulse[0, 0], [0.5, 0])
    np.testing.assert_array_equal(result.angular[0, 1, :, 2], [1, -1])


@pytest.mark.parametrize('slots', [0, 3])
def test_reference_no_response(dtype, slots):
    data = _scene(dtype, slots=slots, steps=3)
    data['inv_mass'].fill(0)
    data['inv_inertia'].fill(0)
    data['gap0'].fill(-1)
    data['old_impulse'].fill(1)
    result = _reference_check(data)
    for field in result[2:5]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('count,scans', [(7, 1), (129, 4)])
def test_mixed(dtype, count, scans):
    data = _scene(dtype, count, 3, 4, scans)
    rng = np.random.default_rng(680)
    for key in ('xpos', 'linear', 'angular', 'anchor', 'gap0'):
        values = data[key]
        values[:] = rng.uniform(-0.25, 0.25, values.shape)
    for key in ('linear', 'angular', 'delta_linear', 'delta_angular'):
        if key not in data:
            data[key] = rng.uniform(-0.125, 0.125, (count, 3, 4, 3)).astype(dtype)
        data[key][:, 0] = 0
    for key in ('normal', 'xquat'):
        values = rng.normal(size=data[key].shape)
        data[key][:] = values / np.linalg.norm(values, axis=-1, keepdims=True)
    data['inv_mass'][:, 1:] = [0.75, 1.5]
    data['inv_inertia'][:, 1:] = [[1, 0.125, 0], [0.125, 0.5, 0], [0, 0, 0.75]]
    data['old_impulse'][:] = rng.uniform(0, 0.125, (count, 3))
    data['valid'][::3, 1] = False
    data['valid'][1::5] = False
    invalid = ~data['valid']
    data['body'][invalid] = [-1, 500]
    for key in ('anchor', 'normal', 'gap0', 'old_impulse'):
        data[key][invalid] = np.nan
    result = _reference_check(data)
    assert np.any(result.active) and np.any(~result.active[data['valid']])


def _inputs(count=1, slots=1, steps=1, scans=1):
    data = _scene(np.float32, count, slots, steps, scans)
    for name in ('delta_linear', 'delta_angular'):
        data[name] = np.zeros((count, 3, steps, 3), np.float32)
    return data


def _kernel_check(data, actual):
    expected = reference(**data)
    bound = 16 * np.finfo(np.float32).eps
    valid = data['valid']
    fixed = (data['inv_mass'] == 0) & (data['inv_inertia'] == 0).all(axis=(-2, -1))
    near = np.abs(expected.predicted_gap[valid]) < bound
    assert near.sum() <= .01 * near.size
    peak = (0., '')
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if name == 'active':
            np.testing.assert_array_equal(value, target)
            continue
        assert np.isfinite(value).all()
        if name in ('xpos', 'xquat', 'linear', 'angular'):
            np.testing.assert_array_equal(value[fixed].view(np.uint32), target[fixed].view(np.uint32))
        else:
            np.testing.assert_array_equal(value[~valid], 0)
        ratio = np.abs(value.astype(float) - target) / (bound * (1 + np.abs(target.astype(float))))
        peak = max(peak, (float(ratio.max(initial=0)), name))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_active_rows import kernel as tgs_active_rows
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    kernels = {}
    launches = count()

    def execute(data):
        nenv, slots = data['valid'].shape
        steps = data['substeps']
        key = (data['xpos'].shape[1], slots, data['timestep'], steps, data['iterations'])
        if key not in kernels:
            kernels[key] = tgs_active_rows.build(*key)
        kernel = kernels[key]
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for args in kernel.batches(SimpleNamespace(nenv=nenv, **data)):
            if request.param == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                from tests.support import compiled

                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                size = Path(neff).stat().st_size
                assert size > 0
            assert outputs[2].dtype == np.int32 and np.isin(outputs[2], [0, 1]).all()
            batches.append(outputs)
        assert len(batches) == (nenv + 127) // 128
        result = tgs_active_rows.unpack(batches, nenv, steps)
        _kernel_check(data, result)
        return result

    return execute


@pytest.mark.simulator
def test_nki_array_entry():
    from neuron_sim.solver.tgs.tgs_active_rows import kernel as tgs_active_rows
    from tests.support import kernel_contract_checks as _testing

    for slots in (0, 1):
        data = _scene(np.float32, count=7, slots=slots, steps=2, scans=1)
        del data['old_impulse']
        data['linear'][:, 1, 0] = -1
        data['angular'][:, 1, 2] = .5
        data['gap0'][:] = .75
        with _testing.simulator_only():
            result = tgs_active_rows.tgs_active_rows(**data)
        _kernel_check(data, result)


def test_touch_boundary(run):
    data = _inputs(count=128)
    data['gap0'][:, 0] = .5
    data['linear'][:, 1, 0] = np.linspace(-2, 0, 128, dtype=np.float32)
    data['linear'][64, 1, 0] = -1
    result = run(data)
    assert result.active[64, 0, 0] and result.impulse[64, 0, 0] == 0


def test_late_entry(run):
    data = _inputs(steps=2)
    data['gap0'][:] = .75
    data['linear'][0, 1, 0] = -1
    result = run(data)
    np.testing.assert_array_equal(result.active[0, 0], [False, True])
    np.testing.assert_array_equal(result.predicted_gap[0, 0], [.25, -.25])


def test_release_reentry(run):
    data = _inputs(steps=3)
    data['delta_linear'][0, 1, :, 0] = [-1, 1, -3]
    result = run(data)
    np.testing.assert_array_equal(result.active[0, 0], [True, False, True])
    assert result.impulse[0, 0, 1] == 0


def test_kernel_old_eccentric(run):
    data = _inputs()
    data['body'][0, 0] = [1, 2]
    data['anchor'][0, 0, :, 1] = [1, -1]
    data['linear'][0, 1:, 0] = [-1, 2]
    data['angular'][0, 1:, 2] = 1
    data['old_impulse'][:] = 1
    result = run(data)
    np.testing.assert_array_equal(result.delta_impulse, -1)
    np.testing.assert_array_equal(result.angular, 0)
    np.testing.assert_array_equal(result.linear[0, 1:, 0, 0], [0, 1])


def test_kernel_shared_release(run):
    data = _inputs(slots=2, scans=2)
    data['linear'][0, 1:, 0] = [-1, 3]
    result = run(data)
    np.testing.assert_array_equal(result.active[0, :, 0], [False, True])
    assert result.impulse[0, 0, 0] == 0


def test_same_sweep_entry(run):
    data = _inputs(slots=2)
    data['body'][0, 1] = [1, 2]
    data['linear'][0, 1:, 0] = [-2, -1]
    np.testing.assert_array_equal(run(data).active, True)


def test_kernel_rotating_anchor(run):
    data = _inputs(steps=2)
    data['anchor'][0, 0, 1, 1] = 1
    data['angular'][0, 1, 2] = 1.5
    data['gap0'][:] = .25
    data['delta_angular'][0, 1, 1, 2] = -2
    result = run(data)
    np.testing.assert_array_equal(result.active[0, 0], [True, False])
    assert result.gap[0, 0, 1] != .25


def test_kernel_no_response(run):
    data = _inputs(count=7, steps=2)
    data['inv_mass'].fill(0)
    data['inv_inertia'].fill(0)
    data['old_impulse'].fill(2)
    data['gap0'].fill(-1)
    result = run(data)
    for field in result[2:5]:
        np.testing.assert_array_equal(field, 0)


def test_reuse_frame(run):
    data = _inputs(count=7, steps=2)
    data['gap0'][:] = -.5
    data['delta_linear'][:, 1, 1, 0] = -2
    first = run(data)
    np.testing.assert_array_equal(first.active, True)
    data['body'][:] = [2, 1]
    data['valid'][::2] = False
    data['gap0'][:] = 3
    data['delta_linear'].fill(0)
    for name in ('xpos', 'xquat', 'linear', 'angular'):
        data[name] = getattr(first, name)[:, :, -1].copy()
    second = run(data)
    np.testing.assert_array_equal(second.active, False)
    np.testing.assert_array_equal(second.impulse, 0)


def test_mixed_tail(run):
    data = _inputs(count=129, slots=2, steps=3, scans=2)
    rng = np.random.default_rng(168)
    for name in ('xpos', 'linear', 'angular', 'anchor', 'gap0', 'delta_linear', 'delta_angular'):
        data[name][:] = rng.uniform(-.25, .25, data[name].shape)
    for name in ('linear', 'angular', 'delta_linear', 'delta_angular'):
        data[name][:, 0] = 0
    for name in ('normal', 'xquat'):
        vectors = rng.normal(size=data[name].shape)
        data[name][:] = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    data['inv_mass'][:, 1:] = [.75, 1.5]
    data['inv_inertia'][:, 1:] = [[1, .125, 0], [.125, .5, 0], [0, 0, .75]]
    data['body'][::2] = [[1, 2], [0, 2]]
    data['old_impulse'][:] = rng.uniform(0, .125, (129, 2))
    data['valid'][::3, 1] = False
    data['valid'][1::5] = False
    invalid = ~data['valid']
    data['body'][invalid] = [-1, 500]
    for name in ('anchor', 'normal', 'gap0', 'old_impulse'):
        data[name][invalid] = np.nan
    result = run(data)
    assert result.active.any() and (~result.active[data['valid']]).any()
    assert not np.array_equal(result.xpos[0], result.xpos[-1])
