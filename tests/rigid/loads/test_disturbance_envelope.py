"""Closed-form impulses and independent integration of world wrenches, then real NKI feedback compared with the independent float32 integrator, then trn2 lowering, compiler-side execution and physical allocation checks.
"""

from itertools import count
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.loads.disturbance_envelope.reference import disturbance_envelope
from neuron_sim.rigid.loads.disturbance_envelope.reference import disturbance_envelope as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1, count=1):
    shape = (nenv, count)
    quat = np.zeros((nenv, 4, 4), dtype)
    quat[..., 0] = 1

    def vectors(vector):
        return np.broadcast_to(np.array(vector, dtype), (*shape, 3)).copy()

    return dict(time=np.zeros(nenv, dtype), dt=1, start=np.full(shape, .125, dtype),
                stop=np.full(shape, .625, dtype), body_id=np.ones(shape, int),
                local_pos=vectors([0, 0, 0]), local_end=vectors([3, 0, 0]),
                force=vectors([0, 2, 0]), torque=vectors([1, 0, 0]), xquat=quat,
                xpos=np.zeros((nenv, 4, 3), dtype), xipos=np.zeros((nenv, 4, 3), dtype),
                xfrc_applied=np.zeros((nenv, 4, 6), dtype))


def _check(actual, expected, dtype):
    assert actual.shape == np.shape(expected) and actual.dtype == dtype
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1), ratio.max()


@pytest.mark.parametrize(('gains', 'impulse'), [
    (None, [0, 1, 0, .5, 0, 1.5]),
    ([0, 1], [0, .5, 0, .25, 0, 1]),
    ([1, 0], [0, .5, 0, .25, 0, .5]),
    ([-1, 1], [0, 0, 0, 0, 0, .5]),
    ([0, 0], [0, 0, 0, 0, 0, 0]),
])
def test_short_pulse(dtype, gains, impulse):
    case = _case(dtype)
    if gains is not None:
        case.update(knots=np.array([[[0, 1]]], dtype), values=np.array([[gains]], dtype))
    total, mask, state = disturbance_envelope(**case)
    np.testing.assert_array_equal(mask, [[True]])
    _check(total[0, 1], impulse, dtype)
    np.testing.assert_array_equal(total, state.disturbance, strict=True)


def _reference(case):
    """Simpson's identity is exact for each quadratic wrench component."""
    active = np.zeros_like(case['body_id'], bool)
    result = np.zeros_like(case['xfrc_applied'], float)
    matrix = np.empty(9)
    for row, slot in np.ndindex(active.shape):
        index = row, slot
        body = case['body_id'][index]
        start, stop = float(case['start'][index]), float(case['stop'][index])
        time = float(case['time'][row])
        low, high = max(start, time), min(stop, time + case['dt'])
        if not 0 < body < result.shape[1] or high <= low:
            continue
        active[index] = True
        target = row, body
        mujoco.mju_quat2Mat(matrix, case['xquat'][target].astype(float))
        knots, values = [0, 1], [1, 1]
        if 'knots' in case:
            knots, values = case['knots'][index].astype(float), case['values'][index].astype(float)
        times = start + np.asarray(knots) * (stop - start)
        cuts = [low, *times[(times > low) & (times < high)], high]
        for begin, end in zip(cuts[:-1], cuts[1:], strict=True):
            for sample, weight in ((begin, 1), ((begin + end) / 2, 4), (end, 1)):
                phase = (sample - start) / (stop - start)
                point = (1 - phase) * case['local_pos'][index].astype(float) + phase * case['local_end'][index]
                dx, dy, dz = matrix.reshape(3, 3) @ point + case['xpos'][target] - case['xipos'][target]
                fx, fy, fz = case['force'][index].astype(float)
                moment = np.array([dy * fz - dz * fy, dz * fx - dx * fz, dx * fy - dy * fx])
                wrench = np.r_[fx, fy, fz, moment + case['torque'][index]]
                result[target] += wrench * np.interp(sample, times, values) * weight * (end - begin) / 6
    return active, result / case['dt']


def _frame(case, user, history=None, reset_ids=()):
    mask, expected = _reference(case)
    total, active, state = disturbance_envelope(**case, history=history, reset_ids=reset_ids)
    np.testing.assert_array_equal(active, mask, strict=True)
    np.testing.assert_array_equal(state.user, user, strict=True)
    _check(state.disturbance, expected, user.dtype)
    _check(total, user + expected, user.dtype)
    case['xfrc_applied'] = total
    return state


@pytest.mark.parametrize('dt', [.25, .5, 1])
def test_triangle_across_steps(dtype, dt):
    case = _case(dtype)
    case.update(dt=dt, knots=np.array([[[0, .25, 1]]], dtype), values=np.array([[[0, 2, 0]]], dtype))
    user = case['xfrc_applied'].copy()
    impulse = np.zeros(6, dtype)
    state = None
    for time in np.arange(0, 1 + dt, dt):
        case['time'][:] = time
        state = _frame(case, user, state)
        impulse += dt * state.disturbance[0, 1]
    _check(impulse, [0, 1, 0, .5, 0, 1.25], dtype)
    np.testing.assert_array_equal(case['xfrc_applied'], user, strict=True)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_overlap_rotation_and_reset(dtype, nenv):
    case = _case(dtype, nenv, 5)
    rng = np.random.default_rng(530)
    for name in ('xpos', 'xipos', 'xquat', 'local_pos', 'local_end', 'force', 'torque', 'xfrc_applied'):
        case[name][:] = rng.uniform(-1, 1, case[name].shape)
    case['xquat'] /= np.linalg.norm(case['xquat'], axis=-1, keepdims=True)
    case['body_id'][:] = [1, 2, 1, 3, 1]
    case['start'][:] = [-.125, .25, .375, 1.125, -.25]
    case['stop'][:] = [1.5, 1.875, .75, 2.25, 1.75]
    case['time'][:] = np.arange(nenv) % 3 / 32
    case['knots'] = np.tile(np.array([0, .125, .625, 1], dtype), (nenv, 5, 1))
    case['values'] = rng.uniform(-1, 1, case['knots'].shape).astype(dtype)
    user = case['xfrc_applied'].copy()
    snapshot = {name: field.copy() for name, field in case.items() if name != 'dt'}
    total, _, _ = disturbance_envelope(**case)
    for name, field in snapshot.items():
        np.testing.assert_array_equal(case[name], field, strict=True)
    state = _frame(case, user)
    np.testing.assert_array_equal(case['xfrc_applied'], total, strict=True)
    case['time'] += 1
    case['xquat'][:] = [.5, -.5, .5, .5]
    ids = np.arange(0, nenv, 64)
    case['time'][ids] = 0
    case['body_id'][ids] = [2, 0, 0, 0, 0]
    case['xfrc_applied'][ids] = user[ids] = 3
    state = _frame(case, user, state, ids)
    case['time'][:] = 4
    _frame(case, user, state)
    np.testing.assert_array_equal(case['xfrc_applied'], user, strict=True)


@pytest.mark.parametrize('linear', [False, True])
def test_reference_small_step_at_large_time(dtype, linear):
    case = _case(dtype)
    case['time'][:] = 1024
    case['start'][:] = 1023
    case['stop'][:] = 1025
    case['dt'] = 2**-15
    if linear:
        case.update(knots=np.array([[[0, .25, 1]]], dtype), values=np.array([[[0, .5, 2]]], dtype))
    _frame(case, case['xfrc_applied'].copy())


def test_cancel_and_edit(dtype):
    case = _case(dtype)
    case['force'][0, 0, 1] = 2**40
    case['xfrc_applied'][:] = .125
    user = case['xfrc_applied'].copy()
    state = _frame(case, user)
    case['xfrc_applied'][0, 1, 3] += 2
    user[0, 1, 3] += 2
    case['body_id'][:] = 0
    case['force'][:] = np.nan
    _frame(case, user, state)
    np.testing.assert_array_equal(case['xfrc_applied'], user, strict=True)


def test_inactive_slots(dtype):
    case = _case(dtype, 7, 6)
    case['body_id'][:] = [-1, 0, 4, 1, 1, 1]
    case['stop'][:, 3:] = [.125, -.25, 2]
    case['start'][:, 5] = 1.25
    case['local_end'][:] = np.nan
    case['force'][:] = np.nan
    _frame(case, case['xfrc_applied'].copy())


def test_empty_schedule(dtype):
    case = _case(dtype, 7, 0)
    _frame(case, case['xfrc_applied'].copy())


def test_invalid_inputs(dtype):
    case = _case(dtype)
    for dt in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            disturbance_envelope(**(case | {'dt': dt}))
    with pytest.raises(IndexError):
        disturbance_envelope(**case, reset_ids=[1])
    with pytest.raises(ValueError):
        disturbance_envelope(**case, knots=np.array([[[0, .5, .5, 1]]], dtype), values=np.ones((1, 1, 4), dtype))


def close(name, actual, expected):
    assert actual.dtype == np.float32 and actual.shape == expected.shape
    error = abs(actual.astype(float) - expected)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(expected.astype(float))))
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio.max() <= 1, (name, worst, actual[worst], expected[worst])


def check(result, case, history=None, reset_ids=()):
    total, active, state = reference(**case, history=history, reset_ids=reset_ids)
    expired = case['stop'] - case['time'][:, None] <= np.float32(case['dt'])
    np.testing.assert_array_equal(result.active, active, strict=True)
    np.testing.assert_array_equal(result.expired, expired, strict=True)
    close('total', result.xfrc_applied, total)
    close('user', result.user, state.user)
    close('disturbance', result.disturbance, state.disturbance)
    np.testing.assert_array_equal(result.disturbance[:, 0], 0.)
    np.testing.assert_array_equal(result.user[reset_ids, ...], case['xfrc_applied'][reset_ids, ...])
    return total, state


def simulate(kernel, data):
    return kernel.simulate(data)


def schedule(nenv, linear, seed=153):
    case = _case(np.float32, nenv, 5)
    rng = np.random.default_rng(seed)
    for name in ('xpos', 'xipos', 'xquat', 'local_pos', 'local_end', 'force', 'torque', 'xfrc_applied'):
        case[name][:] = rng.uniform(-1, 1, case[name].shape)
    case['xquat'] /= np.linalg.norm(case['xquat'], axis=-1, keepdims=True)
    case['time'][:] = np.arange(nenv) % 7 / 64
    case['dt'] = .65
    case['start'][:] = [-.275, .125, .375, .875, -.25]
    case['stop'][:] = [1.5, 1.875, .605, 2.25, 1.75]
    case['body_id'][:] = [1, 2, 1, 3, 1]
    case['body_id'][1::3, 1] = 3
    if linear:
        case['knots'] = np.tile(np.array([0, .17, .625, 1], np.float32), (nenv, 5, 1))
        case['values'] = rng.uniform(-1, 1, case['knots'].shape).astype(np.float32)
    return case


def sequence(launch, nenv, linear, group=1):
    from neuron_sim.rigid.loads.disturbance_envelope import kernel as device

    case = schedule(nenv, linear)
    kernel = device.build(4, 5, 4 if linear else 0, G=group)
    data = device.frame(**case)
    result = launch(kernel, data)
    total, state = check(result, case)
    if nenv <= 129:
        active, exact = _reference(case)
        np.testing.assert_array_equal(result.active, active)
        close('Simpson', result.disturbance, exact)
    ids = np.arange(0, nenv, 64)
    case['time'] += case['dt']
    case['time'][ids] = .125
    case['dt'] = .475
    case['start'][:, 2] = .7
    case['stop'][:, 2] = 1.6
    case['body_id'][:] = [3, 0, 2, 2, 3]
    case['xquat'][:] = [.5, -.5, .5, .5]
    case['xpos'] += .25
    if linear:
        case['knots'][..., 1] = .325
        case['values'] *= -.75
    for loads in (total, result.xfrc_applied):
        loads[:, 1, 4] += .375
        loads[ids] = 3
    case['xfrc_applied'] = total
    feedback = device.DisturbanceHistory(result.user, result.disturbance)
    data = device.frame(**(case | {'xfrc_applied': result.xfrc_applied}), history=feedback, reset_ids=ids)
    result = launch(kernel, data)
    total, state = check(result, case, state, ids)
    case['time'][:] = 4
    case['xfrc_applied'] = total
    feedback = device.DisturbanceHistory(result.user, result.disturbance)
    data = device.frame(**(case | {'xfrc_applied': result.xfrc_applied}), history=feedback)
    last = launch(kernel, data)
    check(last, case, state)
    assert last.expired.all() and not last.active.any()
    np.testing.assert_array_equal(last.xfrc_applied, result.user, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('linear', [False, True])
def test_sequence(nenv, linear):
    sequence(simulate, nenv, linear)


@pytest.mark.simulator
def test_grouped_tail():
    sequence(simulate, 257, True, 2)


def pulse(launch, gains, expected):
    from neuron_sim.rigid.loads.disturbance_envelope import kernel as device

    case = _case(np.float32)
    if gains is not None:
        case.update(knots=np.array([[[0, 1]]], np.float32), values=np.array([[gains]], np.float32))
    result = launch(device.build(4, 1, 0 if gains is None else 2), device.frame(**case))
    check(result, case)
    assert result.active.item() and result.expired.item()
    close('closed', result.xfrc_applied[0, 1], np.array(expected))


PULSES = [(None, [0, 1, 0, .5, 0, 1.5]), ([0, 1], [0, .5, 0, .25, 0, 1]),
          ([1, 0], [0, .5, 0, .25, 0, .5]), ([-1, 1], [0, 0, 0, 0, 0, .5]),
          ([0, 0], [0, 0, 0, 0, 0, 0])]


@pytest.mark.simulator
@pytest.mark.parametrize(('gains', 'expected'), PULSES)
def test_pulse(gains, expected):
    pulse(simulate, gains, expected)


def inactive(launch, slots):
    from neuron_sim.rigid.loads.disturbance_envelope import kernel as device

    case = _case(np.float32, 7, slots)
    if slots:
        case['body_id'][:] = [-1, 0, 4, 1, 1, 1, 1]
        case['stop'][:, 3:] = [.125, 0, 2, .125]
        case['start'][:, 4:] = [-1, 1, .5]
        case['start'][1, 3] = np.nan
        case['stop'][2, 3] = np.nan
        case['force'][:] = np.nan
    case['xfrc_applied'][:] = .125
    state = device.DisturbanceHistory(np.full_like(case['xfrc_applied'], .125), np.zeros_like(case['xfrc_applied']))
    state.disturbance[:, 1, 1] = 2**40
    case['xfrc_applied'] += state.disturbance
    result = launch(device.build(4, slots), device.frame(**case, history=state))
    check(result, case, state)
    np.testing.assert_array_equal(result.xfrc_applied, state.user, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('slots', [0, 7])
def test_inactive(slots):
    inactive(simulate, slots)


def cancel(launch):
    from neuron_sim.rigid.loads.disturbance_envelope import kernel as device

    case = _case(np.float32, 7)
    case['force'][:, 0, 1] = 2**40
    case['xfrc_applied'][:] = .125
    kernel = device.build(4, 1)
    first = launch(kernel, device.frame(**case))
    total, state = check(first, case)
    case['body_id'][:] = 0
    case['force'][:] = np.nan
    case['xfrc_applied'] = total
    case['xfrc_applied'][:, 1, 3] += 2
    first.xfrc_applied[:, 1, 3] += 2
    history = device.DisturbanceHistory(first.user, first.disturbance)
    data = device.frame(**(case | {'xfrc_applied': first.xfrc_applied}), history=history)
    last = launch(kernel, data)
    check(last, case, state)
    expected = np.full_like(total, .125)
    expected[:, 1, 3] += 2
    np.testing.assert_array_equal(last.xfrc_applied, expected, strict=True)


@pytest.mark.simulator
def test_cancel_large_load():
    cancel(simulate)


@pytest.mark.simulator
@pytest.mark.parametrize('linear', [False, True])
def test_kernel_small_step_at_large_time(linear):
    from neuron_sim.rigid.loads.disturbance_envelope import kernel as device

    case = schedule(7, linear)
    case['time'][:] = 1024
    case['start'][:] = 1023
    case['stop'][:] = 1025
    case['dt'] = 2**-15
    total, active, history = device.run(**case)
    expected, overlap, state = reference(**case)
    np.testing.assert_array_equal(active, overlap, strict=True)
    close('total', total, expected)
    close('disturbance', history.disturbance, state.disturbance)
    np.testing.assert_array_equal(history.user, state.user, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('phases', [[0, .5, .5, 1], [.25, .5, .75, 1], [0, .5, .75, .875], [0, .75, .5, 1],
                                    [0, np.nan, .5, 1]])
def test_kernel_refuses_bad_phases_like_the_reference(phases):
    """The simulator entry refuses the phase tables the reference refuses, before anything runs."""
    from neuron_sim.rigid.loads.disturbance_envelope import kernel as device

    case = _case(np.float32)
    tables = dict(knots=np.array([[phases]], np.float32), values=np.ones((1, 1, 4), np.float32))
    message = 'strictly increasing phases from 0 to 1'
    with pytest.raises(ValueError, match=message):
        reference(**case, **tables)
    with pytest.raises(ValueError, match=message):
        device.frame(**case, **tables)
    with pytest.raises(ValueError, match=message):
        device.frame(**case, knots=np.array([[[0, .5, .75, 1]]], np.float32),
                     values=np.array([[[1, np.nan, 1, 1]]], np.float32))
    # an inactive slot is not checked, as in the reference
    idle = case | {'body_id': np.zeros((1, 1), int)}
    reference(**idle, **tables)
    device.frame(**idle, **tables)


@pytest.mark.simulator
def test_no_reference_and_no_preload(monkeypatch):
    from neuron_sim.rigid.loads.disturbance_envelope import kernel as device
    from neuron_sim.rigid.loads.disturbance_envelope import reference as numpy_ref

    case = schedule(7, True)
    data = device.frame(**case)
    with monkeypatch.context() as patch:
        patch.setattr(numpy_ref, '_phase_moments', lambda *args: pytest.fail('host integration'))
        kernel = device.build(4, 5, 4)
        data.values[:] *= -.5
        data.body_id[:] = 3
        result = kernel.simulate(data)
    case['body_id'][:] = 3
    check(result, case)


@pytest.fixture
def compiled(tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    launches = count()

    def run(kernel, data):
        def batch(*args):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                             simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA']
            assert report['instructions']['Vector'] > 0
            for name, output in zip(kernel.output_names, outputs, strict=True):
                if name in ('active', 'expired'):
                    assert output.shape == (128, kernel.G, data.start.shape[1], 1)
                    assert output.dtype == np.int32 and np.isin(output, (0, 1)).all()
                else:
                    assert output.shape == (128, kernel.G, data.xpos.shape[1], 6)
                    assert output.dtype == np.float32
            return outputs

        with patch.object(kernel, 'simulate_batch', side_effect=batch) as launch:
            result = kernel.simulate(data)
        assert launch.call_count == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
        return result

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('linear', [False, True])
def test_compiled_sequence(compiled, nenv, linear):
    sequence(compiled, nenv, linear)


@pytest.mark.compiled
@pytest.mark.parametrize(('gains', 'expected'), PULSES)
def test_compiled_pulse(compiled, gains, expected):
    pulse(compiled, gains, expected)


@pytest.mark.compiled
@pytest.mark.parametrize('slots', [0, 7])
def test_compiled_inactive(compiled, slots):
    inactive(compiled, slots)


@pytest.mark.compiled
def test_compiled_cancel_large_load(compiled):
    cancel(compiled)


@pytest.mark.compiled
@pytest.mark.parametrize('seed', [1530, 1531, 1532])
def test_compiled_grouped(compiled, seed):
    from neuron_sim.rigid.loads.disturbance_envelope import kernel as device

    case = schedule(137, True, seed)
    case['body_id'][128:] = [3, 2, 3, 0, 2]
    result = compiled(device.build(4, 5, 4, G=2), device.frame(**case))
    check(result, case)
