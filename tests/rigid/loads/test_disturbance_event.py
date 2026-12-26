"""Independent point transforms and per-event wrench sums, then raw event ports, feedback and ordered accumulation
against the float32 NumPy reference, also run through trn2 compiler simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.loads.disturbance_event.reference import DisturbanceHistory, disturbance_event
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, nenv=7, count=5):
    rng = np.random.default_rng(318)

    def vectors(*shape):
        return rng.uniform(-1, 1, (*shape, 3)).astype(dtype)

    quat = rng.normal(size=(nenv, 4, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    start = rng.integers(0, 4, (nenv, count))
    return dict(step=np.arange(nenv) % 4, start=start, stop=start + rng.integers(1, 5, start.shape),
                body_id=rng.integers(1, 4, start.shape), local_pos=vectors(nenv, count),
                force=vectors(nenv, count), torque=vectors(nenv, count), xpos=vectors(nenv, 4),
                xquat=quat.astype(dtype), xipos=vectors(nenv, 4),
                xfrc_applied=np.concatenate((vectors(nenv, 4), vectors(nenv, 4)), axis=-1))


def _reference(case):
    active = np.zeros_like(case['body_id'], dtype=bool)
    wrench = np.zeros_like(case['xfrc_applied'], dtype=np.float64)
    matrix = np.empty(9)
    for row, slot in np.ndindex(active.shape):
        body = case['body_id'][row, slot]
        if not 0 < body < wrench.shape[1]:
            continue
        if not case['start'][row, slot] <= case['step'][row] < case['stop'][row, slot]:
            continue
        active[row, slot] = True
        mujoco.mju_quat2Mat(matrix, case['xquat'][row, body].astype(float))
        point = matrix.reshape(3, 3) @ case['local_pos'][row, slot] + case['xpos'][row, body]
        dx, dy, dz = point - case['xipos'][row, body]
        fx, fy, fz = case['force'][row, slot].astype(float)
        moment = np.array([dy * fz - dz * fy, dz * fx - dx * fz, dx * fy - dy * fx])
        wrench[row, body, :3] += (fx, fy, fz)
        wrench[row, body, 3:] += moment + case['torque'][row, slot]
    return active, wrench


def _check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1)


def reference_frame(case, user, history=None, reset_ids=()):
    active, wrench = _reference(case)
    total, mask, state = disturbance_event(**case, history=history, reset_ids=reset_ids)
    np.testing.assert_array_equal(mask, active, strict=True)
    np.testing.assert_array_equal(state.user, user, strict=True)
    _check(state.disturbance, wrench, user.dtype.type)
    _check(total, user + wrench, user.dtype.type)
    idle = np.all(wrench == 0, axis=-1)
    np.testing.assert_array_equal(total[idle], user[idle])
    np.testing.assert_array_equal(state.disturbance[idle], 0)
    return total, state


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_moving_frames(dtype, nenv):
    case = _case(dtype, nenv)
    user = case['xfrc_applied'].copy()
    history = None
    for _ in range(9):
        case['xquat'] = np.roll(case['xquat'], 1, axis=-1)
        case['xipos'] *= -1
        case['xfrc_applied'], history = reference_frame(case, user, history)
        case['step'] += 1
    np.testing.assert_array_equal(case['xfrc_applied'], user)


def test_current_pose_and_expiry(dtype):
    case = _case(dtype, 1, 1)
    case['start'][:] = 0
    case['stop'][:] = 2
    case['body_id'][:] = 1
    case['xpos'][:] = case['xipos'][:] = [3, 4, 5]
    case['local_pos'][:] = [1, 0, 0]
    case['force'][:] = [0, 0, 2]
    case['torque'][:] = [0, 0, 1]
    case['xfrc_applied'][:] = 7
    history = None
    for tick, moment in enumerate(([0, -2, 1], [2, 0, 1], [0, 0, 0])):
        case['step'][:] = tick
        case['xquat'][:] = [1, 0, 0, 0] if tick == 0 else [0.5] * 4
        total, active, history = disturbance_event(**case, history=history)
        assert active.item() == (tick < 2)
        np.testing.assert_array_equal(history.disturbance[0, 1, 3:], moment)
        np.testing.assert_array_equal(total[0, 1, 3:], np.array(moment) + 7)
        case['xfrc_applied'] = total


def test_coincident_events_and_boundaries(dtype):
    case = _case(dtype, 1)
    case['body_id'][:] = 2
    case['start'][:] = [1, 1, 2, 3, 4]
    case['stop'][:] = [3, 2, 3, 3, 3]
    case['force'][0, 1] = -case['force'][0, 0]
    case['force'][0, 2] = 0
    user = case['xfrc_applied'].copy()
    history = None
    for tick in range(5):
        case['step'][:] = tick
        case['xfrc_applied'], history = reference_frame(case, user, history)


def test_bad_targets_do_not_gather(dtype):
    case = _case(dtype)
    case['start'][:] = 0
    case['stop'][:] = 9
    case['body_id'][2] = [-1, 0, 4, 10000, 3]
    case['force'][2, :4] = np.nan
    case['local_pos'][2, :4] = np.inf
    for field in case.values():
        field.flags.writeable = False
    with np.errstate(all='raise'):
        reference_frame(case, case['xfrc_applied'])


def test_partial_reset_and_user_edits(dtype):
    case = _case(dtype)
    case['start'][:] = 0
    case['stop'][:] = 5
    case['body_id'][:] = 1
    user = case['xfrc_applied'].copy()
    total, history = reference_frame(case, user)
    for field in history:
        field.flags.writeable = False
    ids = [5, 0, 2]
    total[ids] = user[ids] = 3
    total[1, 1, 0] += 1
    user[1, 1, 0] += 1
    case['xfrc_applied'] = total
    case['step'][:] = 5
    case['step'][ids] = [0, 5, 3]
    case['body_id'][ids] = 2
    reference_frame(case, user, history, ids)


def test_common_rotation(dtype):
    case = _case(dtype)
    total, history = reference_frame(case, case['xfrc_applied'])
    for key in ('xpos', 'xipos', 'force', 'torque'):
        case[key] = np.roll(case[key], 1, axis=-1)
    for index in np.ndindex(case['xquat'].shape[:2]):
        result = np.empty(4)
        mujoco.mju_mulQuat(result, np.full(4, 0.5), case['xquat'][index].astype(float))
        case['xquat'][index] = result
    order = [2, 0, 1, 5, 3, 4]
    case['xfrc_applied'] = case['xfrc_applied'][..., order]
    rotated, state = reference_frame(case, case['xfrc_applied'])
    _check(rotated, total[..., order].astype(float), dtype)
    _check(state.disturbance, history.disturbance[..., order].astype(float), dtype)


def test_permuted_history(dtype):
    case = _case(dtype, 129)
    user = case['xfrc_applied'].copy()
    case['xfrc_applied'], history = reference_frame(case, user)
    case['step'] += 1
    case['body_id'] = 4 - case['body_id']
    total, state = reference_frame(case, user, history)
    order = np.random.default_rng(55).permutation(129)
    shuffled = {key: value[order] for key, value in case.items()}
    carried = type(history)(*(field[order] for field in history))
    result, replay = reference_frame(shuffled, user[order], carried)
    np.testing.assert_array_equal(result, total[order])
    np.testing.assert_array_equal(replay.disturbance, state.disturbance[order])


def test_empty_schedule_withdraws_large_load(dtype):
    case = _case(dtype, 1, 1)
    case['start'][:] = 0
    case['force'][:] = 2**60
    user = case['xfrc_applied'].copy()
    total, history = reference_frame(case, user)
    empty = _case(dtype, 1, 0)
    empty['xfrc_applied'] = total
    reference_frame(empty, user, history)


SCENARIOS = ('moving', 'coincident', 'invalid', 'clock', 'prefix')


def _compare(actual, expected, name):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    target = expected.astype(np.float64)
    ratio = np.abs(actual - target) / (16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
    index = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio[index] <= 1, (name, index, actual[index], target[index])


def kernel_frame(kernel, launch, case, count, history=None, reset_ids=()):
    nenv, capacity = case['body_id'].shape
    reset = np.zeros(nenv, np.int32)
    reset[list(reset_ids)] = 1
    previous = history if history is not None else DisturbanceHistory(
        *(np.zeros_like(case['xfrc_applied']) for _ in range(2)))
    data = SimpleNamespace(**case, nenv=nenv, count=count, reset=reset, prev_user=previous.user,
                           prev_disturbance=previous.disturbance)
    batches = [launch(kernel, args) for args in kernel.batches(data)]
    assert len(batches) == (nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    outputs = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        tail = (capacity, 1) if name == 'active' else case['xfrc_applied'].shape[1:]
        for tile in parts:
            assert tile.shape == (128, kernel.G, *tail)
            assert tile.dtype == (np.int32 if name == 'active' else np.float32)
        outputs.append(np.concatenate(parts).reshape(-1, *tail)[:nenv])
    total, active, user, disturbance = outputs
    ids = case['body_id'].copy()
    ids[np.arange(capacity) >= count[:, None]] = 0
    reference = dict(case, body_id=ids)
    expected, mask, state = disturbance_event(**reference, history=history, reset_ids=reset_ids)
    np.testing.assert_array_equal(active[..., 0], mask.astype(np.int32), strict=True)
    np.testing.assert_array_equal(user, state.user, strict=True)
    _compare(disturbance, state.disturbance, 'disturbance')
    _compare(total, expected, 'total')
    idle = np.all(state.disturbance == 0, axis=-1)
    np.testing.assert_array_equal(disturbance[idle], 0)
    np.testing.assert_array_equal(total[idle], state.user[idle])
    return total, DisturbanceHistory(user, disturbance)


def _run(launch, nenv, scenario, group=1):
    from neuron_sim.rigid.loads.disturbance_event import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    case = _case(np.float32, nenv)
    kernel = device.build(4, 5, G=group)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    count = np.full(nenv, 5, np.int32)
    if scenario == 'coincident':
        case['body_id'][:] = 2
        case['start'][:] = -1
        case['stop'][:] = 5
        case['force'][:, 1] = -case['force'][:, 0]
        case['force'][:, 2] = 0
    elif scenario == 'invalid':
        case['start'][:] = 0
        case['stop'][:] = 5
        case['body_id'][:] = [-1, 0, 4, 2**30, 3]
        case['local_pos'][:, :4] = np.inf
        case['force'][:, :4] = np.nan
        case['torque'][:, :4] = np.nan
    elif scenario == 'clock':
        tick = 2**24 + 1
        case['step'][:] = tick
        case['start'][:] = [tick, tick - 1, tick + 1, tick, tick + 1]
        case['stop'][:] = [tick + 1, tick, tick + 2, tick, tick - 1]
    elif scenario == 'prefix':
        case['start'][:] = -1
        case['stop'][:] = 8
        count[:] = (np.arange(nenv) + 2) % 6
    total, state = kernel_frame(kernel, launch, case, count)
    if scenario == 'moving':
        mask, wrench = _reference(case)
        assert mask.any()
        _compare(state.disturbance, wrench, 'MuJoCo rotation')
        case['xfrc_applied'] = total
        case['step'] += 1
        case['xquat'] = np.roll(case['xquat'], 1, axis=-1)
        case['xpos'] *= -1
        case['body_id'] = 4 - case['body_id']
        kernel_frame(kernel, launch, case, count, state)


def _sequence(launch):
    from neuron_sim.rigid.loads.disturbance_event import kernel as device

    case = _case(np.float32, 129)
    kernel = device.build(4, 5)
    count = np.ones(129, np.int32)
    case['start'][:] = 1
    case['stop'][:] = 4
    case['body_id'][:] = 1
    case['xquat'][:] = [1, 0, 0, 0]
    case['xpos'][:] = case['xipos'][:] = [3, 4, 5]
    case['local_pos'][:] = [1, 0, 0]
    case['force'][:] = [0, 0, 2]
    case['torque'][:] = [0, 0, 1]
    case['xfrc_applied'][:] = 7
    history = None
    for tick in range(6):
        case['step'][:] = tick
        reset_ids = ()
        if tick == 2:
            case['xquat'][:] = 0.5
            case['xfrc_applied'][1, 1, 2] += 3
        if tick == 3:
            count[:] = 3
            case['body_id'][:] = [3, 2, 3, 1, 1]
            reset_ids = [0, 128]
            case['step'][reset_ids] = [0, 1]
            case['xfrc_applied'][reset_ids] = 11
            case['force'][128, 0] = 2**60
        if tick == 5:
            count[:] = 0
            case['step'][:] = 1
        total, history = kernel_frame(kernel, launch, case, count, history, reset_ids)
        if tick in (1, 2):
            moment = [0, -2, 1] if tick == 1 else [2, 0, 1]
            np.testing.assert_array_equal(history.disturbance[128, 1, 3:], moment)
        case['xfrc_applied'] = total
    np.testing.assert_array_equal(total[128], 11)
    assert total[1, 1, 2] == 10


def _simulate(kernel, args):
    return kernel.simulate_batch(*args)


@pytest.mark.simulator
@pytest.mark.parametrize('scenario', SCENARIOS)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_events(nenv, scenario):
    _run(_simulate, nenv, scenario)


@pytest.mark.simulator
def test_feedback():
    _sequence(_simulate)


@pytest.mark.simulator
def test_grouped_tail():
    _run(_simulate, 257, 'moving', group=2)


@pytest.mark.simulator
@pytest.mark.parametrize(('nbody', 'capacity'), [(1, 1), (2, 3), (3, 8)])
def test_static_sizes(nbody, capacity):
    from neuron_sim.rigid.loads.disturbance_event import kernel as device

    case = _case(np.float32, 7, capacity)
    for name in ('xpos', 'xquat', 'xipos', 'xfrc_applied'):
        case[name] = case[name][:, :nbody]
    case['body_id'][:] = nbody - 1
    case['start'][:] = 0
    case['stop'][:] = 4
    kernel_frame(device.build(nbody, capacity), _simulate, case, np.full(7, capacity, np.int32))


@pytest.mark.simulator
def test_padding_isolation():
    def perturb(kernel, args):
        expected = _simulate(kernel, args)
        for field in args:
            field[7:] = 42
        outputs = _simulate(kernel, args)
        for actual, reference in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(actual[:7], reference[:7], strict=True)
        return outputs

    _run(perturb, 7, 'prefix')


@pytest.fixture
def compiled(tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    tools = compiled_support.namespace()
    programs = []

    def launch(kernel, args):
        if programs:
            assert kernel.function is programs[0]
        folder = tmp_path / str(len(programs))
        programs.append(kernel.function)
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        assert outputs is not None and len(outputs) == 4
        counts = tools['instruction_counts'](folder)
        assert counts['COPY_PREDICATED'] > 0 and counts['TENSOR_TENSOR'] > 0
        return outputs

    return launch


@pytest.mark.compiled
@pytest.mark.parametrize('scenario', SCENARIOS)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_events(compiled, nenv, scenario):
    _run(compiled, nenv, scenario)


@pytest.mark.compiled
def test_compiled_feedback(compiled):
    _sequence(compiled)
