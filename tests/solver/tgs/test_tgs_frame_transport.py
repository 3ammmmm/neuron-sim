"""Independent world-space checks for moving TGS contacts.

Moving contacts: independent feedback loops on NKI and compiled trn2 instructions.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_frame_transport.reference import tgs_frame_transport
from neuron_sim.solver.tgs.tgs_frame_transport.reference import tgs_frame_transport as reference


def _inputs(dtype, environments=1, slots=1):
    shape = (environments, slots)

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype), (*shape, *np.shape(value))).copy()

    return dict(normal=field([0, 0, 1]), anchor=field(np.zeros((2, 3))), xquat=field([[1, 0, 0, 0]] * 2),
                linear=field(np.zeros((2, 3))), angular=field(np.zeros((2, 3))), inv_mass=field([0.5, 0.5]),
                inv_inertia=field([np.eye(3)] * 2), normal_impulse=field(8), friction=field(0.5),
                timestep=0.125, valid=np.ones(shape, bool), twist=field(0))


def _reference_check(actual, expected):
    expected = np.asarray(expected, float)
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    assert ratio.max() <= 1, ratio.max()


def _seed(data):
    data['linear'][..., 1, :] = [0.5, -0.25, 0]
    result = tgs_frame_transport(**data)
    np.testing.assert_array_equal(result.history.impulse, [[[-1, 0.5, 0]]])
    np.testing.assert_array_equal(result.history.offset, [[[1 / 16, -1 / 32, 0]]])
    data['linear'].fill(0)
    return result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_turn_coordinates_only(dtype):
    data = _inputs(dtype)
    history = _seed(data)
    turned = np.array([[[[0, 0, 1], [0, 1, 0], [-1, 0, 0]]]], dtype)
    data['normal'][...] = [1, 0, 0]
    result = tgs_frame_transport(**data, history=history._replace(frame=turned))
    np.testing.assert_array_equal(result.history.frame, [[[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]])
    np.testing.assert_array_equal(result.old_impulse, [[[0, 0.5, 1]]])
    np.testing.assert_array_equal(result.old_offset, [[[0, -1 / 32, -1 / 16]]])
    np.testing.assert_array_equal(result.delta, [[[0, 0.25, 0.5]]])
    np.testing.assert_array_equal(result.slip, 0)
    wrong = history.impulse[0, 0, :2] @ result.history.frame[0, 0, 1:]
    assert np.linalg.norm(wrong - result.old_impulse) > 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_physical_spin(dtype):
    data = _inputs(dtype)
    history = _seed(data)
    data['twist'].fill(np.pi / 2)
    result = tgs_frame_transport(**data, history=history)
    _reference_check(result.old_impulse, [-0.5, -1, 0])
    _reference_check(result.old_offset, [1 / 32, 1 / 16, 0])
    _reference_check(result.history.impulse, [-0.75, -1.5, 0])
    np.testing.assert_array_equal(result.slip, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_common_rotation_with_history(dtype):
    data = _inputs(dtype)
    history = _seed(data)
    data['normal'][...] = [1, 0, 0]
    data['twist'].fill(np.pi / 2)
    data['anchor'][...] = [[1, 0, 0], [0, 1, 0]]
    data['xquat'][...] = [0.5, 0.5, 0.5, 0.5]
    data['angular'][...] = [1, 2, 3]
    data['linear'][...] = [[3, 0, -1], [-2, 1, 0]]
    result = tgs_frame_transport(**data, history=history)
    np.testing.assert_array_equal(result.arm, [[[[0, 1, 0], [0, 0, 1]]]])
    np.testing.assert_array_equal(result.slip, 0)
    _reference_check(result.old_impulse, [0, -1, 0.5])
    _reference_check(result.history.offset, [0, 1 / 16, -1 / 32])
    _reference_check(result.delta, [0, -0.25, 0.125])
    _reference_check(result.linear, [[3, 0.125, -1.0625], [-2, 0.875, 0.0625]])
    _reference_check(result.angular, [[0.875, 2, 3], [1.25, 2, 3]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rigid_motion(dtype):
    data = _inputs(dtype)
    data['anchor'][...] = [[1, 0, 0], [0, 0.5, 0]]
    data['angular'][...] = [0.5, -1, 2]
    history = None
    for index in range(5):
        angle = index * 0.25
        data['xquat'][...] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        data['normal'][...] = [np.sin(angle), 0, np.cos(angle)]
        arms = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 0.5, 0]])
        data['linear'][...] = [0.25, -0.125, 0.5] - np.cross([0.5, -1, 2], arms)
        result = tgs_frame_transport(**data, history=history)
        history = result.history
        _reference_check(result.arm, arms)
        for value in (result.slip, result.delta, history.offset, history.impulse):
            _reference_check(value, 0)
        _reference_check(result.linear, data['linear'])
        _reference_check(result.angular, data['angular'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reason', ['lost', 'opposite', 'zero', 'static'])
def test_restart(dtype, reason):
    data = _inputs(dtype)
    history = _seed(data)
    if reason == 'lost':
        data['valid'].fill(False)
        for name in ('anchor', 'normal', 'xquat', 'inv_mass', 'inv_inertia', 'normal_impulse', 'friction'):
            data[name].fill(np.nan)
    elif reason == 'opposite':
        data['normal'] *= -1
    elif reason == 'zero':
        data['normal'].fill(0)
    else:
        data['inv_mass'].fill(0)
        data['inv_inertia'].fill(0)
    data['linear'][...] = [1, 2, 3]
    with np.errstate(all='raise'):
        result = tgs_frame_transport(**data, history=history)
    assert result.history.valid.item() == (reason == 'opposite')
    assert not result.carried.item()
    np.testing.assert_array_equal(result.linear, data['linear'])
    np.testing.assert_array_equal(result.angular, data['angular'])
    for value in (result.old_impulse, result.old_offset, result.delta, result.history.impulse, result.history.offset):
        np.testing.assert_array_equal(value, 0)
    fresh = tgs_frame_transport(**_inputs(dtype), history=result.history)
    assert not fresh.carried.item()
    np.testing.assert_array_equal(fresh.history.impulse, 0)
    np.testing.assert_array_equal(fresh.history.offset, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shrink_reverse_release(dtype):
    data = _inputs(dtype)
    history = None
    old = 0
    for speed, load, impulse in [(1, 2, -1), (0, 0.5, -0.25), (-1, 0.5, 0.25), (0, 0, 0)]:
        data['linear'][..., 1, 0] = speed
        data['normal_impulse'].fill(load)
        result = tgs_frame_transport(**data, history=history)
        history = result.history
        assert result.sliding.item()
        np.testing.assert_array_equal(history.offset, 0)
        np.testing.assert_array_equal(history.impulse, [[[impulse, 0, 0]]])
        change = impulse - old
        np.testing.assert_array_equal(result.delta, [[[change, 0, 0]]])
        np.testing.assert_array_equal(result.linear, [[[[-change / 2, 0, 0], [speed + change / 2, 0, 0]]]])
        old = impulse


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_seed_tie(dtype):
    data = _inputs(dtype)
    data['normal'].fill(1)
    frame = tgs_frame_transport(**data).history.frame[0, 0]
    candidates = (3 * np.eye(3) - 1) / np.sqrt(6)
    allowed = candidates if dtype == np.float32 else candidates[:1]
    _reference_check(frame[1], allowed[np.argmax(allowed @ frame[1])])
    _reference_check(frame[0], np.ones(3) / np.sqrt(3))
    _reference_check(frame[2], np.cross(frame[0].astype(float), frame[1]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('slots', [0, 4])
def test_mixed_reconnect(dtype, slots):
    data = _inputs(dtype, 129, slots)
    data['linear'][..., 1, 0] = 0.5
    history = tgs_frame_transport(**data).history
    data['linear'].fill(0)
    data['valid'][::2, ::2] = False
    live = data['valid'].copy()
    lost = tgs_frame_transport(**data, history=history)
    data['valid'].fill(True)
    rejoined = tgs_frame_transport(**data, history=lost.history)
    np.testing.assert_array_equal(lost.history.valid, live)
    np.testing.assert_array_equal(rejoined.carried, live)
    np.testing.assert_array_equal(rejoined.history.valid, True)
    np.testing.assert_array_equal(rejoined.history.impulse[..., 0], -2 * live)
    np.testing.assert_array_equal(rejoined.history.offset[..., 0], live / 16)
    np.testing.assert_array_equal(rejoined.delta[~live], 0)


def _skew(vector):
    first, second, third = vector
    return np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])


def _reference(inputs, history):
    normal = inputs['normal'] / np.linalg.norm(inputs['normal'])
    plane = np.eye(3) - np.outer(normal, normal)
    if history is None:
        first = plane[:, np.argmin(abs(normal))].copy()
        first /= np.linalg.norm(first)
        frame = np.array([normal, first, np.cross(normal, first)])
        old = offset = np.zeros(3)
    else:
        previous, impulse, displacement = history
        skew = _skew(np.cross(previous[0], normal))
        tilt = np.eye(3) + skew + skew @ skew / (1 + previous[0] @ normal)
        angle = inputs['twist']
        rotation = (np.eye(3) + np.sin(angle) * _skew(normal) + (np.cos(angle) - 1) * plane) @ tilt
        frame = previous @ rotation.T
        old, offset = rotation @ impulse, rotation @ displacement

    arms = np.empty((2, 3))
    jacobian = np.empty((3, 12))
    mass = np.zeros((12, 12))
    for side, sign in enumerate((-1, 1)):
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, inputs['xquat'][side])
        arms[side] = matrix.reshape(3, 3) @ inputs['anchor'][side]
        linear = slice(side * 6, side * 6 + 3)
        spin = slice(side * 6 + 3, side * 6 + 6)
        jacobian[:, linear] = sign * np.eye(3)
        jacobian[:, spin] = -sign * _skew(arms[side])
        mass[linear, linear] = inputs['inv_mass'][side] * np.eye(3)
        mass[spin, spin] = inputs['inv_inertia'][side]
    velocity = np.column_stack((inputs['linear'], inputs['angular'])).ravel()
    slip = plane @ jacobian @ velocity
    displacement = offset + inputs['timestep'] * slip
    system = np.zeros((4, 4))
    system[:3, :3] = jacobian @ mass @ jacobian.T
    system[3, :3] = system[:3, 3] = normal
    trial = old + np.linalg.solve(system, np.r_[-slip - displacement / inputs['timestep'], 0])[:3]
    radius = inputs['friction'] * inputs['normal_impulse']
    length = np.linalg.norm(trial)
    assert abs(length - radius) > 16 * np.finfo(np.float32).eps * (1 + radius)
    sliding = length > radius
    impulse = trial * (radius / length) if sliding else trial
    delta = impulse - old
    motion = (velocity + mass @ jacobian.T @ delta).reshape(2, 6)
    return dict(arm=arms, old_impulse=old, old_offset=offset, slip=slip, delta=delta,
                linear=motion[:, :3], angular=motion[:, 3:], sliding=sliding, frame=frame,
                impulse=impulse, offset=np.zeros(3) if sliding else displacement)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('environments', [1, 129])
def test_slow_tilt_world_replay(dtype, environments):
    data = _inputs(dtype, environments, 3)
    rng = np.random.default_rng(790)
    shape = data['valid'].shape
    data['anchor'][:] = rng.uniform(-0.3, 0.3, data['anchor'].shape)
    data['inv_mass'][:] = [0.75, 1.25]
    data['inv_inertia'][:] = [[1, 0.2, 0], [0.2, 0.75, -0.1], [0, -0.1, 0.5]]
    data['inv_mass'][:, 1, 0] = 0
    data['inv_inertia'][:, 1, 0] = 0
    for name in ('linear', 'angular'):
        data[name][:] = rng.uniform(-0.25, 0.25, data[name].shape)
    history = None
    for index in range(6):
        data['normal'][...] = [0.22 - 0.04 * index, 0.05 + 0.03 * index, 1]
        data['twist'][:] = rng.uniform(-0.15, 0.15, shape)
        data['normal_impulse'][:] = [4, 0.125, 2 if index < 2 else 0.0625]
        angle = rng.uniform(-0.5, 0.5, (*shape, 2))
        data['xquat'][..., 0] = np.cos(angle)
        data['xquat'][..., 3] = np.sin(angle)
        expected = []
        for key in np.ndindex(shape):
            inputs = {name: value[key].astype(float) if name != 'timestep' else value for name, value in data.items()}
            previous = None if history is None else tuple(value[key].astype(float) for value in history[1:])
            expected.append(_reference(inputs, previous))
        result = tgs_frame_transport(**data, history=history)
        history = result.history
        np.testing.assert_array_equal(result.carried, index > 0)
        np.testing.assert_array_equal(history.valid, True)
        for name in expected[0]:
            actual = getattr(history if name in history._fields else result, name)
            reference = np.array([entry[name] for entry in expected]).reshape(actual.shape)
            if name == 'sliding':
                np.testing.assert_array_equal(actual, reference)
            else:
                assert actual.dtype == dtype
                _reference_check(actual, reference)
        frame = history.frame.astype(float)
        _reference_check((frame @ frame.swapaxes(-1, -2)).astype(dtype), np.eye(3))
        vectors = result.old_impulse, result.old_offset, result.delta, result.slip, history.impulse, history.offset
        for vector in vectors:
            _reference_check(np.sum(frame[..., 0, :] * vector, axis=-1).astype(dtype), 0)
        for name in ('linear', 'angular'):
            motion = getattr(result, name)
            np.testing.assert_array_equal(motion[:, 1, 0], data[name][:, 1, 0])
            data[name] = motion


LIMIT = 16 * np.finfo(np.float32).eps


def _data(nenv=1, nslot=1):
    shape = (nenv, nslot)

    def field(value):
        return np.broadcast_to(np.asarray(value, np.float32), (*shape, *np.shape(value))).copy()

    return dict(normal=field([0, 0, 1]), anchor=field(np.zeros((2, 3))), xquat=field([[1, 0, 0, 0]] * 2),
                linear=field([[0, 0, 0], [0.5, -0.25, 0]]), angular=field(np.zeros((2, 3))),
                inv_mass=field([0.5, 0.5]), inv_inertia=field([np.eye(3)] * 2), normal_impulse=field(8),
                friction=field(0.5), timestep=0.125, valid=np.ones(shape, bool), twist=field(0))


@pytest.fixture
def run(backend, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_frame_transport import kernel as device

    if backend == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

    def launch(data):
        if backend == 'nki':
            return device.tgs_frame_transport(**data)
        shape = data['valid'].shape
        kernel = device.build(nslot=shape[1])
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for args in kernel.batches(device._inputs(**data)):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            counts = compiled.instruction_counts(folder)
            assert Path(neff).stat().st_size and counts['TENSOR_TENSOR'] and counts['ACTIVATE']
            assert len(outputs) == len(kernel.writes)
            for name, output in zip(kernel.writes, outputs, strict=True):
                flag = name in ('sliding', 'carried', 'history_valid')
                assert output.dtype == (np.int32 if flag else np.float32)
                if flag:
                    assert np.isin(output, [0, 1]).all()
            batches.append(outputs)
        assert len(batches) == (shape[0] + 127) // 128
        return device._unpack(batches, shape)

    return launch


def _kernel_check(actual, expected, name):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    if actual.dtype == bool:
        np.testing.assert_array_equal(actual, expected, err_msg=name)
        return 0.
    assert actual.dtype == np.float32
    target = expected.astype(np.float64)
    ratio = abs(actual.astype(np.float64) - target) / (LIMIT * (1 + abs(target)))
    peak = ratio.max()
    assert peak <= 1, (name, peak, np.unravel_index(ratio.argmax(), ratio.shape))
    return peak


def _compare(actual, expected):
    ratios = {}
    for result, target in ((actual, expected), (actual.history, expected.history)):
        for name in target._fields:
            if name != 'history':
                ratios[name] = _kernel_check(getattr(result, name), getattr(target, name), name)
    return max(ratios.values())


def _replay(run, data, steps, change):
    actual = expected = None
    peak = 0.
    for index in range(steps):
        change(data, index)
        inputs = data.copy()
        reference_inputs = data.copy()
        if actual is not None:
            inputs.update(linear=actual.linear, angular=actual.angular, history=actual.history)
            reference_inputs.update(linear=expected.linear, angular=expected.angular, history=expected.history)
        actual = run(inputs)
        expected = reference(**reference_inputs)
        same = reference(**inputs)
        peak = max(peak, _compare(actual, expected), _compare(actual, same))
        fixed = (data['inv_mass'] == 0) & (data['inv_inertia'] == 0).all(axis=(-2, -1))
        unchanged = fixed | ~same.history.valid[..., None]
        for name in ('linear', 'angular'):
            np.testing.assert_array_equal(getattr(actual, name)[unchanged].view(np.uint32),
                                          inputs[name][unchanged].view(np.uint32))
        yield actual


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_common_rotation(run):
    data = _data()
    initial = run(data)
    peak = _compare(initial, reference(**data))
    data['normal'][:] = [1, 0, 0]
    data['twist'].fill(np.pi / 2)
    data['anchor'][:] = [[1, 0, 0], [0, 1, 0]]
    data['xquat'].fill(0.5)
    data['angular'][:] = [1, 2, 3]
    data['linear'][:] = [[3, 0, -1], [-2, 1, 0]]
    data['history'] = initial.history
    result = run(data)
    peak = max(peak, _compare(result, reference(**data)))
    for name, value in (('old_impulse', [0, -1, 0.5]), ('delta', [0, -0.25, 0.125]),
                        ('linear', [[3, 0.125, -1.0625], [-2, 0.875, 0.0625]]),
                        ('angular', [[0.875, 2, 3], [1.25, 2, 3]])):
        peak = max(peak, _kernel_check(getattr(result, name)[0, 0], np.asarray(value, np.float32), name))


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_tilt_and_twist(run):
    data = _data(1, 3)
    data['inv_mass'][:] = [0.75, 1.25]
    data['inv_inertia'][:] = [[1, 0.2, 0], [0.2, 0.75, -0.1], [0, -0.1, 0.5]]
    data['angular'][:] = [[0.125, 0, 0.25], [0, 0.25, -0.25]]

    def change(fields, index):
        fields['normal'][:] = [[0.22 - index * 0.04, 0.05 + index * 0.03, 1], [1, 2, 0.1], [1, 1, 1]]
        fields['twist'][:] = [0.15, -0.12, 0.25]
        fields['anchor'][:] = [[0.1, 0.05 * index, -0.12], [0.2, 0.1, 0.02 * index]]
        fields['xquat'][:] = [np.cos(0.1 * index), 0, np.sin(0.1 * index), 0]
        fields['normal_impulse'][:] = [4, 0.125, 2 if index < 2 else 0.0625]

    for index, result in enumerate(_replay(run, data, 5, change)):
        np.testing.assert_array_equal(result.carried, index > 0)
        assert result.history.valid.all()
        assert result.sliding.any() and not result.sliding.all()


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_antipodal_and_nonresponsive(run):
    data = _data(1, 5)

    def change(fields, index):
        if index == 1:
            fields['normal'][0, :3] = [[0, 0, -2], [0, 0, 0], [2.**-21, 0, -1]]
            fields['inv_mass'][0, 3:] = 0
            fields['inv_inertia'][0, 3] = 0
            fields['anchor'][0, 4, 0] = [1, 0, 0]
        if index == 2:
            fields['normal'][:] = [0, 1, 0]
            fields['inv_mass'].fill(0.5)

    _, reversed_step, restored = _replay(run, data, 3, change)
    np.testing.assert_array_equal(reversed_step.carried, False)
    np.testing.assert_array_equal(reversed_step.history.valid, [[True, False, True, False, False]])
    np.testing.assert_array_equal(restored.carried, reversed_step.history.valid)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_budget_withdrawal(run):
    data = _data()

    def change(fields, index):
        fields['normal_impulse'].fill([2, 0.5, 1, 4][index])
        fields['friction'].fill([0.25, 0.125, 0, 0.75][index])

    first, reduced, released, restored = _replay(run, data, 4, change)
    assert first.sliding.item() and reduced.sliding.item() and released.sliding.item()
    assert np.any(released.old_impulse) and not np.any(released.history.impulse)
    np.testing.assert_array_equal(released.delta, -released.old_impulse)
    assert not restored.sliding.item()


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_mixed_disconnect_reconnect(run):
    data = _data(129, 4)
    rng = np.random.default_rng(179)
    for name in ('anchor', 'linear', 'angular'):
        data[name][:] = rng.uniform(-0.2, 0.2, data[name].shape)
    data['inv_mass'][:] = [0.75, 1.25]
    data['inv_mass'][:, 1, 0] = 0
    data['inv_inertia'][:, 1, 0] = 0
    data['linear'][:, 1, 0, 1] = -0.
    data['normal_impulse'][:] = [3, 0.15, 0.3, 2]
    lost = (np.arange(129)[:, None] + np.arange(4)) % 3 == 0

    def change(fields, index):
        fields['valid'][:] = ~lost if index == 1 else True
        fields['normal'][:] = [0.25 * index, 0.1, 1]
        fields['normal'][~fields['valid']] = np.nan
        fields['twist'][:] = rng.uniform(-0.2, 0.2, fields['valid'].shape)
        fields['anchor'][..., 0] += 0.025

    _, disconnected, rejoined = _replay(run, data, 3, change)
    np.testing.assert_array_equal(disconnected.history.valid, ~lost)
    np.testing.assert_array_equal(rejoined.carried, ~lost)
    assert rejoined.history.valid.all()
    assert not np.array_equal(rejoined.linear[0], rejoined.linear[128])


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_stale_frame_mutation(run, monkeypatch):
    from neuron_sim.solver.tgs.tgs_frame_transport import kernel as device

    data = _data()
    seed = run(data)
    _compare(seed, reference(**data))
    data.update(history=seed.history, linear=seed.linear, angular=seed.angular)
    data['normal'][:] = [1, 0, 0]
    expected = reference(**data)
    original = device._basis

    def stale(cx, normal, active, previous, history_valid, twist):
        frame, carried = original(cx, normal, active, previous, history_valid, twist)
        cx.issue('copy', frame.cols(3, 6), previous.cols(3, 6))
        return frame, carried

    monkeypatch.setattr(device, '_basis', stale)
    wrong = run(data)
    with pytest.raises(AssertionError, match='old_impulse'):
        _kernel_check(wrong.old_impulse, expected.old_impulse, 'old_impulse')
    with pytest.raises(AssertionError, match='delta'):
        _kernel_check(wrong.delta, expected.delta, 'delta')
