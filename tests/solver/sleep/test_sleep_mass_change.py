"""Compare physical mass-edit batches against the reference on both CPU verification levels.

Then world-origin momentum and independent island checks for mass edits.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.solver.sleep.sleep_mass_change import reference as numpy_ref
from neuron_sim.solver.sleep.sleep_mass_change import reference as sleep_mass_change
from tests.support import compiled
from tests.support.chip_probe import resources

CASES = ('eccentric', 'single_edits', 'islands', 'invalid', 'overflow', 'singular', 'no_op', 'rotated', 'tail')


def _random_frame(nenv):
    frame = _case(np.float32, nenv)
    rng = np.random.default_rng(139 + nenv)
    for name in ('body_mass', 'new_mass', 'body_inertia', 'new_inertia'):
        frame[name][:] = rng.uniform(1, 1.9, frame[name].shape)
    for name in ('xpos', 'velocity', 'omega', 'body_ipos', 'new_ipos'):
        frame[name][:] = rng.uniform(-1, 1, frame[name].shape)
    for name in ('xquat', 'body_iquat'):
        quat = rng.normal(size=frame['xquat'].shape)
        frame[name] = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(np.float32)
    for name in ('selected', 'preserve_momentum', 'asleep'):
        frame[name][:] = rng.random(frame[name].shape) < .65
    frame['quiet_time'][:] = rng.random(frame['quiet_time'].shape)
    for row in frame['body_island']:
        rng.shuffle(row)
    frame['selected'][-1, 0] = frame['preserve_momentum'][-1, 0] = True
    return frame


def _frame(name):
    if name in ('rotated', 'tail'):
        return _random_frame(129 if name == 'tail' else 7)
    frame = _case(np.float32)
    if name == 'eccentric':
        frame['selected'][0, 0] = True
        frame['new_ipos'][0, 0] = [0, 1, 0]
        frame['new_inertia'][0, 0] = [5, 2, 3]
    elif name == 'single_edits':
        frame['selected'][0, [0, 1, 5]] = True
        frame['new_mass'][0, [1, 5]] = 2
        frame['new_ipos'][0, 1] = [0, 1, 0]
        frame['new_inertia'][0, 5] = [4, 4, 4]
    elif name == 'islands':
        frame['body_island'][0] = [2**27, 2**27 + 1, 2**27, 2**27, 0, -1, -1, 2**27]
        frame['selected'][0, [0, 3, 5, 7]] = True
        frame['body_mass'][0, 7] = 0
        frame['preserve_momentum'][:] = False
        frame['new_ipos'][:] = [1, -2, 3]
    elif name == 'invalid':
        frame['selected'][:] = True
        frame['new_mass'][0, :4] = [0, -1, 4, np.inf]
        frame['new_ipos'][0, 4, 1] = np.nan
        frame['new_inertia'][0, 5:] = [[1, 2, 4], [0, 1, 1], [1, np.inf, 2]]
    elif name == 'overflow':
        frame['selected'][0, [0, 2]] = True
        frame['new_mass'][0, 0] = np.finfo(np.float32).tiny / 2
        frame['asleep'][0, 2] = False
    elif name == 'singular':
        frame['selected'][:] = True
        frame['new_inertia'][:] = [1e-9, 1, 1]
        frame['xquat'][:] = [.9238795, 0, 0, .38268343]
    elif name == 'no_op':
        frame['selected'][:] = True
        frame['new_mass'][:] = frame['body_mass']
        frame['selected'][0, 5] = False
        frame['new_mass'][0, 5] = np.nan
    else:
        raise ValueError(name)
    return frame


def _kernel_check(frame, actual):
    from neuron_sim.solver.sleep.sleep_mass_change import kernel as device

    expected = numpy_ref.run(**frame)
    assert device.BINDING.writes == expected._fields
    for name, target in expected._asdict().items():
        value = getattr(actual, name)
        assert value.dtype == target.dtype and value.shape == target.shape
        if name not in ('inertia', 'velocity', 'omega', 'xpos'):
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        if name != 'inertia':
            updated = expected.changed.copy()
            if name != 'xpos':
                updated &= frame['preserve_momentum']
            np.testing.assert_array_equal(value[~updated].view(np.uint32), frame[name][~updated].view(np.uint32))
        error = np.abs(value.astype(np.float64) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(target.astype(np.float64)) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], target[worst])


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.sleep.sleep_mass_change import kernel as device

    frame = _frame(name)
    model, data = device.bind(**frame)
    with _testing.simulator_only(), np.errstate(over='ignore', invalid='ignore'):
        actual, info = _conv.run_segment(model, data, device.BINDING.segment)
    assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('sleep_mass_change', 'kernel')
    _kernel_check(frame, actual)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_mass_change import kernel as device

    frame = _frame(name)
    model, data = device.bind(**frame)
    kernel = device.build(model)
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['Vector'] and report['instructions']['Scalar']
        batches.append(outputs)
    fields = {}
    for key, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, key)
        values = np.concatenate(parts)[:data.nenv].reshape(host.shape)
        if host.dtype == bool:
            assert values.dtype == np.int32 and np.isin(values, [0, 1]).all()
        else:
            assert values.dtype == np.float32
        fields[key] = values.astype(host.dtype, copy=False)
    _kernel_check(frame, data.replace(**fields))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1):
    shape = (nenv, 8)

    def field(value, kind=dtype):
        return np.broadcast_to(np.asarray(value, kind), shape + np.shape(value)).copy()

    labels = np.tile(np.array([17, 3, 17, 17, 3, -1, -1, 9], np.int32), (nenv, 1))
    dynamic = field(True, bool)
    dynamic[:, 3] = False
    return dict(body_island=labels, dynamic=dynamic, quiet_time=field(2), asleep=field(True, bool),
                xpos=field([4, -3, 2]), xquat=field([1, 0, 0, 0]), velocity=field([1, 2, -1]),
                omega=field([2, 1, 3]), body_mass=field(2), body_ipos=field([0, 0, 0]),
                body_inertia=field([2, 3, 4]), selected=field(False, bool), new_mass=field(4),
                new_ipos=field([0, 0, 0]), new_inertia=field([2, 3, 4]), preserve_momentum=field(True, bool))


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(np.float64))
    return matrix.reshape(3, 3)


def _check(actual, reference, dtype, scale=None):
    if scale is None:
        scale = np.abs(reference)
    ratio = np.abs(actual - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
    assert np.all(ratio <= 1), (actual, reference, ratio)
    return ratio.max()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_world_origin(dtype, nenv):
    data = _case(dtype, nenv)
    rng = np.random.default_rng(3900 + nenv)
    shape = data['body_mass'].shape
    for name in ('body_mass', 'new_mass', 'body_inertia', 'new_inertia'):
        data[name][:] = rng.uniform(1, 1.9, data[name].shape)
    for name in ('velocity', 'omega', 'xpos', 'body_ipos', 'new_ipos'):
        data[name][:] = rng.uniform(-1, 1, data[name].shape)
    for name in ('xquat', 'body_iquat'):
        quat = rng.normal(size=(*shape, 4))
        data[name] = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(dtype)
    for name in ('asleep', 'preserve_momentum', 'selected'):
        data[name][:] = rng.random(shape) < 0.65
    data['quiet_time'][:] = rng.random(shape)
    data['selected'][0, 0] = data['preserve_momentum'][0, 0] = True
    for labels in data['body_island']:
        rng.shuffle(labels)
    before = {key: value.copy() for key, value in data.items()}
    result = sleep_mass_change.run(**data)
    for key, value in data.items():
        np.testing.assert_array_equal(value, before[key], strict=True)
    for value in result:
        assert value.dtype == (bool if value.dtype.kind == 'b' else dtype)
    changed = data['selected'] & data['dynamic']
    np.testing.assert_array_equal(result.changed, changed, strict=True)
    assert not result.bad.any()
    wake = np.zeros_like(changed)
    for env, body in zip(*np.nonzero(changed), strict=True):
        labels = data['body_island'][env]
        wake[env, body] = True
        if labels[body] >= 0:
            for other in np.flatnonzero(data['dynamic'][env]):
                if labels[other] == labels[body]:
                    wake[env, other] = True
    np.testing.assert_array_equal(result.wake, wake, strict=True)
    np.testing.assert_array_equal(result.quiet_time, np.where(wake, 0, data['quiet_time']), strict=True)
    np.testing.assert_array_equal(result.asleep, data['asleep'] & ~wake, strict=True)
    for name in ('mass', 'ipos', 'inertia'):
        expected = data['body_' + name].copy()
        expected[changed] = data['new_' + name][changed]
        np.testing.assert_array_equal(getattr(result, 'body_' + name), expected, strict=True)
    keep = changed & data['preserve_momentum']
    for name in ('velocity', 'omega', 'xpos'):
        untouched = ~changed if name == 'xpos' else ~keep
        np.testing.assert_array_equal(getattr(result, name)[untouched], data[name][untouched], strict=True)

    ratios = []
    for index in np.ndindex(shape):
        rotation = _rotation(data['xquat'][index])
        axes = rotation @ _rotation(data['body_iquat'][index])
        origin = data['xpos'][index] - rotation @ data['body_ipos'][index]
        center = origin + rotation @ result.body_ipos[index]
        old = axes @ np.diag(data['body_inertia'][index]) @ axes.T
        world = axes @ np.diag(result.body_inertia[index]) @ axes.T
        ratios.append(_check(result.inertia[index], world, dtype))
        ratios.append(_check(result.xpos[index], center, dtype))
        if not keep[index]:
            continue
        momentum = float(data['body_mass'][index]) * data['velocity'][index].astype(float)
        orbital = np.cross(data['xpos'][index], momentum)
        spin = old @ data['omega'][index]
        angular = orbital + spin
        expected_spin = angular - np.cross(center, momentum)
        expected_omega = np.linalg.solve(world, expected_spin)
        ratios.append(_check(result.velocity[index], momentum / result.body_mass[index], dtype))
        ratios.append(_check(result.omega[index], expected_omega, dtype))
        after = float(result.body_mass[index]) * result.velocity[index].astype(float)
        after_angular = np.cross(result.xpos[index], after) + world @ result.omega[index]
        ratios.append(_check(after, momentum, dtype))
        ratios.append(_check(after_angular, angular, dtype, np.abs(orbital) + np.abs(spin)))


@pytest.mark.parametrize('edit', ['mass', 'ipos', 'inertia'])
def test_single_edit(dtype, edit):
    data = _case(dtype)
    data['selected'][0, 0] = True
    data['new_mass'][:] = 2
    if edit == 'mass':
        data['new_mass'][0, 0] = 4
    elif edit == 'ipos':
        data['new_ipos'][0, 0] = [0, 1, 0]
    else:
        data['new_inertia'][0, 0] = [4, 4, 4]
    result = sleep_mass_change.run(**data)
    np.testing.assert_array_equal(result.wake, [[True, False, True, False, False, False, False, False]])
    np.testing.assert_array_equal(result.velocity[0, 0], [0.5, 1, -0.5] if edit == 'mass' else [1, 2, -1])
    expected = {'mass': [2, 1, 3], 'ipos': [3, 1, 3.5], 'inertia': [1, 0.75, 3]}
    _check(result.omega[0, 0], np.array(expected[edit]), dtype)


@pytest.mark.parametrize(('name', 'bad_value'), [
    ('mass', 0), ('mass', -1), ('mass', np.nan), ('mass', np.inf),
    ('ipos', [0, -np.inf, 1]), ('ipos', [np.nan, 0, 0]), ('inertia', [1, 2, 4]),
    ('inertia', [0, 1, 1]), ('inertia', [2, -1, 2]), ('inertia', [1, 1, np.nan]),
])
def test_atomic_rejection(dtype, name, bad_value):
    data = _case(dtype)
    data['selected'][0, [0, 1, 3, 7]] = True
    data['body_mass'][0, 7] = 0
    data['new_ipos'][:] = [1, 2, 3]
    data['new_inertia'][:] = [5, 2, 3]
    data['new_' + name][0, [0, 2, 3, 7]] = bad_value
    result = sleep_mass_change.run(**data)
    np.testing.assert_array_equal(result.bad, [[True, False, False, False, False, False, False, False]])
    np.testing.assert_array_equal(np.flatnonzero(result.changed), [1])
    np.testing.assert_array_equal(np.flatnonzero(result.wake), [1, 4])
    for key in ('body_mass', 'body_ipos', 'body_inertia', 'xpos', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, key)[~result.changed], data[key][~result.changed], strict=True)
    np.testing.assert_array_equal(result.inertia[0, 0], np.diag([2, 3, 4]))
    np.testing.assert_array_equal(result.quiet_time[~result.wake], data['quiet_time'][~result.wake])
    np.testing.assert_array_equal(result.asleep, ~result.wake)


def test_noop_and_singleton(dtype):
    data = _case(dtype)
    data['selected'][:] = True
    data['new_mass'][:] = data['body_mass']
    data['new_mass'][0, 5] = 3
    data['preserve_momentum'][:] = False
    result = sleep_mass_change.run(**data)
    np.testing.assert_array_equal(np.flatnonzero(result.wake), [5])
    np.testing.assert_array_equal(result.velocity, data['velocity'], strict=True)
    np.testing.assert_array_equal(result.omega, data['omega'], strict=True)
    data['body_mass'] = result.body_mass
    data['quiet_time'][:] = 1
    replay = sleep_mass_change.run(**data)
    assert not (replay.changed | replay.wake | replay.bad).any()
    np.testing.assert_array_equal(replay.quiet_time, data['quiet_time'], strict=True)


def test_overflow_and_valid_neighbor(dtype):
    data = _case(dtype)
    data['selected'][0, [0, 2]] = True
    data['new_mass'][0, 0] = np.finfo(dtype).tiny / 2
    data['new_ipos'][0, 0] = [1, 0, 1]
    data['new_inertia'][0, 0] = [3, 3, 3]
    data['asleep'][0, 2] = False
    result = sleep_mass_change.run(**data)
    np.testing.assert_array_equal(np.flatnonzero(result.bad), [0])
    np.testing.assert_array_equal(np.flatnonzero(result.changed), [2])
    np.testing.assert_array_equal(np.flatnonzero(result.wake), [0, 2])
    np.testing.assert_array_equal(result.quiet_time[result.wake], 0)
    for key in ('body_mass', 'body_ipos', 'body_inertia', 'xpos', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, key)[0, 0], data[key][0, 0], strict=True)
