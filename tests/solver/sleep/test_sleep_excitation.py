"""Exercise the same sleep-island trajectories on both NKI execution levels.

Then independent body and island checks for the external wake decision.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_excitation import reference as numpy_ref
from neuron_sim.solver.sleep.sleep_excitation import reference as sleep_excitation

EPS = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda kernel, args: kernel.simulate_batch(*args)

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled as compiled_support

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiled_support.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _execute(kernel, launch, data, history):
    nenv, nisland, nbody = data['members'].shape
    ports = SimpleNamespace(nenv=nenv, **data)
    for name in ('dt', 'decay', 'single_limit', 'accumulated_limit'):
        setattr(ports, name, np.full(nenv, data[name], np.float32))
    if history is None:
        history = (np.zeros_like(data['members']), np.zeros((nenv, nisland), np.float32))
    ports.old_members, ports.old_activity = history
    batches = [launch(kernel, args) for args in kernel.batches(ports)]
    batch = 128 * kernel.G
    assert len(batches) == (nenv + batch - 1) // batch
    shapes = [(nbody, 6), (nisland,), (nisland,), (nbody,), (nisland, nbody), (nisland,)]
    values = []
    for index, (parts, shape) in enumerate(zip(zip(*batches, strict=True), shapes, strict=True)):
        value = np.concatenate(parts).reshape(-1, *shape)[:nenv]
        assert value.dtype == (np.int32 if index in (2, 3, 4) else np.float32)
        values.append(value)
    return numpy_ref.Excitation(*values[:4], numpy_ref.History(*values[4:]))


def _check(actual, expected, data, previous):
    for name, got, ref in [('delta', actual.delta_qvel, expected.delta_qvel),
                           ('load', actual.island_load, expected.island_load),
                           ('activity', actual.history.activity, expected.history.activity)]:
        error = np.abs(got.astype(np.float64) - ref)
        ratio = error / (EPS * (1 + np.abs(ref.astype(np.float64))))
        assert ratio.max() <= 1, name
        np.testing.assert_array_equal(got[ref == 0], 0)
    np.testing.assert_array_equal(actual.reason, expected.reason)
    np.testing.assert_array_equal(actual.wake, expected.wake)
    np.testing.assert_array_equal(actual.history.members, expected.history.members)
    inherited = numpy_ref._inherit(expected.history.members, previous, np.float32)
    total = data['decay'] * inherited + expected.island_load
    near = 0
    for quantity, name in [(expected.island_load, 'single_limit'), (total, 'accumulated_limit')]:
        limit = data[name]
        near += np.count_nonzero(np.abs(quantity - limit) < EPS * (limit + 1))
    assert near * 100 <= 2 * total.size


def _kernel_case(nenv):
    shape = (nenv, 5)
    members = np.zeros((nenv, 3, 5), bool)
    members[:, 0, :2] = True
    members[:, 1, 2:4] = True
    return dict(members=members, asleep=np.ones(shape, bool), fixed=np.zeros(shape, bool),
                xpos=np.zeros((*shape, 3), np.float32), point=np.zeros((*shape, 3), np.float32),
                xfrc_applied=np.zeros((*shape, 6), np.float32), inv_mass=np.ones(shape, np.float32),
                inv_inertia=np.broadcast_to(np.eye(3, dtype=np.float32), (*shape, 3, 3)).copy(),
                dt=0.25, decay=0.75, single_limit=1.5, accumulated_limit=2.25)


@pytest.mark.simulator
def test_single_body_decay(launch):
    from neuron_sim.solver.sleep.sleep_excitation import kernel as sleep_excitation

    data = _kernel_case(7)
    for name, value in data.items():
        if isinstance(value, np.ndarray):
            data[name] = value[:, :1, :1] if name == 'members' else value[:, :1]
    data['xfrc_applied'][:, 0, 0] = np.arange(7)
    data['dt'] = 0.125
    data['decay'] = 0.5
    data['accumulated_limit'] = 1.2
    prior = numpy_ref.History(data['members'].copy(), np.ones((7, 1), np.float32))
    kernel = sleep_excitation.build(nbody=1, nisland=1, G=2)
    actual = _execute(kernel, launch, data, prior)
    _check(actual, numpy_ref.run(**data, history=prior), data, prior)
    np.testing.assert_array_equal(actual.reason[:, 0], [0, 0, 0, 0, 0, 0, 2])


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv,steps', [
    ('weak', 1, 5), ('torque', 7, 1), ('fixed', 7, 1), ('inactive', 1, 2), ('swap', 7, 2),
    ('replace', 7, 2), ('split_merge', 1, 2), ('tail', 129, 1), ('mixed', 129, 2),
])
def test_excitation(launch, case, nenv, steps):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_excitation import kernel as sleep_excitation

    data = _kernel_case(nenv)
    kernel = sleep_excitation.build(nbody=5, nisland=3)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    force = data['xfrc_applied']
    members = data['members']
    rng = np.random.default_rng(119)
    previous = history = None
    for step in range(steps):
        if case == 'weak':
            force[:, 0, 0] = 3
        elif case == 'torque':
            force[:, 0, 3:] = [3, -4, 2]
            force[:, 2, 4] = 10
            data['inv_inertia'][:, 0] = [[2, 0.5, 0], [0.5, 1, 0.25], [0, 0.25, 2]]
        elif case == 'fixed':
            data['fixed'][:, [0, 2, 3]] = True
            data['asleep'][:, 0] = False
            force[:, [0, 2, 3]] = np.nan
            force[:, 1, 2] = 7
            force[:, 4, 0] = 20
        elif case == 'inactive':
            force[:, :4, 0] = 5 if step else 2
            if step:
                data['asleep'][:, 1] = False
                members[:, 1] = False
        elif case in ('swap', 'replace', 'split_merge'):
            force[:, 0, 1] = 4
            force[:, 2, 0] = -2
            if step:
                if case == 'swap':
                    members[:] = np.roll(members, 1, axis=1)
                elif case == 'replace':
                    members[:, :, [1, 3]] = members[:, :, [3, 1]]
                else:
                    members[:, 0, 1] = False
                    members[:, 1, 1] = True
        elif case == 'tail':
            force[:, 0, 0] = np.linspace(0, 4, nenv)
            force[-1, 0, 0] = 6
            force[-1, 2, 0] = 9
        else:
            members[:] = rng.integers(-1, 3, (nenv, 1, 5)) == np.arange(3)[None, :, None]
            data['fixed'][:] = rng.random((nenv, 5)) < 0.15
            data['asleep'][:] = rng.random((nenv, 5)) < 0.8
            for field in ('xpos', 'point', 'xfrc_applied'):
                data[field][:] = rng.normal(size=data[field].shape)
            data['inv_mass'][:] = rng.uniform(0.1, 2, (nenv, 5))
            matrix = rng.normal(size=(nenv, 5, 3, 3)).astype(np.float32) * 0.5
            data['inv_inertia'][:] = matrix @ matrix.swapaxes(-1, -2)
        expected = numpy_ref.run(**data, history=previous)
        actual = _execute(kernel, launch, data, history)
        _check(actual, expected, data, previous)
        previous, history = expected.history, actual.history
        if case == 'weak':
            assert actual.reason[0, 0] == (2 if step == 4 else 0)
        if case == 'tail':
            np.testing.assert_array_equal(actual.reason[-1], [1, 3, 0])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1, nbody=4):
    shape = (nenv, nbody)
    return dict(
        members=np.broadcast_to(np.eye(nbody, dtype=bool), (*shape, nbody)).copy(),
        asleep=np.ones(shape, bool), fixed=np.zeros(shape, bool),
        xpos=np.zeros((*shape, 3), dtype), point=np.zeros((*shape, 3), dtype),
        xfrc_applied=np.zeros((*shape, 6), dtype), inv_mass=np.ones(shape, dtype),
        inv_inertia=np.broadcast_to(np.eye(3, dtype=dtype), (*shape, 3, 3)).copy(),
        dt=0.5, decay=0.75, single_limit=4, accumulated_limit=6,
    )


def test_offset_and_free_torque(dtype):
    data = _case(dtype)
    data['xpos'][:] = [3, 4, 5]
    data['point'][:] = [3, 6, 5]
    data['inv_inertia'][:] = [[3, 0, 1], [0, 2, 0], [1, 0, 2]]
    data['inv_mass'][:] = 0.5
    data['xfrc_applied'][0] = [[2, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 4],
                               [0, 0, 0, 0, -5, 0], [0, 6, 0, 0, 0, 0]]
    result = sleep_excitation.run(**data)
    np.testing.assert_array_equal(result.delta_qvel[0], [[0.5, 0, 0, -2, 0, -4], [0.5, 0, 0, 0, 0, 0],
                                                         [0, 0, 0, 0, -5, 0], [0, 1.5, 0, 0, 0, 0]])
    np.testing.assert_array_equal(result.island_load, [[4.5, 0.5, 5, 1.5]])
    np.testing.assert_array_equal(result.reason, [[1, 0, 1, 0]])


def test_opposing_loads_and_reset(dtype):
    data = _case(dtype)
    data['members'][0, 1] = False
    data['members'][0, 0, 1] = True
    data['xfrc_applied'][0, :, 0] = [5, -5, 14, 1]
    result = sleep_excitation.run(**data)
    np.testing.assert_array_equal(result.reason, [[1, 0, 3, 0]])
    np.testing.assert_array_equal(result.wake, [[True, True, True, False]])
    np.testing.assert_array_equal(result.history.activity, [[0, 0, 0, 0.5]])
    data['xfrc_applied'].fill(0)
    after = sleep_excitation.run(**data, history=result.history)
    assert not after.wake.any()
    np.testing.assert_array_equal(after.history.activity, [[0, 0, 0, 0.375]])


@pytest.mark.parametrize(('decay', 'expected'), [(0, [2, 2, 2, 2]), (0.75, [2, 3.5, 4.625, 5.46875]),
                                               (1, [2, 4, 0, 2])])
def test_persistent(dtype, decay, expected):
    data = _case(dtype, nbody=1)
    data.update(decay=decay, accumulated_limit=5.75)
    data['xfrc_applied'][0, 0, 3] = 4
    history = None
    for value in expected:
        result = sleep_excitation.run(**data, history=history)
        history = result.history
        assert history.activity.item() == value
        assert result.reason.item() == (2 if value == 0 else 0)
        assert result.wake.item() == (value == 0)


def test_gap_and_active_reset(dtype):
    data = _case(dtype, nbody=2)
    data['xfrc_applied'][0, :, 0] = 6
    prior = sleep_excitation.run(**data).history
    data['xfrc_applied'].fill(0)
    data['asleep'][0, 1] = False
    gap = sleep_excitation.run(**data, history=prior)
    np.testing.assert_array_equal(gap.history.activity, [[2.25, 0]])
    data['asleep'].fill(True)
    data['xfrc_applied'][0, :, 0] = 6
    data['accumulated_limit'] = 4.5
    result = sleep_excitation.run(**data, history=gap.history)
    np.testing.assert_array_equal(result.reason, [[2, 0]])
    np.testing.assert_array_equal(result.history.activity, [[0, 3]])


def test_fixed_and_active(dtype):
    data = _case(dtype)
    data['xfrc_applied'][..., 0] = 4
    prior = sleep_excitation.run(**data).history
    data['fixed'][0, :2] = True
    data['asleep'][0, [0, 2]] = False
    data['members'][0] = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 0]]
    data['xfrc_applied'][0, :2] = np.nan
    data['xfrc_applied'][0, 2:, 0] = 50
    result = sleep_excitation.run(**data, history=prior)
    assert not result.delta_qvel[0, :2].any()
    assert not result.wake.any() and not result.reason.any() and not result.history.activity.any()
    data['members'][0, 2, 3] = False
    data['members'][0, 0, 3] = True
    result = sleep_excitation.run(**data, history=result.history)
    np.testing.assert_array_equal(result.wake, [[False, False, False, True]])


def test_slot_reuse_and_split(dtype):
    data = _case(dtype)
    data.update(decay=1, accumulated_limit=3.5)
    data['members'][0] = [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
    data['xfrc_applied'][0, :, 0] = [4, 0, 4, 1]
    prior = sleep_excitation.run(**data).history
    data['members'][0] = [[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 1, 0]]
    data['xfrc_applied'][0, :, 0] = 4, 4, 4, 0
    result = sleep_excitation.run(**data, history=prior)
    np.testing.assert_array_equal(result.reason, [[0, 0, 0, 2]])
    np.testing.assert_array_equal(result.history.activity, [[2, 2, 0, 0]])
    np.testing.assert_array_equal(result.wake, [[False, False, True, False]])
    np.testing.assert_array_equal(prior.activity, [[2, 2, 0.5, 0]])


def test_same_first_member_and_size(dtype):
    data = _case(dtype)
    data['members'][0] = [[1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]]
    data['xfrc_applied'][0, 0, 0] = 7
    prior = sleep_excitation.run(**data).history
    data['members'][0, :, [1, 3]] = data['members'][0, :, [3, 1]]
    result = sleep_excitation.run(**data, history=prior)
    assert not result.wake.any()
    np.testing.assert_array_equal(result.history.activity, [[3.5, 0, 0, 0]])


def test_empty(dtype):
    data = _case(dtype, nenv=7, nbody=0)
    result = sleep_excitation.run(**data)
    result = sleep_excitation.run(**data, history=result.history)
    assert result.delta_qvel.shape == (7, 0, 6)
    assert result.wake.shape == result.reason.shape == result.history.activity.shape == (7, 0)


def _body(data, env, body):
    if data['fixed'][env, body]:
        return [0.] * 6
    force_x, force_y, force_z, tx, ty, tz = map(float, data['xfrc_applied'][env, body])
    arm_x, arm_y, arm_z = (data['point'][env, body].astype(float) - data['xpos'][env, body])
    moment = (tx + arm_y * force_z - arm_z * force_y, ty + arm_z * force_x - arm_x * force_z,
              tz + arm_x * force_y - arm_y * force_x)
    scale = float(data['inv_mass'][env, body]) * data['dt']
    angular = [data['dt'] * sum(float(row[axis]) * moment[axis] for axis in range(3))
               for row in data['inv_inertia'][env, body]]
    return [scale * force_x, scale * force_y, scale * force_z, *angular]


def _reference(data, previous):
    members = data['members']
    delta = np.zeros_like(data['xfrc_applied'], dtype=float)
    load = np.zeros(members.shape[:2])
    activity = np.zeros_like(load)
    reason = np.zeros_like(load, dtype=np.uint8)
    wake = np.zeros_like(data['asleep'])
    following = {}
    near = decisions = 0
    for env, islands in enumerate(members):
        for body in range(delta.shape[1]):
            delta[env, body] = _body(data, env, body)
        for slot, mask in enumerate(islands):
            group = tuple(body for body in np.flatnonzero(mask) if not data['fixed'][env, body])
            instant = sum(math.hypot(*delta[env, body]) for body in group)
            load[env, slot] = instant
            if not group or not all(data['asleep'][env, body] for body in group):
                continue
            total = previous.get((env, group), 0) * data['decay'] + instant
            for value, limit, bit in ((instant, data['single_limit'], 1), (total, data['accumulated_limit'], 2)):
                decisions += 1
                near += int(abs(value - limit) < 16 * np.finfo(np.float32).eps * (limit + 1))
                if value >= limit:
                    reason[env, slot] |= bit
            if reason[env, slot]:
                for body in group:
                    wake[env, body] = True
            else:
                following[env, group] = activity[env, slot] = total
    return following, (delta, load, activity), reason, wake, near, decisions


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_trajectory(dtype, nenv):
    rng = np.random.default_rng(1900 + nenv)
    data = _case(dtype, nenv, 6)
    data.update(dt=0.125, single_limit=0.91, accumulated_limit=1.45)
    shape = data['fixed'].shape
    data['fixed'][:] = rng.random(shape) < 0.15
    data['inv_mass'][:] = rng.integers(1, 9, shape) / 4
    data['inv_inertia'][:] = [[1, 0.25, 0], [0.25, 1.5, -0.5], [0, -0.5, 1]]
    history, previous = None, {}
    worst = near = decisions = 0
    for frame in range(16):
        if frame % 4 == 0:
            labels = rng.integers(0, 4, shape)
            data['members'][:] = labels[:, None, :] == np.arange(6)[None, :, None]
        data['members'] = np.roll(data['members'], 1, axis=1)
        data['asleep'][:] = rng.random(shape) > 0.1
        for name in ('xpos', 'point', 'xfrc_applied'):
            data[name][:] = rng.integers(-8, 9, data[name].shape) / 8
        previous, expected, reason, wake, count, checks = _reference(data, previous)
        near += count
        decisions += checks
        result = sleep_excitation.run(**data, history=history)
        history = result.history
        np.testing.assert_array_equal(history.members, data['members'] & ~data['fixed'][:, None, :])
        np.testing.assert_array_equal(result.reason, reason)
        np.testing.assert_array_equal(result.wake, wake)
        for actual, reference in zip((result.delta_qvel, result.island_load, history.activity), expected, strict=True):
            assert actual.dtype == dtype and actual.shape == reference.shape
            ratio = np.abs(actual - reference) / (16 * np.finfo(dtype).eps * (np.abs(reference) + 1))
            assert np.all(ratio <= 1)
            worst = max(worst, ratio.max())
    assert near <= 0.01 * decisions
