"""Exercise identical float32 frame transitions on both NKI execution levels."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.noslip.noslip_sleep.reference import run
from neuron_sim.solver.noslip.noslip_sleep.reference import run as kernel_reference
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, pairs, nbody=5, nenv=1, width=2):
    bodies = (nenv, nbody)
    slots = (nenv, len(pairs))
    dynamic = np.ones(bodies, bool)
    dynamic[:, 0] = False
    rows = np.zeros((*slots, 2, nbody, width), dtype)
    for slot, (left, right) in enumerate(pairs):
        rows[:, slot, :, left, :2] = -np.eye(2)
        rows[:, slot, :, right, :2] = np.eye(2)
    rows = rows.reshape(*slots, 2, nbody * width)
    return dict(body_island=np.full(bodies, -1, np.int32), dynamic=dynamic, asleep=dynamic.copy(),
                quiet_time=np.full(bodies, 3, dtype), qvel=np.zeros((*bodies, width), dtype),
                body_id=np.tile(np.array(pairs, np.int32).reshape(-1, 2), (nenv, 1, 1)),
                valid=np.ones(slots, bool), normal_impulse=np.full(slots, 4, dtype),
                friction=np.full(slots, 0.5, dtype), jacobian=rows, response=rows.swapaxes(-1, -2).copy(),
                tangent_impulse=np.zeros((*slots, 2), dtype), external_slip=np.zeros((*slots, 2), dtype),
                iterations=3, slip_threshold=np.full(nenv, 0.125, dtype))


def islands(labels, dynamic, pairs, valid):
    neighbors = {body: set() for body in np.flatnonzero(dynamic)}
    for body in neighbors:
        if labels[body] >= 0:
            neighbors[body].update(peer for peer in neighbors if labels[peer] == labels[body])
    for left, right in pairs[valid]:
        if left in neighbors and right in neighbors:
            neighbors[left].add(right)
            neighbors[right].add(left)
    remaining = set(neighbors)
    while remaining:
        pending = [remaining.pop()]
        group = []
        while pending:
            body = pending.pop()
            group.append(body)
            pending.extend(neighbors[body] & remaining)
            remaining.difference_update(neighbors[body])
        yield sorted(group)


def reference(data):
    sleeping = data['asleep'].copy()
    clock = data['quiet_time'].copy()
    velocity = data['qvel'].astype(np.float64)
    nenv, _, width = velocity.shape
    impulse = np.where(data['valid'][..., None], data['tangent_impulse'], 0).astype(np.float64)
    delta = np.zeros_like(impulse)
    request = np.zeros_like(data['valid'])
    participating = np.zeros_like(request)
    near_threshold = 0
    comparisons = 0
    for env in range(nenv):
        dynamic = data['dynamic'][env]
        pairs = data['body_id'][env]
        valid = data['valid'][env]
        for group in islands(data['body_island'][env], dynamic, pairs, valid):
            dofs = [body * width + axis for body in group for axis in range(width)]
            speed = velocity[env, group].copy()
            speed[sleeping[env, group]] = 0
            speed = speed.ravel()
            contacts = []
            for slot in np.flatnonzero(valid):
                ends = [body for body in pairs[slot] if body in group]
                if not ends:
                    continue
                rows = data['jacobian'][env, slot][:, dofs].astype(float)
                columns = data['response'][env, slot][dofs].astype(float)
                bias = data['external_slip'][env, slot].astype(float)
                block = rows @ columns
                radius = float(data['normal_impulse'][env, slot]) * float(data['friction'][env, slot])
                usable = block[0, 0] > 0 and np.linalg.det(block) > 0
                if usable and data['iterations'] and radius > 0:
                    magnitude = np.linalg.norm(rows @ speed + bias)
                    threshold = float(data['slip_threshold'][env])
                    request[env, slot] = magnitude > threshold
                    near_threshold += int(abs(magnitude - threshold) < 16 * np.finfo(np.float32).eps * (1 + threshold))
                    comparisons += 1
                contacts.append((slot, ends, rows, columns, bias, radius, usable))
            if any(request[env, contact[0]] for contact in contacts):
                sleeping[env, group] = False
                clock[env, group] = 0
            moving = [body for body in group if not sleeping[env, body]]
            work = []
            for slot, ends, rows, columns, bias, radius, usable in contacts:
                if not all(body in moving for body in ends):
                    continue
                columns[np.repeat(sleeping[env, group], width)] = 0
                block = rows @ columns
                if not usable or np.linalg.det(block) <= 0:
                    impulse[env, slot] = 0
                    continue
                work.append((slot, rows, columns, bias, radius, np.linalg.inv(block)))
            for _ in range(data['iterations']):
                for slot, rows, columns, bias, radius, inverse in work:
                    participating[env, slot] = radius > 0
                    old = impulse[env, slot].copy()
                    trial = old - inverse @ (rows @ speed + bias)
                    length = np.linalg.norm(trial)
                    if length > radius:
                        trial *= radius / length
                    speed += columns @ (trial - old)
                    impulse[env, slot] = trial
                    delta[env, slot] = trial - data['tangent_impulse'][env, slot]
            for index, body in enumerate(group):
                if body in moving:
                    velocity[env, body] = speed.reshape(-1, width)[index]
    if data['qvel'].dtype == np.float32:
        assert 100 * near_threshold <= comparisons
    return dict(request=request, wake=data['asleep'] & ~sleeping, active=data['dynamic'] & ~sleeping,
                asleep=sleeping, quiet_time=clock, participating=participating, delta_impulse=delta,
                tangent_impulse=impulse, qvel=velocity)


def check(data):
    expected = reference(data)
    saved = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    result = run(**data)
    for name, original in saved.items():
        np.testing.assert_array_equal(data[name], original)
    dtype = data['qvel'].dtype
    ratios = []
    for name, target in expected.items():
        actual = getattr(result, name)
        assert actual.dtype == (bool if target.dtype == bool else dtype)
        if name in ('qvel', 'tangent_impulse', 'delta_impulse'):
            bound = 16 * np.finfo(dtype).eps * (1 + np.abs(target))
            ratios.append(np.max(np.abs(actual - target) / bound, initial=0))
            assert ratios[-1] <= 1, (name, ratios[-1])
        else:
            np.testing.assert_array_equal(actual, target)
    frozen = ~expected['active']
    assert result.qvel[frozen].tobytes() == data['qvel'][frozen].tobytes()
    idle = ~expected['participating']
    for name in ('delta_impulse', 'tangent_impulse'):
        np.testing.assert_array_equal(getattr(result, name)[idle], expected[name][idle])
    return result


@pytest.mark.parametrize('pairs', [[], [(0, 1)], [(1, 2)], [(0, 1), (1, 2), (2, 0)]])
def test_static_support(dtype, pairs):
    data = scene(dtype, pairs)
    data['qvel'][:] = [17, -9]
    data['tangent_impulse'][:] = [0.5, -0.25]
    result = check(data)
    assert not result.request.any() and not result.active.any()
    np.testing.assert_array_equal(result.tangent_impulse, data['tangent_impulse'])


def test_frozen_support(dtype):
    data = scene(dtype, [(0, 1), (2, 0)])
    data['qvel'][:] = [-0.0, 23]
    data['external_slip'][0, 0] = [3, 4]
    data['response'][0, 0, 4:6] = 27
    result = check(data)
    np.testing.assert_array_equal(result.wake, [[False, True, False, False, False]])
    assert result.qvel[0, 1, 0] < 0 and result.qvel[0, 1, 1] < 0


def test_external_slip_two_sleepers(dtype):
    data = scene(dtype, [(1, 2)])
    data['external_slip'][0, 0] = [2, -1]
    result = check(data)
    np.testing.assert_array_equal(result.wake, [[False, True, True, False, False]])
    np.testing.assert_array_equal(result.qvel[0, 1], -result.qvel[0, 2])


@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_moving_peer_chain(dtype, iterations):
    data = scene(dtype, [(3, 4), (2, 3), (1, 2)], nbody=7)
    data['iterations'] = iterations
    data['body_island'][0, [4, 5]] = 31
    data['asleep'][0, 1] = False
    data['qvel'][0, 1] = [3, 1]
    result = check(data)
    assert result.wake.sum() == (4 if iterations else 0)
    assert result.request.sum() == (1 if iterations else 0)
    assert result.participating.sum() == (3 if iterations else 0)
    assert bool(result.qvel[0, 4, 0]) == (iterations >= 3)


@pytest.mark.parametrize('kind', ['threshold', 'friction', 'normal_impulse', 'singular', 'invalid', 'idle_peer',
                                  'cancelled'])
def test_no_request(dtype, kind):
    data = scene(dtype, [(1, 2)], nenv=129 if kind == 'threshold' else 1)
    data['external_slip'][:] = [1, 0]
    if kind == 'threshold':
        data['slip_threshold'][:] = np.linspace(1, 2, 129)
    elif kind == 'cancelled':
        data['asleep'][0, 1] = False
        data['qvel'][0, 1] = [1, 0]
    elif kind == 'singular':
        data['response'][..., 1] = 0
    elif kind == 'invalid':
        data['valid'][:] = False
        data['body_id'][:] = [-1, 999]
        for field in ('jacobian', 'response', 'external_slip', 'tangent_impulse'):
            data[field][:] = np.nan
    elif kind == 'idle_peer':
        data['asleep'][0, 1] = False
        data['external_slip'][:] = 0
    else:
        data[kind][:] = 0
    result = check(data)
    assert not result.wake.any() and not result.request.any()


def test_unloaded_link_and_disabled_bridge(dtype):
    data = scene(dtype, [(1, 2), (2, 3), (3, 4)])
    data['normal_impulse'][0, 1] = 0
    data['valid'][0, 2] = False
    data['external_slip'][0, 0] = [0.1, -0.1]
    result = check(data)
    np.testing.assert_array_equal(result.wake, [[False, True, True, True, False]])
    np.testing.assert_array_equal(result.participating, [[True, False, False]])


def test_bad_endpoint(dtype):
    data = scene(dtype, [(0, 1)])
    data['body_id'][0, 0, 0] = -1
    with pytest.raises(ValueError, match='endpoint'):
        run(**data)


def test_three_frames(dtype):
    data = scene(dtype, [(0, 1), (1, 2), (2, 3)])
    data['valid'][0, 2] = False
    data['external_slip'][0, 0] = [1, 0]
    for frame, count in enumerate((2, 1, 0)):
        if frame == 1:
            data['external_slip'][:] = 0
            data['valid'][0, 2] = True
        if frame == 2:
            data['friction'][0, 0] = 0
        result = check(data)
        assert result.wake.sum() == count
        for field in ('asleep', 'quiet_time', 'tangent_impulse', 'qvel'):
            data[field] = getattr(result, field)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_batch(dtype, nenv):
    rng = np.random.default_rng(1049)
    data = scene(dtype, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (0, 6)], 7, nenv, 6)
    for name in ('qvel', 'external_slip', 'tangent_impulse'):
        data[name][:] = rng.uniform(-0.4, 0.4, data[name].shape)
    data['valid'][:] = rng.random(data['valid'].shape) > 0.15
    data['asleep'] &= rng.random(data['asleep'].shape) > 0.3
    data['body_island'][::2, 3:5] = 8
    data['normal_impulse'][:] = rng.uniform(0.2, 1.5, data['valid'].shape)
    data['slip_threshold'][:] = rng.uniform(0.05, 0.35, nenv)
    rows = data['jacobian'].reshape(nenv, 6, 2, 7, 6)
    rows[..., 3:] = rows[..., :1] * rng.uniform(-0.5, 0.5, rows[..., 3:].shape)
    data['response'][:] = data['jacobian'].swapaxes(-1, -2) * rng.uniform(0.7, 1.3, (nenv, 1, 42, 1))
    check(data)


STATE = ('qvel', 'asleep', 'quiet_time', 'tangent_impulse')


def _frame(case, nenv):
    pairs = [(1, 2), (2, 3)] if case in ('chain', 'relay', 'mixed', 'frames') else [(0, 1)]
    if case == 'sleepers':
        pairs = [(1, 2)]
    data = scene(np.float32, pairs, nbody=5, nenv=nenv)
    data['iterations'] = 2 if len(pairs) > 1 else 1
    data['external_slip'][:, 0] = [3, -4]
    data['tangent_impulse'][:] = [0.25, -0.125]
    data['qvel'][:] = [0.375, -0.5]
    selected = np.ones(nenv, bool)
    if case == 'chain':
        data['body_island'][:, 3:] = 12
        data['external_slip'][:] = 0
        data['asleep'][:, 1] = False
    elif case == 'relay':
        data['normal_impulse'][:, 1] = 0
        data['body_island'][:, 3:] = 16777217
        data['body_island'][::2, 4] = 16777216
        data['valid'][1::3, 1] = False
    elif case == 'threshold':
        data['slip_threshold'][:] = np.linspace(4, 6, nenv)
    elif case == 'release':
        data['asleep'][:, 1] = False
        data['friction'][::2] = 0
        data['normal_impulse'][1::2] = 0
    elif case == 'singular':
        data['response'][..., 1] = 0
        data['asleep'][::2, 1] = False
    elif case == 'empty':
        data['valid'][:] = False
        data['body_id'][:] = [-1, 999]
        for name in ('jacobian', 'response', 'external_slip', 'tangent_impulse'):
            data[name][:] = np.nan
    elif case == 'zero':
        data['iterations'] = 0
        data['asleep'][::2, 1] = False
    elif case == 'partial':
        data['asleep'][:, 1] = False
        data['body_island'][:, 1:3] = 7
        data['slip_threshold'][:] = 10
        data['jacobian'][:, 0, :, 4:6] = np.eye(2)
        data['response'][:] = data['jacobian'].swapaxes(-1, -2)
    elif case == 'mixed':
        rng = np.random.default_rng(149)
        for name in ('qvel', 'external_slip', 'tangent_impulse'):
            data[name][:] = rng.uniform(-0.8, 0.8, data[name].shape)
        data['valid'][::4, 1] = False
        data['asleep'] &= rng.random(data['asleep'].shape) > 0.3
        data['normal_impulse'][:] = rng.uniform(0.2, 1.5, data['valid'].shape)
        data['body_island'][::2, 3:] = 8
        data['jacobian'][:, :, 1] += 0.25 * data['jacobian'][:, :, 0]
        data['response'][:] = data['jacobian'].swapaxes(-1, -2) * rng.uniform(0.7, 1.3, (nenv, 1, 10, 1))
        selected[::3] = False
    elif case == 'frames':
        data['valid'][:, 1] = False
        selected[1::2] = False
    return data, selected


def _check(data, selected, result):
    expected = kernel_reference(**data)
    worst = 0.
    for name, target in expected._asdict().items():
        actual = getattr(result, name)
        assert actual.shape == target.shape and actual.dtype == target.dtype
        target[~selected] = data[name][~selected] if name in STATE else 0
        if name in STATE:
            assert actual[~selected].tobytes() == data[name][~selected].tobytes()
        if name not in ('qvel', 'tangent_impulse', 'delta_impulse'):
            np.testing.assert_array_equal(actual, target, err_msg=name)
            continue
        exact = ~expected.active if name == 'qvel' else ~expected.participating
        assert actual[exact].tobytes() == target[exact].tobytes(), name
        np.testing.assert_array_equal(actual[~np.isfinite(target)], target[~np.isfinite(target)])
        values = target.astype(np.float64)
        ratio = abs(actual - values) / (16 * np.finfo(np.float32).eps * (1 + abs(values)))
        ratio[~np.isfinite(values)] = 0
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max())


def _launch(kernel, args, level, folder):
    from nki import _config

    from tests.support import kernel_contract_checks as _testing

    if level == 'nki':
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        outputs, seconds, counts = compile_program(kernel, args, folder)
    report = resources(folder)
    assert counts['TENSOR_TENSOR'] > 0
    assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
    assert 0 < report['instructions']['DMA'] <= kernel.instructions['DMA']
    return outputs


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case, nenv', [('sleepers', 1), ('chain', 1), ('relay', 7), ('threshold', 129),
                                       ('release', 7), ('singular', 7), ('empty', 1), ('zero', 7),
                                       ('partial', 7), ('mixed', 129), ('frames', 7)])
def test_frame(level, case, nenv, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.noslip.noslip_sleep import kernel as noslip_sleep

    data, selected = _frame(case, nenv)
    kernel = noslip_sleep.build(nbody=5, width=2, nslot=data['valid'].shape[1], iterations=data['iterations'])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == 24
    for frame in range(3 if case == 'frames' else 1):
        if frame:
            pairs = [(0, 3), (3, 4)] if frame == 1 else [(0, 1), (0, 4)]
            changed = scene(np.float32, pairs, nbody=5, nenv=nenv)
            for name in ('jacobian', 'response', 'body_id', 'valid'):
                data[name] = changed[name]
            data['body_island'][:] = [-1, 13, 12, 12, -1] if frame == 1 else [-1, 8, 8, -1, 8]
            selected[1:] = ~selected[1:]
        inputs = SimpleNamespace(nenv=nenv, selected=selected, **data)
        batches = []
        for index, args in enumerate(kernel.batches(inputs)):
            raw = _launch(kernel, args, level, tmp_path / f'{frame}-{index}')
            batch = []
            for name, field in zip(kernel.writes, raw, strict=True):
                if name in ('request', 'wake', 'active', 'asleep', 'participating'):
                    assert field.dtype == np.int32 and np.isin(field, (0, 1)).all()
                    field = field.astype(bool)
                else:
                    assert field.dtype == np.float32
                shape = data['valid'].shape if name in ('request', 'participating') else data['asleep'].shape
                if name in STATE:
                    shape = data[name].shape
                if name == 'delta_impulse':
                    shape = data['tangent_impulse'].shape
                batch.append(field.reshape(128, *shape[1:]))
            batches.append(batch)
        assert len(batches) == (nenv + 127) // 128
        result = noslip_sleep.NoslipSleepResult(*(np.concatenate(parts)[:nenv]
                                                for parts in zip(*batches, strict=True)))
        _check(data, selected, result)
        if case == 'sleepers':
            np.testing.assert_array_equal(result.wake[0], [False, True, True, False, False])
        if case == 'chain':
            np.testing.assert_array_equal(result.wake[0], [False, False, True, True, True])
        for name in STATE:
            data[name] = getattr(result, name)


@pytest.mark.simulator
def test_nki_empty_capacity():
    from neuron_sim.solver.noslip.noslip_sleep import kernel as noslip_sleep
    from tests.support import kernel_contract_checks as _testing

    data = scene(np.float32, [], nenv=7)
    data['asleep'][::2, 1] = False
    data['qvel'][:] = [1, -2]
    with _testing.simulator_only():
        result = noslip_sleep.run(**data)
    for actual, target in zip(result, kernel_reference(**data), strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)


@pytest.mark.simulator
def test_nki_reject_missing_sweep(monkeypatch):
    from neuron_sim.solver.noslip.noslip_sleep import kernel as noslip_sleep
    from tests.support import kernel_contract_checks as _testing

    data, selected = _frame('sleepers', 1)
    monkeypatch.setattr(noslip_sleep, '_sweep', lambda *args: None)
    with _testing.simulator_only():
        result = noslip_sleep.run(**data, selected=selected)
    with pytest.raises(AssertionError, match='delta_impulse'):
        _check(data, selected, result)
