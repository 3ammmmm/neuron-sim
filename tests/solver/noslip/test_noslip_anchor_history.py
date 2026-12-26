"""Device claim, fixed-sweep projection and history replacement on both CPU levels."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.solver.noslip.noslip_anchor_history.reference import AnchorHistory, noslip_anchor_history
from neuron_sim.solver.noslip.noslip_anchor_history.reference import noslip_anchor_history as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1, slots=1, bodies=2):
    shape = (count, slots)
    eye = np.eye(3, dtype=dtype)
    rotations = np.tile(eye, (count, bodies, 1, 1))
    return dict(contact_id=np.tile(np.arange(slots) + 10, (count, 1)), body_id=np.tile([0, 1], (*shape, 1)),
                valid=np.ones(shape, bool), pos=np.zeros((*shape, 3), dtype),
                frame=np.tile(eye[[2, 0, 1]], (*shape, 1, 1)),
                xipos=np.zeros((count, bodies, 3), dtype), xmat=rotations, cvel=np.zeros((count, bodies, 6), dtype),
                inv_mass=np.ones((count, bodies), dtype), inv_inertia=rotations.copy(),
                normal_impulse=np.full(shape, 16, dtype), friction=np.full(shape, 0.5, dtype),
                tangent_impulse=np.zeros((*shape, 2), dtype), timestep=0.5, iterations=1)


def test_two_body_levers(dtype):
    data = scene(dtype)
    data['pos'][0, 0, 2] = 1
    data['cvel'][0, 1] = [0, 2, 0, 2, -8, 7]
    result = noslip_anchor_history(**data)
    equal(result.source, -1)
    equal(result.drift, 0)
    equal(result.impulse, [[[-1, 2]]])
    equal(result.cvel, [[[2, 1, 0, 1, -2, 0], [-2, 1, 0, 1, -6, 7]]])
    equal(result.history.anchor, [[[[0, 0, 1], [0, 0, 1]]]])


def test_common_motion_then_drift(dtype):
    data = scene(dtype)
    data['xipos'][0, 1, 0] = 2
    data['pos'][0, 0] = [1, 2, 3]
    history = noslip_anchor_history(**data).history
    equal(history.anchor, [[[[1, 2, 3], [-1, 2, 3]]]])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype)
    data['xmat'][:] = rotation
    data['xipos'] = data['xipos'] @ rotation.T + [dtype(7), dtype(-4), dtype(1)]
    data['frame'] = data['frame'] @ rotation.T
    data['pos'][:] = [9, 6, 2]
    moved = noslip_anchor_history(**data, history=history)
    equal(moved.drift, 0)
    equal(moved.cvel, 0)
    equal(moved.history.anchor, history.anchor)
    data['xipos'][0, 1] += [-1, 2, 5]
    data['inv_inertia'][:] = 0
    result = noslip_anchor_history(**data, history=moved.history)
    equal(result.source, 0)
    equal(result.drift, [[[2, 1]]])
    equal(result.target, [[[-4, -2]]])
    equal(result.impulse, [[[-2, -1]]])
    equal(result.cvel, [[[0, 0, 0, -1, 2, 0], [0, 0, 0, 1, -2, 0]]])
    equal(result.history.anchor, history.anchor)


@pytest.mark.parametrize('remaining', [-1, 0, 5, 10, 11])
def test_budget_and_rebuild(dtype, remaining):
    data = scene(dtype)
    history = noslip_anchor_history(**data).history
    data['tangent_impulse'][:] = [3, 4]
    data['normal_impulse'][:] = 2 * (remaining + 5)
    data['cvel'][0, 1, 3:] = [12, 16, 1]
    data['iterations'] = 4
    result = noslip_anchor_history(**data, history=history)
    expected = np.array([6, 8]) * min(10, max(0, remaining)) / 10
    equal(result.impulse[0, 0], -expected)
    equal(result.cvel[0, 0, 3:5], expected)
    equal(result.cvel[0, 1, 3:5], [12, 16] - expected)
    equal(result.history.valid, remaining >= 10)
    data['pos'][:] = [1, 2, 3]
    data['cvel'][:] = 0
    data['normal_impulse'][:] = 16
    rebuilt = noslip_anchor_history(**data, history=result.history)
    equal(rebuilt.source, 0 if remaining >= 10 else -1)
    equal(rebuilt.history.valid, True)
    equal(rebuilt.history.anchor[0, 0, 1], 0 if remaining >= 10 else [1, 2, 3])


@pytest.mark.parametrize('reason', ['invalid', 'empty', 'fixed', 'friction', 'normal'])
def test_retire(dtype, reason):
    data = scene(dtype, slots=int(reason != 'empty'))
    initial = scene(dtype)
    history = noslip_anchor_history(**initial).history
    data['cvel'][0, 0] = np.arange(6)
    if reason == 'invalid':
        data['valid'][:] = False
        data['body_id'][:] = 999
        data['pos'][:] = np.nan
        data['frame'][:] = np.nan
    elif reason == 'fixed':
        data['inv_mass'][:] = 0
        data['inv_inertia'][:] = 0
    elif reason in ('friction', 'normal'):
        data['friction' if reason == 'friction' else 'normal_impulse'][:] = 0
    result = noslip_anchor_history(**data, history=history)
    equal(result.cvel, data['cvel'])
    equal(result.impulse, 0)
    for field in result.history:
        equal(field, 0)
    initial['xipos'][0, 0, 1] = 2
    rebuilt = noslip_anchor_history(**initial, history=result.history)
    equal(rebuilt.source, -1)
    equal(rebuilt.drift, 0)
    equal(rebuilt.history.anchor[0, 0, 0], [0, -2, 0])


def test_reorder_and_claim(dtype):
    data = scene(dtype, slots=4)
    data['contact_id'][0] = [11, 10, 10, 12]
    data['valid'][0, 1] = False
    data['pos'][0, :, 0] = [1, 2, 3, 4]
    history = noslip_anchor_history(**data).history
    history.contact_id[0, 3] = 10
    data = scene(dtype, slots=5)
    data['contact_id'][0] = [10, 10, 11, 10, 12]
    data['body_id'][0, 3] = [1, 0]
    data['xipos'][0, 1, 0] = 2
    data['iterations'] = 0
    result = noslip_anchor_history(**data, history=history)
    equal(result.source, [[2, -1, 0, -1, -1]])
    equal(result.history.valid, [[True, False, True, True, True]])
    equal(result.history.anchor[0, :, 0, 0], [3, 0, 1, -2, 0])
    equal(result.drift[0, :, 0], [2, 0, 2, 0, 0])
    equal(result.cvel, 0)
    equal(result.impulse, 0)


def test_reorder_with_independent_rotation(dtype):
    data = scene(dtype, slots=2, bodies=4)
    data['body_id'][0, 1] = [2, 3]
    data['pos'][0, :, 0] = [1, 2]
    history = noslip_anchor_history(**data).history
    data['xmat'][0, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    data['xipos'][0, 2, 1] = 2
    data['inv_inertia'][:] = 0
    for field in ('contact_id', 'body_id', 'pos'):
        data[field] = data[field][:, ::-1]
    result = noslip_anchor_history(**data, history=history)
    equal(result.source, [[1, 0]])
    equal(result.drift, [[[0, -2], [-1, 1]]])
    equal(result.impulse, [[[0, 2], [1, -1]]])
    equal(result.cvel[0, :, 3:], [[-1, 1, 0], [1, -1, 0], [0, -2, 0], [0, 2, 0]])
    equal(result.history.anchor, history.anchor[:, ::-1])


def test_rank_one_response(dtype):
    data = scene(dtype)
    data['pos'][0, 0, 0] = 1
    data['inv_mass'][:] = 0
    data['cvel'][0, 1, 2] = 2
    result = noslip_anchor_history(**data)
    equal(result.cvel, data['cvel'])
    equal(result.impulse, 0)
    equal(result.history.valid, False)


@pytest.mark.parametrize('field,value', [('iterations', -1), ('timestep', 0), ('timestep', np.inf)])
def test_bad_controls(dtype, field, value):
    data = scene(dtype)
    data[field] = value
    with pytest.raises(ValueError):
        noslip_anchor_history(**data)


def mixed_scene(dtype, count):
    rng = np.random.default_rng(4607)
    data = scene(dtype, count, 4, 4)
    data['body_id'][:] = [[0, 1], [1, 2], [2, 3], [3, 1]]
    data['valid'][1::3, 1] = False
    for field in ('frame', 'xmat'):
        rotation, _ = np.linalg.qr(rng.normal(size=data[field].shape))
        data[field][:] = rotation
    for field in ('pos', 'xipos', 'cvel', 'tangent_impulse'):
        data[field][:] = rng.uniform(-0.25, 0.25, data[field].shape)
    data['inv_mass'][:] = rng.uniform(0.75, 1.5, data['inv_mass'].shape)
    matrix = rng.uniform(-0.4, 0.4, data['inv_inertia'].shape)
    data['inv_inertia'] += matrix @ matrix.swapaxes(-1, -2)
    data['inv_mass'][:, 0] = 0
    data['inv_inertia'][:, 0] = 0
    data['normal_impulse'][:] = [4, 0.85, 2, 0.75]
    order = [2, 0, 3]
    anchor = rng.uniform(-0.3, 0.3, (count, 3, 2, 3)).astype(dtype)
    old_valid = np.ones((count, 3), bool)
    old_valid[::4, 2] = False
    history = AnchorHistory(data['contact_id'][:, order], data['body_id'][:, order], old_valid, anchor)
    return data, history


def scalar_rounds(data, history, env, rounds):
    body = data['body_id'][env]
    velocity = data['cvel'][env].astype(float)
    source = np.full(len(body), -1)
    drift = np.zeros((len(body), 2))
    impulse = np.zeros_like(drift)
    local = np.zeros((len(body), 2, 3))
    keep = np.zeros(len(body), bool)
    records = {}
    for slot in np.flatnonzero(data['valid'][env]):
        for old in np.flatnonzero(history.valid[env]):
            if (history.contact_id[env, old] == data['contact_id'][env, slot]
                    and np.array_equal(history.body_id[env, old], body[slot])):
                source[slot] = old
                break
        axes = data['frame'][env, slot, 1:].astype(float)
        points, skew = [], []
        mobility = np.zeros((3, 3))
        for side, index in enumerate(body[slot]):
            center = data['xipos'][env, index].astype(float)
            rotation = data['xmat'][env, index].astype(float)
            if source[slot] < 0:
                point = data['pos'][env, slot].astype(float)
                local[slot, side] = rotation.T @ (point - center)
            else:
                local[slot, side] = history.anchor[env, source[slot], side]
                point = center + rotation @ local[slot, side]
            points.append(point)
            dx, dy, dz = point - center
            lever = np.array([[0, -dz, dy], [dz, 0, -dx], [-dy, dx, 0]])
            skew.append(lever)
            mobility += np.eye(3) * data['inv_mass'][env, index] - lever @ data['inv_inertia'][env, index] @ lever
        drift[slot] = axes @ (points[1] - points[0])
        used = np.linalg.norm(data['tangent_impulse'][env, slot].astype(float))
        radius = float(data['normal_impulse'][env, slot]) * float(data['friction'][env, slot]) - used
        records[slot] = axes, skew, axes @ mobility @ axes.T, radius

    target = -drift / data['timestep']
    for _ in range(rounds):
        thresholds = 0
        for slot, (axes, skew, block, radius) in records.items():
            speeds = [velocity[index, 3:] - skew[side] @ velocity[index, :3]
                      for side, index in enumerate(body[slot])]
            residual = target[slot] - axes @ (speeds[1] - speeds[0])
            trial = impulse[slot] + np.linalg.solve(block, residual)
            length = np.linalg.norm(trial)
            thresholds += int(abs(length - radius) < 16 * np.finfo(np.float32).eps * (radius + 1))
            keep[slot] = length <= radius
            projected = trial if keep[slot] else trial / length * radius
            kick = axes.T @ (projected - impulse[slot])
            for side, index in enumerate(body[slot]):
                force = kick if side else -kick
                velocity[index, :3] += data['inv_inertia'][env, index] @ (skew[side] @ force)
                velocity[index, 3:] += data['inv_mass'][env, index] * force
            impulse[slot] = projected
        retained = local * keep[:, None, None]
        yield source, drift, target, impulse.copy(), velocity.copy(), keep.copy(), retained, thresholds


def check_real(actual, reference, dtype):
    assert actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
    ratio = np.abs(actual.astype(float) - reference) / bound
    assert np.max(ratio) <= 1
    return np.max(ratio)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_rounds(dtype, count):
    data, history = mixed_scene(dtype, count)
    inputs = [value for value in data.values() if isinstance(value, np.ndarray)] + list(history)
    before = [value.copy() for value in inputs]
    references = [scalar_rounds(data, history, env, 4) for env in range(count)]
    peak = 0
    threshold_count = 0
    for iteration, batch in enumerate(zip(*references, strict=True), start=1):
        source, drift, target, impulse, velocity, keep, anchor, thresholds = map(np.stack, zip(*batch, strict=True))
        threshold_count += thresholds.sum()
        data['iterations'] = iteration
        result = noslip_anchor_history(**data, history=history)
        equal(result.source, source)
        equal(result.history.valid, keep)
        equal(result.history.contact_id, np.where(keep, data['contact_id'], 0))
        equal(result.history.body_id, np.where(keep[..., None], data['body_id'], 0))
        equal(result.cvel[:, 0], data['cvel'][:, 0])
        equal(result.impulse[~data['valid']], 0)
        equal(result.history.anchor[~keep], 0)
        for actual, want in ((result.drift, drift), (result.target, target), (result.impulse, impulse),
                                  (result.cvel, velocity), (result.history.anchor, anchor)):
            peak = max(peak, check_real(actual, want, dtype))
        for actual, original in zip(inputs, before, strict=True):
            equal(actual, original)
    assert threshold_count == 0


def _scene(count=1, slots=1, bodies=2):
    shape = (count, slots)
    identity = np.eye(3, dtype=np.float32)
    rotation = np.tile(identity, (count, bodies, 1, 1))
    return dict(contact_id=np.tile(np.arange(slots) + 2**52, (count, 1)),
                body_id=np.tile([0, 1], (*shape, 1)), valid=np.ones(shape, bool),
                pos=np.zeros((*shape, 3), np.float32), frame=np.tile(identity[[2, 0, 1]], (*shape, 1, 1)),
                xipos=np.zeros((count, bodies, 3), np.float32), xmat=rotation, inv_inertia=rotation.copy(),
                inv_mass=np.ones((count, bodies), np.float32), cvel=np.zeros((count, bodies, 6), np.float32),
                normal_impulse=np.full(shape, 16, np.float32), friction=np.full(shape, .5, np.float32),
                tangent_impulse=np.zeros((*shape, 2), np.float32), timestep=.5, iterations=1)


def _history(data, order):
    return AnchorHistory(*(data[name][:, order].copy() for name in ('contact_id', 'body_id', 'valid')),
                         np.zeros((len(data['valid']), len(order), 2, 3), np.float32))


def _compare(actual, expected, data, history):
    assert actual.source.dtype == expected.source.dtype and actual.source.shape == expected.source.shape
    for env, slot in zip(*np.nonzero(actual.source != expected.source), strict=True):
        chosen, first = actual.source[env, slot], expected.source[env, slot]
        assert history is not None and first >= 0 and 0 <= chosen < history.valid.shape[1]
        assert history.valid[env, chosen]
        for field in (history.contact_id, history.body_id, history.anchor):
            equal(field[env, chosen], field[env, first])
    for got, want in zip(actual.history[:3], expected.history[:3], strict=True):
        equal(got, want, strict=True)
    fixed = (data['inv_mass'] == 0) & (data['inv_inertia'] == 0).all(axis=(-1, -2))
    equal(actual.cvel[fixed].view(np.uint32), data['cvel'][fixed].view(np.uint32))
    equal(actual.history.anchor[~actual.history.valid], 0)
    equal(actual.impulse[~data['valid']], 0)
    for name, got, want in zip(('drift', 'target', 'impulse', 'cvel', 'anchor'),
                               (*actual[1:5], actual.history.anchor), (*expected[1:5], expected.history.anchor),
                               strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        ratio = abs(got.astype(float) - want) / ((1 + abs(want.astype(float))) * 16 * np.finfo(np.float32).eps)
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio.max() <= 1, (name, location, got[location], want[location])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path, monkeypatch):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.noslip.noslip_anchor_history import kernel as device
    from tests.support import kernel_contract_checks as _testing

    launches = []
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled as compiled_support

        def compiled(kernel, *args):
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            neff, outputs = compiled_support.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
            counts = compiled_support.instruction_counts(folder)
            assert Path(neff).stat().st_size > 0 and counts['TENSOR_REDUCE'] and counts['TENSOR_TENSOR']
            if args[0].shape[2] > 1:
                assert counts['COPY_PREDICATED'] > 0
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY and kernel.instructions['DMA'] == 24
            launches.append(neff)
            return outputs

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)

    def run(data, history=None, group=1):
        expected = reference(**data, history=history)
        batches = (len(data['valid']) + 128 * group - 1) // (128 * group)
        if request.param == 'nki':
            with _testing.simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as calls:
                actual = device.noslip_anchor_history(**data, history=history, G=group)
            assert calls.call_count == batches
        else:
            before = len(launches)
            actual = device.noslip_anchor_history(**data, history=history, G=group)
            assert len(launches) - before == batches
        _compare(actual, expected, data, history)
        return actual

    return run


def test_lever(check):
    data = _scene()
    data['pos'][0, 0, 2] = 1
    data['cvel'][0, 1] = [0, 2, 0, 2, -8, 7]
    result = check(data)
    equal(result.source, -1)
    equal(result.history.anchor, [[[[0, 0, 1], [0, 0, 1]]]])
    np.testing.assert_allclose(result.impulse, [[[-1, 2]]], rtol=16 * np.finfo(np.float32).eps)


def test_claim_tie_and_duplicate(check):
    data = _scene(7, 3)
    data['contact_id'][:, 2] = data['contact_id'][:, 0]
    data['valid'][::2, 0] = False
    old = _history(data, [1, 2, 2])
    old.anchor[:, 0, 1, 1] = .75
    old.anchor[:, 1:, 0, 0] = .25
    old.valid[1::3, 1] = False
    data['iterations'] = 0
    result = check(data, old)
    equal(result.history.valid.sum(axis=1), 2)
    equal(result.impulse, 0)
    equal(result.cvel, data['cvel'])


def test_runtime_keys_and_orientation(check):
    data = _scene(7, 2, 3)
    old = _history(data, [1, 0])
    old.anchor[:, 1, :, 0] = 1
    data['xmat'][:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    data['frame'][:, 0] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    data['contact_id'][1::2, 0] += 1 << 33
    data['body_id'][::2, 1] = [1, 0]
    data['body_id'][1::2, 1] = [2, 0]
    result = check(data, old)
    equal(result.source[::2, 0], 1)
    equal(result.source[1::2, 0], -1)
    equal(result.source[:, 1], -1)
    equal(result.drift[::2, 0], np.ones((4, 2)))


def test_release_rebuild(check):
    data = _scene(7)
    data['tangent_impulse'][:] = [3, 4]
    data['normal_impulse'][:, 0] = [0, 8, 10, 20, 30, 32, 64]
    data['friction'][-1] = 0
    data['cvel'][:, 1, 3:5] = [12, 16]
    data['iterations'] = 2
    released = check(data, _history(data, [0]))
    equal(released.history.valid[:, 0], [False, False, False, False, True, True, False])
    equal(released.cvel[:3], data['cvel'][:3])
    data['friction'][:] = 1
    data['normal_impulse'][:] = 16
    data['pos'][:] = [1, 2, 3]
    data['cvel'][:] = 0
    rebuilt = check(data, released.history)
    equal(rebuilt.source[:, 0], [-1, -1, -1, -1, 0, 0, -1])
    equal(rebuilt.history.valid, True)


def test_no_response(check):
    data = _scene(7)
    data['inv_mass'][:] = 0
    data['inv_inertia'][::2] = 0
    data['pos'][:, 0, 0] = 1
    data['cvel'][:, 1, 2] = 3
    result = check(data)
    equal(result.cvel, data['cvel'])
    equal(result.history.valid, False)


def test_disappearance(check):
    data = _scene(7)
    old = _history(data, [0])
    data['valid'][:] = False
    data['pos'][:] = data['frame'][:] = np.nan
    data['normal_impulse'][:] = data['tangent_impulse'][:] = np.nan
    data['body_id'][:] = 999
    data['cvel'][:] = np.arange(6)
    result = check(data, old)
    equal(result.cvel, data['cvel'])
    equal(result.source, -1)
    equal(result.history.valid, False)


@pytest.mark.parametrize('count,rounds,group', [(1, 1, 1), (7, 3, 1), (129, 2, 1), (129, 1, 2)])
def test_shared(check, count, rounds, group):
    rng = np.random.default_rng(146 + count + rounds)
    data = _scene(count, 2, 3)
    data['iterations'] = rounds
    data['body_id'][:, 1] = [1, 2]
    data['body_id'][1::3, 0] = [2, 1]
    data['valid'][2::3, 0] = False
    data['inv_mass'][:] = rng.uniform(.5, 1.5, (count, 3))
    basis = rng.uniform(-.4, .4, data['inv_inertia'].shape)
    data['inv_inertia'] += basis @ basis.swapaxes(-1, -2)
    data['inv_mass'][:, 0] = data['inv_inertia'][:, 0] = 0
    for field in ('xmat', 'frame'):
        data[field][:] = np.linalg.qr(rng.normal(size=data[field].shape))[0]
    for field in ('pos', 'xipos', 'cvel', 'tangent_impulse'):
        data[field][:] = rng.uniform(-.25, .25, data[field].shape)
    data['normal_impulse'][:] = rng.uniform(.5, 4, (count, 2))
    data['friction'][:] = rng.uniform(.25, 1, (count, 2))
    old = _history(data, [1, 0])
    old.anchor[:] = rng.uniform(-.3, .3, old.anchor.shape)
    old.valid[::4, 0] = False
    result = check(data, old, group)
    assert np.any(result.impulse[-1] != 0)
