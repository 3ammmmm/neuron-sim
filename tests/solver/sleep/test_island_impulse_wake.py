"""Exercise the same frame transitions in NKI and trn2 instruction simulation."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.solver.sleep.island_impulse_wake.reference import run as reference
from neuron_sim.solver.sleep.island_impulse_wake.reference import run


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.island_impulse_wake import kernel
    from tests.support import kernel_contract_checks as _testing

    with ExitStack() as stack:
        if request.param == 'nki':
            calls = stack.enter_context(_testing.launches())
        else:
            from tests.support import compiled as compiled_support

            calls = []

            def compiled(leaf, *args):
                folder = tmp_path / str(len(calls))
                folder.mkdir()
                neff, outputs = compiled_support.compile_trn2(leaf.function, *args, artifacts_dir=str(folder),
                                                              simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                calls.append(neff)
                return outputs

            monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)

        def check(data):
            expected = reference(**data)
            before = len(calls)
            result = kernel.run(**data)
            assert len(calls) - before == (len(data['valid']) + 127) // 128
            for name, got, want in zip(expected._fields, result, expected, strict=True):
                assert got.shape == want.shape and got.dtype == want.dtype
                if name.endswith('cvel'):
                    error = np.abs(got.astype(float) - want)
                    ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(want) + 1))
                    assert np.all(ratio <= 1)
                    assert_array_equal(got[want == 0], 0)
                else:
                    assert_array_equal(got, want, err_msg=name)
            return result

        yield check


def _scene(count=1, slots=3):
    bodies = (count, 6)
    contacts = (count, slots)
    return dict(body_island=np.full(bodies, -1), dynamic=np.ones(bodies, bool),
                quiet_time=np.arange(1, count * 6 + 1, dtype=np.float32).reshape(bodies),
                asleep=np.ones(bodies, bool), inv_mass=np.ones(bodies, np.float32),
                inv_inertia=np.tile(np.eye(3, dtype=np.float32), (*bodies, 1, 1)),
                body_id=np.tile([0, 1], (*contacts, 1)), arm=np.zeros((*contacts, 2, 3), np.float32),
                frame=np.tile(np.eye(3, dtype=np.float32), (*contacts, 1, 1)),
                contact_id=np.tile(np.arange(slots), (count, 1)), valid=np.ones(contacts, bool),
                impulse=np.zeros((*contacts, 6), np.float32), linear_threshold=1, angular_threshold=1)


@pytest.mark.parametrize('change', ['replay', 'cut_edge', 'cut_contact', 'split', 'freeze'])
def test_chain(launch, change):
    data = _scene(7)
    data['body_id'][:] = [[0, 1], [3, 4], [4, 5]]
    data['body_island'][:, 1:3] = 2**28
    data['body_island'][:, 3] = 2**28 + 1
    data.update(edges=np.tile([[3, 2], [5, 99]], (7, 1, 1)), edge_valid=np.tile([True, False], (7, 1)))
    data['inv_mass'][:, 1] = .125
    data['impulse'][:, 0, 1] = 2
    data['asleep'][:, 2] = False
    data['impulse'][:, 2, 3] = .25
    result = launch(data)
    assert_array_equal(result.excited[0], [1, 0, 0, 0, 0, 0])
    assert_array_equal(result.wake, True)
    assert_array_equal(result.first_cvel[0, 5], [.25, 0, 0, 0, 0, 0])
    if change == 'replay':
        data.update(asleep=result.asleep, quiet_time=result.quiet_time)
    elif change == 'cut_edge':
        data['edge_valid'][:, 0] = False
    elif change == 'cut_contact':
        data['valid'][:, 1] = False
    elif change == 'split':
        data['body_island'][:, 2] = -1
    else:
        data['dynamic'][:, 4] = False
        data['inv_inertia'][:, 4] = np.nan
        data['inv_mass'][:, 4] = np.nan
    updated = launch(data)
    if change == 'replay':
        assert_array_equal(updated.first_cvel, 0)
        assert_array_equal(updated.first, False)
    else:
        assert_array_equal(updated.wake[:, 5], False)
        assert_array_equal(updated.quiet_time[:, 5], data['quiet_time'][:, 5])


@pytest.mark.parametrize('case', ['torque', 'eccentric', 'cancel', 'couple', 'equal', 'joint_norm'])
def test_wrench(launch, case):
    data = _scene()
    if case == 'eccentric':
        data['frame'][0, 0] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
        data['arm'][0, 0] = [[2, 0, 0], [0, 0, 1]]
        data['inv_inertia'][0, 0] = [[2, 0, .5], [0, 1, 0], [.5, 0, 3]]
        data['impulse'][0, 0] = [1, 0, 0, 0, -1, 0]
    elif case == 'torque':
        data['impulse'][0, 1, 3:] = [.25, -2, 3]
    elif case == 'joint_norm':
        data['impulse'][0, 0, :2] = [.75, .75]
    else:
        data['impulse'][0, :2, 1] = [2, -1 if case == 'equal' else -2]
        if case == 'couple':
            data['arm'][0, :2, 1, 0] = [.5, -.5]
    result = launch(data)
    if case == 'eccentric':
        assert_array_equal(result.delta_cvel[0, :2], [[-3, 0, -6.5, 0, -1, 0], [0, 0, 0, 0, 1, 0]])
    if case == 'couple':
        assert_array_equal(result.delta_cvel[0, 1], [0, 0, 2, 0, 0, 0])
    assert result.wake.any() == (case not in ('equal', 'cancel'))


@pytest.mark.parametrize('slots', [0, 1, 4])
def test_ownership(launch, slots):
    data = _scene(slots=slots)
    if slots:
        data['valid'][0, 0] = False
        data['body_id'][0, 0] = [-1, 90]
        for name in ('impulse', 'frame', 'arm'):
            data[name][0, 0] = np.nan
    if slots == 4:
        data['contact_id'][0] = [2**27, 2**27, 2**27, 2**27 + 1]
        data['body_id'][0, 2] = [1, 2]
        data['impulse'][0, 1:, 0] = [.75, 100, .75]
    result = launch(data)
    assert_array_equal(result.wake[0], [slots == 4, slots == 4, False, False, False, False])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_batch(launch, count):
    rng = np.random.default_rng(125 + count)
    data = _scene(count)
    for name in ('dynamic', 'asleep', 'valid'):
        data[name][:] = rng.random(data[name].shape) < .8
    for name in ('impulse', 'arm', 'inv_inertia', 'inv_mass'):
        data[name][:] = rng.uniform(-1, 1, data[name].shape)
    data['inv_mass'] = abs(data['inv_mass'])
    inertia = data['inv_inertia']
    data['inv_inertia'] = inertia @ inertia.swapaxes(-1, -2)
    data['frame'][:] = np.linalg.qr(rng.normal(size=data['frame'].shape))[0]
    data['body_island'][:] = rng.integers(-1, 4, (count, 6))
    data['body_id'][:] = rng.integers(6, size=(count, 3, 2))
    data['contact_id'][:] = rng.integers(4, size=(count, 3))
    data.update(edges=rng.integers(6, size=(count, 2, 2)), edge_valid=rng.random((count, 2)) < .5,
                linear_threshold=rng.uniform(.1, 1, count).astype(np.float32),
                angular_threshold=rng.uniform(.1, 1, count).astype(np.float32))
    launch(data)


def test_extreme_limits(launch):
    data = _scene(4, 1)
    data['linear_threshold'] = np.array([1e30, 1e30, 1e-30, 1e-30], np.float32)
    data['impulse'][:, 0, 0] = [2e30, 5e29, 2e-30, 5e-31]
    assert_array_equal(launch(data).wake[:, 0], [True, False, True, False])


def test_empty_bodies(launch):
    data = _scene(slots=0)
    for name in ('body_island', 'dynamic', 'quiet_time', 'asleep', 'inv_mass', 'inv_inertia'):
        data[name] = data[name][:, :0]
    assert launch(data).delta_cvel.shape == (1, 0, 6)


@pytest.mark.simulator
def test_nki_bad_endpoint():
    from neuron_sim.solver.sleep.island_impulse_wake import kernel

    data = _scene()
    data['body_id'][0, 0, 0] = -1
    with pytest.raises(ValueError, match='endpoint'):
        kernel.run(**data)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1, bodies=7, slots=5):
    shape = (count, bodies)
    contacts = (count, slots)
    return dict(body_island=np.full(shape, -1), dynamic=np.ones(shape, bool),
                quiet_time=np.arange(1, count * bodies + 1, dtype=dtype).reshape(shape),
                asleep=np.ones(shape, bool), inv_mass=np.ones(shape, dtype),
                inv_inertia=np.broadcast_to(np.eye(3, dtype=dtype), (*shape, 3, 3)).copy(),
                body_id=np.broadcast_to([0, 1], (*contacts, 2)).copy(), arm=np.zeros((*contacts, 2, 3), dtype),
                frame=np.broadcast_to(np.eye(3, dtype=dtype), (*contacts, 3, 3)).copy(),
                contact_id=np.broadcast_to(np.arange(slots), contacts).copy(), valid=np.ones(contacts, bool),
                impulse=np.zeros((*contacts, 6), dtype), linear_threshold=1, angular_threshold=1)


def test_static_and_invalid(dtype):
    data = scene(dtype)
    data['asleep'][0, 0] = False
    data['valid'][0, 1:] = False
    data['body_id'][0, 1:] = [-1, 500]
    for name in ('frame', 'arm', 'impulse'):
        data[name][0, 1:] = np.nan
    result = run(**data)
    assert_array_equal(result.delta_cvel, 0)
    assert not result.wake.any()
    assert_array_equal(result.asleep, data['asleep'])
    assert_array_equal(result.quiet_time, data['quiet_time'])


def test_eccentric_and_pure_torque(dtype):
    data = scene(dtype, slots=1)
    data['frame'][0, 0] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    data['arm'][0, 0] = [[2, 0, 0], [0, 0, 1]]
    data['inv_inertia'][0, 0] = [[2, 0, .5], [0, 1, 0], [.5, 0, 3]]
    data['inv_mass'][0, :2] = [.5, .25]
    data['impulse'][0, 0] = [1, 0, 0, 0, -1, 0]
    result = run(**data)
    assert_array_equal(result.delta_cvel[0, :2], [[-3, 0, -6.5, 0, -.5, 0], [0, 0, 0, 0, .25, 0]])
    assert_array_equal(result.excited[0], [1, 0, 0, 0, 0, 0, 0])
    assert_array_equal(result.first_cvel, result.delta_cvel)


@pytest.mark.parametrize('second,excited', [(-2, False), (-1, False), (.75, True)])
def test_net_before_threshold(dtype, second, excited):
    data = scene(dtype, slots=2)
    data['dynamic'][0, 0] = False
    data['impulse'][0, :, 0] = [2, second]
    result = run(**data)
    assert_array_equal(result.wake[0], [0, excited, 0, 0, 0, 0, 0])
    assert result.delta_cvel[0, 1, 3] == 2 + second
    assert_array_equal(result.delta_cvel[0, 0], 0)


def test_chain_split_merge_and_replay(dtype):
    data = scene(dtype, slots=4)
    data['dynamic'][0, 0] = False
    data['body_id'][0] = [[0, 1], [3, 2], [4, 5], [0, 6]]
    data['body_island'][0] = [-1, 99, 99, -1, -1, -1, -1]
    data.update(edges=np.array([[[4, 3], [3, 4], [-1, 90]]]), edge_valid=np.array([[True, True, False]]))
    data['impulse'][0, 0, 3] = 2
    data['impulse'][0, 2, 1] = .5
    data['asleep'][0, 2] = False
    initial = run(**data)
    assert_array_equal(initial.wake[0], [0, 1, 1, 1, 1, 1, 0])
    assert_array_equal(initial.first[0], [0, 1, 0, 1, 1, 1, 0])
    assert_array_equal(initial.quiet_time[0], [1, 0, 0, 0, 0, 0, 7])
    assert initial.first_cvel[0, 5, 4] == .5
    data.update(asleep=initial.asleep, quiet_time=initial.quiet_time)
    replay = run(**data)
    assert_array_equal(replay.first_cvel, 0)
    assert not replay.first.any()
    assert_array_equal(replay.delta_cvel, initial.delta_cvel)
    data['valid'][0, 1] = False
    split = run(**data)
    assert_array_equal(split.wake[0], [0, 1, 1, 0, 0, 0, 0])
    data['body_island'][0, 3] = 99
    assert_array_equal(run(**data).wake, initial.wake)
    data['valid'][0, 0] = False
    assert not run(**data).wake.any()


def test_first_valid_identity(dtype):
    data = scene(dtype, slots=4)
    data['contact_id'][0] = [50, 50, 50, 51]
    data['valid'][0, 0] = False
    data['body_id'][0, 2] = [1, 2]
    data['impulse'][0, :, 1] = [10, .75, 7, .75]
    result = run(**data)
    assert_array_equal(result.delta_cvel[0, :, 4], [-1.5, 1.5, 0, 0, 0, 0, 0])
    assert_array_equal(result.wake[0], [1, 1, 0, 0, 0, 0, 0])


def test_withdraw_reorder_and_sleep_again(dtype):
    data = scene(dtype, slots=2)
    data['body_id'][0] = [[0, 1], [1, 2]]
    data['impulse'][0, 0, :2] = [.75, .75]
    data['valid'][0, 1] = False
    initial = run(**data)
    assert_array_equal(initial.first[0, :3], [True, True, False])
    data.update(asleep=initial.asleep, quiet_time=initial.quiet_time)
    for name in ('contact_id', 'valid', 'body_id', 'impulse'):
        data[name] = data[name][:, ::-1].copy()
    data['valid'][0, 0] = True
    merged = run(**data)
    assert_array_equal(merged.first[0, :3], [False, False, True])
    assert_array_equal(merged.first_cvel, 0)
    assert_array_equal(merged.quiet_time[0, :3], 0)
    data['valid'][:] = False
    data['asleep'][:] = True
    data['quiet_time'][:] = 8
    withdrawn = run(**data)
    assert_array_equal(withdrawn.quiet_time, 8)
    assert_array_equal(withdrawn.delta_cvel, 0)
    data['valid'][0, 1] = True
    returned = run(**data)
    assert_array_equal(returned.first_cvel, initial.first_cvel)
    assert_array_equal(returned.quiet_time[0, :3], [0, 0, 8])


def test_angular_limit_and_force_couple(dtype):
    data = scene(dtype, slots=2)
    data['dynamic'][0, 0] = False
    data['impulse'][0, :, 1] = [2, -2]
    data['arm'][0, :, 1, 0] = [.25, -.25]
    result = run(**data)
    assert_array_equal(result.delta_cvel[0, 1], [0, 0, 1, 0, 0, 0])
    assert not result.wake.any()
    data['angular_threshold'] = .75
    assert_array_equal(run(**data).first_cvel[0, 1], [0, 0, 1, 0, 0, 0])


@pytest.mark.parametrize('bodies', [0, 3])
def test_empty(dtype, bodies):
    data = scene(dtype, bodies=bodies, slots=0)
    result = run(**data)
    assert result.first_cvel.shape == (1, bodies, 6)
    assert_array_equal(result.quiet_time, data['quiet_time'])
    assert_array_equal(result.asleep, data['asleep'])


def test_bad_endpoint(dtype):
    data = scene(dtype)
    data['body_id'][0, 0, 0] = -1
    with pytest.raises(ValueError, match='endpoint'):
        run(**data)


def reference_reference(data, env):
    labels = data['body_island'][env]
    dynamic = data['dynamic'][env]
    graph = [set() for _ in labels]
    delta = np.zeros((len(labels), 6))
    scale = np.zeros_like(delta)

    def link(left, right):
        if dynamic[left] and dynamic[right]:
            graph[left].add(right)
            graph[right].add(left)

    for body, label in enumerate(labels):
        if label >= 0:
            for other in np.flatnonzero(labels == label):
                link(body, other)
    for pair in data['edges'][env, data['edge_valid'][env]]:
        link(*pair)
    seen = set()
    for slot in np.flatnonzero(data['valid'][env]):
        identity = data['contact_id'][env, slot]
        if identity in seen:
            continue
        seen.add(identity)
        pair = data['body_id'][env, slot]
        link(*pair)
        for side, body in enumerate(pair):
            if not dynamic[body]:
                continue
            offset_x, offset_y, offset_z = data['arm'][env, slot, side].astype(float)
            skew = np.array([[0, -offset_z, offset_y], [offset_z, 0, -offset_x], [-offset_y, offset_x, 0]])
            rotation = data['frame'][env, slot].astype(float).T
            inertia = data['inv_inertia'][env, body].astype(float)
            response = np.block([[inertia @ skew @ rotation, inertia @ rotation],
                                 [data['inv_mass'][env, body] * rotation, np.zeros((3, 3))]])
            term = response @ data['impulse'][env, slot]
            delta[body] += term if side else -term
            scale[body] += abs(term)
    excited = ((np.linalg.norm(delta[:, :3], axis=1) > data['angular_threshold'][env])
               | (np.linalg.norm(delta[:, 3:], axis=1) > data['linear_threshold'][env]))
    wake = excited.copy()
    stack = list(np.flatnonzero(excited))
    while stack:
        for neighbor in graph[stack.pop()]:
            if not wake[neighbor]:
                wake[neighbor] = True
                stack.append(neighbor)
    return delta, scale, excited, wake


@pytest.mark.parametrize('count', [1, 7, 129])
def test_batched_graph(dtype, count):
    rng = np.random.default_rng(2531 + count)
    data = scene(dtype, count, 12, 9)
    data.update(edges=rng.integers(12, size=(count, 4, 2)), edge_valid=rng.random((count, 4)) < .6,
                linear_threshold=rng.uniform(.3, 1.8, count).astype(dtype),
                angular_threshold=rng.uniform(.4, 2, count).astype(dtype))
    for name, probability in [('asleep', .7), ('dynamic', .8), ('valid', .85)]:
        data[name][:] = rng.random(data[name].shape) < probability
    data['body_island'][:] = rng.integers(-5, 6, (count, 12)).clip(min=-1)
    data['contact_id'][:] = rng.integers(16, size=(count, 9))
    data['body_id'][..., 0] = rng.integers(12, size=(count, 9))
    data['body_id'][..., 1] = (data['body_id'][..., 0] + rng.integers(1, 12, size=(count, 9))) % 12
    for name in ('arm', 'impulse', 'inv_mass', 'inv_inertia'):
        data[name][:] = rng.uniform(-1, 1, data[name].shape)
    data['inv_mass'][:] = abs(data['inv_mass'])
    matrix = data['inv_inertia']
    data['inv_inertia'] = matrix @ matrix.swapaxes(-2, -1)
    rotation, _ = np.linalg.qr(rng.normal(size=data['frame'].shape))
    data['frame'][:] = rotation
    for field in data.values():
        field.setflags(write=False)
    result = run(**data)
    assert result.delta_cvel.dtype == result.first_cvel.dtype == result.quiet_time.dtype == dtype
    maximum = 0
    for env in range(count):
        delta, scale, excited, wake = reference_reference(data, env)
        first = wake & data['asleep'][env]
        assert_array_equal(result.excited[env], excited)
        assert_array_equal(result.wake[env], wake)
        assert_array_equal(result.first[env], first)
        assert_array_equal(result.asleep[env], data['asleep'][env] & ~wake)
        assert_array_equal(result.quiet_time[env], np.where(wake, 0, data['quiet_time'][env]))
        assert_array_equal(result.first_cvel[env, ~first], 0)
        assert_array_equal(result.delta_cvel[env, ~data['dynamic'][env]], 0)
        for actual, expected in [(result.delta_cvel[env], delta), (result.first_cvel[env], delta * first[:, None])]:
            ratio = abs(actual - expected) / (16 * np.finfo(dtype).eps * (scale + 1))
            assert np.all(ratio <= 1)
            maximum = max(maximum, ratio.max())
