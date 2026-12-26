"""Closed-form frame transfers and independent world-space rigid body checks.

Both simulators run the same frame sequences against independent reference snapshots.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tests.support import compiled
from neuron_sim.solver.tgs.tgs_frame_warmstart import reference
from neuron_sim.solver.tgs.tgs_frame_warmstart.reference import save_frame_history, tgs_frame_warmstart


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_scene(dtype, ids, count=1):
    shape = (count, len(ids))
    return dict(
        contact_id=np.tile(np.array(ids, dtype=int), (count, 1)),
        body=np.broadcast_to([0, 1], (*shape, 2)).copy(),
        valid=np.ones(shape, bool), anchor=np.zeros((*shape, 2, 3), dtype),
        frame=np.broadcast_to(np.eye(3, dtype=dtype), (*shape, 3, 3)).copy(),
        arm=np.zeros((*shape, 2, 3), dtype), friction=np.ones(shape, dtype),
        linear=np.zeros((count, 3, 3), dtype), angular=np.zeros((count, 3, 3), dtype),
        inv_mass=np.ones((count, 3), dtype),
        inv_inertia=np.broadcast_to(np.eye(3, dtype=dtype), (count, 3, 3, 3)).copy(),
        timestep=0.125, substep=0,
    )


def _reference_save(scene, impulse):
    values = np.broadcast_to(np.asarray(impulse, dtype=scene['frame'].dtype), (*scene['valid'].shape, 3))
    return save_frame_history(scene['contact_id'], scene['body'], scene['anchor'], scene['valid'],
                              scene['frame'], values, scene['timestep'], scene.get('enabled', True))


def test_claim_once(dtype):
    old = _reference_scene(dtype, [4, 4, 4, 4, 8])
    old['valid'][0, 0] = False
    old['anchor'][0, 2, 1, 0] = 1
    history = _reference_save(old, [[99, 0, 0], [2, 0, 0], [3, 0, 0], [9, 0, 0], [7, 0, 0]])
    assert_array_equal(history.valid, [[False, True, True, False, True]])
    new = _reference_scene(dtype, [4, 8, 4, 4, 4, 7])
    new['anchor'][0, 0, 1, 0] = 1
    new['anchor'][0, 3, 0, 0] = 0.125
    result = tgs_frame_warmstart(**new, history=history, anchor_tol=0.25)
    assert_array_equal(result.source, [[2, 4, 1, -1, -1, -1]])
    assert_array_equal(result.impulse[..., 0], [[3, 7, 2, 0, 0, 0]])
    assert_array_equal(result.linear[0], [[-12, 0, 0], [12, 0, 0], [0, 0, 0]])


def test_anchor_distance_and_order(dtype):
    old = _reference_scene(dtype, [1, 1, 2, 3, 4, 5])
    old['anchor'][0, 1, 0, 0] = 0.25
    new = _reference_scene(dtype, [1, 1, 2, 3, 4, 5])
    new['anchor'][0, :, 0, 0] = [0.1875, 0.125, 0.5, 0, 0, 0.25]
    new['anchor'][0, 3, 1, 1] = 0.5
    new['body'][0, 4] = [1, 0]
    result = tgs_frame_warmstart(**new, history=_reference_save(old, [1, 0, 0]), anchor_tol=0.25)
    assert_array_equal(result.source, [[1, 0, -1, -1, -1, 5]])


def test_tie_and_masked_slots(dtype):
    old = _reference_scene(dtype, [3, 3, 4])
    old['anchor'][0, :2, 1, 2] = [-0.125, 0.125]
    history = _reference_save(old, [2, 0, 0])
    new = _reference_scene(dtype, [3, 3, 4])
    new['enabled'] = np.array([[False, True, True]])
    new['inv_mass'][0, 1] = 0
    new['inv_inertia'][0, 1] = 0
    new['linear'][0, 1] = [-0., 1., 2.]
    new['angular'][0, 1] = [1., -0., 3.]
    assert_array_equal(tgs_frame_warmstart(**new, history=history).source, [[-1, -1, 2]])
    result = tgs_frame_warmstart(**new, history=history, anchor_tol=0.5)
    assert_array_equal(result.source, [[-1, 0, 2]])
    for name in ('linear', 'angular'):
        assert getattr(result, name)[0, 1].tobytes() == new[name][0, 1].tobytes()
    saved = _reference_save(new, result.impulse)
    assert_array_equal(saved.valid, [[False, True, True]])


@pytest.mark.parametrize('duration', [0, -1, np.inf, np.nan])
def test_bad_frame_duration(dtype, duration):
    scene = _reference_scene(dtype, [0])
    scene['timestep'] = duration
    with pytest.raises(ValueError, match='timestep'):
        _reference_save(scene, [1, 0, 0])
    with pytest.raises(ValueError, match='timestep'):
        tgs_frame_warmstart(**scene)


@pytest.mark.parametrize('duration', [0.0625, 0.5])
def test_rotate_scale_clip(dtype, duration):
    scene = _reference_scene(dtype, [0, 1, 2, 3])
    history = _reference_save(scene, [4, 6, 8])
    scene['frame'][0, :2] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    scene['frame'][0, 2] = [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]
    scene['friction'][0] = [1.25, 3, 1, 0]
    scene['timestep'] = duration
    result = tgs_frame_warmstart(**scene, history=history)
    expected = np.array([[4, 4, -3], [4, 8, -6], [0, 0, 0], [4, 0, 0]]) * (duration / 0.125)
    assert_array_equal(result.impulse[0], expected)
    assert_array_equal(result.source, [[0, 1, 2, 3]])
    assert_array_equal(history.frame[0, 0], np.eye(3))


def test_first_substep_only_and_solved_cache(dtype):
    scene = _reference_scene(dtype, [9])
    scene['arm'][0, 0] = [[0, 2, 0], [0, 0, 3]]
    scene['inv_mass'][0, :2] = [0.5, 2]
    scene['inv_inertia'][0, 1] *= 2
    history = _reference_save(scene, [2, 1, 0])
    for step in range(5):
        scene['substep'] = step
        result = tgs_frame_warmstart(**scene, history=history)
        assert_array_equal(result.source, [[-1 if step else 0]])
        assert_array_equal(result.impulse[0, 0], [0, 0, 0] if step else [2, 1, 0])
        assert_array_equal(result.linear[0], [[-1, -0.5, 0], [4, 2, 0], [0, 0, 0]])
        assert_array_equal(result.angular[0], [[0, 0, 4], [-6, 12, 0], [0, 0, 0]])
        scene.update(linear=result.linear, angular=result.angular)
    solved = np.array([[[5, -1, 2]]], dtype)
    saved = _reference_save(scene, solved)
    solved.fill(0)
    scene.update(substep=0, timestep=0.25)
    assert_array_equal(tgs_frame_warmstart(**scene, history=saved).impulse, [[[10, -2, 4]]])
    assert_array_equal(history.impulse, [[[2, 1, 0]]])


@pytest.mark.parametrize('retire', ['disabled', 'invalid', 'identity', 'empty'])
def test_retire_then_return(dtype, retire):
    original = _reference_scene(dtype, [6])
    scene = _reference_scene(dtype, [] if retire == 'empty' else [6])
    if retire == 'disabled':
        scene['enabled'] = False
    if retire == 'invalid':
        scene['valid'][:] = False
    if retire == 'identity':
        scene['contact_id'][:] = -1
    scene['frame'].fill(np.nan)
    scene['arm'].fill(np.nan)
    scene['anchor'].fill(np.nan)
    scene['body'].fill(-99)
    result = tgs_frame_warmstart(**scene, history=_reference_save(original, [3, 0, 0]))
    assert_array_equal(result.source, -1)
    for field in result[1:]:
        assert_array_equal(field, 0)
    saved = _reference_save(scene, [np.nan] * 3)
    for field in saved[:-1]:
        assert_array_equal(field, 0)
    for history in (None, saved):
        cold = tgs_frame_warmstart(**original, history=history)
        assert_array_equal(cold.source, -1)
        assert_array_equal(cold.impulse, 0)


def _world_reference(scene, old, totals, order):
    velocity = scene['linear'].astype(float)
    spin = scene['angular'].astype(float)
    impulse = np.zeros_like(velocity, shape=(*scene['valid'].shape, 3))
    for env, slots in enumerate(order):
        for slot, previous in enumerate(slots):
            if previous < 0:
                continue
            key = env, slot
            basis = scene['frame'][key].astype(float)
            force = old['frame'][env, previous].astype(float).T @ totals[env, previous] / old['timestep']
            trial = force * scene['timestep']
            load = max(0., trial @ basis[0])
            shear = sum((axis @ trial) * axis for axis in basis[1:])
            radius = load * scene['friction'][key]
            length = np.linalg.norm(shear)
            if length > radius:
                shear = radius * shear / length
            impulse[key] = [load, *(basis[1:] @ shear)]
            world = load * basis[0] + shear
            for side, body in enumerate(scene['body'][key]):
                signed = world if side else -world
                rx, ry, rz = scene['arm'][key][side].astype(float)
                skew = np.array([[0, -rz, ry], [rz, 0, -rx], [-ry, rx, 0]])
                velocity[env, body] += signed * scene['inv_mass'][env, body]
                spin[env, body] += scene['inv_inertia'][env, body] @ skew @ signed
    return impulse, velocity, spin


@pytest.mark.parametrize('count', [1, 7, 129])
def test_world_reference(dtype, count):
    rng = np.random.default_rng(4300 + count)
    old = _reference_scene(dtype, range(5), count)
    new = _reference_scene(dtype, range(6), count)
    for scene in (old, new):
        axes = rng.normal(size=scene['frame'].shape)
        scene['frame'][:] = np.linalg.qr(axes)[0]
    old['anchor'][:] = rng.uniform(-1, 1, old['anchor'].shape)
    old['body'][:, 1::2] = [1, 2]
    order = np.array([rng.permutation([0, 1, 3, 4, -1, -1]) for _ in range(count)])
    rows, slots = np.nonzero(order >= 0)
    for name in ('contact_id', 'anchor', 'body'):
        new[name][rows, slots] = old[name][rows, order[rows, slots]]
    new['contact_id'][order < 0] = np.tile([10, 11], count)
    new['timestep'] = 0.09375
    for name in ('linear', 'angular', 'arm', 'inv_inertia'):
        new[name][:] = rng.uniform(-0.5, 0.5, new[name].shape)
    matrix = new['inv_inertia']
    new['inv_inertia'] = matrix @ matrix.swapaxes(-2, -1)
    new['inv_mass'][:] = rng.uniform(0.1, 1, (count, 3))
    new['inv_mass'][:, 2] = 0
    new['inv_inertia'][:, 2] = 0
    new['friction'][:] = rng.uniform(0, 2, order.shape)
    totals = rng.uniform(-1, 1, (count, 5, 3)).astype(dtype)
    totals[..., 0] = abs(totals[..., 0])
    expected = _world_reference(new, old, totals, order)
    result = tgs_frame_warmstart(**new, history=_reference_save(old, totals))
    assert_array_equal(result.source, order)
    for _name, actual, want in zip(result._fields[1:], result[1:], expected, strict=True):
        assert actual.dtype == dtype
        ratio = abs(actual - want) / ((1 + abs(want)) * 16 * np.finfo(dtype).eps)
        assert ratio.max() <= 1
    for name in ('linear', 'angular'):
        assert_array_equal(getattr(result, name)[:, 2], new[name][:, 2])
    saved = _reference_save(new, result.impulse)
    for name in ('contact_id', 'body', 'valid', 'anchor', 'frame', 'timestep'):
        assert_array_equal(getattr(saved, name), new[name])
    assert_array_equal(saved.impulse, result.impulse)


@pytest.fixture(params=(pytest.param("level1", marks=pytest.mark.simulator),
                        pytest.param("level2", marks=pytest.mark.compiled)))
def launch(request, tmp_path):
    from neuron_sim.solver.tgs.tgs_frame_warmstart import kernel as device
    from tests.support import kernel_contract_checks as _testing

    calls = []
    if request.param == "level2":
        compiler = compiled.fresh()

    def run(kernel, *args):
        if request.param == "level1":
            with _testing.simulator_only():
                result = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            neff, result = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert len(result) == len(kernel.writes)
        calls.append(kernel.segment)
        return result

    run.calls = calls
    yield run
    assert device.BINDING.segment in calls


def _kernel_scene(ids, count=1):
    shape = (count, len(ids))
    return dict(contact_id=np.tile(np.array(ids, np.int32), (count, 1)),
                body=np.broadcast_to(np.array([0, 1], np.int32), (*shape, 2)).copy(),
                anchor=np.zeros((*shape, 2, 3), np.float32), valid=np.ones(shape, bool),
                frame=np.broadcast_to(np.eye(3, dtype=np.float32), (*shape, 3, 3)).copy(),
                arm=np.zeros((*shape, 2, 3), np.float32), friction=np.ones(shape, np.float32),
                linear=np.zeros((count, 3, 3), np.float32), angular=np.zeros((count, 3, 3), np.float32),
                inv_mass=np.ones((count, 3), np.float32),
                inv_inertia=np.broadcast_to(np.eye(3, dtype=np.float32), (count, 3, 3, 3)).copy(),
                timestep=0.125, substep=0, enabled=np.ones(shape, bool))


def _check_calls(launch, start, segment, scene):
    batches = (len(scene["valid"]) + 127) // 128 if scene["valid"].size else 0
    assert launch.calls[start:] == [segment] * batches


def _kernel_save(launch, scene, totals):
    from neuron_sim.solver.tgs.tgs_frame_warmstart import kernel as device

    fields = {name: scene[name] for name in device.SAVE.reads if name != "impulse"}
    fields["impulse"] = np.broadcast_to(np.asarray(totals, np.float32), (*scene["valid"].shape, 3))
    expected = reference.save_frame_history(**fields)
    start = len(launch.calls)
    actual = device.save_frame_history(**fields, launch=launch)
    _check_calls(launch, start, device.SAVE.segment, scene)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want, strict=True)
    return actual, expected


def _check_float(got, want):
    want = np.asarray(want, dtype=float)
    assert got.shape == want.shape and np.isfinite(got).all()
    ratio = abs(got.astype(float) - want) / ((1 + abs(want)) * 16 * np.finfo(np.float32).eps)
    assert ratio.max(initial=0) <= 1
    return ratio.max(initial=0)


def _warm(launch, scene, histories=(None, None), tol=0):
    from neuron_sim.solver.tgs.tgs_frame_warmstart import kernel as device

    expected = reference.tgs_frame_warmstart(**scene, history=histories[1], anchor_tol=tol)
    start = len(launch.calls)
    result = device.tgs_frame_warmstart(**scene, history=histories[0], anchor_tol=tol, launch=launch)
    _check_calls(launch, start, device.BINDING.segment, scene)
    np.testing.assert_array_equal(result.source, expected.source, strict=True)
    active = expected.impulse[..., 0] > 0
    touched = np.zeros_like(scene["inv_mass"], bool)
    env, slot = np.nonzero(active)
    touched[env[:, None], scene["body"][env, slot]] = True
    unchanged = dict(impulse=~active, linear=~touched | (scene["inv_mass"] == 0),
                     angular=~touched | ~scene["inv_inertia"].any(axis=(-1, -2)))
    for name in ("impulse", "linear", "angular"):
        got, want = getattr(result, name), getattr(expected, name)
        assert got.dtype == want.dtype == np.float32
        _check_float(got, want)
        assert got[unchanged[name]].tobytes() == want[unchanged[name]].tobytes()
    return result


def test_first_then_later_and_next_frame(launch):
    scene = _kernel_scene([7])
    assert _warm(launch, scene).source.item() == -1
    history = _kernel_save(launch, scene, [2, 0, 0])
    scene["timestep"] *= 2
    first = _warm(launch, scene, history)
    _check_float(first.linear[0, :, 0], [-4, 4, 0])
    scene.update(linear=first.linear, angular=first.angular, substep=1)
    later = _warm(launch, scene, history)
    assert later.source.item() == -1 and not later.impulse.any()
    solved = _kernel_save(launch, scene, [5, -1, 2])
    scene.update(substep=0, timestep=0.125)
    third = _warm(launch, scene, solved)
    _check_float(third.impulse[0, 0], [2.5, -0.5, 1])


def test_reorder_and_wide_ids(launch):
    old = _kernel_scene([16777216, 16777217, 2147483647], 7)
    old["body"][:, 2] = [1, 2]
    history = _kernel_save(launch, old, [[1, 0, 0], [2, 0, 0], [3, 0, 0]])
    new = _kernel_scene([2147483647, 16777217, 16777216, 10], 7)
    new["body"][:, 0] = [1, 2]
    new["body"][1, 1] = [1, 0]
    actual = _warm(launch, new, history)
    np.testing.assert_array_equal(actual.source[0], [2, 1, 0, -1])
    _check_float(actual.linear[0, :, 0], [-3, 0, 3])
    assert actual.source[1, 1] == -1


def test_nearest_tie_duplicate_and_consumption(launch):
    old = _kernel_scene([3, 3, 3], 7)
    old["anchor"][:, :, 1, 2] = [-0.125, 0.125, 0.125]
    history = _kernel_save(launch, old, [[2, 0, 0], [3, 0, 0], [99, 0, 0]])
    new = _kernel_scene([3, 3, 3, 3], 7)
    new["anchor"][:, :, 1, 2] = [0, 0, 0.0625, -0.0625]
    new["anchor"][1, :2, 1, 2] = 0.1
    new["anchor"][2, 0, 0, 1] = 0.3
    new["enabled"][3, 0] = False
    actual = _warm(launch, new, history, 0.25)
    np.testing.assert_array_equal(actual.source[:4], [[0, -1, 1, -1], [1, -1, 0, -1],
                                                     [-1, 0, 1, -1], [-1, 0, 1, -1]])


def test_frame_change_disk_and_torque(launch):
    old = _kernel_scene([1, 2, 3])
    old["frame"][:, 0] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    history = _kernel_save(launch, old, [[3, -2, 4], [4, 1, 0], [1, 1, 2]])
    new = _kernel_scene([1, 2, 3])
    new["frame"][:, 1] = np.diag([-1, -1, 1])
    new["frame"][:, 2] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    new["friction"] = [0.5, 1, 0]
    new["arm"][:, 0] = [[0, 1, 0], [1, 0, 0]]
    new["inv_mass"][0, 0] = 0
    new["inv_inertia"][0, 1] = 0
    actual = _warm(launch, new, history)
    _check_float(actual.impulse[0], [[2, 0.6, 0.8], [0, 0, 0], [2, 0, 0]])
    _check_float(actual.angular[0, 0], [-0.8, 0, 2])


def test_retired_cache_and_invalid_slots(launch):
    old = _kernel_scene([4, 5, -1], 7)
    old["valid"][:, 0] = False
    old["enabled"][:, 1] = False
    old["frame"][:] = np.nan
    history = _kernel_save(launch, old, [np.nan, np.inf, 0])
    assert not history[0].valid.any() and not history[0].frame.any()
    new = _kernel_scene([4, 5, 6], 7)
    new["linear"][:, 0, 2] = -0.
    new["angular"][:, 1, 1] = -0.
    assert (_warm(launch, new, history).source == -1).all()
    empty = _kernel_save(launch, _kernel_scene([], 7), [0, 0, 0])
    assert (_warm(launch, new, empty).source == -1).all()


def test_mixed_tail_and_runtime_rebind(launch):
    old = _kernel_scene([4, 6], 129)
    history = _kernel_save(launch, old, [[2, 0, 0], [1, -1, 1]])
    new = _kernel_scene([6, 4], 129)
    new["valid"][1::4, 0] = False
    new["contact_id"][2::4, 1] = -1
    new["enabled"][3::4] = False
    new["arm"][3::4] = np.nan
    new["frame"][3::4] = np.nan
    new["inv_inertia"][::3, 0] = 0
    new["inv_mass"][::3, 0] = 0
    new["linear"][:, 0, 0] = -0.
    new["angular"][:, 0, 1] = -0.
    new["arm"][:, 1, 0, 1] = 2
    new["anchor"][-1, 0, 1, 2] = 0.26
    new["contact_id"][-1, 1] = 6
    actual = _warm(launch, new, history, 0.25)
    np.testing.assert_array_equal(actual.source[[0, -1]], [[1, 0], [-1, 1]])


def test_oblique_basis_shared_bodies(launch):
    rng = np.random.default_rng(143)
    old, new = _kernel_scene([2, 3, 4], 7), _kernel_scene([4, 2, 3], 7)
    old["body"][:] = [[0, 1], [1, 2], [2, 0]]
    new["body"][:] = old["body"][:, [2, 0, 1]]
    for scene in (old, new):
        scene["frame"][:] = np.linalg.qr(rng.normal(size=scene["frame"].shape))[0]
    for name in ("arm", "linear", "angular", "inv_mass", "friction"):
        new[name][:] = rng.random(new[name].shape)
    matrix = rng.random(new["inv_inertia"].shape)
    new["inv_inertia"][:] = matrix @ matrix.swapaxes(-1, -2)
    new["timestep"] = 0.173
    history = _kernel_save(launch, old, rng.uniform(-1, 1, (7, 3, 3)))
    result = _warm(launch, new, history)
    assert np.count_nonzero(result.impulse[..., 0]) > 0
