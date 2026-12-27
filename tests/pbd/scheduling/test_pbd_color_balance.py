"""Independent work and write-set checks against unbatched colored PBD.

Compare both physical execution paths with the independent float32 step.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.pbd.scheduling.pbd_color_balance.reference import pbd_color_balance
from neuron_sim.pbd.scheduling.pbd_colored_step.reference import pbd_colored_step
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_scene(dtype, size=1):
    rng = np.random.default_rng(860)
    vectors = (size, 12, 3)
    mass = rng.uniform(.5, 2, (size, 12)).astype(dtype)
    mass[:, 0] = 0
    return dict(timestep=.125, position=rng.normal(size=vectors).astype(dtype),
                velocity=rng.normal(size=vectors).astype(dtype), acceleration=rng.normal(size=vectors).astype(dtype),
                inv_mass=mass, valid=np.ones_like(mass, bool),
                endpoints=np.array([[0, 1], [2, 3], [4, 5], [0, 6], [1, 2], [5, 8]]),
                rest_length=rng.uniform(.3, 1.2, (size, 6)).astype(dtype),
                triangles=np.array([[7, 8, 9], [0, 10, 11], [3, 4, 7]]),
                rest_area=rng.uniform(.3, 1.2, (size, 3)).astype(dtype),
                colors=np.array([4, 4, 4, 4, 1, 19, 4, 4, 1]),
                constraint_valid=np.ones((size, 9), bool), iterations=3)


def _audit(data, work, batches, result):
    plan = result.plan
    topology = [*data['endpoints'], *data['triangles']]
    colors = data['colors']
    labels = sorted(set(colors))
    np.testing.assert_array_equal(plan.colors, labels)
    size, count = data['constraint_valid'].shape
    assert plan.load.shape == (size, len(labels), batches)
    assert plan.offsets.shape == (size, len(labels), batches + 1)
    assert plan.source_slot.shape == (size, count)
    assert plan.load.dtype == np.int64
    expected = np.zeros((size, count), np.intp)
    for env in range(size):
        costs = work if work.ndim == 1 else work[env]
        live = {slot for slot, nodes in enumerate(topology) if data['constraint_valid'][env, slot]
                and all(data['valid'][env, node] for node in nodes)}
        seen = set()
        cursor = 0
        for group, color in enumerate(labels):
            writers = set()
            remaining = {slot for slot in live if colors[slot] == color}
            queues = [[] for _ in range(batches)]
            while remaining:
                slot = max(remaining, key=lambda item: (int(costs[item]), -item))
                remaining.remove(slot)
                min(queues, key=lambda queue: sum(int(costs[item]) for item in queue)).append(slot)
            for batch, queue in enumerate(queues):
                start, stop = plan.offsets[env, group, batch:batch + 2]
                assert start == cursor and start <= stop <= count
                members = plan.source_slot[env, start:stop]
                load = 0
                for slot in members:
                    assert slot in live and slot not in seen and colors[slot] == color
                    seen.add(slot)
                    nodes = {node for node in topology[slot] if data['inv_mass'][env, node] > 0}
                    assert writers.isdisjoint(nodes)
                    writers.update(nodes)
                    load += int(costs[slot])
                assert members.tolist() == queue
                assert plan.load[env, group, batch] == load
                cursor = stop
        assert seen == live
        assert np.all(plan.source_slot[env, cursor:] == -1)
        expected[env, list(live)] = data['iterations']
    np.testing.assert_array_equal(result.executions, expected, strict=True)


def _reference_check(data, work, batches):
    reference = pbd_colored_step(**data)
    result = pbd_color_balance(**data, workload=work, batch_count=batches)
    _audit(data, work, batches, result)
    for field in reference._fields:
        actual = getattr(result, field)
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, getattr(reference, field), strict=True, err_msg=field)
    return result


@pytest.mark.parametrize('size,batches,rounds', [(1, 1, 1), (7, 2, 0), (7, 3, 4), (129, 4, 3), (1, 10, 2)])
def test_mixed(dtype, size, batches, rounds):
    data = _reference_scene(dtype, size)
    data['iterations'] = rounds
    data['valid'][1::3, 8] = False
    data['constraint_valid'][2::4, ::2] = False
    data['constraint_valid'][3::5, 5] = False
    work = np.random.default_rng(86).integers(0, 10, (size, 9))
    work[::2, 6] = 2**54
    _reference_check(data, work, batches)


@pytest.mark.parametrize('weights,slots,loads', [
    ([2] * 9, [0, 2, 6, 1, 3, 7], [6, 6]),
    ([0] * 9, [0, 1, 2, 3, 6, 7], [0, 0]),
    ([1, 3, 5, 2, 8, 9, 1000000, 5, 0], [6, 2, 7, 1, 3, 0], [1000000, 16]),
])
def test_stable_ties(dtype, weights, slots, loads):
    data = _reference_scene(dtype)
    plan = _reference_check(data, np.array(weights), 2).plan
    assert plan.source_slot[0, 2:8].tolist() == slots
    assert plan.load[0, 1].tolist() == loads


def test_two_round_chain(dtype):
    data = _reference_scene(dtype)
    data['position'].fill(0)
    data['position'][0, :3, 0] = [0, 3, 6]
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    data['inv_mass'].fill(1)
    data['constraint_valid'][:] = False
    data['constraint_valid'][0, [0, 4]] = True
    data['rest_length'].fill(1)
    data['iterations'] = 2
    result = _reference_check(data, np.arange(9), 2)
    np.testing.assert_array_equal(result.position[0, :3, 0], [1.875, 2.875, 4.25])
    np.testing.assert_array_equal(result.velocity[0, :3, 0], [15, -1, -14])
    np.testing.assert_array_equal(result.multiplier[0, [0, 4]], [-1.875, -1.75])


def test_revoke_and_restore(dtype):
    data = _reference_scene(dtype, 7)
    work = np.arange(9)
    first = _reference_check(data, work, 3)
    data.update(position=first.position, velocity=first.velocity)
    data['constraint_valid'][:, [4, 8]] = False
    data['constraint_valid'][0] = False
    data['rest_length'][:, 4] = np.nan
    second = _reference_check(data, work, 3)
    assert not second.plan.load[:, 0].any()
    assert not second.multiplier[:, [4, 8]].any()
    assert not second.solved[0].any()
    data.update(position=second.position, velocity=second.velocity)
    data['constraint_valid'][:] = True
    data['rest_length'][:, 4] = 1
    third = _reference_check(data, work, 3)
    np.testing.assert_array_equal(third.plan.source_slot, first.plan.source_slot)


def test_degenerate_and_fixed_still_visit(dtype):
    data = _reference_scene(dtype)
    data['inv_mass'][0, [2, 3, 4, 7]] = 0
    data['position'][0, 6] = data['position'][0, 0]
    data['velocity'].fill(0)
    data['acceleration'].fill(0)
    result = _reference_check(data, np.ones(9, int), 4)
    assert not result.solved[0, [1, 3, 8]].any()
    assert not result.multiplier[0, [1, 3, 8]].any()
    assert np.all(result.executions == 3)


@pytest.mark.parametrize('edges,faces', [(0, 0), (6, 0), (0, 3)])
def test_empty_families(dtype, edges, faces):
    data = _reference_scene(dtype)
    data.update(endpoints=data['endpoints'][:edges], triangles=data['triangles'][:faces],
                rest_length=data['rest_length'][:, :edges], rest_area=data['rest_area'][:, :faces],
                colors=data['colors'][6 - edges:6 + faces], constraint_valid=np.ones((1, edges + faces), bool))
    _reference_check(data, np.ones(edges + faces, int), 3)


@pytest.mark.parametrize('rounds', [0, 2])
def test_cross_batch_conflict(dtype, rounds):
    data = _reference_scene(dtype, 7)
    data['iterations'] = rounds
    data['inv_mass'][-1, 0] = 1
    data['constraint_valid'][-1, 3] = False
    with pytest.raises(ValueError, match='conflicting'):
        pbd_color_balance(**data, workload=np.ones(9, int), batch_count=9)
    data['constraint_valid'][-1, 7] = False
    _reference_check(data, np.ones(9, int), 9)


@pytest.mark.parametrize('work,batches', [(np.ones(8, int), 2), (np.ones(9), 2), (-np.ones(9, int), 2),
                                          (np.ones(9, int), 0), (np.ones(9, int), True),
                                          (np.full(9, 2**62), 1)])
def test_invalid_plan(dtype, work, batches):
    with pytest.raises(ValueError):
        pbd_color_balance(**_reference_scene(dtype), workload=work, batch_count=batches)


CASES = [('ties', 1, 1, 2), ('empty', 7, 1, 4), ('dynamic', 129, 2, 2), ('wide', 7, 0, 2),
         ('chain', 7, 3, 1), ('zero', 7, 1, 3), ('fixed', 7, 2, 2), ('repeat', 7, 2, 2),
         ('no_slots', 1, 2, 1)]


def _kernel_scene(case, env, rounds, batches):
    rng = np.random.default_rng(186)
    position, velocity, acceleration = rng.normal(size=(3, env, 8, 3)).astype(np.float32)
    mass = rng.uniform(.25, 2, (env, 8)).astype(np.float32)
    mass[:, 0] = 0
    valid = np.ones(mass.shape, bool)
    edges = np.array([[0, 1], [2, 3], [0, 4], [1, 5]])
    faces = np.array([[5, 6, 7]])
    colors = np.array([3, 3, 3, 11, 3])
    enabled = np.ones((env, len(colors)), bool)
    work = rng.integers(0, 12, enabled.shape)
    if case == 'ties':
        work = np.full(5, 6)
    elif case == 'empty':
        enabled[:] = False
    elif case == 'dynamic':
        enabled[::3, 0] = False
        enabled[1::4, 3] = False
        valid[::5, 7] = False
        position[~valid] = np.nan
        mass[2::3, 2] = 0
        work[::2, 1] = 2**54 + 1
        work[::2, 4] = 2**54 + 2
    elif case == 'wide':
        work[:] = [2**55 + 1, 2**55, 2**44 - 1, 0, 2**44 - 1]
        enabled[::2, 1] = False
    elif case == 'chain':
        edges, faces, colors = np.array([[0, 1], [1, 2]]), faces[:0], np.array([2, 5])
        enabled, work = enabled[:, :2], work[:, :2]
        position.fill(0)
        position[:, :3, 0] = (0, 3, 6)
        velocity.fill(0)
        acceleration.fill(0)
        mass.fill(1)
    elif case == 'zero':
        work.fill(0)
        enabled[:, 3] = False
    elif case == 'fixed':
        mass[::2] = 0
        velocity.fill(0)
        acceleration.fill(0)
        position[:, 1] = position[:, 0]
        position[:, 6] = position[:, 7]
    elif case == 'no_slots':
        edges, faces, colors = edges[:0], faces[:0], colors[:0]
        enabled, work = enabled[:, :0], work[:, :0]
    rest = rng.uniform(.25, 1.25, enabled.shape).astype(np.float32)
    rest[~enabled] = np.nan
    return dict(timestep=.5, position=position, velocity=velocity, acceleration=acceleration, inv_mass=mass,
                valid=valid, endpoints=edges, rest_length=rest[:, :len(edges)], triangles=faces,
                rest_area=rest[:, len(edges):], colors=colors, constraint_valid=enabled, iterations=rounds,
                workload=work, batch_count=batches)


def _kernel_check(data, result):
    ref = pbd_color_balance(**data)
    for actual, expected in zip(result.plan, ref.plan, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    for name in ('solved', 'executions'):
        np.testing.assert_array_equal(getattr(result, name), getattr(ref, name), strict=True)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name in ('predicted_position', 'position', 'velocity', 'multiplier'):
        actual, target = getattr(result, name), getattr(ref, name)
        assert actual.dtype == target.dtype == np.float32
        assert np.isfinite(actual).all() and np.isfinite(target).all()
        unchanged = fixed if name != 'multiplier' else target == 0
        np.testing.assert_array_equal(actual[unchanged], target[unchanged])
        scale = 1 + np.abs(target.astype(np.float64))
        if name == 'velocity':
            terms = np.abs(ref.position.astype(np.float64)) + np.abs(data['position'].astype(np.float64))
            scale = np.where(fixed[..., None], 1., 1 + terms / data['timestep']) * max(1, data['iterations'])
        ratio = np.abs(actual.astype(np.float64) - target) / (16 * np.finfo(np.float32).eps * scale)
        assert np.all(ratio <= 1), name
    return ref


def _compiled(leaf, frame, folder):
    tools = compiled.namespace()
    outputs = []
    for index, args in enumerate(leaf.batches(frame)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, batch = tools['compile_trn2'](leaf.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0 and batch is not None
        outputs.append(batch)
    values = {}
    for name, parts in zip(leaf.output_names, zip(*outputs, strict=True), strict=True):
        target = getattr(frame, name)
        assert all(part.dtype == target.dtype for part in parts)
        values[name] = np.concatenate(parts)[:frame.nenv].reshape(target.shape)
    return frame.replace(**values)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,env,rounds,batches', CASES)
def test_balance(level, case, env, rounds, batches, tmp_path, monkeypatch):
    from neuron_sim.runtime import executor

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.pbd.scheduling.pbd_color_balance import kernel

    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _kernel_scene(case, env, rounds, batches)
    model, frame = kernel.bind(**data)
    leaf = kernel.build(model) if level == 'trn2' else None
    for step in range(2 if case == 'repeat' else 1):
        if level == 'nki':
            with patch.object(executor, 'launch', wraps=executor.launch) as launched:
                output, info = _conv.run_segment(model, frame, kernel.BINDING.segment)
            assert launched.call_count == (env + 127) // 128
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('pbd_color_balance', 'kernel')
        else:
            output = _compiled(leaf, frame, tmp_path / str(step))
        result = kernel.unpack(model, output)
        _kernel_check(data, result)
        if case == 'repeat' and not step:
            data.update(position=result.position, velocity=result.velocity, workload=data['workload'][:, ::-1])
            data['constraint_valid'][::2, 1] = False
            _, frame = kernel.bind(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('error', ['conflicting', 'finite', 'int64'])
def test_nki_invalid_plan(error):
    from neuron_sim.pbd.scheduling.pbd_color_balance import kernel

    data = _kernel_scene('wide', 7, 0, 2)
    if error == 'conflicting':
        data['inv_mass'][-1, 0] = 1
    elif error == 'finite':
        data['rest_area'][-1, 0] = np.nan
    else:
        data['workload'][-1] = 2**62
    with pytest.raises(ValueError, match=error):
        kernel.pbd_color_balance(**data)


@pytest.mark.simulator
def test_nki_wrong_priority(monkeypatch):
    from neuron_sim.pbd.scheduling.pbd_color_balance import kernel

    choose = kernel._choose
    monkeypatch.setattr(kernel, '_choose', lambda cx, eligible, digits, ids, largest:
                        choose(cx, eligible, digits, ids, False))
    data = _kernel_scene('wide', 7, 0, 2)
    result = kernel.pbd_color_balance(**data)
    with pytest.raises(AssertionError):
        _kernel_check(data, result)
