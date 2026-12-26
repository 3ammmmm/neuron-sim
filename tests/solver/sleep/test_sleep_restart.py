"""Closed-form continuations across sleep_step checkpoint boundaries.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.solver.sleep.sleep_restart import restore_sleep, save_sleep
from neuron_sim.solver.sleep.sleep_step.static import BINDING, FIELDS
from neuron_sim.solver.sleep.sleep_step.reference import run
from neuron_sim.types import make_data_class

Batch = make_data_class(spec.name for spec in FIELDS)
IDS = np.array([73, 10, 56, 88, 41])
ORDER = np.array([3, 4, 2, 1, 0])
DURATION = 0.34375


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def batch(dtype, nenv=1, *, reordered=False):
    model = SimpleNamespace(nbody=5, nedge=4, nsupport=0, nattachment=0, dt=0.125,
                            linear_threshold=0.5, angular_threshold=0.25, sleep_duration=DURATION)
    kinds = {'real': dtype, 'int': np.int32, 'bool': bool}
    fields = {spec.name: np.full((nenv, *field_shapes(spec, model)[0]), spec.zero, kinds[spec.kind])
              for spec in FIELDS}
    data = Batch(nenv, dtype, **fields)
    data.xquat[..., 0] = 1
    data.inv_mass.fill(0.5)
    data.inv_inertia[:] = np.eye(3)
    data.fixed[:, 1 if reordered else 4] = True
    data.valid.fill(True)
    data.edges[:] = ([(3, 0), (4, 2), (1, 3), (2, 1)] if reordered else
                     [(0, 2), (1, 3), (0, 4), (4, 1)])
    return model, data


def step(model, data, frame, columns):
    if frame == 4:
        data.xfrc_applied[:, columns[2], 0] = 4
    if frame == 5:
        data.wake_request[:, columns[1]] = True
    return run(model, data)


@pytest.mark.parametrize('cut', [1, 2, 3, 4, 5])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_timeline(dtype, nenv, cut):
    model, data = batch(dtype, nenv)
    data.quiet_time[:, [0, 2]] = 0.125
    data.xpos[..., 0] = np.arange(nenv)[:, None] + np.arange(5) * 2
    for frame in range(1, cut + 1):
        data = step(model, data, frame, np.arange(5))
    data.body_island.fill(99)
    archive = save_sleep(data, body_ids=IDS)
    _, target = batch(dtype, nenv, reordered=True)
    target.body_island.fill(17)
    target.wake_request.fill(True)
    target.xfrc_applied.fill(16)
    target.reset.fill(True)
    rows = np.arange(nenv)[::-1]
    restored = restore_sleep(archive, target, body_ids=IDS[ORDER], src_ids=rows, dst_ids=np.arange(nenv))
    equal(restored.nisland, 2)
    equal(restored.body_island, np.tile([0, -1, 1, 0, 1], (nenv, 1)))
    columns = np.argsort(ORDER)
    for frame in range(cut + 1, 10):
        restored = step(model, restored, frame, columns)
        for pair, start, wake in (([0, 2], 1, 4), ([1, 3], 0, 5)):
            members = columns[pair]
            ticks = frame + start if frame < wake else frame - wake
            equal(restored.quiet_time[:, members], min(ticks / 8, DURATION))
            equal(restored.sleeping[:, members], ticks >= 3)
            equal(restored.active[:, members], ticks < 3)
            equal(restored.wake[:, members], frame == wake)
            equal(restored.first_awake[:, members], frame == wake)
        equal(restored.active[:, columns[4]], False)
        expected = rows[:, None] + np.arange(5, dtype=dtype) * 2
        expected[:, 2] += min(max(frame - 3, 0), 3) / 32
        equal(restored.xpos[:, columns, 0], expected)
        equal(restored.qvel[:, columns[2], 0], 0.25 if 4 <= frame <= 6 else 0)
        equal(restored.solver_seed[:, columns[2], 0], 2 if frame == 5 else 0)
        equal(restored.xfrc_applied, 0)
        equal(restored.wake_request, False)


@pytest.mark.parametrize('held', [False, True])
@pytest.mark.parametrize('event', ['request', 'force', 'reset'])
def test_pending_once(dtype, held, event):
    model, data = batch(dtype)
    data.sleeping[:, :4] = True
    data.quiet_time[:, :4] = DURATION
    data.qvel[:, :4] = 9
    data.qacc_warmstart.fill(13)
    data.wake_request[:, 0] = event == 'request'
    data.xfrc_applied[:, 2, 0] = 4 if event == 'force' else 0
    data.reset[:] = event == 'reset'
    if held:
        data.flags[:] = 1 << bit('BAD_STATE')
        data = run(model, data)
    _, target = batch(dtype, reordered=True)
    restored = restore_sleep(save_sleep(data, body_ids=IDS), target, body_ids=IDS[ORDER])
    equal(restored.flags, (1 << bit('BAD_STATE')) if held else 0)
    equal(restored.wake_request[0], [False, False, False, False, event == 'request'])
    equal(restored.reset, event == 'reset')
    restored.flags.fill(0)
    first = run(model, restored)
    equal(first.first_awake[0], [False, False, event != 'reset', False, event != 'reset'])
    equal(first.solver_seed, 0)
    equal(first.reset, False)
    equal(first.wake_request, False)
    equal(first.xfrc_applied, 0)
    second = run(model, restore_sleep(save_sleep(first), target))
    equal(second.wake, False)
    equal(second.first_awake, False)
    if event == 'reset':
        equal(first.active, False)
        equal(first.sleeping, False)
        equal(first.quiet_time, 0)
        equal(second.xpos[0, 2], 9 / 8)
    else:
        equal(second.quiet_time[:, [2, 4]], 0.125)
        equal(second.sleeping[:, [0, 3]], True)
        equal(second.xpos[0, 2, 0], 1 / 16 if event == 'force' else 0)


def test_selective_snapshot(dtype, tmp_path):
    model, source = batch(dtype, 7)
    source.quiet_time[:] = np.arange(7)[:, None] / 32
    source.xquat[:, :, :] = [0, 1, 0, 0]
    source.qacc_warmstart[:] = np.arange(7)[:, None, None]
    source.qvel[..., 0] = 0.25
    source.active.fill(True)
    source.wake.fill(True)
    source.first_awake.fill(True)
    source.solver_seed.fill(7)
    source.qacc.fill(16)
    archive = save_sleep(source)
    source.quiet_time.fill(0)
    path = tmp_path / 'sleep.npz'
    np.savez(path, **archive)
    _, target = batch(dtype, 129)
    for name in BINDING.writes:
        getattr(target, name).fill(1)
    target.valid[2] = False
    dst = [128, 0, 127]
    with np.load(path, allow_pickle=False) as saved:
        result = restore_sleep(saved, target, src_ids=[6, 2, 6], dst_ids=dst)
    untouched = np.ones(129, bool)
    untouched[dst] = False
    for name in BINDING.writes:
        equal(getattr(target, name), 1)
        assert getattr(result, name)[untouched].tobytes() == getattr(target, name)[untouched].tobytes()
    for name in ('active', 'wake', 'first_awake', 'solver_seed'):
        equal(getattr(result, name)[dst], 0)
    equal(result.qacc, 0)
    equal(result.xquat[dst, 0], np.tile([0, 1, 0, 0], (3, 1)))
    result.quiet_time[128] = 0
    equal(archive['quiet_time'][6], 6 / 32)
    advanced = run(model, result)
    equal(advanced.quiet_time[dst, 0], [0.125, 0.1875, 0.3125])
    equal(advanced.solver_seed[dst, 0, 0], [6, 2, 6])
    equal(advanced.xpos[dst, 0, 0], 1 / 32)


@pytest.mark.parametrize('change', ['split', 'merge', 'exchange', 'fixed', 'invalid'])
def test_topology_atomic(dtype, change):
    _, source = batch(dtype, 2)
    archive = save_sleep(source)
    _, target = batch(dtype, 2)
    target.quiet_time.fill(0.25)
    if change == 'split':
        target.valid[1, 0] = False
    elif change == 'merge':
        target.edges[1, 3] = [1, 2]
    elif change == 'exchange':
        target.edges[1, :2] = [(0, 3), (1, 2)]
    elif change == 'fixed':
        target.fixed[1, 4] = False
    else:
        target.edges[1, 0] = [-1, 2]
    with pytest.raises(ValueError, match='topology|edge'):
        restore_sleep(archive, target)
    equal(target.quiet_time, 0.25)
    equal(restore_sleep(archive, target, src_ids=[0]).quiet_time[:, 0], [0, 0.25])


def test_empty_graph_and_relabel(dtype):
    model, data = batch(dtype, 2)
    data.valid.fill(False)
    data.edges.fill(-1)
    data.fixed[1] = True
    data.quiet_time[0, :4] = [0, 0.125, 0.25, DURATION]
    data.sleeping[0, 3] = True
    archive = save_sleep(data)
    archive['body_island'][0] = [8, 22, 0, 5, -1]
    data.sleeping.fill(False)
    result = run(model, restore_sleep(archive, data))
    equal(result.nisland, [4, 0])
    equal(result.sleeping[0], [False, False, True, True, False])
    equal(result.active[1], False)


@pytest.mark.parametrize('options', [dict(src_ids=[-1]), dict(src_ids=[1]), dict(src_ids=[True]),
                                     dict(src_ids=[0, 0], dst_ids=[0, 0]), dict(dst_ids=[]),
                                     dict(body_ids=[0, 1, 2, 3, 3]), dict(body_ids=IDS)])
def test_reject_mapping(options):
    _, data = batch(np.float32)
    with pytest.raises(ValueError):
        restore_sleep(save_sleep(data), data, **options)


def test_equivalent_rewiring(dtype):
    model, data = batch(dtype)
    data.edges[0, 2] = [0, 1]
    data.quiet_time[0, :4] = [0.25, 0.25, 0.125, 0.25]
    archive = save_sleep(data)
    data.edges[0] = [(3, 2), (2, 1), (1, 0), (-7, 14)]
    data.valid[0, 3] = False
    data.quiet_time.fill(0)
    restored = restore_sleep(archive, data)
    equal(restored.nisland, 1)
    equal(restored.quiet_time[0, :4], [0.25, 0.25, 0.125, 0.25])
    equal(run(model, restored).quiet_time[0, :4], 0.25)


def test_archive_layout_and_empty_selection(dtype):
    _, source = batch(dtype)
    archive = save_sleep(source)
    _, target = batch(dtype, 2)
    target.valid.fill(False)
    target.quiet_time.fill(0.25)
    equal(restore_sleep(archive, target, src_ids=[]).quiet_time, 0.25)
    with pytest.raises(ValueError, match='batch size'):
        restore_sleep(archive, target)
    with pytest.raises(ValueError, match='fields'):
        restore_sleep(dict(archive, wake=source.wake), source)
    with pytest.raises(ValueError, match='quiet_time'):
        restore_sleep(dict(archive, quiet_time=source.quiet_time[:, :-1]), source)
    with pytest.raises(ValueError, match='sleeping'):
        restore_sleep(dict(archive, sleeping=source.sleeping.astype(np.int32)), source)


@pytest.mark.parametrize('archive', [b'PK\x03\x04', 'sleep.npz', object(), None])
def test_reject_what_is_not_an_archive(archive):
    """The bytes of pbd_restart, a path, another tool's Snapshot object or None: ValueError, not TypeError."""
    _, data = batch(np.float32)
    with pytest.raises(ValueError, match='mapping returned by save_sleep'):
        restore_sleep(archive, data)


def test_reject_another_topic_and_lists():
    _, data = batch(np.float32)
    with pytest.raises(ValueError, match='fields'):
        restore_sleep({'xpos': np.zeros((1, 5, 3))}, data)
    archive = save_sleep(data)
    with pytest.raises(ValueError, match='not arrays'):
        restore_sleep(dict(archive, body_island=archive['body_island'].tolist()), data)


def test_a_diverged_row_stays_in_its_row(dtype):
    """A row whose real state went to NaN before the save comes back as NaN; the other row as saved."""
    _, data = batch(dtype, 2)
    data.quiet_time[0] = np.nan
    data.quiet_time[1] = 0.125
    archive = save_sleep(data)
    _, target = batch(dtype, 2)
    restored = restore_sleep(archive, target)
    assert np.isnan(restored.quiet_time[0]).all()
    equal(restored.quiet_time[1], 0.125)
