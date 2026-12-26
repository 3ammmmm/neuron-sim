"""Post-commit views through the public step, including compiled batch_view_step leaves."""

from contextlib import nullcontext

import numpy as np
import pytest

from neuron_sim.runtime import launcher, plan
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.sim import Sim
from neuron_sim.io.state.batch_view_step.static import BINDING, VIEW_AXES
from tests.support.cases.views_step_reference import MJCF, Snapshot, Step, Write, views_step_reference
from tests.io.state.test_batch_view_step import launch as launch

CONTACT = """<mujoco><option gravity="0 0 0" timestep=".015625"/><worldbody>
<geom type="plane" size="1 1 .1"/><body><joint type="slide" axis="0 0 1"/>
<geom size=".125" mass="1"/></body></worldbody></mujoco>"""


@pytest.fixture(autouse=True)
def clear_recorder():
    yield
    launcher.set_recorder(None)


def _check(event, view):
    assert view.keys() == VIEW_AXES.keys()
    np.testing.assert_array_equal(view['env_ids'], np.asarray(event.env_ids, np.int64), strict=True)
    np.testing.assert_array_equal(view['frame'], np.full(len(event.env_ids), event.version, np.int64), strict=True)
    np.testing.assert_array_equal(view['generation'], 0)
    for name in ('ready', 'committed', 'qpos_valid', 'qvel_valid', 'body_valid'):
        assert view[name].dtype == bool and view[name].all(), name
    for name in ('qpos', 'qvel'):
        np.testing.assert_array_equal(view[name + '_adr'], 0)
        if event.env_ids:
            np.testing.assert_array_equal(view[name][:, 0], event.expected[name], strict=True)
    np.testing.assert_array_equal(view['time'], event.expected['time'], strict=True)
    np.testing.assert_array_equal(view['xpos'][:, 1, 0], event.expected['qpos'][:, 0], strict=True)
    np.testing.assert_array_equal(view['cvel'][:, 1, 3], event.expected['qvel'][:, 0], strict=True)


def _replay(device, size, dtype):
    sim = Sim(MJCF, size, device=device, dtype=dtype)
    views.enable(sim)
    retained = []
    for event in views_step_reference(size, dtype):
        if isinstance(event, Write):
            views.write(sim, env_ids=event.env_ids, **event.values)
        elif isinstance(event, Step):
            sim.step(event.count)
            if event.count:
                records = launcher.last_run()['steps']
                publications = [record for record in records if record['segment'] == views.BINDING.segment]
                assert len(publications) == event.count and records[-1] is publications[-1]
                if device == 'sim':
                    for record in publications:
                        assert record['execution'] == 'simulator'
                        assert [part['kernel'] for part in record['steps']] == [BINDING.segment] * ((size + 127) // 128)
        else:
            assert isinstance(event, Snapshot)
            ids = None if event.full else event.env_ids
            snapshot = views.snapshot(sim)
            actual = snapshot.read(env_ids=ids)
            retained.append((event, snapshot, actual))
            for name, values in sim.read('ctrl', 'qfrc_applied', env_ids=ids).items():
                np.testing.assert_array_equal(values, event.expected[name], strict=True)
        for checkpoint, old, readback in retained:
            _check(checkpoint, readback)
            np.testing.assert_array_equal(old.frame, checkpoint.version)
            assert not old.data.qpos.flags.writeable
            assert not np.shares_memory(old.data.qpos, sim._data.view_values)
    event, old, readback = next(item for item in retained if len(set(item[0].env_ids)) < len(item[0].env_ids))
    readback['qpos'][0] = -99
    assert readback['qpos'][3, 0, 0] == event.expected['qpos'][3, 0]
    _check(event, old.read(env_ids=event.env_ids))
    _check(retained[-1][0], views.snapshot(sim).read())


@pytest.mark.simulator
@pytest.mark.parametrize('device,dtype', [('reference', np.float64), ('reference', np.float32),
                                          pytest.param('sim', np.float32, marks=pytest.mark.simulator)])
@pytest.mark.parametrize('size', [1, 7, 129])
def test_transactions(device, dtype, size):
    from tests.support import kernel_contract_checks as _testing
    with _testing.simulator_only() if device == 'sim' else nullcontext():
        _replay(device, size, dtype)


@pytest.mark.parametrize('launch', [pytest.param('trn2', marks=(pytest.mark.simulator, pytest.mark.compiled))],
                         indirect=True)
def test_compiled_transactions(launch, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    original = _conv.Kernel.simulate_batch
    ports_seen = set()

    def execute(kernel, *ports):
        if kernel.segment != BINDING.segment:
            return original(kernel, *ports)
        ports_seen.add(kernel.input_names)
        return launch(kernel, *ports)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', execute)
    _replay('sim', 129, np.float32)
    assert ports_seen == {('values', 'history', 'ids', 'tags', 'versions', 'previous'),
                          ('values', 'header', 'objects', 'env_ids')}


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_mixed_frames_and_reset(device):
    sim = Sim(MJCF, 4, device=device)
    views.enable(sim)
    sim.step()
    before = views.snapshot(sim)
    sim.write(qpos=np.arange(4, dtype=np.float32)[:, None] + 3)
    generation = np.array([0, 0, 2**43, 0])
    frame = np.array([2**48 + 3, 2, 7, 1])
    versions = dict.fromkeys(BINDING.reads, (generation, frame))
    versions['cvel'] = generation, frame - [0, 1, 0, 0]
    views.publish(sim, frame=frame, generation=generation, ready=[True, True, False, True], field_versions=versions)
    view = views.snapshot(sim).read(env_ids=[2, 0, 3, 1, 0])
    np.testing.assert_array_equal(view['generation'], [2**43, 0, 0, 0, 0])
    np.testing.assert_array_equal(view['frame'], [-1, frame[0], 1, 1, frame[0]])
    np.testing.assert_array_equal(view['ready'], [False, True, True, True, True])
    np.testing.assert_array_equal(view['committed'], [False, True, False, False, True])
    np.testing.assert_array_equal(view['qpos'][:, 0, 0], [0, 3, 0, 0, 3])
    np.testing.assert_array_equal(view['qpos_adr'][:, 0, 0], [-1, 0, 0, 0, 0])
    np.testing.assert_array_equal(before.read()['qpos'], 0)
    sim.step()
    np.testing.assert_array_equal(views.snapshot(sim).read()['frame'], [frame[0] + 1, 2, 0, 2])


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_contact_expires_after_integration(device):
    sim = Sim(CONTACT, 2, device=device)
    views.enable(sim)
    views.write(sim, qpos=np.array([[.1], [.25]], np.float32), qvel=np.array([[4], [0]], np.float32))
    selection = dict(env_ids=[1, 0, 0], joint_ids=[0, 0], body_ids=[1, 0, 1], slot_ids=[0, 0])
    old = views.snapshot(sim)
    sim.step()
    current = views.snapshot(sim).read(**selection)
    for name, ids in selection.items():
        np.testing.assert_array_equal(current[name], ids)
    assert not current['contact_valid'].any()
    for name in ('contact_geom', 'contact_cand'):
        np.testing.assert_array_equal(current[name], -1)
    for name in ('contact_pos', 'contact_frame', 'contact_dist'):
        np.testing.assert_array_equal(current[name], 0)
    previous = old.read(**selection)
    np.testing.assert_array_equal(previous['contact_valid'], [[False, False], [True, True], [True, True]])
    np.testing.assert_array_equal(previous['contact_geom'][1, 0], [0, 1])
    np.testing.assert_array_equal(current['xpos'][:, 0, 2], current['qpos'][:, 0, 0])


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_ragged_identity(device):
    xml = '''<mujoco><option gravity="0 0 0"><flag constraint="disable"/></option><worldbody>
    <body><joint type="ball"/><geom size=".125"/></body>
    <body><joint type="slide" axis="1 0 0"/><geom size=".125"/></body></worldbody></mujoco>'''
    sim = Sim(xml, 3, device=device)
    views.enable(sim)
    positions = np.eye(3, 5, dtype=np.float32)
    positions[:, 4] = [3, 7, 11]
    views.write(sim, qpos=positions)
    sim.step()
    snapshot = views.snapshot(sim)
    view = snapshot.read(env_ids=[2, 0, 2], joint_ids=[1, 0, 1], body_ids=[2, 0, 1])
    np.testing.assert_array_equal(view['joint_ids'], [1, 0, 1])
    np.testing.assert_array_equal(view['qpos'][:, 1], positions[[2, 0, 2], :4])
    np.testing.assert_array_equal(view['qpos'][:, 2, 0], [11, 3, 11])
    np.testing.assert_array_equal(view['qpos'][:, 0, 1:], 0)
    np.testing.assert_array_equal(view['qpos_adr'][0], [[4, -1, -1, -1], [0, 1, 2, 3], [4, -1, -1, -1]])
    np.testing.assert_array_equal(view['qvel_adr'][0], [[3, -1, -1], [0, 1, 2], [3, -1, -1]])
    for name in ('qpos', 'qvel'):
        np.testing.assert_array_equal(view[name + '_valid'], view[name + '_adr'] >= 0)
    with pytest.raises(IndexError):
        snapshot.read(env_ids=[3])


@pytest.mark.simulator
def test_failed_publication_is_atomic(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    sim = Sim(MJCF, 129, device='sim')
    views.enable(sim)
    original = _conv.Kernel.simulate_batch
    calls = 0

    def fail_tail(kernel, *ports):
        nonlocal calls
        if kernel.segment == BINDING.segment:
            calls += 1
            if calls % 2 == 0:
                raise RuntimeError('publication tail')
        return original(kernel, *ports)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', fail_tail)
    with pytest.raises(RuntimeError, match='publication tail'):
        views.write(sim, env_ids=[128], qvel=np.ones((1, 1), np.float32))
    with pytest.raises(RuntimeError, match='publication tail'):
        sim.step()
    assert launcher.last_run() is None
    np.testing.assert_array_equal(views.snapshot(sim).frame, 0)
    for values in sim.read('time', 'qvel').values():
        np.testing.assert_array_equal(values, 0)


def test_aliased_readback_detected(monkeypatch):
    from neuron_sim.io.state.batch_view_step.reference import StateSnapshot

    original = StateSnapshot.read
    buffer = np.empty(7, np.float32)

    def alias(snapshot, **selection):
        result = original(snapshot, **selection)
        if result['time'].size == buffer.size:
            buffer[:] = result['time']
            result['time'] = buffer
        return result

    monkeypatch.setattr(StateSnapshot, 'read', alias)
    with pytest.raises(AssertionError, match='Arrays are not equal'):
        _replay('reference', 7, np.float32)


def test_disabled_forward_and_failure():
    plain = Sim(MJCF)
    original = plan.build_plan(plain._model)
    sim = Sim(MJCF)
    views.enable(sim)
    sim.forward()
    sim.step(0)
    np.testing.assert_array_equal(views.snapshot(sim).frame, [0])
    with pytest.raises(ValueError):
        views.write(sim, qpos=np.ones(2, np.float32))
    with pytest.raises(ValueError):
        views.publish(sim, field_versions={})
    np.testing.assert_array_equal(views.snapshot(sim).frame, [0])
    plain.step()
    assert plan.build_plan(plain._model) == original
    assert all(record['segment'] != views.BINDING.segment for record in launcher.last_run()['steps'])
    with pytest.raises(ValueError, match='not enabled'):
        views.snapshot(plain)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['frame', 'address', 'payload'])
def test_kernel_fault_detected(monkeypatch, fault):
    from neuron_sim.runtime import conv as _conv
    original = _conv.Kernel.simulate_batch

    def corrupt(kernel, *ports):
        output = original(kernel, *ports)
        if kernel.segment == BINDING.segment:
            if len(ports) == 6 and fault == 'frame':
                output[1].reshape(128, -1)[0, 4] += 1
            if len(ports) == 4 and fault != 'frame':
                output[1 if fault == 'address' else 0].reshape(128, -1)[0, 43 if fault == 'address' else 0] += 1
        return output

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', corrupt)
    with pytest.raises(AssertionError, match='Arrays are not equal'):
        _replay('sim', 7, np.float32)


@pytest.mark.parametrize('device,dtype', [('reference', np.float64),
                                          pytest.param('sim', np.float32, marks=pytest.mark.simulator),
                                          pytest.param('trn', np.float32, marks=pytest.mark.chip)])
def test_reset_counts_every_reset_row(device, dtype):
    """views.reset counts resets on the Sim itself on every device, so reset policies see the episode."""
    sim = Sim(MJCF, 3, device=device, dtype=dtype)
    views.enable(sim)
    sim.step()
    views.reset(sim, env_ids=[2, 0])
    views.reset(sim, env_ids=[2])
    np.testing.assert_array_equal(sim.reset_counts(), [2, 1, 3])
    seen = []

    def policy(sim, env_ids, start, episodes):
        seen.append(episodes.copy())
        return {}

    views.reset(sim, env_ids=[2, 1], policy=policy)
    np.testing.assert_array_equal(seen[0], [3, 1])
    np.testing.assert_array_equal(sim.reset_counts(), [2, 2, 4])
