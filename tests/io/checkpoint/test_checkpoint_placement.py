"""Where restoring state places it: staged on one core unpacked, then placed again the way the Sim was placed.

The trainium cases run on the in-memory device of tests/runtime/test_device_envs_per_partition.py with the
forward of the staged rows replaced by a recorder, so they check placement and the copy of the state only; the
tests in tests/chip/io/test_checkpoint_placement.py run the real forward. The cpu case checks that the host
forward of a restore runs unpacked; the simulator case runs restore and warm-up inside the setting.
"""

from copy import copy

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import DeviceError, UnsupportedSettingError
from neuron_sim.io.checkpoint import checkpoint_step_extension as checkpoint
from neuron_sim.runtime import device as _device
from neuron_sim.runtime import launcher, layout, step_extension
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.sim import Sim
from tests.runtime.test_device_envs_per_partition import NENV, XML, Runtime

PLACEMENTS = [(1, 1), (2, 1), (1, 2), (2, 2)]
EDGE = [0, 127, 128, 255, 256, NENV - 1]


@pytest.fixture
def trn(monkeypatch, tmp_path):
    """Route device.py to an in-memory runtime with two visible cores."""
    node = tmp_path / 'neuron0'
    node.touch()
    runtime = Runtime()
    monkeypatch.setattr(_device, '_DEVICE', node)
    monkeypatch.setattr(_device, '_runtime', lambda: (runtime, runtime))
    monkeypatch.setattr(_device, 'topology', lambda: dict(lnc=1, visible=2, cores_per_chip=8))
    monkeypatch.setattr(launcher, '_recorder', None)
    return runtime


@pytest.fixture
def uploads(monkeypatch):
    """The ``(shards, envs_per_partition)`` settings in force at each upload of host Data."""
    seen = []
    upload = _device.upload

    def recording(model, data, *args, **kwargs):
        seen.append((launcher._SHARDS.get(), launcher._ENVS_PER_PARTITION.get()))
        return upload(model, data, *args, **kwargs)

    monkeypatch.setattr(_device, 'upload', recording)
    return seen


@pytest.fixture
def forwards(monkeypatch):
    """The envs_per_partition setting and the placement of the state at each forward; the forward is skipped.

    Like the real forward, it starts the Sim's accounting afresh.
    """
    seen = []

    def forward(sim):
        seen.append((launcher._ENVS_PER_PARTITION.get(), checkpoint._placement(sim)))
        sim._recorder.reset()
        sim._last_run = {'forward': len(seen)}

    monkeypatch.setattr(Sim, 'forward', forward)
    return seen


def _downloads(sim, read):
    """``(bytes, copies)`` that ``read(copy)`` downloads from a copy of ``sim`` with its own recorder."""
    probe = copy(sim)
    probe._recorder = Recorder()
    read(probe)
    report = probe.accounting()
    return report['totals']['bytes_out'], report['copies']['out']


def _placed(cores, count):
    """A trainium Sim placed on ``cores`` cores with ``count`` environments per partition, every row distinct."""
    with launcher.shards(cores), launcher.envs_per_partition(count):
        sim = Sim(XML, NENV, 'trn')
    qpos = 1 + np.arange(NENV * 2, dtype=np.float32).reshape(NENV, 2)
    sim.write(qpos=qpos, qvel=-qpos)
    return sim, qpos


@pytest.mark.parametrize('cores,count', PLACEMENTS)
def test_restore_stages_unpacked_and_keeps_the_placement(trn, uploads, forwards, tmp_path, cores, count):
    sim, qpos = _placed(cores, count)
    path = tmp_path / 'state.bin'
    checkpoint.save_state(sim, path)
    sim.write(qpos=np.zeros_like(qpos))
    uploads.clear()
    # The settings in force at the call place nothing: the Sim keeps the placement it was made with.
    with launcher.shards(1), launcher.envs_per_partition(4):
        checkpoint.restore_state(sim, path)
    assert uploads == ([(1, 1)] if (cores, count) == (1, 1) else [(1, 1), (cores, count)])
    assert forwards == [(1, (1, 1))]
    assert checkpoint._placement(sim) == (cores, count)
    np.testing.assert_array_equal(sim.read('qpos')['qpos'], qpos)
    np.testing.assert_array_equal(sim.read('qvel')['qvel'], -qpos)


@pytest.mark.parametrize('cores,count', PLACEMENTS)
def test_partial_restore_merges_into_the_other_rows(trn, uploads, forwards, tmp_path, cores, count):
    sim, qpos = _placed(cores, count)
    path = tmp_path / 'state.bin'
    checkpoint.save_state(sim, path)
    sim.write(qpos=np.zeros_like(qpos))
    selected = np.zeros(NENV, bool)
    selected[EDGE] = True
    uploads.clear()
    checkpoint.restore_state(sim, path, selected=selected)
    assert uploads == [(1, 1), (cores, count)]
    assert checkpoint._placement(sim) == (cores, count)
    expected = np.where(selected[:, None], qpos, 0)
    np.testing.assert_array_equal(sim.read('qpos')['qpos'], expected)


@pytest.mark.parametrize('cores,count', PLACEMENTS[1:])
def test_fork_keeps_the_placement(trn, uploads, forwards, tmp_path, cores, count):
    sim, qpos = _placed(cores, count)
    path = tmp_path / 'state.bin'
    sim.save(path)
    before = sim._data
    uploads.clear()
    with launcher.shards(1), launcher.envs_per_partition(4):
        branch = sim.fork(path)
    assert uploads == [(1, 1), (cores, count)]
    assert checkpoint._placement(branch) == (cores, count) and branch._data is not before
    assert sim._data is before and checkpoint._placement(sim) == (cores, count)
    np.testing.assert_array_equal(branch.read('qpos')['qpos'], qpos)


@pytest.mark.parametrize('cores,count', PLACEMENTS[1:])
def test_forward_placed_keeps_the_placement(trn, uploads, forwards, cores, count):
    sim, qpos = _placed(cores, count)
    unpacked, _ = _placed(1, 1)
    first = _downloads(sim, lambda probe: probe.read(*checkpoint.STATE_FIELDS, 'flags', 'overflow_count'))
    second = _downloads(unpacked, lambda probe: (probe.read(*layout.table(probe._model)),
                                                 step_extension.read_state(probe)))
    uploads.clear()
    checkpoint.forward_placed(sim)
    assert uploads == [(1, 1), (cores, count)]
    assert forwards == [(1, (1, 1))]
    assert sim._last_run == {'forward': 1}
    # both downloads are counted: the state read before the forward and the forwarded rows read after it
    report = sim.accounting()
    assert first[1] > 0 and second[1] > 0
    assert (report['totals']['bytes_out'], report['copies']['out']) == (first[0] + second[0], first[1] + second[1])
    assert report['copies']['in'] > 0
    assert checkpoint._placement(sim) == (cores, count)
    np.testing.assert_array_equal(sim.read('qpos')['qpos'], qpos)


@pytest.mark.parametrize('cores,count', PLACEMENTS[1:])
def test_forward_placed_keeps_the_flags_and_counters(trn, uploads, forwards, cores, count):
    """Flags and overflow counters set by earlier steps survive the round trip, as a forward keeps them."""
    sim, qpos = _placed(cores, count)
    rows = np.arange(NENV)
    shapes = sim.read('flags', 'overflow_count')
    flags = (rows % 7 + 1).astype(shapes['flags'].dtype)
    counters = (1 + np.arange(shapes['overflow_count'].size)).reshape(shapes['overflow_count'].shape)
    counters = counters.astype(shapes['overflow_count'].dtype)
    sim._store('flags', rows, flags)
    sim._store('overflow_count', rows, counters)
    # the stubbed forward adds nothing, so both come back as written
    checkpoint.forward_placed(sim)
    assert forwards == [(1, (1, 1))]
    assert checkpoint._placement(sim) == (cores, count)
    after = sim.read('flags', 'overflow_count')
    np.testing.assert_array_equal(after['flags'], flags)
    np.testing.assert_array_equal(after['overflow_count'], counters)
    np.testing.assert_array_equal(sim.read('qpos')['qpos'], qpos)


def test_forward_placed_refuses_topic_state_and_other_devices(trn, uploads, forwards, monkeypatch):
    sim, _ = _placed(1, 2)
    data = sim._data
    uploads.clear()
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint.plan, 'declarations', lambda model: ('render',))
        with pytest.raises(UnsupportedSettingError, match='physics-only'):
            checkpoint.forward_placed(sim)
    assert sim._data is data and uploads == [] and forwards == []
    with pytest.raises(DeviceError, match='sim.forward'):
        checkpoint.forward_placed(Sim(XML, 2))


def test_host_restore_forward_runs_unpacked(forwards):
    sim = Sim(XML, 3)
    state = sim.get_state()
    with ns.envs_per_partition(2):
        sim.set_state(state)
    assert forwards == [(1, (1, 1))]


@pytest.mark.simulator
def test_simulator_restore_and_warmup_inside_the_setting():
    from tests.runtime.fused.test_fused_step_envs_per_partition import short

    sim = Sim(short('humanoid'), 7, device='simulator')
    sim.write(qvel=np.random.default_rng(5).normal(size=(7, sim._model.nv)).astype(np.float32))
    sim.step(2)
    qpos = sim.read('qpos')['qpos']
    with ns.envs_per_partition(2):
        sim.set_state(sim.get_state())
        np.testing.assert_array_equal(sim.read('qpos')['qpos'], qpos)
        assert sim.warmup() is True
    np.testing.assert_array_equal(sim.read('qpos')['qpos'], qpos)
    with ns.envs_per_partition(2):
        sim.step(1)
    assert np.isfinite(sim.read('qpos')['qpos']).all()
