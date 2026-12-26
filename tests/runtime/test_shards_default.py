"""``ns.shards()`` with no count, resolved against a stubbed core count.

``shards(None)`` asks for the cores of one chip: every core of the first visible chip (8 at LNC=1, 4 at LNC=2),
or every visible core when fewer than one chip's worth are visible. A host with more than one visible chip is
not refused. An explicit count is used as given, and one that does not fit in one visible chip is still refused
before anything is placed. The device runtime is the in-memory one of test_device_envs_per_partition, so no
Trainium is needed.
"""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import SettingError
from neuron_sim.runtime import device as _device
from neuron_sim.runtime import launcher, loader
from tests.runtime.test_device_envs_per_partition import XML, Runtime

NENV = 300


def _topology(visible, lnc=1):
    return dict(lnc=lnc, visible=visible, cores_per_chip=8 // lnc)


@pytest.fixture
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string(XML))


@pytest.fixture
def place(monkeypatch, tmp_path):
    """Return a function that places host Data with a stubbed visible core count and records the cores used."""
    node = tmp_path / 'neuron0'
    node.touch()
    runtime = Runtime()
    monkeypatch.setattr(_device, '_DEVICE', node)
    monkeypatch.setattr(_device, '_runtime', lambda: (runtime, runtime))

    def run(model, cores, visible, lnc=1, nenv=NENV):
        monkeypatch.setattr(_device, 'topology', lambda: _topology(visible, lnc))
        data = loader.make_data(model, nenv, np.float32)
        data.qpos[:] = np.arange(data.qpos.size, dtype=np.float32).reshape(data.qpos.shape)
        runtime.placed.clear()
        with launcher.shards(cores):
            state = _device.upload(model, data)
        return state, data, {core for _, core, _ in runtime.placed}

    return run


@pytest.mark.parametrize('visible,lnc,expected', [
    (1, 1, 1),      # one core visible
    (2, 1, 2),      # part of one chip visible
    (8, 1, 8),      # exactly one chip
    (16, 1, 8),     # two chips: the first chip's cores
    (64, 1, 8),     # a whole trn2 host
    (32, 2, 4),     # LNC=2: four logical cores per chip
    (3, 2, 3),
])
def test_missing_count_resolves_to_one_chip(visible, lnc, expected):
    assert _device.resolve_shards(None, _topology(visible, lnc)) == expected


@pytest.mark.parametrize('count', [1, 2, 7, 8, 9, 64])
def test_explicit_count_is_unchanged(count):
    assert _device.resolve_shards(count, _topology(16)) == count


def test_shards_context_keeps_none():
    """The setting stores None; only placement turns it into a core count."""
    with ns.shards():
        assert launcher._SHARDS.get() is None
    assert launcher._SHARDS.get() == 1


@pytest.mark.parametrize('visible,lnc,expected', [(16, 1, 8), (64, 1, 8), (32, 2, 4), (2, 1, 2)])
def test_default_upload_uses_one_chip(place, model, visible, lnc, expected):
    """With more than one chip visible the default is no longer refused: it splits over the first chip."""
    state, data, cores = place(model, None, visible, lnc)
    assert len(state.shards) == expected
    assert [shard.core for _, shard in state.shards] == list(range(expected))
    assert cores == set(range(expected))
    assert sum(shard.nenv for _, shard in state.shards) == NENV
    np.testing.assert_array_equal(_device.read_field(state, 'qpos'), data.qpos)


def test_default_upload_on_one_visible_core(place, model):
    state, data, cores = place(model, None, 1)
    assert not state.shards and state.core == 0
    assert cores == {0}
    np.testing.assert_array_equal(_device.read_field(state, 'qpos'), data.qpos)


def test_default_upload_with_fewer_envs_than_cores(place, model):
    state, _, cores = place(model, None, 16, nenv=3)
    assert [(start, shard.nenv, shard.core) for start, shard in state.shards] == [(0, 1, 0), (1, 1, 1), (2, 1, 2)]
    assert cores == {0, 1, 2}


@pytest.mark.parametrize('count,visible', [(2, 16), (8, 16), (4, 4)])
def test_explicit_count_that_fits_is_used(place, model, count, visible):
    state, _, cores = place(model, count, visible)
    assert len(state.shards) == count
    assert cores == set(range(count))


@pytest.mark.parametrize('count,visible,lnc', [(9, 16, 1), (5, 32, 2), (3, 2, 1)])
def test_explicit_count_outside_one_chip_is_refused(place, model, count, visible, lnc):
    with pytest.raises(SettingError, match=f'{count} cores requested outside one visible chip') as info:
        place(model, count, visible, lnc)
    assert isinstance(info.value, ValueError)
