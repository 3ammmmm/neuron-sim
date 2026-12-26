"""Indexed reset of trainium state split across cores.

State placed inside ``launcher.shards(N)`` with ``N > 1`` keeps its batches per core, so the indexed reset
programs, which run on one core, do not apply. The selected rows are reset on the host the same way as state
that packs several environments per partition. These tests run on the in-memory device of
tests/runtime/test_device_envs_per_partition.py and check every row and the receipt against the same reset on
the reference device; nothing is launched.
"""

import numpy as np
import pytest

from neuron_sim.io.reset import step_index_reset
from neuron_sim.io.reset.indexed_reset_step import static as contract
from neuron_sim.runtime import device as _device
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim
from tests.runtime.test_device_envs_per_partition import Runtime

XML = """
<mujoco>
  <worldbody>
    <body>
      <joint type="hinge"/>
      <geom size=".1"/>
      <body pos="0 0 .3">
        <joint type="slide"/>
        <geom size=".1"/>
      </body>
    </body>
  </worldbody>
  <keyframe>
    <key time="1.5" qpos=".25 -.5" qvel="3 4"/>
  </keyframe>
</mujoco>
"""
NENV = 300
# Rows on both cores (the split is at 150) and on both sides of a 128-row batch edge.
IDS = [NENV - 1, 0, 149, 150, 128, 7]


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


def _sharded(count=1, seed=1):
    """A trainium Sim split across two cores with ``count`` environments per partition, every row distinct."""
    with launcher.shards(2), launcher.envs_per_partition(count):
        sim = Sim(XML, NENV, 'trn')
    assert len(sim._data.shards) == 2 and sim._data.tensors == {}
    qpos = np.arange(NENV * 2, dtype=np.float32).reshape(NENV, 2) + seed
    sim.write(qpos=qpos, qvel=-qpos)
    return sim, qpos


def _pair(count=1):
    sharded, qpos = _sharded(count)
    numpy_ref = Sim(XML, NENV, 'reference')
    numpy_ref.write(qpos=qpos, qvel=-qpos)
    return sharded, numpy_ref


def _order(ids):
    order = np.full(NENV, -1, np.intp)
    order[ids] = np.arange(len(ids))
    return order


def _same(sharded, numpy_ref, ids, receipt, expected):
    """Every row of the state, and every reset field of the reset rows, equals the reference reset."""
    np.testing.assert_array_equal(receipt.selected, expected.selected, strict=True)
    np.testing.assert_array_equal(receipt.request_index, expected.request_index, strict=True)
    np.testing.assert_array_equal(receipt.request_index, _order(ids), strict=True)
    actual, reference = sharded.read(*contract.STATE), numpy_ref.read(*contract.STATE)
    for name in contract.STATE:
        np.testing.assert_array_equal(actual[name], reference[name], strict=True, err_msg=name)
    actual = sharded.read(*contract.FIELDS, env_ids=ids)
    reference = numpy_ref.read(*contract.FIELDS, env_ids=ids)
    for name in contract.FIELDS:
        np.testing.assert_array_equal(actual[name], reference[name], strict=True, err_msg=name)


@pytest.mark.parametrize('count', [1, 2])
@pytest.mark.parametrize('request_args', [
    {},
    {'qpos': -np.arange(12, dtype=np.float32).reshape(6, 2)},
    {'keyframe': 0},
], ids=['default', 'qpos', 'keyframe'])
def test_reset_matches_reference(trn, count, request_args):
    sharded, numpy_ref = _pair(count)
    receipt = step_index_reset.reset(sharded, IDS, **request_args)
    expected = step_index_reset.reset(numpy_ref, IDS, **request_args)
    _same(sharded, numpy_ref, IDS, receipt, expected)
    assert trn.executed == []


@pytest.mark.parametrize('count', [1, 2])
def test_resident_initial(trn, count):
    sharded, numpy_ref = _pair(count)
    source, start = _sharded(count, seed=7)
    initial = numpy_ref._data.replace(qpos=start.copy(), qvel=-start)
    override = np.float32([[1, 2], [3, 4]])
    ids = [NENV - 1, 149]
    receipt = step_index_reset.reset(sharded, ids, initial=source._data, qvel=override)
    expected = step_index_reset.reset(numpy_ref, ids, initial=initial, qvel=override)
    _same(sharded, numpy_ref, ids, receipt, expected)
    np.testing.assert_array_equal(sharded.read('qpos', env_ids=ids)['qpos'], start[ids])
    np.testing.assert_array_equal(sharded.read('qvel', env_ids=ids)['qvel'], override)
    assert trn.executed == []


def test_initial_placed_otherwise_is_refused(trn, monkeypatch):
    """An initial state not split like the Sim is refused before any device access."""
    sharded, _ = _sharded()
    whole = Sim(XML, NENV, 'trn')
    before = sharded.read(*contract.FIELDS)
    report = sharded.accounting()
    with monkeypatch.context() as patch:
        patch.setattr(_device, '_runtime', lambda: pytest.fail('device access before validation'))
        with pytest.raises(ValueError, match='expected matching resident initial state'):
            step_index_reset.reset(sharded, [1], initial=whole._data)
    assert sharded.accounting() == report
    for name, value in sharded.read(*contract.FIELDS).items():
        assert value.tobytes() == before[name].tobytes(), name
