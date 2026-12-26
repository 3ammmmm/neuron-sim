"""Indexed reset of state that packs several environments per partition.

On trainium the indexed reset programs need one environment per partition. With more, the selected rows are
copied to a host batch in request order, reset by the reference implementation and written back. The
receipt of that small batch is spread over all rows of the Sim. The host test checks that spreading against
a reset of the whole batch; the chip tests check the packed path against the same reset on the reference
device.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.io.reset import step_index_reset
from neuron_sim.io.reset.indexed_reset_step import static as contract
from neuron_sim.io.reset.indexed_reset_step.reference import ResetResult
from neuron_sim.runtime import launcher, loader
from neuron_sim.sim import Sim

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
IDS = [NENV - 1, 0, 255, 256, 7]


def _order(nenv, ids):
    order = np.full(nenv, -1, np.intp)
    order[ids] = np.arange(len(ids))
    return order


def test_scatter_receipt():
    result = ResetResult(None, np.array([True, True, False]), np.array([0, 1, -1], np.intp))
    receipt = step_index_reset._scatter_receipt(6, np.array([4, 0, 2]), result)
    assert isinstance(receipt, step_index_reset.Receipt)
    np.testing.assert_array_equal(receipt.selected, np.array([True, False, False, False, True, False]),
                                  strict=True)
    np.testing.assert_array_equal(receipt.request_index, np.array([1, -1, -1, -1, 0, -1], np.intp),
                                  strict=True)
    empty = step_index_reset._scatter_receipt(3, np.array([], np.intp),
                                              ResetResult(None, np.zeros(0, bool), np.zeros(0, np.intp)))
    np.testing.assert_array_equal(empty.selected, np.zeros(3, bool), strict=True)
    np.testing.assert_array_equal(empty.request_index, np.full(3, -1, np.intp), strict=True)


def test_rows_in_request_order_match_whole_batch():
    """Resetting the selected rows as their own batch, then spreading the receipt, equals one whole-batch reset."""
    model = loader.put_model(mujoco.MjModel.from_xml_string(XML))
    data = loader.make_data(model, NENV, np.float32)
    data.qpos[:] = np.arange(data.qpos.size, dtype=np.float32).reshape(data.qpos.shape) + 1
    data.qvel[:] = -data.qpos
    override = -1000 - np.arange(len(IDS) * 2, dtype=np.float32).reshape(len(IDS), 2)
    whole = step_index_reset.reset_batch(model, data, IDS, device='reference', qvel=override)
    rows = loader.make_data(model, len(IDS), np.float32)
    rows = rows.replace(**{name: getattr(data, name)[IDS] for name in contract.FIELDS})
    part = step_index_reset.reset_batch(model, rows, None, device='reference', qvel=override)
    receipt = step_index_reset._scatter_receipt(NENV, np.array(IDS), part)
    np.testing.assert_array_equal(receipt.selected, whole.selected, strict=True)
    np.testing.assert_array_equal(receipt.request_index, whole.request_index, strict=True)
    np.testing.assert_array_equal(receipt.request_index, _order(NENV, IDS), strict=True)
    for name in contract.FIELDS:
        np.testing.assert_array_equal(getattr(part.data, name), getattr(whole.data, name)[IDS], strict=True,
                                      err_msg=name)


def _pair(seed=1):
    """A Sim placed with two environments per partition and a reference Sim, both in the same state."""
    with launcher.envs_per_partition(2):
        packed = Sim(XML, NENV, 'trn')
    assert packed._data.envs_per_partition == 2 and packed._data.batch_rows == 256
    numpy_ref = Sim(XML, NENV, 'reference')
    qpos = np.arange(NENV * 2, dtype=np.float32).reshape(NENV, 2) + seed
    for sim in (packed, numpy_ref):
        sim.write(qpos=qpos, qvel=-qpos)
    return packed, numpy_ref


def _same(packed, numpy_ref, ids, receipt, expected):
    """Every row of the state, and every reset field of the reset rows, equals the reference reset."""
    np.testing.assert_array_equal(receipt.selected, expected.selected, strict=True)
    np.testing.assert_array_equal(receipt.request_index, expected.request_index, strict=True)
    np.testing.assert_array_equal(receipt.request_index, _order(NENV, ids), strict=True)
    actual, reference = packed.read(*contract.STATE), numpy_ref.read(*contract.STATE)
    for name in contract.STATE:
        np.testing.assert_array_equal(actual[name], reference[name], strict=True, err_msg=name)
    actual, reference = packed.read(*contract.FIELDS, env_ids=ids), numpy_ref.read(*contract.FIELDS, env_ids=ids)
    for name in contract.FIELDS:
        np.testing.assert_array_equal(actual[name], reference[name], strict=True, err_msg=name)


def _unchanged(sim, before):
    for name, value in sim.read(*contract.FIELDS).items():
        assert value.tobytes() == before[name].tobytes(), name


@pytest.mark.chip
@pytest.mark.parametrize('request_args', [
    {},
    {'qpos': -np.arange(10, dtype=np.float32).reshape(5, 2)},
    {'qpos': np.full((5, 2), .5, np.float32), 'qvel': -1000 - np.arange(10, dtype=np.float32).reshape(5, 2)},
], ids=['default', 'qpos', 'qpos-qvel'])
def test_overrides(request_args):
    packed, numpy_ref = _pair()
    receipt = step_index_reset.reset(packed, IDS, **request_args)
    expected = step_index_reset.reset(numpy_ref, IDS, **request_args)
    _same(packed, numpy_ref, IDS, receipt, expected)
    if 'qvel' in request_args:
        np.testing.assert_array_equal(packed.read('qvel', env_ids=IDS)['qvel'], request_args['qvel'])


@pytest.mark.chip
def test_keyframe():
    packed, numpy_ref = _pair()
    ids = [256, 3, NENV - 1]
    receipt = step_index_reset.reset(packed, ids, keyframe=0)
    expected = step_index_reset.reset(numpy_ref, ids, keyframe=0)
    _same(packed, numpy_ref, ids, receipt, expected)
    state = packed.read('time', 'qpos', 'qvel', env_ids=ids)
    np.testing.assert_array_equal(state['time'], np.full(len(ids), 1.5, np.float32))
    np.testing.assert_array_equal(state['qpos'], np.broadcast_to(np.float32([.25, -.5]), (len(ids), 2)))
    np.testing.assert_array_equal(state['qvel'], np.broadcast_to(np.float32([3, 4]), (len(ids), 2)))


@pytest.mark.chip
def test_resident_initial():
    packed, numpy_ref = _pair()
    with launcher.envs_per_partition(2):
        source = Sim(XML, NENV, 'trn')
    qpos = 7 + np.arange(NENV * 2, dtype=np.float32).reshape(NENV, 2)
    source.write(qpos=qpos, qvel=qpos / 2)
    initial = numpy_ref._data.replace(qpos=qpos.copy(), qvel=qpos / 2)
    override = np.float32([[1, 2], [3, 4]])
    ids = [NENV - 1, 128]
    receipt = step_index_reset.reset(packed, ids, initial=source._data, qvel=override)
    expected = step_index_reset.reset(numpy_ref, ids, initial=initial, qvel=override)
    _same(packed, numpy_ref, ids, receipt, expected)
    np.testing.assert_array_equal(packed.read('qpos', env_ids=ids)['qpos'], qpos[ids])
    np.testing.assert_array_equal(packed.read('qvel', env_ids=ids)['qvel'], override)
    with pytest.raises(ValueError, match='conflicting'):
        step_index_reset.reset(packed, [2], initial=source._data, keyframe=0)


@pytest.mark.chip
def test_history_fields(monkeypatch):
    from neuron_sim.runtime import device as _device

    packed, numpy_ref = _pair()
    receipt = step_index_reset.reset(packed, IDS, history_fields=())
    expected = step_index_reset.reset(numpy_ref, IDS)
    _same(packed, numpy_ref, IDS, receipt, expected)
    before = packed.read(*contract.FIELDS)
    report = packed.accounting()
    with monkeypatch.context() as patch:
        patch.setattr(_device, '_runtime', lambda: pytest.fail('device access before validation'))
        for history in (('memory',), 'memory'):
            with pytest.raises(ValueError, match='invalid history fields'):
                step_index_reset.reset(packed, [1], history_fields=history)
    assert packed.accounting() == report
    _unchanged(packed, before)


@pytest.mark.chip
def test_pose_stream_refused(monkeypatch):
    from neuron_sim.render.export import step_pose_export
    from neuron_sim.runtime import device as _device

    class Stream:
        """Stands for an enabled pose stream among the declared step extensions."""

    packed, _ = _pair()
    before = packed.read(*contract.FIELDS)
    report = packed.accounting()
    with monkeypatch.context() as patch:
        patch.setattr(step_pose_export, '_Export', Stream)
        patch.setattr(step_index_reset, 'declarations', lambda model: (Stream(),))
        patch.setattr(_device, '_runtime', lambda: pytest.fail('device access before the refusal'))
        with pytest.raises(NotImplementedError, match='indexed reset with a pose stream needs envs_per_partition 1'):
            step_index_reset.reset(packed, [0, 256])
        empty = step_index_reset.reset(packed, [])
    assert not empty.selected.any() and (empty.request_index == -1).all()
    assert packed.accounting() == report
    _unchanged(packed, before)


@pytest.mark.chip
def test_empty_request_touches_nothing():
    packed, _ = _pair()
    before = packed.read(*contract.FIELDS)
    report = packed.accounting()
    receipt = step_index_reset.reset(packed, [])
    np.testing.assert_array_equal(receipt.selected, np.zeros(NENV, bool), strict=True)
    np.testing.assert_array_equal(receipt.request_index, np.full(NENV, -1, np.intp), strict=True)
    assert packed.accounting() == report
    _unchanged(packed, before)
