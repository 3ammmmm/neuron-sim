"""Ordered contact-sensor slot mapping against MuJoCo C sensors, in the reference and in the kernel emitter.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.runtime.loader import put_model
from neuron_sim.sensors.contact.contact_sensor_record_slots.reference import record_slots
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import SensorType
from tests.support import compiled
from tests.support.fixtures import assert_fields


def caller(count, capacity, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact.contact_sensor_record_slots.kernel import emit

    cx = _conv.Context(group)
    labels = cx.temp(max(count, 1), 1, nl.int32)
    masks = cx.temp(2, max(count, 1))
    resident = cx.live
    source, valid = emit(cx, labels.rows(0, count), masks.rows(1, 1).cols(0, count), capacity)
    assert cx.live == resident + 8 * group * capacity
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = source.slot, valid.slot

    @nki.jit
    def kernel(ids, matched):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=ids)
        nisa.dma_copy(dst=slots[1], src=matched)
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtype=nl.int32, buffer=nl.shared_hbm) for index in targets]
        for index, target in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=slots[target])
        return outputs[0], outputs[1]

    return kernel


def run(ids, mask, capacity, group, backend, folder):
    import nki

    from tests.support import kernel_contract_checks as _testing

    nenv, count = ids.shape
    size = 128 * group
    kernel = caller(count, capacity, group)
    batches = []
    for start in range(0, nenv, size):
        indices = np.minimum(np.arange(start, start + size), nenv - 1)
        masks = np.stack((~mask[indices], mask[indices]), axis=1)
        labels = np.pad(ids[indices], ((0, 0), (0, int(count == 0))), constant_values=42)
        masks = np.pad(masks, ((0, 0), (0, 0), (0, int(count == 0))), constant_values=True)
        args = labels.reshape(128, group, -1, 1), masks.astype('f').reshape(128, group, 2, -1)
        if backend == 'sim':
            with _testing.simulator_only():
                out = nki.simulate(kernel)(*args)
        else:
            compile_trn2 = compiled.namespace()['compile_trn2']
            path = folder / str(start)
            path.mkdir()
            neff, out = compile_trn2(kernel, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        for array in out:
            assert array.shape == (128, group, capacity, 1) and array.dtype == np.int32
        batches.append(out)
    actual = tuple(np.concatenate(parts).reshape(-1, capacity)[:nenv] for parts in zip(*batches, strict=True))
    for got, want in zip(actual, record_slots(ids, mask, capacity), strict=True):
        np.testing.assert_array_equal(got, want)
    return actual


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('capacity,nenv,group', [(2, 7, 1), (3, 129, 2)])
def test_slots_against_c(capacity, nenv, group, backend, tmp_path):
    bodies = ''.join(f'<body pos="{pos} 0 0"><joint type="slide" axis="0 0 1"/><geom size=".25"/></body>'
                     for pos in (3, -2, 1, -4, 5))
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
    <geom type="plane" size="8 8 .25" contype="2" conaffinity="2"/>
    <geom name="floor" type="plane" size="6 6 .25"/>{bodies}
    <body pos="7 0 .125"><joint type="slide"/><geom size=".25" contype="2" conaffinity="2"/></body></worldbody>
    <sensor><contact geom1="floor" data="found dist pos" num="{capacity}" reduce="none"/></sensor></mujoco>''')
    floor = model.geom('floor').id
    state = mujoco.MjData(model)
    ids = np.full((nenv, 13), -1, dtype=np.int32)
    mask = np.zeros_like(ids, dtype=bool)
    readings = np.full((*ids.shape, 4), np.nan, dtype=np.float32)
    expected = np.empty((nenv, capacity, 5))
    origins = np.full((nenv, capacity), -1, dtype=np.int32)
    balls = np.arange(5)
    for env in range(nenv):
        count = (5, 0, capacity, 1)[env % 4]
        state.qpos[:-1] = np.where(balls < count, .231 - .013 * balls, 1).astype(np.float32)
        mujoco.mj_forward(model, state)
        contacts = state.contact
        is_floor = (contacts.geom == floor).any(axis=1)
        assert is_floor.sum() == count and state.ncon == count + 1
        rows = np.empty(state.ncon, dtype=int)
        rows[is_floor] = 1 + 2 * np.arange(count)
        rows[~is_floor] = 2
        labels = (8 - np.arange(state.ncon) + env) % ids.shape[1]
        ids[env, rows] = labels
        mask[env, rows] = is_floor
        readings[env, labels] = np.column_stack((contacts.dist, contacts.pos))
        expected[env] = state.sensordata.reshape(capacity, 5)
        for slot in np.flatnonzero(expected[env, :, 0]):
            origin, = np.flatnonzero(contacts.pos[:, 0] == expected[env, slot, 2])
            origins[env, slot] = labels[origin]

    source, valid = run(ids, mask, capacity, group, backend, tmp_path)
    np.testing.assert_array_equal(source, origins)
    np.testing.assert_array_equal(valid, expected[..., 0] != 0)
    rebuilt = np.zeros(expected.shape, dtype=np.float32)
    env, slot = np.nonzero(valid)
    rebuilt[env, slot, 0] = mask.sum(axis=1)[env]
    rebuilt[env, slot, 1:] = readings[env, source[env, slot]]
    assert_fields({'sensordata': rebuilt.reshape(nenv, -1)}, {'sensordata': expected.reshape(nenv, -1)},
                  'sensor_pos', dtype=np.float32)


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_opaque_ids(backend, tmp_path):
    ids = np.array([[2**24 + 1, 42, -1, -2**31 + 1]], dtype=np.int32)
    mask = np.array([[True, False, True, True]])
    source, valid = run(ids, mask, 5, 1, backend, tmp_path)
    np.testing.assert_array_equal(source, [[2**24 + 1, -1, -2**31 + 1, -1, -1]])
    np.testing.assert_array_equal(valid, [[1, 1, 1, 0, 0]])


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_no_records(backend, tmp_path):
    ids = np.empty((7, 0), dtype=np.int32)
    source, valid = run(ids, ids.astype(bool), 3, 1, backend, tmp_path)
    np.testing.assert_array_equal(source, -1)
    np.testing.assert_array_equal(valid, 0)


@pytest.mark.simulator
def test_zero_capacity():
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact.contact_sensor_record_slots.kernel import emit

    cx = _conv.Context(2)
    ids, mask = cx.temp(4, 1, nl.int32), cx.temp(1, 4)
    resident = cx.live
    source, valid = emit(cx, ids, mask, 0)
    assert source.shape == valid.shape == (0, 1) and not cx.ops
    cx.release(source)
    cx.release(valid)
    assert cx.live == resident


@pytest.mark.parametrize('capacity', [2, 3])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_slots_against_c_sensor(capacity, dtype):
    bodies = ''.join(f'<body pos="{pos} 0 0"><joint type="slide" axis="0 0 1"/>'
                     '<geom size=".25"/></body>' for pos in (3, -2, 1, -4, 5))
    model = mujoco.MjModel.from_xml_string(f'''
    <mujoco><worldbody><geom type="plane" size="8 8 .25" contype="2" conaffinity="2"/>
    <geom name="floor" type="plane" size="6 6 .25"/>{bodies}
    <body pos="7 0 .125"><joint type="slide"/><geom size=".25" contype="2" conaffinity="2"/></body></worldbody>
    <sensor><contact geom1="floor" data="found dist pos" num="{capacity}" reduce="none"/></sensor></mujoco>''')
    sensors = table(put_model(model), (SensorType.CONTACT,))
    counts = np.array([5, 0, capacity, 1])
    ids = np.full((len(counts), 13), -1, dtype=np.int32)
    geoms = np.zeros((*ids.shape, 2), dtype=np.int32)
    readings = np.full((*ids.shape, 4), np.nan, dtype=dtype)
    expected = []
    expected_ids = np.full((len(counts), capacity), -1, dtype=np.int32)
    for env, count in enumerate(counts):
        state = mujoco.MjData(model)
        balls = np.arange(model.nq - 1)
        heights = .231 - .013 * balls
        state.qpos[:-1] = np.where(balls < count, heights, 1).astype(dtype)
        mujoco.mj_forward(model, state)
        assert state.ncon == count + 1
        reference = state.sensordata.reshape(capacity, 5).copy()
        expected.append(reference)
        contacts = state.contact
        slots = 1 + 2 * np.arange(state.ncon)
        labels = (8 - np.arange(state.ncon) + env) % ids.shape[1]
        ids[env, slots] = labels
        geoms[env, slots] = contacts.geom
        readings[env, labels] = np.column_stack((contacts.dist, contacts.pos))
        for slot in np.flatnonzero(reference[:, 0]):
            origin, = np.flatnonzero(contacts.pos[:, 0] == reference[slot, 2])
            expected_ids[env, slot] = labels[origin]

    matched = match(sensors, geoms, ids != -1)[:, 0, :]
    source, valid = record_slots(ids, matched, capacity)
    expected = np.stack(expected)
    assert valid.dtype == np.bool_
    np.testing.assert_array_equal(valid, expected[..., 0] != 0)
    np.testing.assert_array_equal(valid.sum(axis=1), np.minimum(counts, capacity))
    np.testing.assert_array_equal(source, expected_ids)
    fields = readings[np.arange(len(counts))[:, None], source]
    found = np.broadcast_to(matched.sum(axis=1)[:, None, None], (*valid.shape, 1))
    rebuilt = np.where(valid[..., None], np.concatenate((found.astype(dtype), fields), axis=-1), 0)
    assert_fields({'sensordata': rebuilt.reshape(len(counts), -1)},
                  {'sensordata': expected.reshape(len(counts), -1)}, 'sensor_pos', dtype=dtype)


@pytest.mark.parametrize(('nenv', 'nrecord', 'capacity'), [(0, 4, 2), (7, 0, 3), (1, 5, 0), (2, 1, 4)])
def test_empty_axes_and_spare_capacity(nenv, nrecord, capacity):
    ids = np.full((nenv, nrecord), 8, dtype=np.int32)
    source, valid = record_slots(ids, np.ones_like(ids, dtype=bool), capacity)
    occupied = np.broadcast_to(np.arange(capacity) < nrecord, (nenv, capacity))
    np.testing.assert_array_equal(valid, occupied)
    np.testing.assert_array_equal(source, np.where(occupied, 8, -1))
