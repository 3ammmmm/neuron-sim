"""Mindist contact sensor selection against MuJoCo C sensor records, in the reference and in the kernel emitter.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.runtime.loader import put_model
from neuron_sim.sensors.contact.sensor_contact_mindist.reference import mindist
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import SensorType
from tests.support import compiled
from tests.support.fixtures import assert_fields


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody>
      <geom name="floor" type="plane" size="3 3 .1"/>
      <body pos="-1 0 .19"><joint type="slide" axis="0 0 1"/><geom name="box" type="box" size=".2 .2 .2"/></body>
      <body pos="1 0 .19"><joint type="slide" axis="0 0 1"/><geom name="ball" size=".2"/></body>
    </worldbody><sensor>
      <contact geom1="box" reduce="mindist" data="dist pos"/>
      <contact geom1="ball" reduce="mindist" data="dist pos"/>
      <contact geom1="box" reduce="none" num="4" data="dist pos"/>
    </sensor></mujoco>''')


kernel_model = model


def run(mask, distances, group, backend, folder):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact.sensor_contact_mindist import kernel as device
    from tests.support import kernel_contract_checks as _testing

    envs, sensors, count = mask.shape
    cx = _conv.Context(group)
    masks = cx.temp(sensors, max(1, count))
    dist = cx.temp(max(1, count), 1)
    resident = cx.live
    valid, index = device.emit(cx, masks.cols(0, count), dist.rows(0, count))
    assert cx.live == resident + 8 * group * sensors
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    vslot, islot = valid.slot, index.slot

    @nki.jit
    def kernel(bits, values):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        if count:
            nisa.dma_copy(dst=slots[0], src=bits)
            nisa.dma_copy(dst=slots[1], src=values)
        device.execute_ops(slots, ops)
        active = nl.ndarray(shapes[vslot], dtype=nl.float32, buffer=nl.shared_hbm)
        source = nl.ndarray(shapes[islot], dtype=nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=active, src=slots[vslot])
        nisa.dma_copy(dst=source, src=slots[islot])
        return active, source

    args = [np.zeros(shape, np.float32) for shape in shapes[:2]]
    args[0].reshape(-1, sensors, max(count, 1))[:envs, :, :count] = mask
    args[1].reshape(-1, max(count, 1))[:envs, :count] = distances
    if backend == 'sim':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    else:
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        compiler.instruction_counts(folder)
    assert all(out.shape == (128, group, sensors, 1) for out in outputs)
    active, source = (out.reshape(-1, sensors)[:envs] for out in outputs)
    assert source.dtype == np.int32
    np.testing.assert_array_equal(active, mask.any(axis=-1))
    np.testing.assert_array_equal(source[active == 0], 0)
    return active.astype(bool), source


def samples(model, envs, dtype):
    mask = np.zeros((envs, 2, 6), bool)
    records = np.full((envs, 6, 4), -9, dtype=dtype)
    readings = []
    for env in range(envs):
        state = mujoco.MjData(model)
        state.qpos[0] = env % 5 == 4
        mujoco.mj_forward(model, state)
        contacts = state.contact
        box = (contacts.geom == model.geom('box').id).any(axis=1)
        if box.any():
            depths = np.array([-.25, -.75 + (1e-10 if env % 5 == 2 else .25), -.75, -.375])
            if env % 5 == 3:
                depths[1] = depths[2]
            contacts.dist[box] = depths[::-1] if env % 2 else depths
        contacts.dist[~box] = -2
        contacts.dist[:] = contacts.dist.astype(dtype)
        contacts.pos[:] = contacts.pos.astype(dtype)
        mujoco.mj_sensorPos(model, state)
        readings.append(state.sensordata.copy())
        slots = slice(1, 1 + state.ncon)
        mask[env, :, slots] = np.stack((box, ~box))
        records[env, slots, 0] = contacts.dist
        records[env, slots, 1:] = contacts.pos
    return mask, records, np.asarray(readings)


@pytest.mark.parametrize('backend,envs,group', [pytest.param('sim', 1, 1, marks=pytest.mark.simulator),
                                                pytest.param('sim', 7, 1, marks=pytest.mark.simulator),
                                                pytest.param('sim', 129, 2, marks=pytest.mark.simulator),
                                                pytest.param('compiled', 129, 2, marks=pytest.mark.compiled),
                                                ('reference64', 7, 1)])
def test_kernel_c_record(kernel_model, backend, envs, group, tmp_path):
    dtype = np.float64 if backend == 'reference64' else np.float32
    mask, records, readings = samples(kernel_model, envs, dtype)
    reference_valid, reference_index = mindist(mask, records[..., 0])
    if backend == 'reference64':
        valid, index = reference_valid, reference_index
    else:
        valid, index = run(mask, records[..., 0], group, backend, tmp_path)
        np.testing.assert_array_equal(valid, reference_valid)
    env, sensor = np.nonzero(valid)
    source = index[valid]
    assert np.all((0 <= source) & (source < mask.shape[-1])) and mask[env, sensor, source].all()
    actual = np.zeros((envs, 2, 4), dtype=dtype)
    actual[valid] = records[env, source]
    np.testing.assert_array_equal(actual[valid][:, 0], records[env, reference_index[valid], 0])
    expected = readings[:, :8].reshape(envs, 2, 4).copy()
    if dtype == np.float32:
        for env in range(envs):
            if env % 5 in (2, 3):
                candidates = readings[env, 8:].reshape(4, 4)
                tied = candidates[candidates[:, 0] == expected[env, 0, 0]]
                assert len(tied) == 2 and not np.array_equal(tied[0, 1:], tied[1, 1:])
                same = np.all(tied == actual[env, 0], axis=1)
                assert same.any()
                expected[env, 0] = tied[same][0]
    assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_pos', dtype=dtype)


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_zero_slots(backend, tmp_path):
    run(np.empty((7, 3, 0), bool), np.empty((7, 0), np.float32), 1, backend, tmp_path)


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_full_and_single_match(backend, tmp_path):
    mask = np.array([[[1, 1, 1], [0, 0, 1]], [[1, 1, 1], [0, 0, 1]]], bool)
    distances = np.array([[1, 2, 3], [3, 2, 1]], np.float32)
    _, index = run(mask, distances, 1, backend, tmp_path)
    np.testing.assert_array_equal(index, [[0, 2], [2, 2]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['unique', 'rounded_tie', 'exact_tie', 'empty'])
def test_reference_c_record(model, dtype, case):
    sensors = table(put_model(model), (SensorType.CONTACT,))
    geom = np.zeros((2, 6, 2), dtype=np.int32)
    occupied = np.zeros(geom.shape[:2], dtype=bool)
    records = np.zeros((*geom.shape[:2], 4), dtype=dtype)
    reference = []
    for env in range(2):
        state = mujoco.MjData(model)
        state.qpos[0] = case == 'empty'
        mujoco.mj_forward(model, state)
        contact = state.contact
        box = (contact.geom == model.geom('box').id).any(axis=1)
        if case != 'empty':
            depths = [-.25, -.5, -.75, -.375]
            if case.endswith('tie'):
                depths[1] = -.75 + (1e-10 if case == 'rounded_tie' else 0)
            contact.dist[box] = depths if env == 0 else depths[::-1]
        contact.dist[~box] = -2
        contact.dist[:] = contact.dist.astype(dtype)
        contact.pos[:] = contact.pos.astype(dtype)
        mujoco.mj_sensorPos(model, state)
        reference.append(state.sensordata.copy())
        slots = slice(1, 1 + state.ncon)
        occupied[env, slots] = True
        geom[env, slots] = contact.geom
        records[env, slots, 0] = contact.dist
        records[env, slots, 1:] = contact.pos

    mask = match(sensors, geom, occupied)[:, :2]
    valid, index = mindist(mask, records[..., 0])
    want_valid = np.tile([case != 'empty', True], (2, 1))
    np.testing.assert_array_equal(valid, want_valid)
    assert valid.dtype == np.bool_ and index.shape == valid.shape and index.dtype.kind in 'iu'
    assert np.all((0 <= index[valid]) & (index[valid] < mask.shape[-1]))
    assert np.all(np.take_along_axis(mask, index[..., None], axis=-1)[valid])
    got = np.where(valid[..., None], records[np.arange(2)[:, None], index], 0)
    for env, reading in enumerate(reference):
        want = reading[:8].reshape(2, 4).copy()
        if dtype == np.float32 and case.endswith('tie'):
            candidates = reading[8:].reshape(4, 4)
            tied = candidates[candidates[:, 0] == want[0, 0]]
            assert len(tied) == 2
            same_record = (tied == got[env, 0]).all(axis=1)
            assert same_record.any()
            want[0] = tied[same_record][0]
        assert_fields({'sensordata': got[env]}, {'sensordata': want}, 'sensor_pos', dtype=dtype)


@pytest.mark.parametrize('shape', [(7, 3, 0), (0, 3, 4), (7, 0, 4)])
def test_empty_axes(shape):
    environments, sensors, slots = shape
    valid, index = mindist(np.zeros(shape, bool), np.zeros((environments, slots)))
    assert valid.shape == index.shape == (environments, sensors)
    assert not valid.any()
