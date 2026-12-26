"""Two elliptic contact records, six net-force sensors and two guarded local readings.

Run the CONTACT bank in place on trn2.

Paired contact frames and directed reductions from resident elliptic rows.
"""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.accounting import Recorder
from tests.sensors.contact import test_contact_sensor_flip as reference
from neuron_sim.runtime.loader import put_model
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import SensorType
from tests.support.chip_probe import Probe
from tests.sensors.contact import test_contact_sensor_chain as chain
from neuron_sim.sensors.contact.sensor_contact_maxforce import reference as maximum
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.chip.sensors.test_sensor import _upload

pytestmark = pytest.mark.chip

SEED = 1256
PORTS = ('contact_geom', 'valid', 'contact_frame', 'contact_force', 'sensordata')


def caller(sensors, fault='none'):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.sensors.contact.contact_sensor_flip import kernel as _contact_sensor_flip
    from neuron_sim.sensors.contact.contact_sensor_netforce import kernel as _contact_sensor_netforce
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact import selected_contact_force_reading as _selected_contact_force_reading
    from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match

    cx = _conv.Context(1)
    geom = cx.temp(2, 2, nl.int32)
    valid, frame, force, output = (cx.temp(*shape) for shape in ((2, 1), (2, 9), (2, 6), (38, 1)))
    cx.fields['sensordata'] = output
    selected = _sensor_contact_match.emit(cx, sensors, geom, valid)
    flip = _contact_sensor_flip.emit(cx, sensors, geom, selected)
    for slot in range(2):
        axes = cx.temp(2, 3)
        for axis in range(2):
            cx.issue('copy', axes.rows(axis, 1), frame.rows(slot, 1).cols(3 * axis, 3))
        _selected_contact_force_reading.emit(cx, force.rows(slot, 1).cols(0, 3), axes,
                                             selected.rows(1, 1).cols(slot), flip.rows(1, 1).cols(slot), 19 + 9 * slot)
        cx.release(axes)
    if fault == 'ignore_flip':
        cx.issue('fill', flip, flip, 0.)
    elif fault == 'local_sum':
        for index in range(9):
            cx.issue('fill', frame.cols(index), frame.cols(index), float(index % 4 == 0))
    net = _contact_sensor_netforce.emit(cx, selected, flip, frame, force)
    for index in range(18):
        cx.issue('copy', output.rows(1 + index, 1), net.rows(index // 3, 1).cols(index % 3))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(pairs, active, frames, forces, initial):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((pairs, active, frames, forces, initial)):
            nisa.dma_copy(dst=slots[index], src=source)
        _contact_sensor_netforce.execute_ops(slots, ops)
        result = nl.ndarray(shapes[4], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[4])
        return result

    cx.instructions['DMA'] += 6
    assert cx.slot_bytes <= _conv.CAPACITY
    return _conv.Kernel(f'sensor_netforce_{fault}', PORTS, ('sensordata',), 1, cx.instructions, cx.peak, kernel,
                        shapes[:5], (np.int32,) + (np.float32,) * 4)


def records(model, nenv, case, dtype):
    rng = np.random.default_rng(SEED)
    quats = rng.standard_normal((nenv, 2, 4))
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    frames = np.empty((nenv, 2, 3, 3))
    for quat, matrix in zip(quats.reshape(-1, 4), frames.reshape(-1, 9), strict=True):
        mujoco.mju_quat2Mat(matrix, quat)
    assert np.all(np.abs(frames) < 1)
    forces = np.zeros((nenv, 2, 6))
    forces[..., :3] = rng.uniform([1., -.7, -.6], [4., .7, .6], (nenv, 2, 3))
    state = mujoco.MjData(model)
    state.qpos[2] = dtype(.19)
    mujoco.mj_forward(model, state)
    ball, floor, slope = (model.geom(name).id for name in ('ball', 'floor', 'slope'))
    np.testing.assert_array_equal(state.contact.geom, [[floor, ball], [ball, slope]])
    np.testing.assert_array_equal(state.contact.dim, [3, 3])
    addresses = state.contact.efc_address.copy()
    assert addresses[0] >= 0 and addresses[1] >= addresses[0] + 3
    geom = np.repeat(state.contact.geom[None], nenv, axis=0)
    geom[1::2] = geom[1::2, :, ::-1].copy()
    if case == 'cancel':
        frames[:, 1] = frames[:, 0]
        frames[:, 1, 1:] *= -1
        forces[:, 1] = forces[:, 0]
        forces[:, 1, 1:3] *= -1
    if case == 'partial':
        frames[:, 1] = frames[:, 0, [0, 2, 1]]
        frames[:, 1, 2] *= -1
        forces[:, 1, :3] = forces[:, 0, [0, 2, 1]]
        forces[:, 1, 2] *= -1
        forces[:, 1] *= .75
    if case == 'reordered':
        geom, frames, forces = (array[:, ::-1].copy() for array in (geom, frames, forces))
    frames, forces = frames.astype(dtype), forces.astype(dtype)
    count = {'single': 1, 'empty': 0}.get(case, 2)
    valid = np.broadcast_to(np.arange(2) < count, (nenv, 2))
    readings = np.empty((nenv, 6, 3))
    for lane in range(nenv):
        state.ncon = 2
        state.contact.geom[:] = geom[lane]
        state.contact.frame[:] = frames[lane].reshape(2, 9)
        for slot, address in enumerate(addresses):
            state.efc_force[address:address + 3] = forces[lane, slot, :3]
            wrench = np.empty(6)
            mujoco.mj_contactForce(model, state, slot, wrench)
            np.testing.assert_array_equal(wrench, forces[lane, slot])
        state.ncon = count
        mujoco.mj_sensorAcc(model, state)
        readings[lane] = state.sensordata.reshape(6, 3)

    world = np.einsum('nsij,nsi->nsj', frames, forces[..., :3])
    sign = np.where(geom[..., 0] == ball, 1, -1).astype(dtype)
    directed = world * sign[..., None]
    on_ball = directed[:, :count].sum(axis=1)
    on_floor_pair = np.where((valid & (geom == floor).any(axis=2))[..., None], directed, 0).sum(axis=1)
    expected = np.stack((world[:, :count].sum(axis=1), on_ball, -on_ball, on_floor_pair, -on_floor_pair,
                         np.zeros_like(on_ball)), axis=1)
    testing.assert_fields({'sensordata': expected}, {'sensordata': readings}, 'sensor_acc', dtype=dtype)
    local = np.concatenate((forces[..., :3], frames[..., :2, :].reshape(nenv, 2, 6)), axis=2)
    local[..., 2:] *= sign[..., None]
    local[~valid] = 0
    initial = (1000 + np.arange(nenv * 38, dtype=dtype)).reshape(nenv, 38, 1)
    inputs = (geom, valid[..., None].astype(dtype), frames.reshape(nenv, 2, 9), forces, initial)
    return inputs, expected, readings, local


def upload(inputs):
    from neuron_sim.runtime import device as _device

    nenv = len(inputs[0])
    data = _device.DeviceData(nenv, np.float32, {}, {}, {})
    for name, array in zip(PORTS, inputs, strict=True):
        data.fields[name] = ((1, *array.shape[1:]), array.dtype)
        batches = data.tensors[name] = []
        for start in range(0, nenv, 128):
            lanes = (start + np.arange(128)) % nenv
            batches.append(_device._upload_batch(array[lanes, None], name, None))
    return data


def launch(model, kernel, inputs, data=None):
    from neuron_sim.runtime import device as _device

    if data is None:
        data = upload(inputs)
    nenv = data.nenv
    launches = []
    _device._launch(model, data, kernel, launches)
    assert [entry['nenv'] for entry in launches] == [min(128, nenv - start) for start in range(0, nenv, 128)]
    assert all(entry['executed'] == 'chip' for entry in launches)
    assert set(kernel.writes) == {'sensordata'}
    for name, array in zip(PORTS[:-1], inputs[:-1], strict=True):
        assert _device.read_field(data, name).tobytes() == array.tobytes(), name
    result = _device.read_field(data, 'sensordata').reshape(nenv, 38)
    np.testing.assert_array_equal(result[:, [0, -1]], inputs[-1][:, [0, -1], 0])
    return result[:, 1:19].reshape(nenv, 6, 3), result[:, 19:37].reshape(nenv, 2, 9), launches


@pytest.fixture(scope='module')
def chip_model():
    source, sensors = reference.scene.__wrapped__()
    return source, sensors, loader.put_model(source)


@pytest.mark.parametrize('nenv', [128, 129])
@pytest.mark.parametrize('case', ['mixed', 'reordered', 'partial', 'cancel', 'single', 'empty'])
def test_netforce(chip_model, case, nenv):
    from tests.support import kernel_contract_checks as _testing

    source, sensors, model = chip_model
    records(source, nenv, case, np.float64)
    inputs, expected, readings, local = records(source, nenv, case, np.float32)
    kernel = caller(sensors)
    actual, selected, launches = launch(model, kernel, inputs)
    np.testing.assert_array_equal(selected, local, strict=True)
    testing.assert_fields({'sensordata': actual}, {'sensordata': readings}, 'sensor_acc', dtype=np.float32)
    _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual}, {'sensordata': expected})
    np.testing.assert_array_equal(actual[:, 5], 0)
    if case == 'empty':
        np.testing.assert_array_equal(actual, 0)
    if case == 'cancel':
        np.testing.assert_array_equal(readings[:, 1], 0)
        np.testing.assert_array_equal(actual[:, 1:3], 0)
    if case == 'partial':
        norm = np.linalg.norm(readings[:, 1], axis=1)
        assert np.all((norm > 0) & (norm < np.linalg.norm(readings[:, 3], axis=1)))
    if case == 'reordered':
        original = records(source, nenv, 'mixed', np.float32)[0]
        baseline = launch(model, kernel, original)[0]
        np.testing.assert_array_equal(actual, baseline)


@pytest.mark.parametrize('fault', ['ignore_flip', 'local_sum'])
def test_reject_fault(chip_model, fault):
    from tests.support import kernel_contract_checks as _testing

    source, sensors, model = chip_model
    inputs, expected, readings, local = records(source, 129, 'mixed', np.float32)
    actual, selected, launches = launch(model, caller(sensors, fault), inputs)
    np.testing.assert_array_equal(selected, local)
    assert np.isfinite(actual).all()
    with pytest.raises(AssertionError, match='sensordata:'):
        testing.assert_fields({'sensordata': actual}, {'sensordata': readings}, 'sensor_acc', dtype=np.float32)
    with pytest.raises(AssertionError, match='sensordata:'):
        _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual}, {'sensordata': expected})


def test_resident_shrink(chip_model):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    source, sensors, model = chip_model
    kernel = caller(sensors)
    data = None
    for case in ('mixed', 'single', 'empty'):
        inputs, expected, readings, local = records(source, 129, case, np.float32)
        if data is None:
            data = upload(inputs)
        else:
            _device.write(data, 'valid', np.arange(129), inputs[1][:, None], Recorder())
        actual, selected, _ = launch(model, kernel, inputs, data)
        np.testing.assert_array_equal(selected, local)
        testing.assert_fields({'sensordata': actual}, {'sensordata': readings}, 'sensor_acc', dtype=np.float32)
        _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual}, {'sensordata': expected})
        if case == 'empty':
            np.testing.assert_array_equal(actual, 0)


READS = ('pairs', 'active', 'ids', 'dist', 'pos', 'frame', 'wrench', 'sensordata')
WRITES = ('matched', 'reverse', 'source', 'valid', 'selected', 'sensordata')
PHASES = ('multiple', 'empty', 'single')
MODES = ('mindist', 'maxforce', 'neighbor', 'none', 'netforce')
COUNT = 4
NENV = 129


def _scene():
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="floor" size="1"/><geom name="other" size="1"/>
      <geom name="left" size="1"/><geom name="right" size="1"/>
      </worldbody><sensor><clock/>
      <contact geom1="floor" reduce="mindist" data="{chain.FIELDS}"/>
      <contact geom1="floor" reduce="maxforce" data="{chain.FIELDS}"/>
      <contact geom1="other" geom2="left" reduce="maxforce" data="{chain.FIELDS}"/>
      <contact geom1="floor" reduce="none" num="2" data="{chain.FIELDS}"/>
      <contact geom1="floor" reduce="netforce" data="force"/><clock/></sensor></mujoco>''')
    sensors = table(put_model(model), (SensorType.CONTACT,))
    np.testing.assert_array_equal(sensors.sensor_dim, [13, 13, 13, 26, 3])
    return model, sensors


def _build(sensors, size):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.sensors.contact.contact_sensor_flip import kernel as _contact_sensor_flip
    from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
    from neuron_sim.sensors.contact.contact_sensor_netforce import kernel as _contact_sensor_netforce
    from neuron_sim.sensors.contact.contact_sensor_record_slots import kernel as _contact_sensor_record_slots
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
    from neuron_sim.sensors.contact.sensor_contact_maxforce import kernel as _sensor_contact_maxforce
    from neuron_sim.sensors.contact.sensor_contact_mindist import kernel as _sensor_contact_mindist

    cx = _conv.Context(1)
    pairs = cx.temp(COUNT, 2, nl.int32)
    active = cx.temp(COUNT, 1)
    ids = cx.temp(COUNT, 1, nl.int32)
    dist, pos, frame, wrench = (cx.temp(COUNT, width) for width in (1, 3, 9, 6))
    target = cx.fields['sensordata'] = cx.temp(size, 1)
    matched = _sensor_contact_match.emit(cx, sensors, pairs, active)
    reverse = _contact_sensor_flip.emit(cx, sensors, pairs, matched)
    nearest_ok, nearest = _sensor_contact_mindist.emit(cx, matched.rows(chain.NEAR, 1), dist)
    strongest, strong_ok = _sensor_contact_maxforce.emit(cx, matched.rows(chain.STRONG, 2), wrench)
    packed, packed_ok = _contact_sensor_record_slots.emit(cx, ids, matched.rows(chain.RAW, 1), 2)
    rows = len(chain.OWNERS)
    source, valid = cx.temp(rows, 1, nl.int32), cx.temp(rows, 1)
    offset = 0
    for indices, bits in ((nearest, nearest_ok), (strongest, strong_ok), (packed, packed_ok)):
        length = indices.shape[0]
        cx.issue('copy', source.rows(offset, length), indices)
        cx.issue('copy', valid.rows(offset, length), bits)
        offset += length
    directions = cx.temp(COUNT, rows)
    for row, owner in enumerate(chain.OWNERS):
        for slot in range(COUNT):
            cx.issue('copy', directions.rows(slot, 1).cols(row), reverse.rows(owner, 1).cols(slot))
    fields = _contact_sensor_gather.emit(cx, valid, source, dist, pos, frame, wrench, directions, pairs)
    for row, owner in enumerate(chain.OWNERS):
        start = int(sensors.sensor_adr[owner]) + (row - chain.OWNERS.index(owner)) * chain.WIDTH
        chain._write_record(cx, row, start, valid.rows(row, 1), fields[4].rows(row, 1).cols(row), *fields[:4])
    total = _contact_sensor_netforce.emit(cx, matched.rows(chain.NET, 1), reverse.rows(chain.NET, 1), frame, wrench)
    for axis in range(3):
        cx.issue('copy', target.rows(int(sensors.sensor_adr[chain.NET]) + axis, 1), total.cols(axis))
    outputs = tuple(tile.slot for tile in (matched, reverse, source, valid, fields[5]))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(READS) + len(WRITES)
    assert cx.slot_bytes <= _conv.CAPACITY

    @nki.jit
    def kernel(pairs, active, ids, dist, pos, frame, wrench, sensordata):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, port in enumerate((pairs, active, ids, dist, pos, frame, wrench, sensordata)):
            nisa.dma_copy(dst=tiles[index], src=port)
        chain._lower(tiles, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        nisa.dma_copy(dst=sensordata, src=tiles[7])
        return (*result, sensordata)

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:len(READS)])
    return _conv.Kernel('contact_sensor_empty', READS, WRITES, 1, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:len(READS)], dtypes)


def _inputs(model, step):
    floor, other, left, right = (model.geom(name).id for name in ('floor', 'other', 'left', 'right'))
    pairs = np.array([[other, left], [floor, left], [right, floor], [floor, right]], np.int32)
    if step:
        pairs[1] = other, right
    active = np.array([1, 1, step == 0, step == 2], np.float32)
    dist = np.array([-.75, -.25, -.125, -.5], np.float32)
    pos = np.arange(1, 13, dtype=np.float32).reshape(COUNT, 3) + step * 16
    frame = np.eye(3, dtype=np.float32)[[0, 1, 2, 1, 2, 0, 2, 0, 1, 0, 2, 1]].reshape(COUNT, 9)
    frame[3, -2] = -1
    wrench = np.array([[32, 4, 3, 0, 0, 0], [2, 1, 3, 100, 0, 0], [8, 2, 4, 0, 0, 0],
                       [5, 3, 1, 0, 0, 0]], np.float32)
    order = (np.arange(COUNT) + np.arange(NENV)[:, None]) % COUNT
    ids = np.broadcast_to(np.arange(COUNT, dtype=np.int32), order.shape)
    positions = pos[order] + np.arange(NENV, dtype=np.float32)[:, None, None] * 64
    return pairs[order], active[order], ids, dist[order], positions, frame[order], wrench[order]


def _expected(model, sensors, inputs, initial):
    pairs, active, _, dist, pos, frame, wrench = inputs
    floor, other, left = (model.geom(name).id for name in ('floor', 'other', 'left'))
    matched = np.zeros((NENV, len(MODES), COUNT), bool)
    reverse = np.zeros_like(matched)
    source = np.full((NENV, len(chain.OWNERS)), -1, np.int32)
    selected = np.zeros((*source.shape, 2), np.int32)
    readings = np.zeros_like(initial)
    readings[:, [0, -1]] = initial[:, [0, -1]]
    for env in range(NENV):
        for slot in np.flatnonzero(active[env]):
            first, second = pairs[env, slot]
            if floor in (first, second):
                matched[env, :, slot] = True
                reverse[env, :, slot] = second == floor
            matched[env, chain.PAIR, slot] = {first, second} == {other, left}
            reverse[env, chain.PAIR, slot] = matched[env, chain.PAIR, slot] and second == other
        for row, owner in enumerate(chain.OWNERS):
            candidates = np.flatnonzero(matched[env, owner])
            if owner == chain.RAW:
                candidates = candidates[row - chain.RAW:row - chain.RAW + 1]
            if not len(candidates):
                continue
            forces = wrench[env, candidates, :3]
            scores = dist[env, candidates] if owner == chain.NEAR else -np.sum(forces**2, axis=1)
            assert np.count_nonzero(scores == scores.min()) == 1
            slot = candidates[scores.argmin()]
            source[env, row] = slot
            selected[env, row] = pairs[env, slot]
            sign = -1 if reverse[env, owner, slot] else 1
            force = wrench[env, slot, :3].copy()
            force[2] *= sign
            start = sensors.sensor_adr[owner] + (row - chain.OWNERS.index(owner)) * chain.WIDTH
            readings[env, start:start + chain.WIDTH] = np.r_[force, dist[env, slot], pos[env, slot],
                                                               sign * frame[env, slot, :6]]
        start = sensors.sensor_adr[chain.NET]
        for slot in np.flatnonzero(matched[env, chain.NET]):
            sign = -1 if reverse[env, chain.NET, slot] else 1
            readings[env, start:start + 3] += sign * wrench[env, slot, :3] @ frame[env, slot].reshape(3, 3)
    valid = source >= 0
    source[~valid[:, chain.NEAR], chain.NEAR] = 0
    return chain.Result(matched, reverse, source, valid, selected, readings)


def _contact_sensor_empty_upload(state, name, values):
    from neuron_sim.runtime import device as _device

    array = values.reshape(NENV, 1, values.shape[1], -1)
    state.fields[name] = (array.shape[1:], array.dtype)
    padded = array[np.arange(256) % NENV]
    state.tensors[name] = [_device._upload_batch(batch, name, None) for batch in np.split(padded, 2)]


def _run():
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    model, sensors = _scene()
    probe = Probe(_build(sensors, model.nsensordata))
    state = _device.DeviceData(NENV, np.float32, {}, {}, {})
    initial = -np.arange(1, NENV * model.nsensordata + 1, dtype=np.float32).reshape(NENV, -1)
    _contact_sensor_empty_upload(state, 'sensordata', initial)
    for name, shape in zip(WRITES[:-1], probe.shapes[:-1], strict=True):
        dtype = np.int32 if name in ('source', 'selected') else np.float32
        _contact_sensor_empty_upload(state, name, np.full((NENV, *shape[2:]), 77, dtype))
    buffers = {name: tuple(state.tensors[name]) for name in WRITES}
    probe.view = _testing.resident_view(probe, state)
    frames = []
    for step, phase in enumerate(PHASES):
        inputs = _inputs(model, step)
        for name, values in zip(READS[:-1], inputs, strict=True):
            _contact_sensor_empty_upload(state, name, values)
        elapsed = probe.launch()
        assert len(elapsed) == 2 and not state.spare
        for name, tensors in buffers.items():
            assert all(old is new for old, new in zip(tensors, state.tensors[name], strict=True))
        mask, reverse, source, valid, geom, data = (array[:, 0] for array in probe.read())
        actual = chain.Result(mask, reverse, source[..., 0], valid[..., 0], geom, data[..., 0])
        expected = _expected(model, sensors, inputs, initial)
        np.testing.assert_array_equal(expected.matched[:, chain.NEAR].sum(axis=1), (2, 0, 1)[step])
        frames.append((phase, actual, expected, elapsed))
    return sensors, frames, probe.stats


def _check(sensors, actual, expected, owner):
    for name in ('matched', 'reverse'):
        np.testing.assert_array_equal(getattr(actual, name)[:, owner], getattr(expected, name)[:, owner], err_msg=name)
    rows = np.flatnonzero(np.array(chain.OWNERS) == owner)
    for name in ('source', 'valid', 'geom'):
        np.testing.assert_array_equal(getattr(actual, name)[:, rows], getattr(expected, name)[:, rows], err_msg=name)
    start = sensors.sensor_adr[owner]
    interval = slice(start, start + sensors.sensor_dim[owner])
    np.testing.assert_array_equal(actual.readings[:, interval], expected.readings[:, interval], err_msg='readings')
    if owner == chain.PAIR:
        assert actual.valid[:, owner].all() and np.all(actual.readings[:, start] != 0)


def _guards(actual, expected):
    for result in (actual, expected):
        assert result.readings.dtype == np.float32
    assert actual.source.dtype == actual.geom.dtype == np.int32
    np.testing.assert_array_equal(actual.readings[:, [0, -1]].view(np.uint32),
                                  expected.readings[:, [0, -1]].view(np.uint32))


def _witness(sensors, frames, fault):
    old = frames[0][1]
    if fault == 'stale_source':
        phase, actual, expected, _ = frames[1]
        owner, field = chain.STRONG, 'source'
        index = (0, owner)
    else:
        phase, actual, expected, _ = frames[2]
        owner, field = chain.RAW, 'readings'
        start = int(sensors.sensor_adr[owner]) + chain.WIDTH
        index = (0, slice(start, start + chain.WIDTH))
    _check(sensors, actual, expected, owner)
    changed = getattr(actual, field).copy()
    clean = changed[index].copy()
    changed[index] = getattr(old, field)[index]
    assert not np.array_equal(clean, changed[index])
    with pytest.raises(AssertionError, match=field):
        _check(sensors, actual._replace(**{field: changed}), expected, owner)
    return dict(phase=phase, env=0, field=field, clean=clean.tolist(), injected=changed[index].tolist(), rejected=True)


def _summary(run):
    sensors, frames, _ = run
    results = {}
    for phase, actual, expected, _ in frames:
        _guards(actual, expected)
        for owner in range(len(MODES)):
            _check(sensors, actual, expected, owner)
        results[phase] = dict(max_abs_error=float(np.max(np.abs(actual.readings - expected.readings))),
                              env0={key: value[0].tolist() for key, value in actual._asdict().items()})
    faults = {fault: _witness(sensors, frames, fault) for fault in ('stale_source', 'stale_tail')}
    return dict(nenv=NENV, modes=list(MODES), addresses=sensors.sensor_adr.tolist(), frames=results, witnesses=faults)


@pytest.fixture(scope='module')
def replay():
    return _run()


@pytest.mark.parametrize('step', range(len(PHASES)), ids=PHASES)
@pytest.mark.parametrize('owner', range(len(MODES)), ids=MODES)
def test_contact(replay, step, owner):
    sensors, frames, _ = replay
    _, actual, expected, _ = frames[step]
    _check(sensors, actual, expected, owner)


def test_guards(replay):
    for _, actual, expected, _ in replay[1]:
        _guards(actual, expected)


@pytest.mark.parametrize('fault', ['stale_source', 'stale_tail'])
def test_stale_rejected(replay, fault):
    _witness(*replay[:2], fault)


CONTACT_SENSOR_SIDE_PHASES = ('left', 'right', 'tie', 'bc', 'empty', 'return')
CONTACT_SENSOR_SIDE_READS = ('contact_cand', 'efc_address', 'contact_dim', 'contact_geom', 'contact_frame',
                             'efc_force', 'sensordata')
CONTACT_SENSOR_SIDE_WRITES = ('local', 'matched', 'reverse', 'source', 'sensordata')


def _contact_sensor_side_scene():
    bodies = ''.join(f'<body><freejoint/><geom name="{name}" size=".1" mass=".1" condim="6" '
                     'friction="1 .08 .06"/></body>' for name in 'abc')
    records = ''.join(f'<contact {criteria} reduce="maxforce" data="force torque normal tangent"/><user dim="2"/>'
                      for criteria in ('geom1="a" geom2="b"', 'geom1="b" geom2="a"', 'geom1="b"'))
    nets = ''.join(f'<contact geom1="{name}" reduce="netforce" data="force"/><user dim="2"/>' for name in 'ba')
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic"/>
        <worldbody>{bodies}</worldbody><sensor><user dim="2"/>{records}{nets}</sensor></mujoco>''')


def _contact_sensor_side_build(model, faulty=False):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.sensors.contact.contact_sensor_flip import kernel as _contact_sensor_flip
    from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
    from neuron_sim.sensors.contact.contact_sensor_netforce import kernel as _contact_sensor_netforce
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact import selected_contact_force_reading as _selected_contact_force_reading
    from neuron_sim.sensors.contact import sensor_net_from_rows as _sensor_net_from_rows
    from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
    from neuron_sim.sensors.contact.sensor_contact_maxforce import kernel as _sensor_contact_maxforce
    from neuron_sim.sensors.contact.contact_netforce_writeback import kernel as contact_netforce_writeback

    sensors = table(model, (SensorType.CONTACT,))
    assert sensors.sensor_dim.tolist() == [12, 12, 12, 3, 3]
    cx = _conv.Context(1)
    shapes_in = ((3, 1), (3, 1), (3, 1), (3, 2), (3, 9), (18, 1), (model.nsensordata, 1))
    for index, (name, shape) in enumerate(zip(CONTACT_SENSOR_SIDE_READS, shapes_in, strict=True)):
        cx.fields[name] = cx.temp(*shape, nl.int32 if index < 4 else nl.float32)
    fields = cx.fields
    local, valid = contact_netforce_writeback._decode(cx, model.opt.cone, fields['efc_address'])
    matched = _sensor_contact_match.emit(cx, sensors, fields['contact_geom'], valid.cols(0))
    reverse = _contact_sensor_flip.emit(cx, sensors, fields['contact_geom'], matched)
    frame, output = fields['contact_frame'], fields['sensordata']
    direction = reverse.rows(3, 2)
    if faulty:
        direction = cx.temp(2, 3)
        cx.issue('fill', direction, direction, 0.)
    net = _contact_sensor_netforce.emit(cx, matched.rows(3, 2), direction, frame, local)
    if faulty:
        cx.issue('neg', net.rows(0, 1), net.rows(0, 1))
    for row, address in enumerate(sensors.sensor_adr[3:]):
        for axis in range(3):
            dest = int(address) + axis + int(faulty and row == 1)
            cx.issue('copy', output.rows(dest, 1), net.rows(row, 1).cols(axis))
    source, found = _sensor_contact_maxforce.emit(cx, matched.rows(0, 3), local)
    directions = cx.temp(3, 3)
    for slot in range(3):
        for row in range(3):
            cx.issue('copy', directions.rows(slot, 1).cols(row), reverse.rows(row, 1).cols(slot))
    wrench, basis, signs = _contact_sensor_gather.emit(cx, found, source, local, frame.cols(0, 6), directions)
    axes = cx.temp(2, 3)
    record = cx.temp(9, 1)
    fields['sensordata'] = record
    for row, address in enumerate(sensors.sensor_adr[:3]):
        for axis in range(2):
            cx.issue('copy', axes.rows(axis, 1), basis.rows(row, 1).cols(3 * axis, 3))
        for offset in (0, 3):
            flip = signs.rows(row, 1).cols(row)
            if faulty and row == 1 and offset == 3:
                flip = signs.rows(row, 1).cols(0)
            _selected_contact_force_reading.emit(cx, wrench.rows(row, 1).cols(offset, 3), axes,
                                                 found.rows(row, 1), flip, 0)
            if faulty and row == 2 and offset == 0:
                cx.issue('neg', record.rows(0, 1), record.rows(0, 1))
            width = 3 if not offset else 9
            cx.issue('copy', output.rows(int(address) + offset, width), record.rows(0, width))
    fields['sensordata'] = output
    targets = tuple(tile.slot for tile in (local, matched, reverse, source, output))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(cand, address, dim, geom, frame, force, initial):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((cand, address, dim, geom, frame, force, initial)):
            nisa.dma_copy(dst=tiles[index], src=value)
        _sensor_net_from_rows.execute_ops(tiles, ops)
        results = []
        for target in targets:
            result = nl.ndarray(shapes[target], types[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[target])
            results.append(result)
        return tuple(results)

    cx.instructions['DMA'] += len(CONTACT_SENSOR_SIDE_READS) + len(CONTACT_SENSOR_SIDE_WRITES)
    assert cx.slot_bytes <= _conv.CAPACITY
    return _conv.Kernel(f'contact_sensor_side_{faulty}', CONTACT_SENSOR_SIDE_READS, CONTACT_SENSOR_SIDE_WRITES, 1,
                        cx.instructions, cx.peak, kernel, shapes[:len(CONTACT_SENSOR_SIDE_READS)],
                        (np.int32,) * 4 + (np.float32,) * 3)


def _state(model, phase, lane, dtype):
    state = mujoco.MjData(model)
    step = CONTACT_SENSOR_SIDE_PHASES.index(phase)
    position = np.array([[-.18, .012, .02], [0., 0., 0.], [-.08, .163, -.018]])
    position[0, 1] += .004 * step + lane * .00001
    position[2, 2] -= .003 * step
    if phase in ('bc', 'empty'):
        position[0, 0] = -.5
    if phase == 'empty':
        position[2, 1] = .5
    state.qpos.reshape(3, 7)[:, :3] = position.astype(dtype)
    state.qvel[:] = ((-1)**step * np.sin(np.arange(18) + lane * .003) * .25).astype(dtype)
    mujoco.mj_forward(model, state)
    assert state.ncon == {'bc': 1, 'empty': 0}.get(phase, 3)
    assert state.nefc == 6 * state.ncon
    for contact in state.contact:
        assert contact.dim == 6 and contact.efc_address >= 0
        contact.frame[:] = contact.frame.astype(dtype)
        start = contact.efc_address
        rows = state.efc_force[start:start + 6]
        assert np.all(rows != 0)
        if phase == 'tie' and 1 in contact.geom:
            rows[:3] = [2., .25, -.5]
        elif 1 not in contact.geom:
            rows[0] += 50
        elif phase in ('left', 'right') and (0 if phase == 'left' else 2) in contact.geom:
            rows[0] += 20
        rows[:] = rows.astype(dtype)
    mujoco.mj_sensorAcc(model, state)
    return state


def _contact_sensor_side_check(actual, expected):
    testing.assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=actual.dtype)


def _reference(model, states, mapping, dtype):
    size = len(states)
    pairs = np.full((size, 3, 2), -1, np.int32)
    ids = np.full((size, 3), -1, np.int32)
    address = np.full_like(ids, -1)
    rows = np.full((size, 18), -991., dtype)
    local = np.zeros((size, 3, 6), dtype)
    frames = np.zeros((size, 3, 3, 3), dtype)
    for lane, (state, slots) in enumerate(zip(states, mapping, strict=True)):
        assert sorted(slots.values()) == list(range(state.ncon))
        rows[lane, :state.nefc] = state.efc_force
        for slot, index in slots.items():
            contact = state.contact[index]
            ids[lane, slot] = index
            pairs[lane, slot] = contact.geom
            address[lane, slot] = contact.efc_address
            frames[lane, slot] = contact.frame.reshape(3, 3)
            wrench = np.empty(6)
            mujoco.mj_contactForce(model, state, index, wrench)
            local[lane, slot] = wrench
    first, second = pairs.transpose(2, 0, 1)
    has_a, has_b = (first == 0) | (second == 0), (first == 1) | (second == 1)
    both = has_a & has_b
    matched = np.stack([both, both, has_b, has_b, has_a], axis=1)
    reverse = matched & (second[:, None] == np.array([0, 1, 1, 1, 0])[None, :, None])
    selected, _ = maximum.select(matched[:, :3], local, ids)
    records = np.concatenate((local, frames[:, :, :2].reshape(size, 3, 6)), axis=-1)
    options = np.repeat(records[:, None], 3, axis=1)
    options[reverse[:, :3]] *= [1, 1, -1, 1, 1, -1, -1, -1, -1, -1, -1, -1]
    scores = np.sum(local[:, :, :3] ** 2, axis=-1)
    ranked = np.where(matched[:, :3], scores[:, None], -np.inf)
    legal = matched[:, :3] & (ranked == ranked.max(axis=2, keepdims=True))
    world = np.einsum('nkij,nki->nkj', frames, local[:, :, :3])
    directed = np.where(reverse[:, 3:, :, None], -world[:, None], world[:, None])
    nets = np.where(matched[:, 3:, :, None], directed, 0).sum(axis=2)
    expected = np.stack([state.sensordata for state in states])
    starts = model.sensor_adr[1::2]
    closed = np.zeros_like(expected, dtype=dtype)
    for row, start in enumerate(starts[3:]):
        closed[:, start:start + 3] = nets[:, row]
    for row, start in enumerate(starts[:3]):
        live = selected[:, row] >= 0
        closed[live, start:start + 12] = options[live, row, selected[live, row]]
    _contact_sensor_side_check(closed, expected)
    return address, rows, local, matched, reverse, options, legal, expected


def _resolve(model, source, legal, options, expected):
    result = expected.copy()
    for row, start in enumerate(model.sensor_adr[1:6:2]):
        live = legal[:, row].any(axis=1)
        slots = source[live, row]
        assert np.all(source[~live, row] == -1)
        assert np.all((slots >= 0) & (slots < 3)) and np.all(legal[live, row, slots])
        tied = legal[:, row].sum(axis=1) > 1
        result[tied, start:start + 12] = options[tied, row, source[tied, row]]
    return result


def _trace(original, dtype, size, assembly=(), sensor=None):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    from tests.support.mujoco_reference import metrics

    model = metrics.mjref.round_model_f32(copy(original)) if dtype == np.float32 else original
    engine = loader.put_model(model).cast(dtype)
    tolerances = metrics.Tolerances.load()
    data = loader.make_data(engine, size, dtype)
    sentinel = -100 - np.arange(size * model.nsensordata, dtype=dtype).reshape(size, -1)
    guard = np.zeros(model.nsensordata, bool)
    for start in model.sensor_adr[::2]:
        guard[start:start + 2] = True
    data = data.replace(sensordata=sentinel, geom_xmat=np.broadcast_to(np.eye(3, dtype=dtype), data.geom_xmat.shape))
    if sensor:
        device = _device.upload(engine, data)
        for name, shape in zip(CONTACT_SENSOR_SIDE_WRITES[:-1], sensor.shapes[:-1], strict=True):
            _upload(device, name, np.full((size, *shape[2:]), 77, np.int32 if name == 'source' else dtype))
        sensor.view = _testing.resident_view(sensor, device)
    for phase in CONTACT_SENSOR_SIDE_PHASES:
        states = [_state(model, phase, lane, dtype) for lane in range(size)]
        records = [metrics.mjref.contacts(model, state) for state in states]
        replay = [metrics.replay32_source(model, state.geom_xpos.copy(), state.geom_xmat.copy(), record)
                  for state, record in zip(states, records, strict=True)]
        positions = np.array([state.geom_xpos for state in states], dtype=dtype)
        if sensor:
            _device.write(device, 'geom_xpos', np.arange(size), positions, sensor.view._recorder)
            times = []
            for leaf in assembly:
                leaf.view = sensor.view
                times.extend(leaf.launch())
            got = sensor.view.read(*contact_assemble.BINDING.writes)
        else:
            assembled = numpy_ref.run(engine, data.replace(geom_xpos=positions))
            got = {name: getattr(assembled, name) for name in contact_assemble.BINDING.writes}
        match = metrics.match_contacts(model, records, got, 'contact_assemble', tolerances, np.dtype(dtype).name,
                                       dtype, params=True, pointwise=True, replay=replay)
        assert match.results
        for result in match.results:
            assert result.ok, result.line()
        reference_result = _reference(model, states, match.slot_to_mj, dtype)
        address, rows, local, matched, reverse, options, legal, expected = reference_result
        if not sensor:
            continue
        _upload(device, 'efc_address', address)
        _device.write(device, 'efc_force', np.arange(size), rows, sensor.view._recorder)
        elapsed = sensor.launch()
        assert len(elapsed) == (size + 127) // 128 and len(times) == len(assembly) * len(elapsed)
        actual = sensor.view.read(*CONTACT_SENSOR_SIDE_WRITES)
        for name, value in zip(CONTACT_SENSOR_SIDE_WRITES[:3], (local, matched, reverse), strict=True):
            np.testing.assert_array_equal(actual[name], value, err_msg=name)
        source = actual['source'][:, :, 0]
        result = _resolve(model, source, legal, options, expected)
        readings = actual['sensordata']
        np.testing.assert_array_equal(readings[:, guard], sentinel[:, guard])
        result[:, guard] = sentinel[:, guard]
        _contact_sensor_side_check(readings, result)
        for row, start in enumerate(model.sensor_adr[1::2]):
            width = 12 if row < 3 else 3
            np.testing.assert_array_equal(readings[~matched[:, row].any(axis=1), start:start + width], 0)
        yield phase, (readings, result, source, legal, options)


@pytest.fixture(scope='module')
def traces():
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics

        original = _contact_sensor_side_scene()
        engine = loader.put_model(metrics.mjref.round_model_f32(copy(original))).cast(np.float32)
        assembly = [Probe(step) for step in contact_assemble.build(engine).steps]
        sensor = Probe(_contact_sensor_side_build(engine))
        result = {}
        for size in (1, 7, 129):
            list(_trace(original, np.float64, size))
            result[size] = dict(_trace(original, np.float32, size, assembly, sensor))
        faulty = Probe(_contact_sensor_side_build(engine, faulty=True))
        faulty.view = sensor.view
        assert len(faulty.launch()) == 2
        corrupted = faulty.view.read('sensordata')['sensordata']
        return original, result, corrupted


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('phase', CONTACT_SENSOR_SIDE_PHASES)
def test_side(traces, size, phase):
    model, frames, _ = traces
    readings, expected, source, legal, options = frames[size][phase]
    _contact_sensor_side_check(readings, expected)
    first, second, broad = model.sensor_adr[1:6:2]
    if phase in ('bc', 'empty'):
        np.testing.assert_array_equal(source[:, :2], -1)
        np.testing.assert_array_equal(source[:, 2] >= 0, phase == 'bc')
        return
    forward = readings[:, first:first + 12]
    backward = readings[:, second:second + 12]
    assert np.all(forward[:, 0] > 0) and np.all(forward[:, 1:6] != 0)
    np.testing.assert_array_equal(backward, forward * [1, 1, -1, 1, 1, -1, -1, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(source[:, 0], source[:, 1])
    if phase in ('left', 'right'):
        np.testing.assert_array_equal(source[:, 0] == source[:, 2], phase == 'left')
    if phase == 'tie':
        np.testing.assert_array_equal(legal[:, 2].sum(axis=1), 2)
        for choice in (0, 1):
            alternative = source.copy()
            alternative[:, 2] = np.nonzero(legal[:, 2])[1].reshape(size, 2)[:, choice]
            candidate = readings.copy()
            candidate[:, broad:broad + 12] = options[np.arange(size), 2, alternative[:, 2]]
            _contact_sensor_side_check(candidate, _resolve(model, alternative, legal, options, expected))


def test_direction_changes(traces):
    model, frames, _ = traces
    first = model.sensor_adr[1]
    records = np.stack([frames[129][phase][0][:, first:first + 12] for phase in ('left', 'right', 'tie', 'return')])
    assert np.all(np.any(np.diff(records[:, :, 6:], axis=0) != 0, axis=2))
    assert np.any(records[:, :, 5] < 0) and np.any(records[:, :, 5] > 0)


@pytest.mark.parametrize(('sensor', 'offset', 'width'), [(1, 5, 1), (2, 0, 1), (3, 0, 3), (4, 0, 4)],
                         ids=['force_only', 'normal', 'after_sum', 'address'])
def test_reject_fault_contact_sensor_side(traces, sensor, offset, width):
    model, frames, bad = traces
    readings, expected, *_ = frames[129]['return']
    starts = model.sensor_adr[1::2]
    np.testing.assert_array_equal(bad[:, starts[1]:starts[1] + 3], readings[:, starts[1]:starts[1] + 3])
    start = starts[sensor] + offset
    region = slice(start, start + width)
    with pytest.raises(AssertionError, match='sensordata:'):
        _contact_sensor_side_check(bad[:, region], expected[:, region])
