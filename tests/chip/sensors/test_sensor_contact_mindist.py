"""Replay fixed contact slots through a single Trainium mindist/gather/write kernel.

Two independent contact reductions over one resident set of records.
"""

import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from neuron_sim.sensors.contact.sensor_contact_mindist.reference import mindist
from tests.scenarios.test_contact_sensor_geometry_host import FIELDS, XML, replay
from tests.chip.sensors.test_sensor import Chip

pytestmark = pytest.mark.chip

READS = ('mask', 'dist', 'pos', 'frame', 'wrench', 'initial')
WRITES = ('valid', 'index', 'distance', 'position', 'axes', 'force_torque', 'sensordata')
WIDTHS = (1, 3, 9, 6)

MODES = ('mindist', 'maxforce')
SENSOR_SOURCES_FIELDS = dict(dist=1, pos=3, frame=9, wrench=6)
PHASES = ('base', 'swap_force', 'swap_dist', 'remove_first', 'remove_second', 'empty', 'tie', 'rounded')


def _metadata(model):
    ids = [model.sensor(name).id for name in FIELDS]
    return dict(sensor_intprm=model.sensor_intprm[ids], sensor_adr=model.sensor_adr[ids],
                sensor_dim=model.sensor_dim[ids], direction=(1, 1, -1))


def _build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
    from neuron_sim.sensors.contact import contact_sensor_geometry as _contact_sensor_geometry
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact.sensor_contact_mindist import kernel as _sensor_contact_mindist

    cx = _conv.Context(1)
    mask = cx.temp(1, 4)
    fields = [cx.temp(4, width) for width in WIDTHS]
    initial = cx.temp(model.nsensordata, 1)
    cx.fields['sensordata'] = initial
    valid, index = _sensor_contact_mindist.emit(cx, mask, fields[0])
    selected = _contact_sensor_gather.emit(cx, valid, index, *fields)
    packed = []
    for field in selected[:3]:
        rows = cx.temp(field.shape[1], 1)
        for axis in range(field.shape[1]):
            cx.issue('copy', rows.rows(axis, 1), field.cols(axis))
        packed.append(rows)
    _contact_sensor_geometry.emit(cx, *packed, **_metadata(model))
    outputs = tuple(tile.slot for tile in (valid, index, *selected, initial))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(mask, dist, pos, frame, wrench, initial):
        tiles = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate((mask, dist, pos, frame, wrench, initial)):
            nisa.dma_copy(dst=tiles[num], src=source)
        _contact_sensor_gather.execute_ops(tiles, ops, _sensor_contact_mindist.execute_ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[slot])
            results.append(result)
        return tuple(results)

    cx.instructions['DMA'] += len(READS) + len(WRITES)
    return _conv.Kernel('mindist', READS, WRITES, 1, cx.instructions, cx.peak, kernel, shapes[:len(READS)])


@pytest.fixture(scope='module')
def probe():
    model = mujoco.MjModel.from_xml_string(XML.replace('<contact ', '<contact reduce="mindist" '))
    return model, put_model(model), _build(model)


def _chip(model, kernel, packet):
    from neuron_sim.runtime import device as _device

    nenv = len(packet['dist'])
    batches = (nenv + 127) // 128
    data = _device.DeviceData(nenv, np.float32, {}, {}, {})
    for name, shape in zip(READS, kernel.shapes, strict=True):
        values = packet[name].astype(np.float32).reshape(nenv, *shape[1:])
        data.fields[name] = (shape[1:], values.dtype)
        padded = values[np.arange(batches * 128) % nenv].reshape(batches, *shape)
        data.tensors[name] = [_device._upload_batch(batch, name, None) for batch in padded]
    for name, width in zip(WRITES, (1, 1, *WIDTHS, model.nsensordata), strict=True):
        data.fields[name] = ((width,), np.dtype(np.int32 if name == 'index' else np.float32))
        data.tensors[name] = [None] * batches
    launches = []
    _device._launch(model, data, kernel, launches)
    assert [entry['executed'] for entry in launches] == ['chip'] * batches
    return {name: _device.read_field(data, name) for name in WRITES}


def _packet(case, nenv, dtype):
    dist = np.tile(np.array([-.125, -.25, -.75, -.5], dtype=dtype), (nenv, 1))
    mask = np.ones((nenv, 1, 4), bool)
    tag = np.arange(nenv * 4, dtype=dtype).reshape(nenv, 4, 1) + 1
    pos = tag + np.array([.125, .25, .5], dtype=dtype)
    frame = np.tile(np.array([np.eye(3), np.roll(np.eye(3), 1, 0), np.roll(np.eye(3), 2, 0),
                              np.diag([-1, -1, 1])], dtype=dtype), (nenv, 1, 1, 1))
    wrench = tag * np.arange(1, 7, dtype=dtype)
    wrench[:, 0, 0] = 10000
    if case == 'swap':
        for field in (dist, pos, frame, wrench):
            field[:, [0, 2]] = field[:, [2, 0]]
    elif case == 'empty':
        mask[:] = False
    elif case == 'cap':
        mask[:, :, 2:] = False
    elif case == 'retained':
        mask[:, :, :3] = False
        dist[:, 3] = .0625
        wrench[:, 3] = 0
    elif case in ('tie', 'rounded'):
        dist[:, 1] = -.75 + (1e-10 if case == 'rounded' else 0)
    elif case == 'batch':
        mask[::3, :, 2] = False
        mask[1::5] = False
        mask[-1] = True
    initial = np.arange(nenv * 9, dtype=dtype).reshape(nenv, 9) + 81
    return dict(mask=mask, dist=dist, pos=pos, frame=frame, wrench=wrench, initial=initial)


def _c_readings(model, packet):
    readings = []
    for env, mask in enumerate(packet['mask'][:, 0]):
        state = mujoco.MjData(model)
        state.sensordata[:] = packet['initial'][env]
        for slot in np.flatnonzero(mask):
            contact = mujoco.MjContact()
            contact.geom[:] = [model.geom('floor').id, model.geom('ball').id]
            contact.dist = packet['dist'][env, slot]
            contact.pos[:] = packet['pos'][env, slot]
            contact.frame[:] = packet['frame'][env, slot].ravel()
            assert mujoco.mj_addContact(model, state, contact) == 0
        mujoco.mj_sensorPos(model, state)
        readings.append(state.sensordata.copy())
    return np.stack(readings)


def _geometry(model, packet, records):
    dist, pos, frame, _ = records
    return replay(dict(**_metadata(model), initial=packet['initial'], dist=dist[:, 0],
                       pos=pos[:, 0], frame=frame[:, 0]))


def _check(model, packet, actual):
    mask, dist = packet['mask'], packet['dist']
    fields = [packet[name] for name in READS[1:5]]
    valid, index = mindist(mask, dist)
    reference = gather(valid, index, *fields)
    expected = _geometry(model, packet, reference)
    np.testing.assert_array_equal(expected, _c_readings(model, packet))
    np.testing.assert_array_equal(actual['valid'], valid)
    source = actual['index']
    assert np.all((source >= 0) & (source < dist.shape[1]))
    np.testing.assert_array_equal(source[~valid], 0)
    np.testing.assert_array_equal(np.take_along_axis(mask[:, 0], source, axis=1), valid)
    records = gather(valid, source, *fields)
    np.testing.assert_array_equal(records[0], reference[0])
    for name, record in zip(WRITES[2:6], records, strict=True):
        np.testing.assert_array_equal(actual[name], record.reshape(len(dist), -1))
    readings = _geometry(model, packet, records)
    assert_fields({'sensordata': actual['sensordata']}, {'sensordata': readings}, 'sensor_pos', dtype=np.float32)
    np.testing.assert_array_equal(actual['sensordata'], readings)


@pytest.mark.parametrize('case', ['unique', 'swap', 'empty', 'cap', 'retained', 'tie', 'rounded'])
def test_record(probe, case):
    model, device_model, kernel = probe
    packet = _packet(case, 1, np.float32)
    if case in ('unique', 'swap'):
        strongest = np.argmax(np.linalg.norm(packet['wrench'][0, :, :3], axis=1))
        assert strongest != np.argmin(packet['dist'][0])
    actual = _chip(device_model, kernel, packet)
    _check(model, packet, actual)
    if case in ('tie', 'rounded'):
        precise = _packet(case, 1, np.float64)
        valid, index = mindist(precise['mask'], precise['dist'])
        records = gather(valid, index, *(precise[name] for name in READS[1:5]))
        np.testing.assert_array_equal(_geometry(model, precise, records), _c_readings(model, precise))
        other = 3 - actual['index'][0, 0]
        alternate = dict(actual, index=np.array([[other]], dtype=np.int32))
        for name, field in zip(WRITES[2:6], READS[1:5], strict=True):
            alternate[name] = packet[field][:, other].reshape(1, -1)
        alternate['sensordata'] = actual['sensordata'].copy()
        alternate['sensordata'][0, 5:8] = -packet['frame'][0, other, 0]
        with pytest.raises(AssertionError, match='sensordata:'):
            _check(model, packet, alternate)
        alternate['sensordata'][0, 1:4] = packet['pos'][0, other]
        _check(model, packet, alternate)


@pytest.mark.parametrize('nenv', [128, 129])
def test_last_environment(probe, nenv):
    model, device_model, kernel = probe
    packet = _packet('batch', nenv, np.float32)
    before = _chip(device_model, kernel, packet)
    _check(model, packet, before)
    packet['dist'][-1, 1] = -2
    after = _chip(device_model, kernel, packet)
    _check(model, packet, after)
    for name in WRITES:
        np.testing.assert_array_equal(before[name][:-1], after[name][:-1])
    assert (before['index'][-1, 0], after['index'][-1, 0]) == (2, 1)
    assert not np.array_equal(before['sensordata'][-1], after['sensordata'][-1])


def _sensor_sources_build():
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact.sensor_contact_maxforce import kernel as _sensor_contact_maxforce
    from neuron_sim.sensors.contact.sensor_contact_mindist import kernel as _sensor_contact_mindist

    context = _conv.Context(1)
    mask = context.temp(1, 2)
    fields = [context.temp(2, width) for width in SENSOR_SOURCES_FIELDS.values()]
    near_valid, near = _sensor_contact_mindist.emit(context, mask, fields[0])
    strong, strong_valid = _sensor_contact_maxforce.emit(context, mask, fields[-1])
    outputs = []
    for valid, index in ((near_valid, near), (strong_valid, strong)):
        records = _contact_sensor_gather.emit(context, valid, index, *fields)
        outputs.extend(tile.slot for tile in (valid, index, *records))
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    assert context.peak <= _conv.CAPACITY

    def lower(tiles, stream):
        _sensor_contact_maxforce.execute_ops(tiles, stream, _sensor_contact_mindist.execute_ops)

    @nki.jit
    def kernel(mask, dist, pos, frame, wrench):
        tiles = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate((mask, dist, pos, frame, wrench)):
            nisa.dma_copy(dst=tiles[num], src=source)
        _contact_sensor_gather.execute_ops(tiles, ops, lower)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[slot])
            results.append(result)
        return tuple(results)

    specs = {f'{mode}_{name}': ((1, width), np.int32 if name == 'index' else np.float32)
             for mode in MODES for name, width in dict(valid=1, index=1, **SENSOR_SOURCES_FIELDS).items()}
    context.instructions['DMA'] += 1 + len(SENSOR_SOURCES_FIELDS) + len(specs)
    return kernel, specs, context


def _model():
    sensors = ''.join(f'<contact geom1="floor" geom2="bar" reduce="{mode}" '
                      'data="found force torque dist pos normal tangent"/>' for mode in MODES)
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco><option cone="elliptic"/><default><geom condim="6"/></default><worldbody>
        <geom name="floor" type="plane" size="2 2 .125"/>
        <body pos="0 0 .125"><freejoint/>
          <geom name="bar" type="capsule" fromto="-.5 0 0 .5 0 0" size=".25"/>
        </body></worldbody><sensor>{sensors}</sensor></mujoco>''')


def _sensor_sources_packet(phase, size, dtype):
    dist = np.array([-.25, -.125])
    wrench = np.array([[3., 1, -2, 80, -40, 20], [4., -6, 8, -1, 2, 3]])
    if phase == 'swap_force':
        wrench[:, :3] = wrench[::-1, :3].copy()
    elif phase == 'swap_dist':
        dist = dist[::-1]
    elif phase in ('tie', 'rounded'):
        gap = 2**-32 if phase == 'rounded' else 0
        dist[1] = dist[0] - gap
        wrench[0, :3] = [8 - gap, 4, -6]
    mask = np.ones((size, 1, 2), dtype)
    if phase in ('remove_first', 'empty'):
        mask[:, :, 0] = 0
    if phase in ('remove_second', 'empty'):
        mask[:, :, 1] = 0
    env = np.arange(size)
    order = (env + env // 128) % 2
    slots = np.stack((order, 1 - order), axis=1)
    pos = env[:, None, None] + np.array([[-.5, .25, .125], [.5, -.25, -.125]])
    frame = np.stack((np.eye(3), np.roll(np.eye(3), 1, axis=0))).reshape(2, 9)
    return dict(mask=mask, dist=dist[slots, None].astype(dtype), pos=pos.astype(dtype),
                frame=frame[slots].astype(dtype), wrench=wrench[slots].astype(dtype))


def _reference(model, packet):
    state = mujoco.MjData(model)
    mujoco.mj_forward(model, state)
    assert state.ncon == 2
    readings = []
    for env, mask in enumerate(packet['mask'][:, 0]):
        slots = np.flatnonzero(mask)
        state.ncon = len(slots)
        for num, slot in enumerate(slots):
            contact = state.contact[num]
            contact.dist = packet['dist'][env, slot, 0]
            contact.pos[:] = packet['pos'][env, slot]
            contact.frame[:] = packet['frame'][env, slot]
            start = contact.efc_address
            assert start >= 0 and contact.dim == 6
            state.efc_force[start:start + 6] = packet['wrench'][env, slot]
            force = np.empty(6)
            mujoco.mj_contactForce(model, state, num, force)
            np.testing.assert_array_equal(force, packet['wrench'][env, slot])
        mujoco.mj_sensorAcc(model, state)
        readings.append(state.sensordata.copy())
    return np.stack(readings).reshape(-1, 2, 17)


def _numpy_ref(packet):
    mask = packet['mask'].astype(bool)
    near_valid, near = mindist(mask, packet['dist'][..., 0])
    strong, strong_valid = select(mask, packet['wrench'])
    result = {}
    for mode, valid, index in zip(MODES, (near_valid, strong_valid), (near, strong), strict=True):
        records = gather(valid, index, *(packet[name] for name in SENSOR_SOURCES_FIELDS))
        result[mode + '_valid'] = valid[..., None]
        result[mode + '_index'] = index[..., None]
        result.update({f'{mode}_{name}': value for name, value in zip(SENSOR_SOURCES_FIELDS, records, strict=True)})
    return result


def _sensor_sources_check(packet, expected, result):
    mask = packet['mask'][:, 0].astype(bool)
    valid = mask.any(axis=1)
    rows = np.flatnonzero(valid)
    indices = []
    for column, mode in enumerate(MODES):
        reference = expected[:, column]
        np.testing.assert_array_equal(reference[:, 0], mask.sum(axis=1))
        np.testing.assert_array_equal(result[mode + '_valid'][:, 0, 0], valid)
        index = result[mode + '_index'][:, 0, 0]
        indices.append(index)
        np.testing.assert_array_equal(index[~valid], 0 if mode == 'mindist' else -1)
        chosen = index[rows]
        assert np.all((chosen >= 0) & (chosen < mask.shape[1])) and mask[rows, chosen].all()
        for name in SENSOR_SOURCES_FIELDS:
            actual = result[f'{mode}_{name}'][:, 0]
            np.testing.assert_array_equal(actual[~valid], 0)
            np.testing.assert_array_equal(actual[rows], packet[name][rows, chosen], err_msg=f'{mode} {name}')
        record = np.concatenate([result[f'{mode}_{name}'][:, 0] for name in ('wrench', 'dist', 'pos', 'frame')], 1)
        if packet['dist'].dtype == np.float64:
            np.testing.assert_array_equal(record[:, :16], reference[:, 1:])
        else:
            if mode == 'mindist':
                scores = packet['dist'][..., 0]
                best = reference[:, 7]
            else:
                scores = np.sum(packet['wrench'][..., :3].astype(np.float64) ** 2, axis=2)
                best = np.sum(reference[:, 1:4] ** 2, axis=1)
            legal = mask & (scores == best[:, None])
            assert legal[rows, chosen].all(), mode
            unique = legal.sum(axis=1) <= 1
            np.testing.assert_array_equal(record[unique, :16], reference[unique, 1:])
    return np.stack(indices, axis=1)


@pytest.fixture(scope='module')
def pipeline():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference.kernel_compare import mjref

        model = _model()
        rounded = mjref.round_model_f32(model)
    records = []
    kernel, specs, context = _sensor_sources_build()
    chip = Chip('sensor_sources', kernel, _sensor_sources_packet('base', 1, np.float32), specs, records)
    chip.report.update(task='sensor_sources', target='trn2', core=0, runtime='nrtpy', dtype='float32', P=128, G=1,
                       timing='blocking session.execute in seconds', fields=SENSOR_SOURCES_FIELDS,
                       sbuf_bytes_per_partition=context.peak, emitted=dict(context.instructions),
                       index_order=MODES, samples=[])
    yield model, rounded, chip
    if path := os.getenv('SENSOR_SOURCES_REPORT'):
        Path(path).write_text(json.dumps(chip.report, indent=2) + '\n')


@pytest.mark.parametrize('phase', PHASES)
def test_sources(pipeline, phase):
    model, rounded, chip = pipeline
    precise = _sensor_sources_packet(phase, 1, np.float64)
    numpy_ref = _sensor_sources_check(precise, _reference(model, precise), _numpy_ref(precise))
    inputs = _sensor_sources_packet(phase, 1, np.float32)
    expected = _reference(rounded, inputs)
    actual = chip.run(inputs, phase)
    indices = _sensor_sources_check(inputs, expected, actual)
    chip.report['samples'].append(dict(phase=phase, chip=indices[0].tolist(), reference64=numpy_ref[0].tolist(),
                                       valid=[int(actual[mode + '_valid'][0, 0, 0]) for mode in MODES]))
    if phase == 'base':
        assert indices[0, 0] != indices[0, 1]
        chip.report['base_records'] = {
            mode: {name: actual[f'{mode}_{name}'][0, 0].tolist() for name in SENSOR_SOURCES_FIELDS} for mode in MODES
        }
        for mode, other in (MODES, MODES[::-1]):
            reused = dict(actual)
            for name in ('index', *SENSOR_SOURCES_FIELDS):
                reused[f'{mode}_{name}'] = actual[f'{other}_{name}']
            with pytest.raises(AssertionError, match=mode):
                _sensor_sources_check(inputs, expected, reused)
    if phase in ('tie', 'rounded'):
        for column, mode in enumerate(MODES):
            other = 1 - indices[0, column]
            alternate = dict(actual)
            alternate[mode + '_index'] = np.full_like(actual[mode + '_index'], other)
            for name in SENSOR_SOURCES_FIELDS:
                alternate[f'{mode}_{name}'] = inputs[name][:, other:other + 1]
            _sensor_sources_check(inputs, expected, alternate)
            alternate[mode + '_frame'] = actual[mode + '_frame']
            with pytest.raises(AssertionError, match=f'{mode} frame'):
                _sensor_sources_check(inputs, expected, alternate)


@pytest.mark.parametrize('size', [128, 129])
def test_sequence(pipeline, size):
    _, model, chip = pipeline
    for phase in PHASES[:5]:
        packet = _sensor_sources_packet(phase, size, np.float32)
        indices = _sensor_sources_check(packet, _reference(model, packet), chip.run(packet, phase))
        if phase == 'base':
            baseline = indices
            assert np.all(baseline[:, 0] != baseline[:, 1])
        elif phase in ('swap_force', 'swap_dist'):
            changed = int(phase == 'swap_force')
            np.testing.assert_array_equal(indices[:, changed], 1 - baseline[:, changed])
            np.testing.assert_array_equal(indices[:, 1 - changed], baseline[:, 1 - changed])
        else:
            np.testing.assert_array_equal(indices[:, 0], indices[:, 1])
