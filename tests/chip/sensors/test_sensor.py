# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/sensor_test.py (MuJoCo 4.1.0).
# Changes: run MJX CONTACT cases on trn2.
"""Single-core contact sensor replay, with C references kept outside the device inputs.

Ordered contact records through a resident trn2 sensor interval.
Adjacent vector cutoffs on a single resident Trainium sensor buffer.
Overlapping contact sensors sharing one resident trn2 output buffer.
Per-channel cutoffs and physical state isolation on one resident joint.
Interleave resident sensor stages across three MJCF declaration orders.
Interleave two resident sensor buffers with equal widths but different stage maps.
Six separate Trainium sensor launches on a shared observation layout.
Two frames of scalar sensor writes on one resident Trainium state.
Set SENSOR_VELOCITY_REFERENCE_ENTRY_REPORT to export the live velocity-only Trainium run.
"""

import hashlib
import json
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mujoco
import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.sensors.core.sensor.static import SensorTable, table
from neuron_sim.sensors.contact.sensor_contact_gather import gather as gather64
from neuron_sim.contact.slots.sensor_contact_match.reference import match as match64
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from neuron_sim.types import SensorType
from tests.contact.core import test_contact_max_force_source_replay
from tests.contact.core import test_contact_force
from tests.contact.slots import test_sensor_contact_match
from neuron_sim.sensors.contact.contact_sensor_record_slots.reference import record_slots
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from tests.sensors.contact.test_contact_no_reduce_slots_replay import freeze
from neuron_sim.sensors.core.sensor import static as sensor
from neuron_sim.sensors.core.sensor import reference as numpy_ref
from neuron_sim.types import ObjType
from tests.support.chip_probe import ENGINES, Probe, resources
from tests.sensors.core import test_sensor as common
from tests.sensors.contact import test_sensor_contact as contact
from tests.support import segment_chip_measure as chip_measure
from tests.support import fixtures as testing
from tests.chip.runtime.test_launcher import _state

pytestmark = pytest.mark.chip

scene = test_sensor_contact_match.scene
frozen = test_contact_force.frozen
PHASES = ('base', 'reorder', 'swap', 'remove', 'empty', 'tie')


@pytest.fixture(scope='module')
def chip_records():
    report = {'target': 'trn2', 'core': 0, 'timing': 'blocking session.execute, seconds', 'runs': []}
    yield report['runs']
    if path := os.getenv('SENSOR_MAXFORCE_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2) + '\n')


class Chip:
    def __init__(self, name, function, inputs, outputs, chip_records):
        from neuron_sim.runtime import conv as _conv, device as _device
        self.runtime, self.session = _device._runtime()
        self.report = {'kernel': name, 'launches': []}
        chip_records.append(self.report)
        self.args = tuple(inputs)
        self.outputs = outputs
        shapes = tuple((128, 1, *array.shape[1:]) for array in inputs.values())
        dtypes = tuple(array.dtype for array in inputs.values())
        kernel = _conv.Kernel(name, self.args, tuple(outputs), 1, {}, 0, function, shapes, dtypes)
        start = perf_counter()
        self.model, self.reads, self.writes = _device._compile(kernel)
        self.report['compile_load_seconds'] = perf_counter() - start
        self.buffers = {}
        for key, field in self.writes.items():
            shape, dtype = outputs[field]
            array = np.full((128, 1, *shape), -99, dtype)
            assert array.nbytes == self.model.output_tensors_info[key].size
            self.buffers[key] = self.runtime.NrtpyTensor.from_numpy(array, field, core_id=0)

    def run(self, inputs, phase):
        size = len(inputs[self.args[0]])
        snapshot = {name: array.tobytes() for name, array in inputs.items()}
        chunks = {name: [] for name in self.outputs}
        for start in range(0, size, 128):
            used = min(128, size - start)
            rows = np.arange(start, start + 128) % size
            tiles = {key: np.ascontiguousarray(inputs[name][rows, None]) for key, name in self.reads.items()}
            tensors = {key: self.runtime.NrtpyTensor.from_numpy(tile, key, core_id=0) for key, tile in tiles.items()}
            sources = {key: tensor.tensor_ref for key, tensor in tensors.items()}
            targets = {key: tensor.tensor_ref for key, tensor in self.buffers.items()}
            before = perf_counter()
            self.session.execute(self.model.model_ref, sources, targets)
            elapsed = perf_counter() - before
            self.report['launches'].append(dict(phase=phase, nenv=size, start=start, used=used, seconds=elapsed))
            for key, tensor in tensors.items():
                assert tensor.numpy().tobytes() == tiles[key].tobytes(), key
            for key, name in self.writes.items():
                chunks[name].append(self.buffers[key].numpy()[:used, 0].copy())
        for name, array in inputs.items():
            assert array.tobytes() == snapshot[name], name
        return {name: np.concatenate(parts) for name, parts in chunks.items()}


def _fused(sensors):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.contact.slots import contact_sensor_gather as gather
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots.sensor_contact_match import kernel as match
    from neuron_sim.sensors.contact.sensor_contact_maxforce import kernel as maximum
    context = _conv.Context(1)
    geom, active = context.temp(4, 2, nl.int32), context.temp(4, 1)
    force, ids = context.temp(4, 6), context.temp(4, 1, nl.int32)
    mask = match.emit(context, sensors, geom, active)
    index, valid = maximum.emit(context, mask, force, ids)
    record, = gather.emit(context, valid, index, force)
    shapes, dtypes, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    outputs = tuple(tile.slot for tile in (mask, index, valid, record))
    assert context.peak <= _conv.CAPACITY

    def lower(slots, stream):
        maximum.execute_ops(slots, stream, match.execute_ops)

    @nki.jit
    def kernel(pairs, present, wrench, original):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((pairs, present, wrench, original)):
            nisa.dma_copy(dst=slots[num], src=field)
        gather.execute_ops(slots, ops, lower)
        result = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in outputs]
        for num, src in enumerate(outputs):
            nisa.dma_copy(dst=result[num], src=slots[src])
        return result[0], result[1], result[2], result[3]

    return kernel, context


def test_contact_match_chip(scene, tmp_path, chip_records):
    path = tmp_path / 'match.npz'
    expected = test_sensor_contact_match.freeze(path, scene, 129)
    with np.load(path, allow_pickle=False) as packet:
        sensors = SensorTable(**{field.name: packet[field.name] for field in fields(SensorTable)})
        order = packet['slot_order']
        geom = np.take_along_axis(packet['contact_geom'], order[..., None], axis=1)
        valid = np.take_along_axis(packet['valid'], order, axis=1)
    inputs = dict(geom=geom, active=valid[..., None].astype(np.float32))
    chip = Chip('contact_match', test_sensor_contact_match.caller(sensors, order.shape[1], 1), inputs,
                {'mask': (expected.shape[1:], np.float32)}, chip_records)
    np.testing.assert_array_equal(chip.run(inputs, 'high_ids')['mask'], expected)


@pytest.mark.parametrize('frozen', ['forward', 'reversed', 'invalid'], indirect=True)
def test_force_reading_chip(frozen, chip_records):
    with np.load(frozen / 'inputs.npz', allow_pickle=False) as packet:
        initial = packet['sensordata']
        inputs = dict(initial=initial[..., None], force=packet['force'][:, None],
                      axes=np.stack((packet['normal'], packet['tangent']), axis=1),
                      valid=packet['valid'][:, None, None].astype(np.float32),
                      reverse=packet['reversed_order'][:, None, None].astype(np.float32))
        width = initial.shape[1]
        kernel, context = test_contact_force._probe(1, width, int(packet['address']))
    chip = Chip('force_reading', kernel, inputs, {'record': ((width, 1), np.float32)}, chip_records)
    chip.report['sbuf_peak'] = context.peak
    test_contact_force.check(chip.run(inputs, frozen.name)['record'][..., 0], frozen)


def test_max_force_source_chip(tmp_path, chip_records):
    path = tmp_path / 'source.npz'
    reference = test_contact_max_force_source_replay.freeze(path, 129, np.float32)
    with np.load(path, allow_pickle=False) as packet:
        inputs = dict(mask=packet['matched'].astype(np.float32), force=packet['forcetorque'],
                      ids=packet['contact_id'][..., None])
    sensors, count = inputs['mask'].shape[1:]
    outputs = dict(slot=((sensors, 1), np.int32), valid=((sensors, 1), np.float32))
    result = Chip('max_force_source', test_contact_max_force_source_replay._caller(1, sensors, count, True), inputs,
                  outputs, chip_records).run(inputs, 'mixed')
    test_contact_max_force_source_replay.check(path, result['slot'][..., 0], result['valid'][..., 0], reference)
    reference = test_contact_max_force_source_replay.freeze(path, 129, np.float64)
    test_contact_max_force_source_replay.check(path, *test_contact_max_force_source_replay.replay(path, 'reference64'),
                                               reference)


def _model():
    from tests.support.mujoco_reference.kernel_compare import mjref

    bodies = ''.join(f'<body pos="{num} 0 .125"><joint type="slide" axis="0 0 1"/>'
                     f'<geom name="ball{num}" size=".25"/></body>' for num in range(4))
    pairs = ''.join(f'<pair geom1="{plane}" geom2="ball{num}" condim="6"/>'
                    for num, plane in enumerate(('ground', 'ground', 'ground', 'other')))
    source = mujoco.MjModel.from_xml_string(f'''
      <mujoco><option cone="elliptic"/><default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="ground" type="plane" size="4 4 .1"/>
      <geom name="other" type="plane" size="4 4 .1"/>{bodies}</worldbody><contact>{pairs}</contact>
      <sensor><contact geom1="ground" data="found force torque" reduce="maxforce"/>
      <contact geom1="other" data="found force torque" reduce="maxforce"/></sensor></mujoco>''')
    return mjref.round_model_f32(source)


def _contacts(mjm, model, sources, data):
    from tests.support.mujoco_reference.kernel_compare import metrics, mjref

    refs = [mjref.contacts(mjm, source) for source in sources]
    replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, ref)
              for source, ref in zip(sources, refs, strict=True)] if data.dtype == np.float32 else None
    match = metrics.match_contacts(mjm, refs, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), np.dtype(data.dtype).name, data.dtype,
                                   params=True, replay=replay)
    assert all(result.ok for result in match.results), [result.line() for result in match.results if not result.ok]
    assert match.count == sum(source.ncon for source in sources)


def _frame(source, model, phase, size):
    forces = np.array([[2, 1, -1, 1, 2, 3], [7, -2, 1, 64, -21, 17],
                       [4, 6, -8, -4, 5, 6], [90, 91, 92, 93, 94, 95]], np.float32)
    if phase in ('swap', 'remove'):
        forces[[0, 2], :3] = forces[[2, 0], :3]
    if phase == 'tie':
        forces[1, :3] = [8, -4, 6]
    states = []
    geom = np.tile(np.array([source.geom('ground').id, source.geom('ball0').id], np.int32), (size, 4, 1))
    ids = np.full((size, 4), -1, np.int32)
    wrench = np.full((size, 4, 6), 500, np.float32)
    for env in range(size):
        state = mujoco.MjData(source)
        if phase == 'remove':
            state.qpos[0] = 1
        elif phase == 'empty':
            state.qpos[:3] = 1
        mujoco.mj_forward(source, state)
        for index, con in enumerate(state.contact):
            ball = con.geom[1] - source.geom('ball0').id
            slot = (ball + env + env // 128 + PHASES.index(phase)) % 4
            geom[env, slot] = con.geom
            ids[env, slot] = index
            value = forces[ball] * np.float32(1 + env / 256)
            state.efc_force[con.efc_address:con.efc_address + 6] = value
            candidate = np.empty(6, np.float64)
            mujoco.mj_contactForce(source, state, index, candidate)
            np.testing.assert_array_equal(candidate, value)
            wrench[env, slot] = candidate
        mujoco.mj_sensorAcc(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, np.float32)
    _contacts(source, model, states, data)
    expected = np.stack([state.sensordata for state in states]).reshape(size, 2, 7)
    mask = (geom[:, None, :, 0] == source.sensor_objid[None, :, None]) & (ids[:, None] >= 0)
    np.testing.assert_array_equal(mask.sum(axis=2), expected[..., 0])
    inputs = dict(geom=geom, active=(ids >= 0)[..., None].astype(np.float32), force=wrench, ids=ids[..., None])
    return inputs, mask, expected


def _check(result, inputs, mask, expected):
    np.testing.assert_array_equal(result['mask'], mask)
    valid = mask.any(axis=2)
    slot = result['slot'][..., 0]
    np.testing.assert_array_equal(result['valid'][..., 0], valid)
    np.testing.assert_array_equal(slot[~valid], -1)
    np.testing.assert_array_equal(result['record'][~valid], 0)
    env, sensor_index = np.nonzero(valid)
    selected = slot[env, sensor_index]
    assert np.all((selected >= 0) & (selected < mask.shape[2]))
    force = inputs['force'].astype(np.float64)
    scores = np.sum(force[..., :3] ** 2, axis=-1)
    best = np.max(np.where(mask, scores[:, None], -np.inf), axis=-1)
    legal = mask & (scores[:, None] == best[..., None])
    assert legal[env, sensor_index, selected].all(), 'not a maximum-force source'
    actual = result['record']
    reference = expected[..., 1:].copy()
    if actual.dtype == np.float32:
        tied = legal.sum(axis=-1) > 1
        rows, columns = np.nonzero(tied)
        reference[tied] = force[rows, slot[rows, columns]]
    testing.assert_fields({'sensordata': actual}, {'sensordata': reference}, 'sensor_acc', dtype=actual.dtype)
    np.testing.assert_array_equal(actual[valid], force[env, selected])
    return legal


@pytest.fixture(scope='module')
def pipeline(chip_records):
    with pytest.MonkeyPatch.context():
        source = _model()
        model = loader.put_model(source)
        sensors = table(model, (SensorType.CONTACT,))
        inputs, _, _ = _frame(source, model, 'base', 1)
        kernel, context = _fused(sensors)
        outputs = dict(mask=((2, 4), np.float32), slot=((2, 1), np.int32), valid=((2, 1), np.float32),
                       record=((2, 6), np.float32))
        chip = Chip('match_maxforce_gather', kernel, inputs, outputs, chip_records)
        chip.report.update(sbuf_peak=context.peak, emitted=dict(context.instructions, DMA=8), examples=[])
        yield source, model, sensors, chip


@pytest.mark.parametrize('size', [128, 129])
def test_sequence(pipeline, size):
    source, model, sensors, chip = pipeline
    for phase in PHASES:
        inputs, mask, expected = _frame(source, model, phase, size)
        matched = match64(sensors, inputs['geom'], inputs['active'][..., 0].astype(bool))
        force = inputs['force'].astype(np.float64)
        slot, valid = select(matched, force, inputs['ids'][..., 0])
        record, = gather64(valid, slot, force)
        reference_result = dict(mask=matched, slot=slot[..., None], valid=valid[..., None], record=record)
        _check(reference_result, inputs, mask, expected)
        result = chip.run(inputs, phase)
        legal = _check(result, inputs, mask, expected)
        assert (legal[:, 0].sum(axis=1) == (2 if phase == 'tie' else 0 if phase == 'empty' else 1)).all()
        for env in (0, size - 1):
            candidates = np.flatnonzero(mask[env, 0])
            torque = np.linalg.norm(force[env, candidates, 3:], axis=1)
            winner = int(result['slot'][env, 0, 0])
            if phase == 'base' and env == 0:
                assert len({int(candidates[0]), int(candidates[torque.argmax()]), winner}) == 3
            chip.report['examples'].append(dict(phase=phase, nenv=size, env=env, slots=candidates.tolist(),
                                                torque_max=int(candidates[torque.argmax()]) if candidates.size else -1,
                                                legal=np.flatnonzero(legal[env, 0]).tolist(), selected=winner,
                                                contact_id=int(inputs['ids'][env, winner, 0]) if winner >= 0 else -1,
                                                record=result['record'][env, 0].tolist()))


@pytest.mark.parametrize('fault', ['torque_rank', 'mixed_record'])
def test_reject_fault(pipeline, fault):
    source, model, _, chip = pipeline
    phase = 'base' if fault == 'torque_rank' else 'tie'
    inputs, mask, expected = _frame(source, model, phase, 1)
    result = chip.run(inputs, fault)
    legal = _check(result, inputs, mask, expected)
    force = inputs['force'][0]
    if fault == 'torque_rank':
        wrong = np.argmax(np.where(mask[0, 0], np.sum(force ** 2, axis=1), -np.inf))
        assert not legal[0, 0, wrong]
        result['slot'][0, 0, 0] = wrong
        result['record'][0, 0] = force[wrong]
    else:
        current = result['slot'][0, 0, 0]
        other, = np.flatnonzero(legal[0, 0] & (np.arange(len(force)) != current))
        alternate = {key: value.copy() for key, value in result.items()}
        alternate['slot'][0, 0, 0] = other
        alternate['record'][0, 0] = force[other]
        _check(alternate, inputs, mask, expected)
        result['record'][0, 0, 3:] = force[other, 3:]
    with pytest.raises(AssertionError):
        _check(result, inputs, mask, expected)


READS = ('pairs', 'active', 'ids', 'base', 'records', 'tags', 'sensordata')
WRITES = ('matched', 'source', 'valid', 'selected_tags', 'sensordata')
WIDTH = 10


def _build(model, sensors, count, capacity):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
    from neuron_sim.sensors.contact.contact_sensor_record_slots import kernel as _contact_sensor_record_slots
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
    cx = _conv.Context(1)
    pairs = cx.temp(count, 2, nl.int32)
    active = cx.temp(count, 1)
    ids = cx.temp(count, 1, nl.int32)
    base = cx.temp(capacity, 1, nl.int32)
    records = cx.temp(count, WIDTH)
    tags = cx.temp(count, 2, nl.int32)
    data = cx.temp(model.nsensordata, 1)
    matched = _sensor_contact_match.emit(cx, sensors, pairs, active)
    source, valid = _contact_sensor_record_slots.emit(cx, ids, matched, capacity)
    local = cx.temp(capacity, 1, nl.int32)
    cx.issue('sub', local, source, base)
    selected, selected_tags = _contact_sensor_gather.emit(cx, valid, local, records, tags)
    start = int(sensors.sensor_adr[0])
    for slot in range(capacity):
        for component in range(WIDTH):
            dest = data.rows(start + slot * WIDTH + component, 1)
            cx.issue('copy', dest, selected.rows(slot, 1).cols(component))
    targets = tuple(tile.slot for tile in (matched, source, valid, selected_tags, data))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(pairs, active, ids, base, records, tags, sensordata):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((pairs, active, ids, base, records, tags, sensordata)):
            nisa.dma_copy(dst=tiles[index], src=field)
        _contact_sensor_gather.execute_ops(tiles, ops, _sensor_contact_match.execute_ops)
        outputs = []
        for target in targets:
            out = nl.ndarray(shapes[target], types[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[target])
            outputs.append(out)
        return tuple(outputs)

    cx.instructions['DMA'] += len(READS) + len(WRITES)
    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:len(READS)])
    assert cx.slot_bytes <= _conv.CAPACITY
    return _conv.Kernel('sensor_capacity', READS, WRITES, 1, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:len(READS)], dtypes)


@pytest.fixture(scope='module')
def replay(tmp_path_factory):
    path = tmp_path_factory.mktemp('sensor_capacity') / 'input.npz'
    freeze(path, 129)
    with np.load(path, allow_pickle=False) as packet:
        order = packet['slot_order']
        ids = np.take_along_axis(packet['record_id'], order, axis=1)
        mask = np.take_along_axis(packet['matched'], order, axis=1)
        capacity = int(packet['capacity'])
    model = loader.put_model(mujoco.MjModel.from_xml_string(f'''
      <mujoco><worldbody><geom name="first" size=".1"/><geom name="second" size=".2"/>
        <geom name="other" size=".3"/></worldbody><sensor>
        <user dim="3"/><contact geom1="first" geom2="second" num="{capacity}" data="force torque dist pos"/>
        <user dim="5"/></sensor></mujoco>'''))
    sensors = table(model, (SensorType.CONTACT,))
    assert model.sensor_dim.tolist() == [3, capacity * WIDTH, 5]
    return Probe(_build(model, sensors, ids.shape[1], capacity)), model, sensors, ids, mask, capacity


def _upload(state, name, array):
    from neuron_sim.runtime import device as _device
    state.fields[name] = (array.shape[1:], array.dtype)
    lanes = np.arange((state.nenv + 127) // 128 * 128)
    padded = array[np.where(lanes < state.nenv, lanes, 0)]
    state.tensors[name] = [_device._upload_batch(batch, name, None) for batch in np.split(padded, len(lanes) // 128)]


def _pattern(mask, case):
    if case == 'replay':
        return mask
    if case == 'holes':
        result = np.zeros_like(mask)
        result[:, [1, -2]] = True
        return result
    count = {'empty': 0, 'partial': 1, 'full': 2, 'overflow': 4}[case]
    rows = mask[mask.sum(axis=1) == count]
    return rows[np.arange(len(mask)) % len(rows)]


@pytest.mark.parametrize('nenv', [128, 129])
@pytest.mark.parametrize('case', ['replay', 'empty', 'holes', 'partial', 'full', 'overflow'])
def test_capacity(replay, nenv, case):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    probe, model, sensors, ids, mask, capacity = replay
    ids, mask = ids[:nenv], mask[:nenv]
    count = ids.shape[1]
    start, stop = map(int, model.sensor_adr[1:])
    state = _device.DeviceData(nenv, np.float32, {}, {}, {})
    sentinel = -1 - np.arange(nenv * model.nsensordata, dtype=np.float32).reshape(nenv, -1)
    _upload(state, 'sensordata', sentinel[:, None, :, None])
    _upload(state, 'ids', ids[:, None, :, None])
    base = np.arange(nenv, dtype=np.int32)[:, None] * count
    _upload(state, 'base', np.broadcast_to(base[:, None, :, None], (nenv, 1, capacity, 1)))
    for name, shape in zip(WRITES[:-1], probe.shapes[:-1], strict=True):
        dtype = np.float32 if name == 'matched' else np.int32
        _upload(state, name, np.full((nenv, *shape[1:]), 77, dtype))
    probe.view = _testing.resident_view(probe, state)
    warm = np.roll(_pattern(mask, 'overflow'), 1, axis=1)
    for step, wanted in enumerate((warm, _pattern(mask, case), np.zeros_like(mask))):
        active = wanted | (ids % 3 != 0)
        pairs = np.empty((*ids.shape, 2), np.int32)
        pairs[..., 0] = 0
        pairs[..., 1] = np.where(wanted | ~active, 1, 2)
        reverse = ids % 2 == 1
        pairs[reverse] = pairs[reverse, ::-1]
        records = np.arange(nenv * count * WIDTH, dtype=np.float32).reshape(nenv, count, WIDTH) + 1 + step * 20000
        tags = np.stack((base + np.arange(count, dtype=np.int32), -ids - 1), axis=-1)
        _upload(state, 'pairs', pairs[:, None])
        _upload(state, 'active', active[:, None, :, None].astype(np.float32))
        _upload(state, 'records', records[:, None])
        _upload(state, 'tags', tags[:, None])
        assert len(probe.launch()) == (nenv + 127) // 128
        actual = probe.view.read(*WRITES)
        matched = match(sensors, pairs, active)[:, 0]
        np.testing.assert_array_equal(matched, wanted, strict=True)
        source, valid = record_slots(ids, matched, capacity)
        selected, selected_tags = gather(valid, source - base, records, tags)
        np.testing.assert_array_equal(actual['matched'][:, 0, 0], matched.astype(np.float32), strict=True)
        np.testing.assert_array_equal(actual['source'][:, 0, :, 0], source, strict=True)
        np.testing.assert_array_equal(actual['valid'][:, 0, :, 0], valid.astype(np.int32), strict=True)
        np.testing.assert_array_equal(actual['selected_tags'][:, 0], selected_tags, strict=True)
        data = actual['sensordata'][:, 0, :, 0]
        np.testing.assert_array_equal(data[:, :start], sentinel[:, :start], strict=True)
        np.testing.assert_array_equal(data[:, stop:], sentinel[:, stop:], strict=True)
        np.testing.assert_array_equal(data[:, start:stop], selected.reshape(nenv, -1), strict=True)


STAGES = (
    ('sensor_pos_frame', 'framepos', .25, 1.),
    ('sensor_vel_frame', 'framelinvel', .5, 1.5),
    ('sensor_acc_frame', 'framelinacc', .75, 2.),
)


def _scene(reverse):
    pairs, raw = [], []
    for _, kind, tight, wide in STAGES:
        for label, limit in (('tight', tight), ('wide', wide), ('raw', 0)):
            channel = f'<{kind} name="{kind}_{label}" objtype="site" objname="probe" cutoff="{limit}"/>'
            (raw if not limit else pairs).append(channel)
    channels = pairs + raw
    if reverse:
        channels.reverse()
    return mj.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0"/>
      <worldbody><body><freejoint/><geom size=".1" mass="1"/><site name="probe"/></body></worldbody>
      <sensor><clock/>{''.join(channels)}<clock/></sensor>
    </mujoco>''')


def _sensor_cutoff_frame(mjm, row):
    state = mj.MjData(mjm)
    scale = (1 + row / 256) * (-1 if row % 2 else 1)
    if row == 2:
        scale = 0
    elif row == 3:
        scale = .25
    state.qpos[:3] = np.roll([-1., .125, 2.], row % 3) * scale
    state.qvel[:3] = np.roll([2., -3., .25], row % 3) * scale
    state.qfrc_applied[:3] = np.roll([-.375, 3., -4.], row % 3) * scale
    mj.mj_forward(mjm, state)
    return state


def _regions(mjm, reference):
    np.testing.assert_array_equal(mjm.sensor_adr[1:-1], np.arange(1, mjm.nsensordata - 1, 3))
    np.testing.assert_array_equal(mjm.sensor_dim[1:-1], 3)
    masks = {}
    for stage, (segment, kind, tight, wide) in enumerate(STAGES, 1):
        mask = np.zeros(mjm.nsensordata, dtype=bool)
        starts = []
        for label in ('tight', 'wide', 'raw'):
            site_sensor = mjm.sensor(f'{kind}_{label}')
            assert site_sensor.needstage[0] == stage
            start = int(site_sensor.adr[0])
            mask[start:start + 3] = True
            starts.append(start)
        assert abs(starts[0] - starts[1]) == 3 and mask.sum() == 9
        raw = reference[:, starts[2]:starts[2] + 3]
        assert raw[0].min() < -tight and raw[0].max() > tight and np.any(np.abs(raw[0]) < tight)
        for start, bound in zip(starts[:2], (tight, wide), strict=True):
            np.testing.assert_array_equal(reference[:, start:start + 3], np.clip(raw, -bound, bound))
        masks[segment] = mask
    return masks


def _compare(actual, reference, mask, segment):
    testing.assert_fields({'sensordata': actual[:, mask]}, {'sensordata': reference[:, mask]},
                          segment, dtype=np.float32)


def _run(nenv, reverse):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    mjm = _scene(reverse)
    states = [_sensor_cutoff_frame(mjm, row) for row in range(nenv)]
    reference = np.stack([state.sensordata for state in states])
    masks = _regions(mjm, reference)
    model = loader.put_model(mjm)
    initial = np.arange(reference.size, dtype=np.float32).reshape(reference.shape) + 4096
    data = loader.put_data(mjm, states, model, dtype=np.float32).replace(sensordata=initial.copy())
    view = _testing.resident_view(model, data)
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    _, session = _device._runtime()
    before = initial
    results = []
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        for segment, mask in masks.items():
            count = execute.call_count
            assert launcher.run_segment(model, view._data, segment, device='trn') is view._data
            launches = launcher.last_run()['launches']
            assert execute.call_count - count == len(batches)
            assert [event['nenv'] for event in launches] == batches
            assert all(event['executed'] == 'chip' and event['kernel'] == segment for event in launches)
            actual = view.read('sensordata')['sensordata'].copy()
            assert actual.shape == initial.shape and actual.dtype == np.float32
            np.testing.assert_array_equal(actual[:, ~mask].view(np.uint32), before[:, ~mask].view(np.uint32),
                                          err_msg=f'{segment} preserved')
            _compare(actual, reference, mask, segment)
            results.append(dict(segment=segment, batches=[event['nenv'] for event in launches],
                                written_slots=np.flatnonzero(mask).tolist(), preserved=int((~mask).sum()) * nenv,
                                max_abs_error=float(np.max(np.abs(actual[:, mask] - reference[:, mask]))),
                                first_row=actual[0, mask].tolist()))
            before = actual
    for segment, mask in masks.items():
        _compare(actual, reference, mask, segment)
    return dict(nenv=nenv, reverse=reverse, stages=results)


@pytest.fixture(scope='module')
def report():
    runs = []
    yield runs
    if path := os.getenv('SENSOR_CUTOFF_REPORT'):
        record = dict(target='trn2', device='trn', visible_cores=os.getenv('NEURON_RT_VISIBLE_CORES'),
                      reference=f'MuJoCo {mj.__version__} mj_forward', dtype='float32',
                      cutoffs={kind: [tight, wide, 0] for _, kind, tight, wide in STAGES}, runs=runs)
        Path(path).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_adjacent_vectors(nenv, reverse, report):
    report.append(_run(nenv, reverse))


def test_reject_neighbor_cutoff(monkeypatch):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    emit = _sensor.emit_cutoff

    def wrong_bound(context, layout, values):
        if layout.sensor_type[0] == int(mj.mjtSensor.mjSENS_FRAMELINVEL):
            limits = layout.component_cutoff.copy()
            limits[:3] = limits[3:6]
            layout = replace(layout, component_cutoff=limits)
        emit(context, layout, values)

    monkeypatch.setattr(_sensor, 'emit_cutoff', wrong_bound)
    with pytest.raises(AssertionError, match='sensordata: .* > '):
        _run(7, False)


SENSOR_OVERLAP_READS = ('pairs', 'active', 'frames', 'forces', 'ids', 'sensordata')
SENSOR_OVERLAP_WRITES = ('matched', 'source', 'valid', 'sensordata')
CAPACITY = 2
COUNT = 4


def _sensor_overlap_build(model, reuse):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.sensors.contact.contact_sensor_flip import kernel as _contact_sensor_flip
    from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
    from neuron_sim.sensors.contact.contact_sensor_netforce import kernel as _contact_sensor_netforce
    from neuron_sim.sensors.contact.contact_sensor_record_slots import kernel as _contact_sensor_record_slots
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
    sensors = table(loader.put_model(model), (SensorType.CONTACT,))
    assert sensors.sensor_dim.tolist() == [3] * 3 + [3 * CAPACITY] * 3
    cx = _conv.Context(1)
    pairs = cx.temp(COUNT, 2, nl.int32)
    active, frames, forces = (cx.temp(COUNT, width) for width in (1, 9, 6))
    ids = cx.temp(COUNT, 1, nl.int32)
    data = cx.temp(model.nsensordata, 1)
    matched = _sensor_contact_match.emit(cx, sensors, pairs, active)
    if reuse:
        for row in range(1, 6):
            cx.issue('copy', matched.rows(row, 1), matched.rows(0, 1))
    flip = _contact_sensor_flip.emit(cx, sensors, pairs, matched)
    net = _contact_sensor_netforce.emit(cx, matched.rows(0, 3), flip.rows(0, 3), frames, forces)
    sources, flags = (cx.temp(3, CAPACITY, nl.int32) for _ in range(2))
    local = cx.temp(COUNT, 3)
    negative = cx.binary('neg', forces.cols(2))
    for row in range(3):
        start = int(sensors.sensor_adr[row])
        for axis in range(3):
            cx.issue('copy', data.rows(start + axis, 1), net.rows(row, 1).cols(axis))
        source, valid = _contact_sensor_record_slots.emit(cx, ids, matched.rows(row + 3, 1), CAPACITY)
        cx.issue('copy', local, forces.cols(0, 3))
        for index in range(COUNT):
            reverse = flip.rows(row + 3, 1).cols(index)
            cx.issue('copy_if', local.rows(index, 1).cols(2), negative.rows(index, 1), reverse)
        selected, = _contact_sensor_gather.emit(cx, valid, source, local)
        start = int(sensors.sensor_adr[row + 3])
        for slot in range(CAPACITY):
            cx.issue('copy', sources.rows(row, 1).cols(slot), source.rows(slot, 1))
            cx.issue('copy', flags.rows(row, 1).cols(slot), valid.rows(slot, 1))
            for axis in range(3):
                cx.issue('copy', data.rows(start + 3 * slot + axis, 1), selected.rows(slot, 1).cols(axis))
        for tile in (source, valid, selected):
            cx.release(tile)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in (matched, sources, flags, data))

    @nki.jit
    def kernel(pairs, active, frames, forces, ids, sensordata):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((pairs, active, frames, forces, ids, sensordata)):
            nisa.dma_copy(dst=tiles[index], src=field)
        _contact_sensor_gather.execute_ops(tiles, ops, _sensor_contact_match.execute_ops)
        outputs = []
        for target in targets:
            result = nl.ndarray(shapes[target], types[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[target])
            outputs.append(result)
        return tuple(outputs)

    cx.instructions['DMA'] += len(SENSOR_OVERLAP_READS) + len(SENSOR_OVERLAP_WRITES)
    assert cx.slot_bytes <= _conv.CAPACITY
    dtypes = tuple(np.int32 if kind == nl.int32 else np.float32 for kind in types[:len(SENSOR_OVERLAP_READS)])
    return _conv.Kernel(f'sensor_overlap_{reuse}', SENSOR_OVERLAP_READS, SENSOR_OVERLAP_WRITES, 1, cx.instructions,
                        cx.peak, kernel, shapes[:len(SENSOR_OVERLAP_READS)], dtypes)


@pytest.fixture(scope='module')
def model():
    positions = ('-.19 0 0', '0 0 0', '.18 0 0', '.09 .16 .02')
    bodies = ''.join(f'<body pos="{pos}"><freejoint/><geom name="{name}" size=".1" mass=".01"/></body>'
                     for name, pos in zip('dabc', positions, strict=True))
    sensors = ''.join(f'<contact geom1="{name}" data="force" {mode}/><user dim="2"/>'
                      for mode in ('reduce="netforce"', f'num="{CAPACITY}"') for name in 'abc')
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic"/><worldbody>{bodies}</worldbody>
        <sensor><user dim="2"/>{sensors}</sensor></mujoco>''')


@pytest.fixture(scope='module')
def probe(model):
    return Probe(_sensor_overlap_build(model, False))


def _reference(model, nenv, case, step, dtype):
    state = mujoco.MjData(model)
    pairs = np.empty((nenv, COUNT, 2), np.int32)
    frames = np.empty((nenv, COUNT, 9), dtype)
    forces = np.zeros((nenv, COUNT, 6), dtype)
    active = np.ones((nenv, COUNT), bool)
    expected = np.empty((nenv, model.nsensordata))
    for lane in range(nenv):
        state.qpos[:] = model.qpos0.astype(dtype)
        state.qvel[0] = dtype((lane + 1) / 2048)
        mujoco.mj_forward(model, state)
        assert state.ncon == COUNT and np.all(state.contact.dim == 3)
        addresses = state.contact.efc_address.copy()
        assert np.all(addresses >= 0) and np.all(np.diff(addresses) >= 3)
        order = np.arange(COUNT)
        if case == 'reverse' or (case == 'mixed' and lane % 2):
            order = order[::-1]
        pairs[lane] = state.contact.geom[order]
        frames[lane] = state.contact.frame[order]
        for index, original in enumerate(order):
            wrench = np.empty(6)
            mujoco.mj_contactForce(model, state, original, wrench)
            forces[lane, index] = wrench
        unique, shared, extra, other = np.argsort(order)
        assert [set(pair) for pair in pairs[lane, [unique, shared, extra, other]]] == [
            {model.geom(name).id for name in names} for names in ('da', 'ab', 'ac', 'bc')]
        if case == 'sparse' or (case == 'mixed' and lane % 3 == 0):
            active[lane, [extra, other]] = False
        if step >= 1:
            active[lane, unique] = False
        if step >= 2:
            forces[lane, shared, 0] += dtype(.5)
        if step == 3:
            active[lane] = False
        kept = np.flatnonzero(active[lane])
        state.ncon = len(kept)
        state.contact.geom[:] = pairs[lane, kept]
        state.contact.frame[:] = frames[lane, kept]
        for slot, record in enumerate(kept):
            address = addresses[slot]
            state.efc_force[address:address + 3] = forces[lane, record, :3]
        mujoco.mj_sensorAcc(model, state)
        expected[lane] = state.sensordata
    return pairs, active, frames, forces, expected


def _selection(model, pairs, active):
    objects = np.array([model.geom(name).id for name in 'abc'])
    matched = (pairs[:, None] == objects[None, :, None, None]).any(axis=-1) & active[:, None]
    ordered = np.sort(np.where(matched, np.arange(COUNT), COUNT), axis=-1)[..., :CAPACITY]
    return matched, np.where(ordered == COUNT, -1, ordered).astype(np.int32)


def _slices(model):
    return [slice(int(start), int(start + width)) for start, width in
            zip(model.sensor_adr[1::2], model.sensor_dim[1::2], strict=True)]


def _closed_form(model, pairs, active, frames, forces):
    matched, source = _selection(model, pairs, active)
    world = np.einsum('...ij,...i->...j', frames.reshape(*active.shape, 3, 3), forces[..., :3])
    values = []
    records = []
    for row, name in enumerate('abc'):
        reverse = pairs[..., 1] == model.geom(name).id
        signed = np.where(reverse[..., None], -world, world)
        values.append(np.where(matched[:, row, :, None], signed, 0).sum(axis=1))
        local = forces[..., :3].copy()
        local[..., 2][reverse] *= -1
        indices = source[:, row, :, None]
        selected = np.take_along_axis(local, indices, axis=1)
        records.append(np.where(indices >= 0, selected, 0).reshape(len(pairs), -1))
    return np.concatenate(values + records, axis=1)


def _sensor_overlap_run(probe, model, nenv, case):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    state = _device.DeviceData(nenv, np.float32, {}, {}, {})
    sentinel = -1 - np.arange(nenv * model.nsensordata, dtype=np.float32).reshape(nenv, -1)
    _upload(state, 'sensordata', sentinel[:, None, :, None])
    _upload(state, 'ids', np.broadcast_to(np.arange(COUNT, dtype=np.int32)[None, None, :, None], (nenv, 1, COUNT, 1)))
    for name, shape in zip(SENSOR_OVERLAP_WRITES[:-1], probe.shapes[:-1], strict=True):
        _upload(state, name, np.full((nenv, *shape[1:]), 77, np.float32 if name == 'matched' else np.int32))
    probe.view = _testing.resident_view(probe, state)
    for step in range(4):
        pairs, active, frames, forces, expected = _reference(model, nenv, case, step, np.float32)
        if step == 0:
            _upload(state, 'pairs', pairs[:, None])
            _upload(state, 'frames', frames[:, None])
        if step != 2:
            _upload(state, 'active', active[:, None, :, None].astype(np.float32))
        if step in (0, 2):
            _upload(state, 'forces', forces[:, None])
        assert len(probe.launch()) == (nenv + 127) // 128
        actual = probe.view.read(*SENSOR_OVERLAP_WRITES)
        yield actual, expected, sentinel, _selection(model, pairs, active), _closed_form(
            model, pairs, active, frames, forces)


def _check_output(actual, expected, region):
    testing.assert_fields({'sensordata': actual[:, region]}, {'sensordata': expected[:, region]},
                          'sensor_acc', dtype=np.float32)


@pytest.mark.parametrize('nenv', [1, 128, 129])
@pytest.mark.parametrize('case', ['full', 'reverse', 'sparse', 'mixed'])
def test_overlap(probe, model, nenv, case):
    from tests.support import kernel_contract_checks as _testing
    regions = _slices(model)
    guard = np.ones(model.nsensordata, bool)
    for region in regions:
        guard[region] = False
    previous = old_source = None
    for step, (actual, expected, sentinel, selection, closed) in enumerate(_sensor_overlap_run(probe, model, nenv,
                                                                                               case)):
        *inputs, reference = _reference(model, nenv, case, step, np.float64)
        testing.assert_fields({'sensordata': _closed_form(model, *inputs)},
                              {'sensordata': reference[:, ~guard]}, 'sensor_acc')
        matched, source = selection
        np.testing.assert_array_equal(actual['matched'][:, 0], np.tile(matched, (1, 2, 1)).astype('f'), strict=True)
        np.testing.assert_array_equal(actual['source'][:, 0], source, strict=True)
        np.testing.assert_array_equal(actual['valid'][:, 0], (source >= 0).astype(np.int32), strict=True)
        data = actual['sensordata'][:, 0, :, 0]
        _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': data[:, ~guard]}, {'sensordata': closed})
        np.testing.assert_array_equal(data[:, guard], sentinel[:, guard], strict=True)
        for index, region in enumerate(regions):
            _check_output(data, expected, region)
            if index >= 3:
                np.testing.assert_array_equal(data[:, region], expected[:, region])
            empty = ~matched[:, index % 3].any(axis=1)
            np.testing.assert_array_equal(data[empty, region], 0)
            if step in (1, 2):
                changed = (data[:, region] != previous[:, region]).any(axis=1)
                should_change = index % 3 < step
                if step == 1 and index == 3:
                    should_change = (old_source[:, 0] != source[:, 0]).any(axis=1)
                np.testing.assert_array_equal(changed, should_change)
        previous, old_source = data.copy(), source


def test_reject_first_mask(model):
    faulty = Probe(_sensor_overlap_build(model, True))
    actual, expected, _, (matched, source), _ = next(_sensor_overlap_run(faulty, model, 129, 'full'))
    data = actual['sensordata'][:, 0, :, 0]
    for index, region in enumerate(_slices(model)):
        if index % 3 == 0:
            _check_output(data, expected, region)
        else:
            with pytest.raises(AssertionError, match='sensordata'):
                _check_output(data, expected, region)
    assert np.all((actual['matched'][:, 0, 1:3] != matched[:, 1:]).any(axis=-1))
    assert np.all((actual['source'][:, 0, 1:] != source[:, 1:]).any(axis=-1))


SENSOR_STAGE_CUTOFF_STAGES = (
    ('sensor_pos_scalar', 'jointpos', 'qpos', (.25, 1., 0.)),
    ('sensor_vel_scalar', 'jointvel', 'qvel', (.5, 2., 0.)),
    ('sensor_acc_scalar', 'jointactuatorfrc', 'qfrc_actuator', (.75, 3., 0.)),
)
SOURCES = ('qpos', 'qvel', 'qfrc_actuator', 'actuator_force', 'ctrl')


def _sensor_stage_cutoff_scene(reverse):
    order = (2, 1, 0) if reverse else (0, 1, 2)
    channels = ''.join(f'<{kind} joint="arm" cutoff="{limits[index]}"/>'
                       for index in order for _, kind, _, limits in SENSOR_STAGE_CUTOFF_STAGES)
    return mj.MjModel.from_xml_string(f'''
        <mujoco><worldbody><body><joint name="arm"/><geom size=".1"/></body></worldbody>
          <actuator><motor joint="arm" gear="-2"/></actuator>
          <sensor>{channels}</sensor>
        </mujoco>''')


def _sensor_stage_cutoff_frame(mjm, row):
    state = mj.MjData(mjm)
    signals = (4., -4., .125, -.125, 0., .5, -1., 1.)
    scale = 1 + (row // len(signals)) / 32
    state.qpos[0] = scale * signals[row % len(signals)]
    state.qvel[0] = -2 * scale * signals[(3 * row) % len(signals)]
    state.ctrl[0] = -1.5 * scale * signals[(5 * row) % len(signals)]
    mj.mj_forward(mjm, state)
    return state


def _replay(nenv, reverse):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    mjm = _sensor_stage_cutoff_scene(reverse)
    states = [_sensor_stage_cutoff_frame(mjm, row) for row in range(nenv)]
    reference = np.stack([state.sensordata for state in states])
    original = {name: np.stack([getattr(state, name) for state in states]).astype(np.float32) for name in SOURCES}
    model = loader.put_model(mjm)
    previous = np.arange(reference.size, dtype=np.float32).reshape(reference.shape) + 4096
    data = loader.put_data(mjm, states, model, dtype=np.float32).replace(sensordata=previous.copy())
    view = _testing.resident_view(model, data)
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    results = []
    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        for stage, (segment, kind, source, limits) in enumerate(SENSOR_STAGE_CUTOFF_STAGES, 1):
            ids = np.flatnonzero(mjm.sensor_needstage == stage)
            slots = mjm.sensor_adr[ids]
            np.testing.assert_array_equal(slots, np.arange(stage - 1, 9, 3))
            np.testing.assert_array_equal(mjm.sensor_cutoff[ids], limits[::-1] if reverse else limits)
            raw = original[source][:, 0]
            if nenv >= 8:
                assert raw.min() < -limits[1] and raw.max() > limits[1]
                assert np.any(raw == 0) and np.any((abs(raw) > 0) & (abs(raw) < limits[0]))
                assert np.any((abs(raw) > limits[0]) & (abs(raw) < limits[1]))
            count = execute.call_count
            assert launcher.run_segment(model, view._data, segment, device='trn') is view._data
            events = launcher.last_run()['launches']
            assert execute.call_count - count == len(batches)
            launched = [event['nenv'] for event in events]
            assert launched == batches
            assert all(event['kernel'] == segment and event['executed'] == 'chip' for event in events)
            snapshot = view.read('sensordata', *SOURCES)
            for name, values in original.items():
                np.testing.assert_array_equal(snapshot[name].view(np.uint32), values.view(np.uint32),
                                              err_msg=f'{segment} changed {name}')
            actual = snapshot['sensordata']
            preserved = np.ones(mjm.nsensordata, dtype=bool)
            preserved[slots] = False
            np.testing.assert_array_equal(actual[:, preserved].view(np.uint32), previous[:, preserved].view(np.uint32),
                                          err_msg=f'{segment} preserved')
            testing.assert_fields({'sensordata': actual[:, slots]}, {'sensordata': reference[:, slots]},
                                  segment, dtype=np.float32)
            results.append(dict(segment=segment, sensor=kind, slots=slots.tolist(), batches=launched,
                                source=source, source_range=[float(raw.min()), float(raw.max())],
                                cutoffs=mjm.sensor_cutoff[ids].tolist(), first_row=actual[0, slots].tolist(),
                                max_abs_error=float(np.max(abs(actual[:, slots] - reference[:, slots]))),
                                preserved=int(preserved.sum()) * nenv, unchanged_sources=len(original) * nenv))
            previous = actual
    return dict(nenv=nenv, reverse=reverse, stages=results)


@pytest.fixture(scope='module')
def sensor_stage_cutoff_report():
    runs = []
    yield runs
    if path := os.getenv('SENSOR_STAGE_CUTOFF_REPORT'):
        record = dict(device='trn', target='trn2', visible_cores=os.getenv('NEURON_RT_VISIBLE_CORES'),
                      reference=f'MuJoCo {mj.__version__} mj_forward', dtype='float32', sources=SOURCES, runs=runs)
        Path(path).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('nenv', [1, 8, 131])
def test_stage_cutoffs(nenv, reverse, sensor_stage_cutoff_report):
    sensor_stage_cutoff_report.append(_replay(nenv, reverse))


def test_reject_mixed_limits(monkeypatch):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    cutoff = _sensor.emit_cutoff

    def mixed(context, layout, values):
        if layout.sensor_type[0] == int(mj.mjtSensor.mjSENS_JOINTVEL):
            limits = layout.component_cutoff.copy()
            limits[0] = limits[1]
            layout = replace(layout, component_cutoff=limits)
        cutoff(context, layout, values)

    monkeypatch.setattr(_sensor, 'emit_cutoff', mixed)
    with pytest.raises(AssertionError, match='sensordata: .* > '):
        _replay(8, False)


def test_reject_neighbor_write(monkeypatch):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    put = _sensor.emit_put

    def overwrite(context, layout, values):
        put(context, layout, values)
        if layout.sensor_type[0] == int(mj.mjtSensor.mjSENS_JOINTVEL):
            put(context, replace(layout, address=layout.address - 1), values)

    monkeypatch.setattr(_sensor, 'emit_put', overwrite)
    with pytest.raises(AssertionError, match='sensor_vel_scalar preserved'):
        _replay(8, False)


def test_reject_source_write(monkeypatch):
    run = launcher.run_segment

    def contaminate(model, data, segment, device):
        result = run(model, data, segment, device=device)
        if segment == 'sensor_pos_scalar':
            data.tensors['qvel'][0] = data.tensors['qpos'][0]
        return result

    monkeypatch.setattr(launcher, 'run_segment', contaminate)
    with pytest.raises(AssertionError, match='sensor_pos_scalar changed qvel'):
        _replay(8, False)


SEGMENTS = ('sensor_pos_scalar', 'sensor_vel_frame', 'sensor_acc_frame')
ORDERS = (
    ('pa', 'va', 'ab', 'pb', 'vb', 'aa'),
    ('aa', 'pb', 'vb', 'ab', 'pa', 'va'),
    ('vb', 'aa', 'pa', 'va', 'ab', 'pb'),
)


def _sensor_address_permutation_scene(order):
    bodies = []
    channels = {}
    for label in ('a', 'b'):
        bodies.append(f'''<body>
          <joint name="rail_{label}" type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          <geom size=".1" mass="1" contype="0" conaffinity="0"/><site name="{label}"/>
        </body>''')
        channels['p' + label] = f'<jointpos name="p{label}" joint="rail_{label}"/>'
        for prefix, kind in (('v', 'framelinvel'), ('a', 'framelinacc')):
            name = prefix + label
            channels[name] = f'<{kind} name="{name}" objtype="site" objname="{label}"/>'
    assert sorted(order) == sorted(channels)
    return mj.MjModel.from_xml_string(f'''<mujoco><option gravity="0 0 0"/>
      <worldbody>{''.join(bodies)}</worldbody>
      <sensor>{''.join(channels[name] for name in order)}</sensor></mujoco>''')


def _addresses(mjm):
    mapping = {}
    cursor = 0
    for index in range(mjm.nsensor):
        name = mjm.sensor(index).name
        stage = int(mjm.sensor_needstage[index])
        start, width = int(mjm.sensor_adr[index]), int(mjm.sensor_dim[index])
        assert stage == 'pva'.index(name[0]) + 1
        assert start == cursor and width == (1 if stage == 1 else 3)
        cursor += width
        mapping[name] = list(range(start, cursor))
    assert cursor == mjm.nsensordata
    return mapping


def _sensor_address_permutation_state(mjm, row, variant):
    state = mj.MjData(mjm)
    scale = (1 + row / 256 + variant / 8) * (-1 if (row + variant) % 2 else 1)
    state.qpos[:] = np.array([1, 2, 3, -4, 5, 6]) * scale
    state.qvel[:] = np.array([-7, 8, 9, 10, -11, 12]) * scale
    state.qfrc_applied[:] = np.array([13, -14, 15, -16, 17, -18]) * scale
    mj.mj_forward(mjm, state)
    return state


@dataclass
class Resident:
    model: object
    view: object
    addresses: dict
    reference: np.ndarray
    snapshots: list

    def columns(self, stage):
        return self.addresses['pva'[stage] + 'a'] + self.addresses['pva'[stage] + 'b']


def _prepare(order, nenv, variant):
    from tests.support import kernel_contract_checks as _testing
    mjm = _sensor_address_permutation_scene(order)
    states = [_sensor_address_permutation_state(mjm, row, variant) for row in range(nenv)]
    reference = np.stack([state.sensordata for state in states])
    model = loader.put_model(mjm)
    sentinel = np.arange(reference.size, dtype=np.float32).reshape(reference.shape) + 4096
    data = loader.put_data(mjm, states, model, dtype=np.float32).replace(sensordata=sentinel.copy())
    view = _testing.resident_view(model, data)
    return Resident(model, view, _addresses(mjm), reference, [sentinel])


def _sensor_address_permutation_compare(actual, reference, segment):
    testing.assert_fields({'sensordata': actual}, {'sensordata': reference}, segment, dtype=np.float32)


def _step(run, stage, execute):
    segment = SEGMENTS[stage]
    columns = run.columns(stage)
    before = run.view.read('sensordata')['sensordata'].copy()
    np.testing.assert_array_equal(before.view(np.uint32), run.snapshots[-1].view(np.uint32))
    count = execute.call_count
    data = run.view._data
    assert launcher.run_segment(run.model, data, segment, device='trn') is data
    events = launcher.last_run()['launches']
    batches = [event['nenv'] for event in events]
    assert batches == [min(128, len(before) - start) for start in range(0, len(before), 128)]
    assert execute.call_count - count == len(events)
    assert all(event['executed'] == 'chip' and event['kernel'] == segment for event in events)
    after = run.view.read('sensordata')['sensordata'].copy()
    run.snapshots.append(after)
    assert after.shape == run.reference.shape and after.dtype == np.float32
    keep = np.ones(after.shape[1], dtype=bool)
    keep[columns] = False
    np.testing.assert_array_equal(after[:, keep].view(np.uint32), before[:, keep].view(np.uint32),
                                  err_msg=f'{segment} preserved')
    _sensor_address_permutation_compare(after[:, columns], run.reference[:, columns], segment)
    return dict(segment=segment, batches=batches, written=columns, preserved=int(keep.sum()) * len(before),
                max_abs_error=float(np.abs(after[:, columns] - run.reference[:, columns]).max()),
                before=before[0].tolist(), after=after[0].tolist())


@pytest.fixture(scope='module')
def sensor_address_permutation_report():
    runs = []
    yield runs
    if path := os.getenv('SENSOR_ADDRESS_PERMUTATION_REPORT'):
        record = dict(target='trn2', device='trn', visible_cores=os.getenv('NEURON_RT_VISIBLE_CORES'),
                      reference=f'MuJoCo {mj.__version__} mj_forward', dtype='float32',
                      snapshot='first environment', execution='stage then order', runs=runs)
        Path(path).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


@pytest.mark.parametrize('nenv,variant', [(1, 0), (7, 1), (128, 0), (131, 1)])
def test_address_permutation(nenv, variant, sensor_address_permutation_report):
    from neuron_sim.runtime import device as _device
    runs = [_prepare(order, nenv, variant) for order in ORDERS]
    records = [dict(order=order, addresses=run.addresses, stages=[]) for order, run in zip(ORDERS, runs, strict=True)]
    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        for stage in range(len(SEGMENTS)):
            for run, record in zip(runs, records, strict=True):
                record['stages'].append(_step(run, stage, execute))
    for stage, segment in enumerate(SEGMENTS):
        canonical = runs[0].snapshots[-1][:, runs[0].columns(stage)]
        for run in runs:
            columns = run.columns(stage)
            final = run.snapshots[-1][:, columns]
            _sensor_address_permutation_compare(final, run.reference[:, columns], segment)
            _sensor_address_permutation_compare(final, canonical, segment)
    sensor_address_permutation_report.append(dict(nenv=nenv, variant=variant, models=records))


@pytest.mark.parametrize('fault', ['stale', 'ordinal'])
def test_reject_wrong_address(fault, monkeypatch):
    from neuron_sim.runtime import device as _device
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    old = _addresses(_sensor_address_permutation_scene(ORDERS[0]))
    run = _prepare(ORDERS[1], 7, 1)
    emit = _sensor.emit_put

    def misdirect(context, layout, values):
        names = [ORDERS[1][index] for index in layout.sensor_id]
        wrong = [old[name][0] for name in names] if fault == 'stale' else layout.sensor_id
        emit(context, replace(layout, address=np.asarray(wrong, dtype=layout.address.dtype)), values)

    monkeypatch.setattr(_sensor, 'emit_put', misdirect)
    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        with pytest.raises(AssertionError, match='sensor_pos_scalar preserved'):
            _step(run, 0, execute)
        assert execute.call_count == 1


POS, VEL, ACC = ('sensor_pos_scalar', 'sensor_vel_scalar', 'sensor_acc_scalar')
KINDS = mujoco.mjtSensor
ARM = '<jointpos joint="arm" cutoff="0.5"/>'
RAIL = '<jointpos joint="rail"/>'
RAW = '<jointpos joint="arm"/>'
DRIVE = '<actuatorfrc actuator="drive" cutoff="2"/>'
SLIDE = '<actuatorfrc actuator="slide"/>'
JOINT = '<jointactuatorfrc joint="arm"/>'
GUARD = '<accelerometer site="imu"/>'
SPEED = '<jointvel joint="arm" cutoff="1"/>'
LAYOUTS = {
    'sparse': (ARM, GUARD, DRIVE, RAIL, JOINT, GUARD, RAW, SLIDE),
    'full': (DRIVE, ARM, SPEED, GUARD, RAIL, '<jointvel joint="rail"/>', JOINT, SLIDE,
             '<jointvel joint="arm"/>', RAW),
}
ORDER = (('sparse', POS), ('full', POS), ('full', VEL), ('sparse', ACC), ('full', ACC))


def make_model(name):
    return mujoco.MjModel.from_xml_string(f'''
        <mujoco><worldbody><body>
          <joint type="slide" name="rail" axis="1 0 0"/><joint name="arm"/>
          <geom size=".1"/><site name="imu"/>
        </body></worldbody><actuator>
          <motor name="drive" joint="arm"/><motor name="slide" joint="rail"/>
        </actuator><sensor>{''.join(LAYOUTS[name])}</sensor></mujoco>''')


def sources(nenv, name, frame):
    rows = np.arange(nenv, dtype=np.float32)
    offset = rows + 16 + 256 * (name == 'full') + 512 * frame
    signal = ((rows + (name == 'full')) % 9 - 4) / 4
    if frame:
        signal = np.where(signal >= 0, signal - 1.25, signal + 1.25)
    return dict(qpos=np.column_stack((offset, signal)), qvel=np.column_stack((-offset, 2 * signal)),
                actuator_force=np.column_stack((4 * signal, offset + 512)),
                qfrc_actuator=np.column_stack((offset + 1, -3 * offset)))


def check_buffer(mjm, fields, segment, expected, actual, label):
    stage, channels = {
        POS: (mujoco.mjtStage.mjSTAGE_POS, {int(KINDS.mjSENS_JOINTPOS): ('qpos', mjm.jnt_qposadr)}),
        VEL: (mujoco.mjtStage.mjSTAGE_VEL, {int(KINDS.mjSENS_JOINTVEL): ('qvel', mjm.jnt_dofadr)}),
        ACC: (mujoco.mjtStage.mjSTAGE_ACC, {
            int(KINDS.mjSENS_ACTUATORFRC): ('actuator_force', mjm.actuator_outadr),
            int(KINDS.mjSENS_JOINTACTFRC): ('qfrc_actuator', mjm.jnt_dofadr),
        }),
    }[segment]
    written = np.zeros(mjm.nsensordata, dtype=bool)
    for index, kind in enumerate(mjm.sensor_type):
        if kind not in channels:
            continue
        assert mjm.sensor_needstage[index] == int(stage) and mjm.sensor_dim[index] == 1
        field, addresses = channels[kind]
        values = fields[field][:, addresses[mjm.sensor_objid[index]]]
        limit = np.float32(mjm.sensor_cutoff[index])
        address = mjm.sensor_adr[index]
        written[address] = True
        expected[:, address] = np.clip(values, -limit, limit) if limit else values
    assert written.sum() == 3
    assert actual.dtype == np.float32 and actual.shape == expected.shape
    for region, mask in [('preserved', ~written), ('written', written)]:
        np.testing.assert_array_equal(actual[:, mask].view(np.uint32), expected[:, mask].view(np.uint32),
                                      err_msg=f'{label} {segment} {region}')


def sparse_stages_replay(nenv):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    states = {}
    for name in LAYOUTS:
        mjm = make_model(name)
        assert mjm.nsensordata == 12
        velocity = mjm.sensor_needstage == int(mujoco.mjtStage.mjSTAGE_VEL)
        assert np.count_nonzero(velocity) == (0 if name == 'sparse' else 3)
        model = loader.put_model(mjm)
        expected = np.arange(nenv * mjm.nsensordata, dtype=np.float32).reshape(nenv, -1)
        expected += 4096 if name == 'sparse' else 8192
        data = loader.make_data(model, nenv, np.float32).replace(sensordata=expected.copy())
        states[name] = mjm, model, _testing.resident_view(model, data), expected

    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        for frame in range(2):
            fields = {name: sources(nenv, name, frame) for name in states}
            for name, (_, _, view, _) in states.items():
                for field, values in fields[name].items():
                    _device.write(view._data, field, np.arange(nenv), values, view._recorder)
            for name, segment in ORDER:
                mjm, model, view, expected = states[name]
                before = execute.call_count
                assert launcher.run_segment(model, view._data, segment, device='trn') is view._data
                launches = launcher.last_run()['launches']
                assert execute.call_count - before == len(batches)
                assert [event['nenv'] for event in launches] == batches
                assert all(event['executed'] == 'chip' and event['kernel'] == segment for event in launches)
                actual = view.read('sensordata')['sensordata']
                check_buffer(mjm, fields[name], segment, expected, actual, f'{name} frame={frame}')
                idle = 'full' if name == 'sparse' else 'sparse'
                _, _, idle_view, idle_expected = states[idle]
                idle_actual = idle_view.read('sensordata')['sensordata']
                np.testing.assert_array_equal(idle_actual.view(np.uint32), idle_expected.view(np.uint32),
                                              err_msg=f'{idle} changed during {name} {segment} frame={frame}')


@pytest.mark.parametrize('nenv', [1, 7, 128, 131])
def test_sparse_stages(nenv):
    sparse_stages_replay(nenv)


@pytest.mark.parametrize('fault', ['clear', 'foreign_offsets'])
def test_reject_sparse_fault(monkeypatch, fault):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    full = make_model('full')
    other = full.sensor_adr[full.sensor_type == int(KINDS.mjSENS_ACTUATORFRC)]
    emit_put = _sensor.emit_put

    def corrupt(context, layout, values):
        if layout.sensor_type[0] == int(KINDS.mjSENS_ACTUATORFRC) and not np.array_equal(layout.address, other):
            if fault == 'clear':
                target = context.fields['sensordata']
                context.issue('fill', target, target, 0.)
            else:
                layout = replace(layout, address=other)
        emit_put(context, layout, values)

    monkeypatch.setattr(_sensor, 'emit_put', corrupt)
    with pytest.raises(AssertionError, match='sparse frame=0 sensor_acc_scalar preserved'):
        sparse_stages_replay(131)


SENSOR_INTERLEAVE_STAGES = ('position', 'velocity', 'acceleration')
FAMILIES = ('scalar', 'frame')
CHANNELS = {
    'accel': ('accelerometer', 'site', 3, 3),
    'angle': ('jointpos', 'joint', 1, 1),
    'speed': ('jointvel', 'joint', 2, 1),
    'load': ('actuatorfrc', 'actuator', 3, 1),
    'rotation': ('framequat', 'site', 1, 4),
    'point': ('framepos', 'site', 1, 3),
    'motion': ('velocimeter', 'site', 2, 3),
}
SENSOR_INTERLEAVE_ORDER = ('accel_a', 'angle_b', 'speed_a', 'load_b', 'rotation_a', 'point_b', 'motion_b',
                           'accel_b', 'speed_b', 'angle_a', 'motion_a', 'load_a', 'point_a', 'rotation_b')
SENSOR_INTERLEAVE_ORDERS = (SENSOR_INTERLEAVE_ORDER, SENSOR_INTERLEAVE_ORDER[::-1])


def _sensor_interleave_scene(order):
    sensors = []
    for name in order:
        channel, obj = name.split('_')
        tag, kind, _, _ = CHANNELS[channel]
        target = f'objtype="site" objname="{obj}"' if tag.startswith('frame') else f'{kind}="{obj}"'
        sensors.append(f'<{tag} name="{name}" {target}/>')
    return mj.MjModel.from_xml_string(f'''
      <mujoco><option gravity="0 0 -1"/><worldbody>
        <body pos=".5 0 0"><joint name="a" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          <site name="a" pos=".25 -.5 .125" euler="20 10 0"/></body>
        <body pos="-.5 0 .25"><joint name="b" axis="0 1 0"/>
          <inertial pos="0 0 0" mass="2" diaginertia="2 2 2"/>
          <site name="b" pos="-.25 .125 .5" euler="0 -15 25"/></body>
      </worldbody><actuator><motor name="a" joint="a"/><motor name="b" joint="b" gear="-2"/></actuator>
      <sensor>{''.join(sensors)}</sensor></mujoco>''')


def _layout(mjm, model, order):
    for field in ('sensor_adr', 'sensor_dim', 'sensor_type', 'sensor_objtype', 'sensor_objid', 'sensor_needstage'):
        np.testing.assert_array_equal(getattr(model, field), getattr(mjm, field))
    slots = {}
    start = 0
    for index, name in enumerate(order):
        channel, obj = name.split('_')
        tag, kind, stage, width = CHANNELS[channel]
        assert mjm.sensor(name).id == index
        assert mjm.sensor_type[index] == getattr(mj.mjtSensor, 'mjSENS_' + tag.upper())
        assert mjm.sensor_objtype[index] == getattr(mj.mjtObj, 'mjOBJ_' + kind.upper())
        assert mjm.sensor_objid[index] == getattr(mjm, kind)(obj).id
        assert mjm.sensor_needstage[index] == stage
        assert (mjm.sensor_adr[index], mjm.sensor_dim[index]) == (start, width)
        slots[name] = list(range(start, start + width))
        start += width
    assert start == mjm.nsensordata == model.nsensordata
    return slots


def _sensor_interleave_state(mjm, row):
    state = mj.MjData(mjm)
    scale = (-1)**row * (row + 1) / 128
    state.qpos[:] = .25 + scale, -.5 + scale / 4
    state.qvel[:] = -.75 * scale, .5 + scale / 2
    state.ctrl[:] = .375 - scale, -.25 - scale / 2
    mj.mj_forward(mjm, state)
    mj.mj_rnePostConstraint(mjm, state)
    return state


def _bits(actual, expected, label):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32), err_msg=label)


def _launch(model, resident, segment, nenv):
    from neuron_sim.runtime import conv as _conv, device as _device
    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        assert launcher.run_segment(model, resident, segment, device='trn') is resident
    events = launcher.last_run()['launches']
    allocations = _device.last_allocations()
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    assert execute.call_count == len(batches)
    assert [event['nenv'] for event in events] == batches
    for event, allocation in zip(events, allocations, strict=True):
        assert event['kernel'] == allocation['kernel'] == segment and event['executed'] == 'chip'
        assert event['nenv'] == allocation['nenv']
        assert 0 < allocation['sbuf_allocated'] == allocations[0]['sbuf_allocated'] <= _conv.CAPACITY
        assert 0 < event['sbuf_peak'] == events[0]['sbuf_peak'] <= _conv.CAPACITY
        assert event['instructions'] == events[0]['instructions'] and sum(event['instructions'].values()) > 0
    return dict(segment=segment, batches=batches, instructions=events[0]['instructions'],
                sbuf_peak=events[0]['sbuf_peak'], sbuf_allocated=allocations[0]['sbuf_allocated'])


def _sensor_interleave_run(order, nenv):
    from neuron_sim.runtime import device as _device
    rules = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    mjm = _sensor_interleave_scene(order)
    model = loader.put_model(mjm)
    slots = _layout(mjm, model, order)
    steps = [step for step in plan.build_plan(model).steps if step.group == 'sensors']
    assert [(step.stage, step.name) for step in steps] == [
        (stage, f'sensor_{stage[:3]}_{family}') for stage in SENSOR_INTERLEAVE_STAGES for family in FAMILIES]
    states = [_sensor_interleave_state(mjm, row) for row in range(nenv)]
    before = 4096 + np.arange(nenv * mjm.nsensordata, dtype=np.float32).reshape(nenv, -1)
    for state, sentinel in zip(states, before, strict=True):
        state.sensordata[:] = sentinel
    data = loader.put_data(mjm, states, model, dtype=np.float32).replace(sensordata=before.copy())
    resident = _device.upload(model, data)
    log = []
    snapshots = {}
    for stage, compute in enumerate((mj.mj_sensorPos, mj.mj_sensorVel, mj.mj_sensorAcc), 1):
        for state in states:
            compute(mjm, state)
        reference = np.stack([state.sensordata for state in states])
        for family in FAMILIES:
            segment = steps[len(log)].name
            names = [name for index, name in enumerate(order) if mjm.sensor_needstage[index] == stage
                     and (mjm.sensor_dim[index] == 1) == (family == 'scalar')]
            written = [col for name in names for col in slots[name]]
            keep = np.ones(mjm.nsensordata, dtype=bool)
            keep[written] = False
            _bits(_device.read_field(resident, 'sensordata'), before, segment + ' input')
            reference_data = launcher.run_segment(model, data.replace(sensordata=before.copy()), segment,
                                                  device='reference')
            record = _launch(model, resident, segment, nenv)
            after = _device.read_field(resident, 'sensordata').copy()
            assert after.shape == before.shape and after.dtype == np.float32
            _bits(after[:, keep], before[:, keep], segment + ' preserved')
            assert np.all(after[:, written] != before[:, written]), segment + ' missing write'
            actual = after[:, written]
            for source, expected in [('reference', reference_data.sensordata), ('C', reference)]:
                want = expected[:, written]
                testing.assert_fields({'sensordata': actual}, {'sensordata': want}, segment, dtype=np.float32)
                rule = testing._comparison_entry(rules, segment, '*', 'sensordata', want)
                error = abs(actual - want.astype(np.float64))
                record['max_abs_' + source] = float(error.max())
                record['max_ratio_' + source] = float((error / (abs(want.astype(float)) + rule['floor'])).max()
                                                     / rule['float32'])
            record.update(written=written, preserved=int(keep.sum()) * nenv, last_row=actual[-1].tolist())
            log.append(record)
            snapshots[segment] = {name: after[:, slots[name]] for name in names}
            before = after
    return snapshots, dict(nenv=nenv, slots=slots, launches=log)


@pytest.fixture(scope='module')
def sensor_interleave_report():
    runs = []
    yield runs
    if path := os.getenv('SENSOR_INTERLEAVE_REPORT'):
        result = dict(target='trn2', visible_cores=os.getenv('NEURON_RT_VISIBLE_CORES'),
                      scope='separate sensor segments, shared DeviceData, not a full step',
                      reference=f'MuJoCo {mj.__version__} staged sensors and same-input float32 reference', runs=runs)
        Path(path).write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


@pytest.fixture(scope='module', params=[1, 7, 131])
def pair(request, sensor_interleave_report):
    results = [_sensor_interleave_run(order, request.param) for order in SENSOR_INTERLEAVE_ORDERS]
    sensor_interleave_report.extend(record for _, record in results)
    return results


@pytest.mark.parametrize('stage', SENSOR_INTERLEAVE_STAGES)
def test_redeclared_stage(pair, stage):
    (first, original), (second, reordered) = pair
    for family in FAMILIES:
        segment = f'sensor_{stage[:3]}_{family}'
        assert first[segment].keys() == second[segment].keys()
        for name, values in first[segment].items():
            assert original['slots'][name] != reordered['slots'][name]
            _bits(second[segment][name], values, name)


def test_object_and_batch_identity(pair):
    for snapshots, _ in pair:
        values = {name: value for group in snapshots.values() for name, value in group.items()}
        assert set(values) == set(SENSOR_INTERLEAVE_ORDER)
        for channel in CHANNELS:
            left, right = values[channel + '_a'], values[channel + '_b']
            assert not np.array_equal(left, right)
            for reading in (left, right):
                assert len(np.unique(reading, axis=0)) == len(reading)


@pytest.mark.parametrize('fault,reason', [('overwrite', 'sensor_vel_scalar preserved'),
                                         ('ordinal', 'sensor_pos_scalar preserved'), ('swap', 'sensordata:')])
def test_reject_bad_scatter(monkeypatch, fault, reason):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    mjm = _sensor_interleave_scene(SENSOR_INTERLEAVE_ORDER)
    slots = _layout(mjm, loader.put_model(mjm), SENSOR_INTERLEAVE_ORDER)
    quat, point = slots['rotation_a'], slots['point_b']
    swap = {col: col + len(point) for col in quat} | {col: col - len(quat) for col in point}
    emit = _sensor.emit_put

    def corrupt(context, layout, values):
        address = layout.address.copy()
        if fault == 'overwrite' and slots['speed_a'][0] in address:
            emit(context, layout, values)
            address[address == slots['speed_a'][0]] = slots['angle_b'][0]
        elif fault == 'ordinal' and slots['angle_b'][0] in address:
            address[:] = layout.sensor_id
        elif fault == 'swap':
            address[:] = [swap.get(col, col) for col in address]
        emit(context, replace(layout, address=address), values)

    monkeypatch.setattr(_sensor, 'emit_put', corrupt)
    with pytest.raises(AssertionError, match=reason):
        _sensor_interleave_run(SENSOR_INTERLEAVE_ORDER, 7)


SENSOR_SCALAR_PHASE_BUFFER_SEGMENTS = ('sensor_pos_scalar', 'sensor_vel_scalar', 'sensor_acc_scalar')
SENSORS = (
    '<jointpos joint="arm" cutoff="0.5"/>',
    '<jointvel joint="arm"/>',
    '<actuatorfrc actuator="drive" cutoff="2"/>',
    '<jointpos joint="rail"/>',
    '<accelerometer site="imu"/>',
    '<jointvel joint="rail"/>',
    '<jointactuatorfrc joint="arm"/>',
    '<jointpos joint="arm"/>',
    '<jointvel joint="arm" cutoff="1"/>',
    '<actuatorfrc actuator="drive"/>',
)
TYPES = mujoco.mjtSensor
SENSOR_SCALAR_PHASE_BUFFER_SOURCES = {
    int(TYPES.mjSENS_JOINTPOS): 'qpos',
    int(TYPES.mjSENS_JOINTVEL): 'qvel',
    int(TYPES.mjSENS_JOINTACTFRC): 'qfrc_actuator',
    int(TYPES.mjSENS_ACTUATORFRC): 'actuator_force',
}


def sensor_scalar_phase_buffer_make_model(reverse):
    sensors = ''.join(SENSORS[::-1] if reverse else SENSORS)
    return mujoco.MjModel.from_xml_string(f'''
        <mujoco><worldbody><body>
          <joint name="rail" type="slide"/><joint name="arm"/>
          <geom size=".1"/><site name="imu"/>
        </body></worldbody>
        <actuator><motor joint="arm" name="drive"/></actuator>
        <sensor>{sensors}</sensor></mujoco>''')


def inputs(nenv, frame):
    rows = np.arange(nenv, dtype=np.float32)
    signal = (1 - 2 * frame) * (1 + rows / 256 + frame / 8)
    signal[1::4] *= -1
    signal[2::4] = frame / 4
    signal[3::4] = 0.5 - frame
    offset = rows + 16 + frame * 512
    return dict(qpos=np.column_stack((offset, signal)), qvel=np.column_stack((-offset, -2 * signal)),
                actuator_force=(4 * signal)[:, None], qfrc_actuator=np.column_stack((offset + 1, -3 * offset)))


def check_phase(mjm, fields, stage, expected, actual):
    written = np.zeros(mjm.nsensordata, dtype=bool)
    for index, kind in enumerate(mjm.sensor_type):
        if kind not in SENSOR_SCALAR_PHASE_BUFFER_SOURCES or mjm.sensor_needstage[index] != stage:
            continue
        assert mjm.sensor_dim[index] == 1
        address = mjm.sensor_adr[index]
        written[address] = True
        source = SENSOR_SCALAR_PHASE_BUFFER_SOURCES[kind]
        obj = mjm.sensor_objid[index]
        if source == 'qpos':
            column = mjm.jnt_qposadr[obj]
        elif source == 'actuator_force':
            column = mjm.actuator_outadr[obj]
        else:
            column = mjm.jnt_dofadr[obj]
        values = fields[source][:, column]
        limit = np.float32(mjm.sensor_cutoff[index])
        expected[:, address] = np.clip(values, -limit, limit) if limit else values
    assert written.sum() == 3 and np.all(np.diff(np.flatnonzero(written)) > 1)
    assert actual.dtype == np.float32 and actual.shape == expected.shape
    for mask, region in ((written, 'written'), (~written, 'preserved')):
        np.testing.assert_array_equal(actual[:, mask].view(np.uint32), expected[:, mask].view(np.uint32),
                                      err_msg=f'{SENSOR_SCALAR_PHASE_BUFFER_SEGMENTS[stage - 1]} {region}')


def sensor_scalar_phase_buffer_replay(nenv, reverse):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    mjm = sensor_scalar_phase_buffer_make_model(reverse)
    model = loader.put_model(mjm)
    expected = np.arange(nenv * mjm.nsensordata, dtype=np.float32).reshape(nenv, -1) + 4096
    fields = inputs(nenv, 0)
    data = loader.make_data(model, nenv, np.float32).replace(sensordata=expected.copy(), **fields)
    view = _testing.resident_view(model, data)
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        for frame in range(2):
            if frame:
                fields = inputs(nenv, frame)
                for name, values in fields.items():
                    _device.write(view._data, name, np.arange(nenv), values, view._recorder)
            for stage, segment in enumerate(SENSOR_SCALAR_PHASE_BUFFER_SEGMENTS, 1):
                before = execute.call_count
                assert launcher.run_segment(model, view._data, segment, device='trn') is view._data
                launches = launcher.last_run()['launches']
                assert execute.call_count - before == len(batches)
                assert [event['nenv'] for event in launches] == batches
                assert all(event['kernel'] == segment and event['executed'] == 'chip' for event in launches)
                check_phase(mjm, fields, stage, expected, view.read('sensordata')['sensordata'])


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('nenv', [1, 7, 128, 131])
def test_phase_buffer(nenv, reverse):
    sensor_scalar_phase_buffer_replay(nenv, reverse)


@pytest.mark.parametrize('fault,region', [('clear', 'preserved'), ('shift', 'written')])
def test_reject_fault_sensor_scalar_phase_buffer(monkeypatch, fault, region):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    emit_put = _sensor.emit_put

    def faulty_put(context, layout, values):
        if layout.sensor_type[0] == int(TYPES.mjSENS_JOINTVEL):
            if fault == 'clear':
                target = context.fields['sensordata']
                context.issue('fill', target, target, 0.)
            else:
                layout = replace(layout, address=layout.address + 1)
        emit_put(context, layout, values)

    monkeypatch.setattr(_sensor, 'emit_put', faulty_put)
    with pytest.raises(AssertionError, match=f'sensor_vel_scalar {region}'):
        sensor_scalar_phase_buffer_replay(131, False)


sensor_scene = common.scene
contact_xml = contact.inline
SENSOR_SEGMENTS = tuple(f'sensor_{stage}_{family}' for stage in ('pos', 'vel', 'acc')
                        for family in ('scalar', 'frame'))
KERNELS = (*SENSOR_SEGMENTS, '_sensor', 'sensor_contact')


def mixed(folder):
    path = Path(folder) / 'mixed.xml'
    path.write_text(contact._xml(contact.WORLD, contact.SENSORS))
    return str(path)


def workload(segment, size, folder):
    from tests.support import kernel_contract_checks as _testing
    name = mixed(folder) if segment == 'sensor_contact' else 'sensor'
    with patch.dict(_testing.STAGES, {segment: ('mj_forward', 'mj_subtreeVel', 'mj_rnePostConstraint')}):
        model, data = _testing.fixture(segment, name, size, 108)
    data = data.replace(sensordata=np.random.default_rng(41).standard_normal(data.sensordata.shape, dtype='f'))
    kernel = _testing._module(segment).build(model)
    if segment == '_sensor':
        layout = sensor.table(model, set(model.sensor_type))
        expected = numpy_ref.put(data, layout, numpy_ref.apply_cutoff(layout, data.sensordata[:, layout.address]))
    else:
        expected = launcher.run_segment(model, data, segment, device='reference')
    return model, data, kernel, expected.sensordata


def mixed_moments(model, data):
    wide = data.replace(dtype=np.float64, **{
        field.name: value.astype(np.float64) for field in fields(data)
        if isinstance(value := getattr(data, field.name), np.ndarray) and value.dtype == np.float32
    })
    layout = sensor.table(model, contact.BINDING.sensor_types)
    geom, specs, _, _ = contact.numpy_ref.groups(model, layout)
    net, = (group for group in specs if group.reduction == 3)
    assert net.site < 0
    columns = layout.address[net.destination[np.isin(net.source, [4, 5, 6])]]
    assert columns.size == 3
    candidate = np.maximum(data.contact_cand, 0)
    regular, reverse = net.regular[candidate], net.reverse[candidate]
    matched = (data.contact_cand >= 0) & (regular | reverse)
    swapped = data.contact_geom[..., 0] != geom[candidate, 0]
    sign = np.where(np.where(swapped, reverse, regular), 1., -1.)
    local = contact.numpy_ref.contact_force(model, wide) * (matched * sign)[..., None]
    weight = np.linalg.norm(local[..., :3], axis=-1, keepdims=True)
    center = (weight * wide.contact_pos).sum(1) / np.maximum(weight.sum(1), 1e-15)
    force = np.einsum('...ij,...i->...j', wide.contact_frame, local[..., :3])
    torque = np.einsum('...ij,...i->...j', wide.contact_frame, local[..., 3:])
    terms = torque + np.cross(wide.contact_pos - center[:, None], force)
    return columns, terms.sum(1), abs(terms).sum(1)


def check_mixed(model, data, actual, reference):
    from tests.support import kernel_contract_checks as _testing
    columns, truth, magnitude = mixed_moments(model, data)
    other = np.ones(actual.shape[1], bool)
    other[columns] = False
    _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual[:, other]},
                                  {'sensordata': reference[:, other]})
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    entry = testing._comparison_entry(table, 'sensor_acc', '*', 'sensordata', truth)
    original = reference[:, columns].astype(np.float64)
    used = abs(actual[:, columns] - original) > entry['kernel'] * (abs(original) + entry['floor'])
    bound = entry['kernel'] * (abs(truth) + entry['floor']) + 2 * np.finfo(np.float32).eps * magnitude
    ratio = abs(actual[:, columns] - truth) / bound
    indices = [(int(row), int(columns[axis])) for row, axis in np.argwhere(used)]
    assert ratio.max() <= 1, f'net torque error/bound: {ratio.max()}'
    assert len(indices) <= 5, indices
    return dict(extended=len(indices), indices=indices, max_ratio=float(ratio.max()))


def compare(segment, actual, reference, model, data):
    assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
    assert np.isfinite(actual).all()
    if segment == '_sensor':
        np.testing.assert_array_equal(actual, reference)
    elif segment == 'sensor_contact':
        assert np.any(reference[:, 1] > 0)
        return check_mixed(model, data, actual, reference)
    else:
        chip = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['chip']
        assert chip['signed_by']
        entry = chip[segment]['sensor']['sensordata']
        target = reference.astype(np.float64)
        error = abs(actual - target) / (abs(target) + entry['floor'])
        assert error.max() <= entry['float32'], f'{segment} sensordata: {error.max()} > {entry["float32"]}'


def run(segment, size, folder, baseline=None):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    model, data, kernel, expected = workload(segment, size, folder)
    view = _testing.resident_view(model, data)
    batches = size // 128
    stats = dict(build_sbuf_bytes_per_partition=kernel.sbuf_estimate, live_peak=kernel.live_peak,
                 emitted=kernel.instructions, inputs=dict(zip(kernel.input_names, kernel.shapes, strict=True)))
    compile_neff = _device._compile_neff

    def observe(program, directory):
        started = perf_counter()
        compiled = compile_neff(program, directory)
        stats.update(compile_s=perf_counter() - started, **resources(Path(directory)))
        assert stats['sbuf_bytes_per_partition'] == program.sbuf_allocated
        return compiled

    def step():
        assert launcher.run_segment(model, view._data, segment, device='trn') is view._data
        info = launcher.last_run()
        assert info['uploads'] == 0
        events = info['launches']
        assert len(events) == batches and all(event['executed'] == 'chip' for event in events)
        return [event['seconds'] * 1e6 for event in events]

    with patch.object(_device, '_compile_neff', observe):
        step()
    first = view.read('sensordata')['sensordata']
    moments = compare(segment, first, expected, model, data)
    if moments is not None:
        stats['net_torque'] = moments
    view = _testing.resident_view(model, data)
    step()
    second = view.read('sensordata')['sensordata']
    np.testing.assert_array_equal(first.view('u4'), second.view('u4'))
    check_resources(stats)
    if baseline is not None:
        steps = [step() for _ in range(1000 // batches)]
        times = [duration for row in steps for duration in row]
        launch = median(times)
        stats.update(launches=len(times), launches_per_step=batches, median_launch_us=launch,
                     fixed_us=baseline, fixed_fraction=baseline / launch,
                     us_per_env_step=median(map(sum, steps)) / size,
                     max_abs=float(abs(first - expected).max()))
    return stats


def check_resources(stats):
    from neuron_sim.runtime import conv as _conv
    assert 0 < stats['sbuf_bytes_per_partition'] <= stats['build_sbuf_bytes_per_partition'] <= _conv.CAPACITY
    counts = stats['instructions']
    assert set(counts) == set(ENGINES.values()) and all(type(value) is int and value >= 0 for value in counts.values())
    assert counts['DMA'] > 0 and sum(counts.values()) > counts['DMA']
    assert stats['neff_bytes'] > 0 and np.isfinite(stats['compile_s']) and stats['compile_s'] > 0


def test_reject_shifted_center(monkeypatch, tmp_path):
    from neuron_sim.sensors.contact.sensor_contact import kernel
    original = kernel._net
    operation = kernel._op

    def shifted(cx, mask, sign, wrench, found, output):
        def shift_x(context, op, dest, source, right=None):
            if op == 'repeat_slot' and source.ref() == output.rows(8, 1).ref():
                context.issue('offset', source, source, 1e-5)
            return operation(context, op, dest, source, right)

        with patch.object(kernel, '_op', shift_x):
            original(cx, mask, sign, wrench, found, output)

    monkeypatch.setattr(kernel, '_net', shifted)
    with pytest.raises(AssertionError, match='net torque error/bound'):
        run('sensor_contact', 128, tmp_path)


def test_reject_missing_write(monkeypatch, tmp_path):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    monkeypatch.setattr(_sensor, 'emit_put', lambda context, layout, values: None)
    with pytest.raises(AssertionError, match='sensor_vel_scalar sensordata'):
        run('sensor_vel_scalar', 128, tmp_path)


class SensorProbe(Probe):
    def __init__(self, kernel):
        outputs = tuple(f'out_{index}' for index in range(len(kernel.writes)))
        super().__init__(replace(kernel, writes=outputs))

    def bind(self, *inputs):
        from neuron_sim.runtime import device as _device
        from tests.support import kernel_contract_checks as _testing
        if inputs:
            return super().bind(*inputs)
        state = _device.DeviceData(128, np.float32, {}, {}, {})
        for name, shape in zip(self.kernel.writes, self.shapes, strict=True):
            state.fields[name] = (shape[1:], np.dtype('f'))
            state.tensors[name] = [None]
        self.view = _testing.resident_view(self, state)


@pytest.mark.parametrize('case', common.CASES)
@pytest.mark.parametrize('group', (1, 2))
def test_inline(sensor_scene, case, group):
    kernel, inputs, expected = common.case_inputs(*sensor_scene, group, case)
    probe = SensorProbe(kernel)
    for count in ((1, 7) if group == 1 else (129,)):
        first = probe.run(*common.pack(kernel, inputs, count, 112))
        second = probe.run(*common.pack(kernel, inputs, count, 312))
        common.compare(first, expected, count, case)
        for left, right in zip(first, second, strict=True):
            valid = left.reshape(128 * group, -1)[:count]
            assert np.isfinite(valid).all()
            np.testing.assert_array_equal(valid.view('u4'), right.reshape(128 * group, -1)[:count].view('u4'))


@pytest.mark.parametrize('kind', [ObjType.UNKNOWN, ObjType.BODY, ObjType.XBODY, ObjType.SITE,
                                  ObjType.CAMERA, ObjType.GEOM])
def test_frame_selection(sensor_scene, kind):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    model, data = sensor_scene
    index = -1 if kind == ObjType.UNKNOWN else 0 if kind == ObjType.CAMERA else 1
    kernel = _sensor.build(model, operation='frame', objtype=kind, objid=index)
    expected = [part.reshape(data.nenv, -1) for part in numpy_ref.frame(model, data, kind, index)]
    inputs = [getattr(data, name) for name in kernel.reads]
    common.compare(SensorProbe(kernel).run(*common.pack(kernel, inputs, 7, 12)), expected, 7, 'frame')


@pytest.mark.parametrize('operation', ['object_velocity', 'object_acceleration'])
def test_welded_motion(sensor_scene, operation):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    model, data = sensor_scene
    rng = np.random.default_rng(77)
    data = data.replace(cvel=rng.normal(size=data.cvel.shape).astype('f'),
                        cacc=rng.normal(size=data.cacc.shape).astype('f'))
    kernel = _sensor.build(model, operation=operation, objtype=ObjType.XBODY, objid=0)
    inputs = [getattr(data, name) for name in kernel.reads]
    expected = [getattr(numpy_ref, operation)(model, data, ObjType.XBODY, 0)]
    common.compare(SensorProbe(kernel).run(*common.pack(kernel, inputs, 7, 76)), expected, 7, operation)


def test_positive_cutoff():
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    source = mujoco.MjModel.from_xml_string('<mujoco><sensor><user dim="3" datatype="positive" cutoff=".5"/>'
                                            '</sensor></mujoco>')
    model = loader.put_model(source)
    kernel = _sensor.build(model, operation='cutoff', types=(SensorType.USER,))
    values = np.tile(np.array([-1., .25, 1.], 'f'), (128, 1))
    actual, = SensorProbe(kernel).run(values.reshape(kernel.shapes[0]))
    layout = sensor.table(model, (SensorType.USER,))
    np.testing.assert_array_equal(actual.reshape(128, 3), numpy_ref.apply_cutoff(layout, values))


@pytest.mark.parametrize('name', ['sensor/sensor.xml', 'sensor/model.xml', 'pendula', 'humanoid'])
def test_writeback(name):
    from tests.support import kernel_contract_checks as _testing
    source = testing.model(name)
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, testing.states(source, 7, 981), model, np.float32)
    data = data.replace(sensordata=np.random.default_rng(99).normal(size=data.sensordata.shape).astype('f'))
    layout = sensor.table(model, set(model.sensor_type))
    expected = numpy_ref.put(data, layout, numpy_ref.apply_cutoff(layout, data.sensordata[:, layout.address]))
    state = launcher.run_segment(model, data, '_sensor', device='trn')
    assert launcher.last_run()['executed'] == 'chip'
    actual = _testing.resident_view(model, state).read('sensordata')['sensordata']
    np.testing.assert_array_equal(actual, expected.sensordata)


@pytest.mark.parametrize(('nenv', 'group'), [(1, 1), (7, 4), (129, 1)])
def test_contact(contact_xml, monkeypatch, nenv, group):
    from tests.support import kernel_contract_checks as _testing
    check = _testing.assert_kernel_fields

    def check_contact(segment, model, got, want):
        assert segment == 'sensor_contact' and np.any(want['sensordata'][:, 1] > 0)
        check('sensor_acc', model, got, want)

    monkeypatch.setattr(_testing, 'assert_kernel_fields', check_contact)
    _testing.check_against_reference('sensor_contact', contact_xml, nenv, group, 108, device='trn')


def test_contact_padding(contact_xml):
    from tests.support import kernel_contract_checks as _testing
    _testing.check_padding('sensor_contact', contact_xml, device='trn')


def contact_run(xml, positions, group=1):
    from neuron_sim.sensors.contact.sensor_contact import kernel
    from tests.support import kernel_contract_checks as _testing
    source = mujoco.MjModel.from_xml_string(xml)
    states = []
    for position in positions:
        state = mujoco.MjData(source)
        state.qpos[:] = position
        mujoco.mj_forward(source, state)
        states.append(state)
    model = loader.put_model(source)
    data = loader.put_data(source, states, model, np.float32)
    data.sensordata[:] = -73
    expected = contact.numpy_ref.run(model, data).sensordata
    actual = _testing._outputs(model, data, kernel.build(model, group), device='trn')
    _testing.assert_kernel_fields('sensor_acc', '*', actual, {'sensordata': expected})
    np.testing.assert_array_equal(data.sensordata, -73)
    np.testing.assert_array_equal(actual['sensordata'][:, 0], -73)
    return actual['sensordata'][:, 1:]


@pytest.mark.parametrize('case,args', [
    (contact.test_stable_ties_and_gap, ()), (contact.test_zero_slots, ()),
    *((contact.test_empty_overflow_and_site, (cone,)) for cone in ('elliptic', 'pyramidal')),
    *((contact.test_site_volume, (shape,)) for shape in ('sphere', 'capsule', 'cylinder', 'ellipsoid', 'mesh')),
    *((contact.test_geometry_and_subsets, (geom,)) for geom in contact.GEOMETRIES.values()),
])
def test_contact_boundary(monkeypatch, case, args):
    monkeypatch.setattr(contact, '_run', contact_run)
    case(*args)


def test_contact_reordered():
    from neuron_sim.sensors.contact.sensor_contact import kernel
    from tests.support import kernel_contract_checks as _testing
    world = contact.PLANE + '''<body><freejoint/><geom name="left" pos="-.2 0 0" size=".1"/>
        <geom name="right" pos=".2 0 0" size=".1"/></body>'''
    xml = contact._xml(world, '<contact geom1="left" data="found pos normal"/>')
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    data = loader.make_data(model, 3, np.float32)
    data.contact_cand[:] = [[0, 1], [1, 0], [-1, -1]]
    data.contact_geom[:] = [[[0, 1], [0, 2]], [[2, 0], [1, 0]], [[-1, -1], [-1, -1]]]
    data.contact_pos[:, :, 0] = [4, 9]
    data.contact_frame[:, :, 0, 2] = 1
    data.sensordata[:] = -73
    result = _testing._outputs(model, data, kernel.build(model, 4), device='trn')['sensordata']
    np.testing.assert_array_equal(result, contact.numpy_ref.run(model, data).sensordata)
    np.testing.assert_array_equal(result[:, 2], [4, 9, 0])
    np.testing.assert_array_equal(result[:, -1], [-1, 1, 0])


def test_contact_rankings():
    from neuron_sim.sensors.contact.sensor_contact import kernel
    from tests.support import kernel_contract_checks as _testing
    spheres = ''.join(f'<geom pos="{offset} 0 0" size=".1"/>' for offset in (0, 1, 4, 8))
    world = contact.PLANE + f'<body><freejoint/>{spheres}</body>'
    sensors = ''.join(f'<contact num="2" data="pos" reduce="{mode}"/>' for mode in ('none', 'mindist', 'maxforce'))
    sensors += '<contact data="found force torque pos" reduce="netforce"/>'
    xml = contact._xml(world, sensors, '<default><geom condim="1"/></default>')
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    data = loader.make_data(model, 1, np.float32)
    data.contact_cand[:] = [0, 1, 2, -1]
    data.contact_geom[:] = [[0, 1], [0, 2], [0, 3], [-1, -1]]
    data.contact_dist[:] = [0, -1, -2, -10]
    data.contact_pos[:, :, 0] = [0, 1, 4, 8]
    data.contact_frame[:] = np.eye(3)
    data.contact_frame[:, 1] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    data.efc_active[:] = True
    data.efc_force[:] = [1, 2, 1, 100]
    result = _testing._outputs(model, data, kernel.build(model), device='trn')['sensordata'][0, 1:]
    np.testing.assert_array_equal(result[:18:3], [0, 1, 4, 1, 1, 0])
    expected = np.array([3, 2, 2, 0, 0, 0, -1, 1.5, 0, 0], dtype=np.float32)
    _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': result[18:]}, {'sensordata': expected})


SEGMENT = 'sensor_vel_frame'
FIELDS = ('site_xpos', 'site_xmat', 'subtree_com', 'cvel')
UPSTREAM = ('kinematics', 'com_pos', 'com_vel')
FLOOR, LIMIT = chip_measure.metrics.Tolerances.load().for_model('*').lookup(SEGMENT, 'sensordata', 'chip')
XML = '''<mujoco><worldbody>
  <body><freejoint/><geom size=".1"/><site name="base" pos=".24 -.13 .08" quat="1 .1 -.2 .15"/></body>
  <body><freejoint/><geom size=".1"/><site name="tip" pos="-.17 .21 .14" quat="1 -.2 .13 .07"/></body>
</worldbody><sensor>
  <clock/><gyro name="gyro" site="tip"/>
  <framelinvel name="relative_v" objtype="site" objname="tip" reftype="site" refname="base"/>
  <clock/><frameangvel name="world_w" objtype="site" objname="tip"/>
  <velocimeter name="speed" site="tip"/><clock/>
  <frameangvel name="relative_w" objtype="site" objname="tip" reftype="site" refname="base"/>
  <framelinvel name="world_v" objtype="site" objname="tip"/><clock/>
</sensor></mujoco>'''


@pytest.fixture(scope='module')
def sensor_velocity_reference_entry_scene():
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as sensor_vel_frame
    source = mj.MjModel.from_xml_string(XML)
    model = loader.put_model(source).cast(np.float32)
    sensors = table(model, sensor_vel_frame.BINDING.sensor_types, 2)
    slots = {}
    for row, index in enumerate(sensors.sensor_id):
        name = source.sensor(index).name
        ref = source.site('base').id if name.startswith('relative') else -1
        assert sensors.sensor_objid[row] == source.site('tip').id and sensors.sensor_refid[row] == ref
        assert sensors.sensor_objtype[row] == mj.mjtObj.mjOBJ_SITE
        if ref >= 0:
            assert sensors.sensor_reftype[row] == mj.mjtObj.mjOBJ_SITE
        start = int(source.sensor_adr[index])
        assert sensors.sensor_adr[row] == start and sensors.sensor_dim[row] == source.sensor_dim[index] == 3
        slots[name] = slice(start, start + 3)
    assert set(slots) == {'gyro', 'speed', 'relative_v', 'relative_w', 'world_v', 'world_w'}
    np.testing.assert_array_equal(sensors.address, np.concatenate([np.arange(part.start, part.stop)
                                                                  for part in slots.values()]))
    report = dict(segment=SEGMENT, target='trn2', core=0, G=1, xml=XML, upstream_float32=UPSTREAM,
                  generator='tests.chip.sensors.test_sensor.'
                            '_entry(source, model, case, frame, nenv, before)',
                  before='frame 0: -1000 - flat float32 index; frame 1: preceding chip sensordata',
                  input_sha256='C-order float32 bytes concatenated in build.inputs order',
                  slots_half_open={name: [part.start, part.stop] for name, part in slots.items()},
                  object_site=int(source.site('tip').id), reference_site=int(source.site('base').id),
                  timing='level4 seconds: warm launcher from host snapshot including upload, excluding readback; '
                         'batch times: blocking execute seconds only', runs=[])
    yield source, model, slots, report
    if path := os.getenv('SENSOR_VELOCITY_REFERENCE_ENTRY_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _entry(source, model, case, frame, nenv, before):
    rows = []
    for row in range(nenv):
        state = _state(source, 'relative' if case == 'opposite' else case, frame, row)
        if case == 'opposite':
            base, tip = state.xmat[1:].reshape(2, 3, 3)
            state.qvel[6:9] = -state.qvel[:3]
            state.qvel[9:] = -tip.T @ base @ state.qvel[3:6]
            mj.mj_forward(source, state)
        rows.append(state)
    inputs = {name: np.stack([getattr(row, name) for row in rows]).astype(np.float32) for name in ('qpos', 'qvel')}
    data = loader.make_data(model, nenv, np.float32).replace(**inputs, sensordata=before.copy())
    for stage, stage_fields in zip(UPSTREAM, (FIELDS[:2], FIELDS[2:3], FIELDS[3:]), strict=True):
        data = launcher.run_segment(model, data, stage, device='reference')
        expected = {name: np.stack([getattr(row, name) for row in rows]).reshape(getattr(data, name).shape)
                    for name in stage_fields}
        testing.assert_fields({name: getattr(data, name) for name in stage_fields}, expected, stage, dtype=np.float32)
    return data, np.stack([row.sensordata for row in rows])


def _sensor_velocity_reference_entry_launch(model, data):
    from neuron_sim.runtime import device as _device
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as sensor_vel_frame
    start_time = perf_counter()
    result = launcher.run_segment(model, data, SEGMENT, device='trn')
    elapsed = perf_counter() - start_time
    record = launcher.last_run()
    assert record['execution'] == 'chip' and record['device'] == 'trn'
    if isinstance(data, _device.DeviceData):
        assert result is data and record['uploads'] == 0
    launches = record['launches']
    assert [item['nenv'] for item in launches] == [min(128, data.nenv - start) for start in range(0, data.nenv, 128)]
    for item, allocation in zip(launches, _device.last_allocations(), strict=True):
        assert item['executed'] == 'chip' and item['seconds'] > 0
        assert item['kernel'] == allocation['kernel'] == SEGMENT and item['nenv'] == allocation['nenv']
        assert allocation['sbuf_allocated'] == sensor_vel_frame.build(model).sbuf_allocated > 0
    return _device.read_field(result, 'sensordata'), elapsed, [item['seconds'] for item in launches]


def _measure(model, data, actual):
    seconds, batches = [], []
    for _ in range(5):
        output, elapsed, times = _sensor_velocity_reference_entry_launch(model, data)
        np.testing.assert_array_equal(output.view(np.uint32), actual.view(np.uint32))
        seconds.append(elapsed)
        batches.append(times)
    return dict(seconds=seconds, batch_seconds=batches, best=min(seconds), env_per_second=data.nenv / min(seconds))


def _sensor_velocity_reference_entry_check(actual, expected, name):
    stats = chip_measure.compare(actual, expected, FLOOR)
    assert stats['max_rel'] <= LIMIT, f'{name}: {stats}'
    return stats['max_rel']


def _faults(model, data, slots, reference, actual):
    rejected = {}
    for fault in ('ignore_reference', 'omit_tip_offset', 'swap_reference'):
        values = {name: getattr(data, name).copy() for name in FIELDS}
        if fault == 'ignore_reference':
            values['cvel'][:, 1] = 0
        elif fault == 'omit_tip_offset':
            values['subtree_com'][:, 2] = data.site_xpos[:, 1]
        else:
            for name, array in values.items():
                index = 0 if name.startswith('site') else 1
                array[[0, -1], index] = array[[-1, 0], index]
        wrong, _, times = _sensor_velocity_reference_entry_launch(model, data.replace(**values))
        if fault == 'swap_reference':
            np.testing.assert_array_equal(wrong[1:-1], actual[1:-1])
        if fault != 'omit_tip_offset':
            np.testing.assert_array_equal(wrong[:, slots['world_v']], actual[:, slots['world_v']])
        names = ('relative_v', 'speed') if fault == 'omit_tip_offset' else ('relative_v', 'relative_w')
        for name in names:
            for row in (0, -1):
                with pytest.raises(AssertionError, match=f'^{name}:'):
                    _sensor_velocity_reference_entry_check(wrong[row, slots[name]], reference[row, slots[name]], name)
        rejected[fault] = dict(channels=names, rows=[0, data.nenv - 1], seconds=times)
    return rejected


@pytest.mark.parametrize('nenv', [4, 128, 129])
@pytest.mark.parametrize('case', ['translation', 'rotation', 'reference_only', 'relative', 'opposite'])
def test_velocity_entry(sensor_velocity_reference_entry_scene, case, nenv):
    from neuron_sim.runtime import device as _device
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as sensor_vel_frame
    source, model, slots, report = sensor_velocity_reference_entry_scene
    before = -1000 - np.arange(nenv * source.nsensordata, dtype=np.float32).reshape(nenv, -1)
    guard = np.ones(source.nsensordata, bool)
    for part in slots.values():
        guard[part] = False
    resident = None
    for frame in range(2):
        data, reference = _entry(source, model, case, frame, nenv, before)
        reference_data = launcher.run_segment(model, data, SEGMENT, device='reference').sensordata
        if resident is None:
            resident = _device.upload(model, data)
        else:
            recorder = Recorder()
            for name in FIELDS:
                _device.write(resident, name, np.arange(nenv), getattr(data, name), recorder)
        actual, _, seconds = _sensor_velocity_reference_entry_launch(model, resident)
        assert actual.dtype == np.float32 and actual.shape == reference.shape
        np.testing.assert_array_equal(actual[:, guard].view(np.uint32), before[:, guard].view(np.uint32))
        errors = {name: _sensor_velocity_reference_entry_check(actual[:, part], reference[:, part], name)
                  for name, part in slots.items()}
        stats = chip_measure.compare(actual[:, ~guard], reference_data[:, ~guard], FLOOR)
        assert stats['max_rel'] <= LIMIT
        if frame:
            assert not np.array_equal(actual, before)
        kernel = sensor_vel_frame.build(model)
        digest = hashlib.sha256(b''.join(getattr(data, name).tobytes() for name in kernel.input_names))
        run = dict(case=case, frame=frame, nenv=nenv, input_sha256=digest.hexdigest(), chip_vs_C=errors,
                   chip_vs_reference=stats, level3_batch_seconds=seconds, batches=_device.last_allocations())
        report['runs'].append(run)
        if frame:
            run['level4'] = _measure(model, data, actual)
        if case == 'opposite' and frame:
            report['build'] = dict(inputs=kernel.input_names, shapes=kernel.shapes, instructions=kernel.instructions,
                                   sbuf_peak=kernel.sbuf_peak)
            simulated = launcher.run_segment(model, data, SEGMENT, device='sim').sensordata
            assert launcher.last_run()['execution'] == 'simulator'
            run['sim_vs_chip'] = chip_measure.compare(simulated[:, ~guard], actual[:, ~guard], FLOOR)
            assert run['sim_vs_chip']['max_rel'] <= LIMIT
            run['rejected'] = _faults(model, data, slots, reference, actual)
        before = actual
