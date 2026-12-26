"""Replay one CONTACT bank through all four reductions in one resident graph."""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.contact.contact_sensor_flip.reference import flip
from neuron_sim.sensors.contact.contact_sensor_netforce.reference import netforce
from neuron_sim.sensors.contact.contact_sensor_record_slots.reference import record_slots
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from neuron_sim.sensors.contact.sensor_contact_mindist.reference import mindist
from neuron_sim.types import SensorType
from tests.support import compiled

SLOTS = 3
WIDTH = 13
NEAR, STRONG, PAIR, RAW, NET = range(5)
OWNERS = (NEAR, STRONG, PAIR, RAW, RAW)
FIELDS = 'force dist pos normal tangent'


@pytest.fixture(scope='module')
def scene():
    model = mj.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic"/>
      <default><geom condim="6"/></default><worldbody>
        <geom name="floor" type="plane" size="3 3 .1"/>
        <geom name="other" type="plane" pos="0 0 -1" size="3 3 .1"/>
        <body pos="0 0 .19"><freejoint/>
          <geom name="left" pos="-1 0 0" size=".2"/>
          <geom name="middle" size=".2"/><geom name="right" pos="1 0 0" size=".2"/>
        </body></worldbody><sensor><clock/>
        <contact geom1="floor" reduce="mindist" data="{FIELDS}"/>
        <contact geom1="floor" reduce="maxforce" data="{FIELDS}"/>
        <contact geom1="left" geom2="floor" reduce="maxforce" data="{FIELDS}"/>
        <contact geom1="floor" reduce="none" num="2" data="{FIELDS}"/>
        <contact geom1="floor" reduce="netforce" data="force"/><clock/>
      </sensor></mujoco>''')
    sensors = table(loader.put_model(model), (SensorType.CONTACT,))
    np.testing.assert_array_equal(sensors.sensor_dim, [WIDTH, WIDTH, WIDTH, 2 * WIDTH, 3])
    return model, sensors


def _write_record(cx, row, address, valid, reverse, dist, pos, frame, wrench):
    """Stage force in the position interval so the two oriented axes land in place."""
    from neuron_sim.sensors.contact import contact_sensor_geometry as _contact_sensor_geometry, selected_contact_force_reading as _selected_contact_force_reading

    target = cx.fields['sensordata']
    axes = cx.temp(2, 3)
    packed = cx.temp(3, 1)
    packed_frame = cx.temp(9, 1)
    for component in range(9):
        cx.issue('copy', packed_frame.rows(component, 1), frame.rows(row, 1).cols(component))
    for axis in range(2):
        cx.issue('copy', axes.rows(axis, 1), frame.rows(row, 1).cols(3 * axis, 3))
    for axis in range(3):
        cx.issue('copy', packed.rows(axis, 1), pos.rows(row, 1).cols(axis))
    _selected_contact_force_reading.emit(cx, wrench.rows(row, 1).cols(0, 3), axes, valid, reverse, address + 4)
    cx.issue('copy', target.rows(address, 3), target.rows(address + 4, 3))
    _contact_sensor_geometry.emit(cx, dist.rows(row, 1), packed, packed_frame, ((8,), (16,)),
                                  (address + 3, address + 4), (1, 3), (1, 1))
    for tile in (packed_frame, packed, axes):
        cx.release(tile)


def _lower(tiles, ops):
    from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
    from neuron_sim.sensors.contact.sensor_contact_maxforce import kernel as _sensor_contact_maxforce
    from neuron_sim.sensors.contact.sensor_contact_mindist import kernel as _sensor_contact_mindist

    def reductions(tiles, ops):
        _sensor_contact_maxforce.execute_ops(tiles, ops, _sensor_contact_mindist.execute_ops)

    _contact_sensor_gather.execute_ops(tiles, ops, reductions)


def _build(sensors, size, group):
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

    cx = _conv.Context(group)
    geom = cx.temp(SLOTS, 2, nl.int32)
    active = cx.temp(SLOTS, 1)
    ids = cx.temp(SLOTS, 1, nl.int32)
    dist, pos, frame, wrench = (cx.temp(SLOTS, width) for width in (1, 3, 9, 6))
    target = cx.temp(size, 1)
    cx.fields['sensordata'] = target
    matched = _sensor_contact_match.emit(cx, sensors, geom, active)
    reversed_order = _contact_sensor_flip.emit(cx, sensors, geom, matched)
    near_ok, near = _sensor_contact_mindist.emit(cx, matched.rows(NEAR, 1), dist)
    strongest, strong_ok = _sensor_contact_maxforce.emit(cx, matched.rows(STRONG, 2), wrench)
    raw, raw_ok = _contact_sensor_record_slots.emit(cx, ids, matched.rows(RAW, 1), 2)
    source = cx.temp(len(OWNERS), 1, nl.int32)
    valid = cx.temp(len(OWNERS), 1)
    for start, index, ok in ((0, near, near_ok), (1, strongest, strong_ok), (3, raw, raw_ok)):
        cx.issue('copy', source.rows(start, index.shape[0]), index)
        cx.issue('copy', valid.rows(start, ok.shape[0]), ok)
    directions = cx.temp(SLOTS, len(OWNERS))
    for row, owner in enumerate(OWNERS):
        for slot in range(SLOTS):
            cx.issue('copy', directions.rows(slot, 1).cols(row), reversed_order.rows(owner, 1).cols(slot))
    fields = _contact_sensor_gather.emit(cx, valid, source, dist, pos, frame, wrench, directions, geom)
    for row, owner in enumerate(OWNERS):
        address = int(sensors.sensor_adr[owner]) + (row - OWNERS.index(owner)) * WIDTH
        _write_record(cx, row, address, valid.rows(row, 1), fields[4].rows(row, 1).cols(row), *fields[:4])
    total = _contact_sensor_netforce.emit(cx, matched.rows(NET, 1), reversed_order.rows(NET, 1), frame, wrench)
    for axis in range(3):
        cx.issue('copy', target.rows(int(sensors.sensor_adr[NET]) + axis, 1), total.cols(axis))
    outputs = tuple(tile.slot for tile in (matched, reversed_order, source, valid, fields[5], target))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 8 + len(outputs)

    @nki.jit
    def kernel(geom, active, ids, dist, pos, frame, wrench, previous):
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, port in enumerate((geom, active, ids, dist, pos, frame, wrench, previous)):
            nisa.dma_copy(dst=tiles[num], src=port)
        _lower(tiles, ops)
        result = []
        for num in outputs:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[num])
            result.append(out)
        return tuple(result)

    return kernel


@dataclass
class Bank:
    geom: np.ndarray
    active: np.ndarray
    dist: np.ndarray
    pos: np.ndarray
    frame: np.ndarray
    wrench: np.ndarray
    previous: np.ndarray
    reference: np.ndarray


def _bank(model, count, dtype):
    state = mj.MjData(model)
    mj.mj_forward(model, state)
    assert state.ncon == SLOTS and np.all(state.contact.dim == 6)
    pairs = state.contact.geom.copy()
    assert len(set(model.geom_bodyid[pairs[:, 1]])) == 1
    previous = -np.arange(1, count * model.nsensordata + 1, dtype=dtype).reshape(count, -1)
    reference = np.empty(previous.shape)
    geom = np.empty((count, SLOTS, 2), np.int32)
    active = np.zeros((count, SLOTS), bool)
    dist = np.empty((count, SLOTS), dtype)
    pos, frame, wrench = (np.empty((count, SLOTS, width), dtype) for width in (3, 9, 6))
    for env in range(count):
        phase = env % 7
        live = (3, 0, 1, 2, 3, 3, 3)[phase]
        order = np.roll(np.arange(SLOTS), env % SLOTS)
        geom[env] = pairs[order]
        if phase in (4, 5):
            geom[env, :phase - 3, 0] = model.geom('other').id
        geom[env, env % 2::2] = geom[env, env % 2::2, ::-1]
        slots = np.sort(order[:live])
        active[env, slots] = True
        dist[env] = np.roll([-.03, -.12, -.05], env // 7)
        wrench[env] = np.roll([[4, .5, -1, 100, 0, 0], [2, 1, .25, 0, 0, 0], [3, -5, 2, 0, 0, 0]],
                              -(env // 7), axis=0)
        if env == 6:
            dist[env, 2] = -.1200000001
            wrench[env, 0, :3] = [5.00000001, 3, -2]
        if phase == 5:
            wrench[env, :, :3] = 0
        dist[env, ~active[env]] = -9
        wrench[env, ~active[env], 0] = 999
        for slot in range(SLOTS):
            pos[env, slot] = [order[slot] - 1, .01 * env, -.02 * (slot + 1)]
            angle = .17 * (env + slot)
            cosine, sine = np.cos(angle), np.sin(angle)
            axes = [[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]]
            frame[env, slot] = np.roll(axes, slot, axis=0).ravel()
        state.ncon = live
        state.contact.geom[:] = geom[env, slots]
        state.contact.dist[:] = dist[env, slots]
        state.contact.pos[:] = pos[env, slots]
        state.contact.frame[:] = frame[env, slots]
        for slot, address in zip(slots, state.contact.efc_address, strict=True):
            assert address >= 0
            state.efc_force[address:address + 6] = wrench[env, slot]
        state.sensordata[:] = previous[env]
        mj.mj_sensorAcc(model, state)
        reference[env] = state.sensordata
    return Bank(geom, active, dist, pos, frame, wrench, previous, reference)


class Result(NamedTuple):
    matched: np.ndarray
    reverse: np.ndarray
    source: np.ndarray
    valid: np.ndarray
    geom: np.ndarray
    readings: np.ndarray


def _run(sensors, bank, backend, folder):
    import nki

    from tests.support import kernel_contract_checks as _testing

    count, size = bank.previous.shape
    group = (count + 127) // 128
    kernel = _build(sensors, size, group)
    ids = np.broadcast_to(np.arange(SLOTS, dtype=np.int32), bank.active.shape)
    ports = (bank.geom, bank.active.astype('f'), ids, bank.dist, bank.pos, bank.frame, bank.wrench,
             bank.previous[..., None])
    lanes = np.arange(128 * group)
    lanes[count:] = 0
    args = tuple(port[lanes].reshape(128, group, port.shape[1], -1) for port in ports)
    if backend == 'nki':
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    else:
        compiler = compiled.fresh()
        neff, result = compiler.compile_trn2(kernel, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    masks, reverse, source, valid, geom, readings = (out.reshape(128 * group, *out.shape[2:])[:count]
                                                     for out in result)
    assert source.dtype == geom.dtype == np.int32
    return Result(masks, reverse, source[..., 0], valid[..., 0], geom, readings[..., 0])


def _numpy_ref(sensors, bank):
    matched = match(sensors, bank.geom, bank.active)
    reverse = flip(sensors, bank.geom, matched)
    near_ok, near = mindist(matched[:, :1], bank.dist)
    strong, strong_ok = select(matched[:, STRONG:RAW], bank.wrench)
    raw, raw_ok = record_slots(np.broadcast_to(np.arange(SLOTS), bank.active.shape), matched[:, RAW], 2)
    source = np.column_stack((near, strong, raw))
    valid = np.column_stack((near_ok, strong_ok, raw_ok))
    geom, force, dist, pos, frame = gather(valid, source, bank.geom, bank.wrench, bank.dist, bank.pos, bank.frame)
    readings = bank.previous.copy()
    for row, owner in enumerate(OWNERS):
        flipped = reverse[np.arange(len(source)), owner, source[:, row]] & valid[:, row]
        sign = np.where(flipped, -1, 1).astype(force.dtype)
        force[:, row, 2] *= sign
        frame[:, row, :6] *= sign[:, None]
        start = sensors.sensor_adr[owner] + WIDTH * (row - OWNERS.index(owner))
        readings[:, start:start + WIDTH] = np.column_stack((force[:, row, :3], dist[:, row], pos[:, row],
                                                            frame[:, row, :6]))
    total = netforce(matched, reverse, bank.frame.reshape(-1, SLOTS, 3, 3), bank.wrench)
    start = sensors.sensor_adr[NET]
    readings[:, start:start + 3] = total[:, NET]
    return Result(matched, reverse, source, valid, geom, readings)


def _membership(model, bank):
    floor, left = model.geom('floor').id, model.geom('left').id
    matched = np.zeros((len(bank.active), 5, SLOTS), bool)
    reverse = np.zeros_like(matched)
    for env, slot in zip(*np.nonzero(bank.active), strict=True):
        first, second = bank.geom[env, slot]
        if floor in (first, second):
            matched[env, :, slot] = True
            reverse[env, :, slot] = second == floor
            matched[env, PAIR, slot] = left in (first, second)
            reverse[env, PAIR, slot] = second == left
    return matched, reverse


def _candidates(bank, env, owner, rank, matches):
    slots = np.flatnonzero(matches)
    if owner == RAW:
        return slots[rank:rank + 1]
    if not len(slots):
        return slots
    if owner == NEAR:
        score = bank.dist[env, slots]
    else:
        force = bank.wrench[env, slots, :3].astype(np.float64)
        score = -np.sum(force * force, axis=1)
    return slots[score == score.min()]


def _record(bank, env, slot, reversed_order):
    sign = -1 if reversed_order else 1
    force = bank.wrench[env, slot, :3].copy()
    force[2] *= sign
    return np.concatenate((force, bank.dist[env, slot:slot + 1], bank.pos[env, slot],
                           sign * bank.frame[env, slot, :6]))


def _check_record(bank, sensors, expected, actual, row):
    matched, reverse = expected
    owner = OWNERS[row]
    rank = row - OWNERS.index(owner)
    start = sensors.sensor_adr[owner] + rank * WIDTH
    interval = slice(start, start + WIDTH)
    for env in range(len(bank.active)):
        choices = _candidates(bank, env, owner, rank, matched[env, owner])
        source = actual.source[env, row]
        reading = actual.readings[env, interval]
        reference = bank.reference[env, interval]
        assert actual.valid[env, row] == bool(len(choices))
        if not len(choices):
            assert source == (0 if owner == NEAR else -1)
            np.testing.assert_array_equal(actual.geom[env, row], 0)
            np.testing.assert_array_equal(reading, 0)
            np.testing.assert_array_equal(reference, 0)
            continue
        assert source in choices, f'illegal source {env=} {row=} {source=} {choices=}'
        np.testing.assert_array_equal(actual.geom[env, row], bank.geom[env, source])
        record = _record(bank, env, source, reverse[env, owner, source])
        np.testing.assert_array_equal(reading, record, err_msg=f'inconsistent record {env=} {row=} {source=}')
        if len(choices) > 1 and reading.dtype == np.float32:
            assert any(np.array_equal(reference, _record(bank, env, slot, reverse[env, owner, slot]))
                       for slot in choices)
        else:
            np.testing.assert_array_equal(reading, reference)


def _check_net(bank, sensors, expected, actual):
    matched, reverse = expected
    start = sensors.sensor_adr[NET]
    reading = actual.readings[:, start:start + 3]
    reference = bank.reference[:, start:start + 3]
    frame = bank.frame.astype(np.float64).reshape(-1, SLOTS, 3, 3)
    world = (bank.wrench[:, :, :3, None] * frame).sum(axis=2)
    signed = np.where(reverse[:, NET, :, None], -world, world)
    terms = np.where(matched[:, NET, :, None], signed, 0.)
    np.testing.assert_allclose(terms.sum(axis=1), reference, rtol=0, atol=0)
    testing.assert_fields({'sensordata': reading}, {'sensordata': reference}, 'sensor_acc', dtype=reading.dtype)
    np.testing.assert_array_equal(reading[~matched[:, NET].any(axis=1)], 0)
    if reading.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (np.abs(terms).sum(axis=1) + 1)
        ratio = np.abs(reading - reference) / bound
        assert ratio.max() <= 1


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def backend(request):
    return request.param


@pytest.fixture(scope='module', params=[1, 7, 129])
def batch(scene, backend, request, tmp_path_factory):
    model, sensors = scene
    bank = _bank(model, request.param, np.float32)
    actual = _run(sensors, bank, backend, tmp_path_factory.mktemp('contact'))
    return bank, _membership(model, bank), actual, _numpy_ref(sensors, bank)


@pytest.mark.simulator
@pytest.mark.compiled
def test_masks_and_guards(scene, batch):
    _, sensors = scene
    bank, expected, actual, numpy_ref = batch
    guard = np.ones(bank.previous.shape[1], bool)
    guard[sensors.address] = False
    for result in (actual, numpy_ref):
        np.testing.assert_array_equal(result.matched, expected[0])
        np.testing.assert_array_equal(result.reverse, expected[1])
        assert result.readings[:, guard].tobytes() == bank.previous[:, guard].tobytes()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('row', range(len(OWNERS)), ids=['near', 'strong', 'pair', 'first', 'second'])
def test_joint_record(scene, batch, row):
    bank, expected, actual, numpy_ref = batch
    for result in (actual, numpy_ref):
        _check_record(bank, scene[1], expected, result, row)


@pytest.mark.simulator
@pytest.mark.compiled
def test_oriented_sum(scene, batch):
    from tests.support import kernel_contract_checks as _testing

    bank, expected, actual, numpy_ref = batch
    for result in (actual, numpy_ref):
        _check_net(bank, scene[1], expected, result)
    start = scene[1].sensor_adr[NET]
    interval = slice(start, start + 3)
    _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual.readings[:, interval]},
                                  {'sensordata': numpy_ref.readings[:, interval]})


@pytest.mark.simulator
@pytest.mark.compiled
def test_unrounded_c(scene, batch):
    model, sensors = scene
    rounded, _, _, _ = batch
    bank = _bank(model, len(rounded.active), np.float64)
    numpy_ref = _numpy_ref(sensors, bank)
    expected = _membership(model, bank)
    for row in range(len(OWNERS)):
        _check_record(bank, sensors, expected, numpy_ref, row)
    _check_net(bank, sensors, expected, numpy_ref)
    if len(bank.active) > 6:
        assert numpy_ref.source[6, NEAR] == 2 and numpy_ref.source[6, STRONG] == 0
        assert rounded.dist[6, 1] == rounded.dist[6, 2] and bank.dist[6, 1] != bank.dist[6, 2]


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('owner', [NEAR, STRONG], ids=['distance', 'force'])
def test_complete_alternatives(scene, batch, owner):
    bank, expected, actual, _ = batch
    sensors = scene[1]
    start = sensors.sensor_adr[owner]
    changed = actual._replace(source=actual.source.copy(), geom=actual.geom.copy(), readings=actual.readings.copy())
    env = 6 if len(bank.active) > 6 else 0
    choices = _candidates(bank, env, owner, 0, expected[0][env, owner])
    assert len(choices) == (2 if env == 6 else 1)
    for slot in range(SLOTS):
        changed.source[env, owner] = slot
        changed.geom[env, owner] = bank.geom[env, slot]
        changed.readings[env, start:start + WIDTH] = _record(bank, env, slot, expected[1][env, owner, slot])
        if slot in choices:
            _check_record(bank, sensors, expected, changed, owner)
        else:
            with pytest.raises(AssertionError, match='illegal source'):
                _check_record(bank, sensors, expected, changed, owner)


@pytest.mark.simulator
@pytest.mark.compiled
def test_mixed_sources_rejected(scene, batch):
    bank, expected, actual, _ = batch
    sensors = scene[1]
    near, strong = sensors.sensor_adr[:2]
    assert actual.source[0, NEAR] != actual.source[0, STRONG]
    broken = actual.readings.copy()
    broken[0, near:near + 3] = broken[0, strong:strong + 3]
    with pytest.raises(AssertionError, match='inconsistent record'):
        _check_record(bank, sensors, expected, actual._replace(readings=broken), NEAR)


@pytest.mark.simulator
@pytest.mark.compiled
def test_missing_flip_rejected(scene, batch):
    bank, expected, actual, _ = batch
    sensors = scene[1]
    start = sensors.sensor_adr[NET]
    broken = actual.readings.copy()
    world = bank.frame[0].reshape(-1, 3, 3).transpose(0, 2, 1) @ bank.wrench[0, :, :3, None]
    broken[0, start:start + 3] = world[:, :, 0].sum(axis=0)
    with pytest.raises(AssertionError, match='sensordata'):
        _check_net(bank, sensors, expected, actual._replace(readings=broken))
