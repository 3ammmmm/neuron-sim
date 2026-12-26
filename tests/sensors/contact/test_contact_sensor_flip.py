"""Contact normal direction bits of matched geometry pairs, in the reference and in the kernel emitter.
"""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.contact.contact_sensor_flip.reference import flip
from neuron_sim.sensors.contact.contact_sensor_netforce.reference import netforce
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import SensorType
from tests.constraint.core.test_efc_jac import compile_program


@pytest.fixture
def scene():
    source = mujoco.MjModel.from_xml_string('''
    <mujoco><option cone="elliptic"/><worldbody>
      <geom name="floor" type="plane" size="2 2 .1"/>
      <geom name="slope" type="box" size="2 2 .1" pos="-.08 0 -.06" zaxis=".8 0 .6"/>
      <body><freejoint/><geom name="ball" size=".2"/></body>
    </worldbody><sensor>
      <contact data="force" reduce="netforce"/>
      <contact data="force" reduce="netforce" geom1="ball"/>
      <contact data="force" reduce="netforce" geom2="ball"/>
      <contact data="force" reduce="netforce" geom1="ball" geom2="floor"/>
      <contact data="force" reduce="netforce" geom1="floor" geom2="ball"/>
      <contact data="force" reduce="netforce" geom1="floor" geom2="slope"/>
    </sensor></mujoco>''')
    return source, table(put_model(source), (SensorType.CONTACT,))


def snapshot(source, dtype, xpos, zpos):
    state = mujoco.MjData(source)
    state.qpos[:3] = np.array([xpos, 0, zpos], dtype=dtype)
    mujoco.mj_forward(source, state)
    frames = state.contact.frame.reshape(-1, 3, 3).astype(dtype)
    state.contact.frame[:] = frames.reshape(-1, 9)
    forces = np.zeros((state.ncon, 6), dtype=dtype)
    for slot, contact in enumerate(state.contact):
        assert contact.dim == 3 and contact.efc_address >= 0
        forces[slot, :3] = [1.23 + slot, -.56, .78]
        state.efc_force[contact.efc_address:contact.efc_address + 3] = forces[slot, :3]
    mujoco.mj_sensorAcc(source, state)
    return state.contact.geom.copy(), frames, forces, state.sensordata.reshape(-1, 3).copy()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_singleton_directions_and_netforce(scene, dtype):
    source, sensors = scene
    signs = {}
    for xpos, zpos in ((.25, .19), (-.12, .25)):
        geoms, _, _, single = snapshot(source, dtype, xpos, zpos)
        assert len(geoms) == 1 and np.any(single[0])
        regular = (single == single[0]).all(axis=-1)
        reverse = (single == -single[0]).all(axis=-1)
        np.testing.assert_array_equal(regular | reverse, single.any(axis=-1))
        signs[tuple(geoms[0])] = regular | reverse, reverse

    geoms, frames, forces, reading = snapshot(source, dtype, 0, .19)
    assert len(signs) == len(geoms) == 2
    matches, directions = zip(*(signs[tuple(pair)] for pair in geoms), strict=True)
    masks = np.stack(matches, axis=-1)
    expected = np.stack(directions, axis=-1)
    assert expected[1].sum() == 1 and np.all(expected[1] != expected[2])
    assert masks[3].sum() == 1 and np.array_equal(masks[3], masks[4])
    assert np.all(expected[3, masks[3]] != expected[4, masks[4]])

    order = np.array([[0, 1, 0], [1, 1, 0]])
    valid = np.array([[True, True, False], [False, True, True]])
    selected = match(sensors, geoms[order], valid)
    np.testing.assert_array_equal(selected, masks.T[order].transpose(0, 2, 1) & valid[:, None])
    bits = flip(sensors, geoms[order], selected)
    assert bits.dtype == np.bool_
    np.testing.assert_array_equal(bits, expected.T[order].transpose(0, 2, 1) & selected)
    batch_forces = forces[order]
    batch_forces[~valid] = np.nan
    actual = netforce(selected, bits, frames[order], batch_forces)
    assert_fields({'sensordata': actual}, {'sensordata': np.stack([reading, reading])}, 'sensor_acc', dtype=dtype)


@pytest.mark.parametrize('nenv,nslot', [(0, 3), (7, 0), (7, 3), (1, 1)])
def test_no_selected_slots(scene, nenv, nslot):
    source, sensors = scene
    geoms = np.empty((nenv, nslot, 2), dtype=np.int32)
    geoms[:] = [source.geom('floor').id, source.geom('ball').id]
    selected = np.zeros((nenv, source.nsensor, nslot), dtype=bool)
    np.testing.assert_array_equal(flip(sensors, geoms, selected), selected, strict=True)


# Model geom 3 is a second convex piece of the ball (geom 2), as on a model with decomposed meshes.
PIECES = np.array([0, 1, 2, 2], np.int32)


def piece_pairs(scene):
    """Slot pairs in source ids, the same pairs with the ball on its second piece, and a validity mask."""
    source, _ = scene
    floor, slope, ball = (source.geom(name).id for name in ('floor', 'slope', 'ball'))
    slots = np.array([(ball, floor), (floor, ball), (slope, ball), (ball, slope), (floor, slope)], np.int32)
    by_source = np.stack([np.roll(slots, shift, axis=0) for shift in range(7)])
    by_piece = by_source.copy()
    by_piece[1::2][by_piece[1::2] == ball] = 3
    valid = np.stack([np.roll([True, True, True, True, False], shift) for shift in range(7)])
    return by_source, by_piece, valid


def test_source_geoms(scene):
    """With geom_source a contact on any piece of a GEOM sensor's geom keeps the order of its source pair."""
    _, sensors = scene
    by_source, by_piece, valid = piece_pairs(scene)
    selected = match(sensors, by_source, valid)
    np.testing.assert_array_equal(match(sensors, by_piece, valid, PIECES), selected, strict=True)
    expected = flip(sensors, by_source, selected)
    np.testing.assert_array_equal(flip(sensors, by_piece, selected, geom_source=PIECES), expected, strict=True)
    # compared by piece id, a contact on the second piece reads as reversed for a sensor that names the ball
    assert (flip(sensors, by_piece, selected) & ~expected).any()
    # no geom_source: unchanged
    np.testing.assert_array_equal(flip(sensors, by_source, selected, geom_source=None), expected, strict=True)


kernel_scene = scene


def caller(sensors, count, group, fused, geom_source=None):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.slots.sensor_contact_match import kernel as _sensor_contact_match
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact.contact_sensor_flip import kernel as device

    cx = _conv.Context(group)
    pairs = cx.temp(count, 2, nl.int32)
    rows = len(sensors.sensor_id)
    mask = cx.temp(count, 1) if fused else cx.temp(rows, count)
    selected = _sensor_contact_match.emit(cx, sensors, pairs, mask, geom_source) if fused else mask
    resident = cx.live
    result = device.emit(cx, sensors, pairs, selected, geom_source=geom_source)
    assert cx.live == resident + 4 * group * rows * count
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    target = result.slot

    @nki.jit
    def kernel(geom, bits):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=geom)
        nisa.dma_copy(dst=slots[1], src=bits)
        device.execute_ops(slots, ops)
        out = nl.ndarray(shapes[target], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[target])
        return out

    cx.instructions['DMA'] += 3
    return _conv.Kernel('contact_sensor_flip', ('geom', 'bits'), ('flip',), group, cx.instructions, cx.peak,
                        kernel, shapes[:2], (np.int32, np.float32))


def run(kernel, pairs, bits, compiled, path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    args = [array.astype(dtype).reshape(shape) for array, dtype, shape in
            zip((pairs, bits), kernel.input_dtypes, kernel.shapes, strict=True)]
    if compiled:
        out, _, counts = compile_program(kernel, args, path)
    else:
        with _testing.simulator_only():
            out = nki.simulate(kernel.function)(*args)
    return out.reshape(-1, *out.shape[2:])


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_contact_order(kernel_scene, nenv, compiled, tmp_path):
    model, sensors = kernel_scene
    pairs, directions = [], []
    for xpos, zpos in ((.25, .19), (-.12, .25)):
        geom, _, _, reading = snapshot(model, np.float32, xpos, zpos)
        assert len(geom) == 1 and np.any(reading[0])
        pairs.append(geom[0])
        directions.append((reading == -reading[0]).all(axis=1))

    group = (nenv + 127) // 128
    env = np.arange(128 * group)[:, None]
    slots = np.arange(4)
    order = (env + slots) % 2
    geom = np.array(pairs)[order]
    selected = match(sensors, geom, (env + slots) % 4 != 3)
    selected[::2, 2, 1] = False
    expected = flip(sensors, geom, selected)[:nenv]
    np.testing.assert_array_equal(expected, (np.array(directions)[order].transpose(0, 2, 1) & selected)[:nenv])
    assert selected[0, 3, 0] and selected[0, 4, 0] and expected[0, 3, 0] != expected[0, 4, 0]

    kernel = caller(sensors, len(slots), group, fused=False)
    for padding in ('populated', 'cleared'):
        if padding == 'cleared':
            geom[nenv:] = -1
            selected[nenv:] = False
        actual = run(kernel, geom, selected, compiled, tmp_path / padding)
        np.testing.assert_array_equal(actual[:nenv], expected.astype(np.float32), strict=True)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_fused_adjacent_ids(kernel_scene, compiled, tmp_path):
    model, sensors = kernel_scene
    high = 2**24 + 1
    ids = np.arange(model.ngeom, dtype=np.int32)
    ids[model.geom('floor').id], ids[model.geom('ball').id] = high - 1, high
    sensors = replace(sensors, sensor_objid=ids[sensors.sensor_objid], sensor_refid=ids[sensors.sensor_refid])
    geom = np.tile(np.array([[high, high - 1], [high - 1, high], [high, high - 1]], dtype=np.int32), (128, 1, 1))
    geom[1::2] = geom[1::2, :, ::-1].copy()
    valid = np.ones(geom.shape[:2], dtype=bool)
    valid[:, -1] = False
    expected = flip(sensors, geom, match(sensors, geom, valid))
    actual = run(caller(sensors, 3, 1, fused=True), geom, valid, compiled, tmp_path / 'fused')
    np.testing.assert_array_equal(actual, expected.astype(np.float32), strict=True)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('fused', [False, True])
def test_source_geoms_kernel(kernel_scene, fused, compiled, tmp_path):
    """The kernel takes geom_source like the reference: a GEOM sensor id stands for every piece."""
    _, sensors = kernel_scene
    by_source, by_piece, valid = piece_pairs(kernel_scene)
    geom = np.zeros((128, *by_piece.shape[1:]), np.int32)
    geom[:len(by_piece)] = by_piece
    active = np.zeros(geom.shape[:2], dtype=bool)
    active[:len(valid)] = valid
    selected = match(sensors, geom, active, PIECES)
    expected = flip(sensors, geom, selected, geom_source=PIECES)
    np.testing.assert_array_equal(expected[:len(by_source)],
                                  flip(sensors, by_source, match(sensors, by_source, valid)), strict=True)
    kernel = caller(sensors, geom.shape[1], 1, fused, geom_source=PIECES)
    actual = run(kernel, geom, active if fused else selected, compiled, tmp_path / 'pieces')
    np.testing.assert_array_equal(actual, expected.astype(np.float32), strict=True)
