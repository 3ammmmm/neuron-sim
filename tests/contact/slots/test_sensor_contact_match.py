"""Freeze contact identities and replay the caller without a model or physics step."""

import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.sensors.core.sensor.static import SensorTable
from neuron_sim.types import ObjType
from tests.contact.slots import test_sensor_contact_match_reference as reference_tests
from tests.contact.slots.test_sensor_contact_match_reference import scene as scene_fixture
from tests.support import compiled

sensor_contact_match_emit_scene = reference_tests.scene


def caller(sensors, count, group, geom_source=None):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.slots.sensor_contact_match import kernel as device
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    geom = cx.temp(count, 2, nl.int32)
    valid = cx.temp(count, 1)
    resident = cx.live
    result = device.emit(cx, sensors, geom, valid, geom_source)
    assert cx.live == resident + 4 * group * np.prod(result.shape)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    target = result.slot

    @nki.jit
    def kernel(pairs, active):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=pairs)
        nisa.dma_copy(dst=slots[1], src=active)
        device.execute_ops(slots, ops)
        out = nl.ndarray(shapes[target], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[target])
        return out

    return kernel


def run(sensors, pairs, active, group, backend, directory, geom_source=None):
    import nki

    from tests.support import kernel_contract_checks as _testing

    kernel = caller(sensors, active.shape[1], group, geom_source)
    size = 128 * group
    chunks = []
    for start in range(0, len(active), size):
        indices = np.arange(start, start + size) % len(active)
        args = (pairs[indices].reshape(128, group, -1, 2), active[indices].astype('f').reshape(128, group, -1, 1))
        if backend == 'sim':
            with _testing.simulator_only():
                out = nki.simulate(kernel)(*args)
                tail = len(active) - start
                if tail < size:
                    for array in args:
                        array.reshape(size, -1)[tail:] = 0
                    changed = nki.simulate(kernel)(*args)
                    np.testing.assert_array_equal(out.reshape(size, -1)[:tail], changed.reshape(size, -1)[:tail])
        else:
            compiler = compiled.fresh()
            path = directory / str(start)
            path.mkdir()
            neff, out = compiler.compile_trn2(kernel, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            compiler.instruction_counts(path)
        assert out.shape == (128, group, len(sensors.sensor_id), active.shape[1])
        chunks.append(out.reshape(size, len(sensors.sensor_id), active.shape[1]))
    actual = np.concatenate(chunks)[:len(active)]
    np.testing.assert_array_equal(actual, match(sensors, pairs, active, geom_source))
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('backend,nenv', [('sim', 1), ('sim', 7), ('sim', 129),
                                          pytest.param('compiled', 129, marks=pytest.mark.compiled)])
def test_c_counts_and_slots(sensor_contact_match_emit_scene, backend, nenv, tmp_path):
    model, sensors = sensor_contact_match_emit_scene
    pairs = np.empty((nenv, 5, 2), dtype=np.int32)
    pairs[:] = (model.geom('floor').id, model.geom('box').id)
    active = np.zeros((nenv, 5), dtype=bool)
    found = []
    state = mujoco.MjData(model)
    for env in range(nenv):
        state.qpos[:] = ((1, 0), (0, 0), (1, 1), (0, 1))[env % 4]
        mujoco.mj_forward(model, state)
        slots = np.roll([2, 4, 0, 1, 3], env)[:state.ncon]
        pairs[env, slots] = state.contact.geom[:, ::-1] if env % 2 else state.contact.geom
        active[env, slots] = True
        found.append(state.sensordata[sensors.sensor_adr].copy())
    actual = run(sensors, pairs, active, 1, backend, tmp_path)
    np.testing.assert_array_equal(actual.sum(axis=-1), found)
    if nenv > 4:
        other = 128 if nenv == 129 else 4
        np.testing.assert_array_equal(found[0], found[other])
        assert not np.array_equal(actual[0], actual[other])


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['sim', pytest.param('compiled', marks=pytest.mark.compiled)])
def test_equal_counts_different_sensors(sensor_contact_match_emit_scene, backend, tmp_path):
    _, sensors = sensor_contact_match_emit_scene
    high = 2**24 + 1
    sensors = replace(sensors, sensor_objid=np.where(sensors.sensor_objid == 1, high, sensors.sensor_objid),
                      sensor_refid=np.where(sensors.sensor_refid == 1, high, sensors.sensor_refid))
    slots = np.array([(0, high), (2, 0), (high - 1, 0), (high, 0), (0, 0)], dtype=np.int32)
    pairs = np.stack([np.roll(slots, shift, axis=0) for shift in range(7)])
    active = np.stack([np.roll([True, True, True, False, True], shift) for shift in range(7)])
    mask = run(sensors, pairs, active, 4, backend, tmp_path)
    np.testing.assert_array_equal(mask[0, :2], [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]])


@pytest.mark.simulator
def test_source_geoms(sensor_contact_match_emit_scene, tmp_path):
    """With a geom_source table a GEOM sensor matches a slot on any piece of its source geom."""
    _, sensors = sensor_contact_match_emit_scene
    geom_source = np.array([0, 1, 2, 2], np.int32)  # model geom 3 is a second piece of the ball (2)
    slots = np.array([(3, 0), (0, 2), (1, 3), (0, 1), (3, 3)], dtype=np.int32)
    pairs = np.stack([np.roll(slots, shift, axis=0) for shift in range(7)])
    active = np.stack([np.roll([True, True, True, True, False], shift) for shift in range(7)])
    mask = run(sensors, pairs, active, 1, 'sim', tmp_path, geom_source)
    np.testing.assert_array_equal(mask[0, 1:3], [[1, 1, 0, 0, 0], [0, 0, 1, 0, 0]])


@pytest.mark.simulator
@pytest.mark.parametrize('column', ['sensor_objtype', 'sensor_reftype'])
def test_unsupported(sensor_contact_match_emit_scene, column):
    _, sensors = sensor_contact_match_emit_scene
    kinds = getattr(sensors, column).copy()
    kinds[-1] = ObjType.BODY
    with pytest.raises(ValueError, match='only GEOM and UNKNOWN'):
        caller(replace(sensors, **{column: kinds}), 5, 1)


scene = scene_fixture
HIGH = 2**24 + 1


def freeze(path, scene, nenv):
    model, sensors = scene
    ids = np.array([0, HIGH, HIGH - 1], dtype=np.int32)

    def remap(column):
        return np.where(column < 0, column, ids[column])

    assert (model.geom('floor').id, model.geom('box').id, model.geom('ball').id) == (0, 1, 2)
    sensors = replace(sensors, sensor_objid=remap(sensors.sensor_objid), sensor_refid=remap(sensors.sensor_refid))
    slots = np.array([(0, HIGH), (HIGH - 1, 0), (HIGH, 0), (HIGH, HIGH - 1), (0, 0), (0, HIGH)], dtype=np.int32)
    pairs = np.tile(slots, (nenv, 1, 1))
    pairs[1::2] = slots[:, ::-1]
    valid = np.tile([True, True, True, True, True, False], (nenv, 1))
    valid[1::4] = False
    valid[2::4] = True
    order = np.stack([np.roll(np.arange(len(slots), dtype=np.int32), env) for env in range(nenv)])
    rows = np.arange(nenv)[:, None]
    reference = match(sensors, pairs[rows, order], valid[rows, order])
    if nenv > 128:
        np.testing.assert_array_equal(reference[0].sum(axis=-1), reference[128].sum(axis=-1))
        assert not np.array_equal(reference[0], reference[128])

    payload = {field.name: getattr(sensors, field.name) for field in fields(sensors)}
    payload.update(contact_geom=pairs, valid=valid, slot_order=order)
    np.savez(path, **payload)
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == set(payload)
        for name, original in payload.items():
            loaded = packet[name]
            assert (loaded.shape, loaded.dtype) == (original.shape, original.dtype), name
            assert loaded.tobytes() == original.tobytes(), name
    return reference


def replay(path, backend):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        sensors = SensorTable(**{field.name: packet[field.name] for field in fields(SensorTable)})
        order = packet['slot_order']
        pairs = np.take_along_axis(packet['contact_geom'], order[..., None], axis=1)
        valid = np.take_along_axis(packet['valid'], order, axis=1)
    assert pairs.dtype == np.int32 and valid.dtype == np.bool_
    nenv, nslot = valid.shape
    kernel = caller(sensors, nslot, 1)
    chunks = []
    for start in range(0, nenv, 128):
        count = min(128, nenv - start)
        geom_tile = np.zeros((128, 1, nslot, 2), dtype=np.int32)
        valid_tile = np.zeros((128, 1, nslot, 1), dtype=np.float32)
        geom_tile[:count, 0] = pairs[start:start + count]
        valid_tile[:count, 0, :, 0] = valid[start:start + count]
        if backend == 'sim':
            with _testing.simulator_only():
                out = nki.simulate(kernel)(geom_tile, valid_tile)
        elif backend == 'compiled':
            from tests.support.compiled import compile_trn2

            artifacts = path.parent / f'batch{start}'
            artifacts.mkdir()
            neff, out = compile_trn2(kernel, geom_tile, valid_tile, artifacts_dir=str(artifacts),
                                     simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            raise ValueError(backend)
        assert out.shape == (128, 1, len(sensors.sensor_id), nslot)
        chunks.append(out[:count, 0])
    np.save(path.with_name(f'{backend}.npy'), np.concatenate(chunks))


def run_child(path, backend):
    command = ('import sys; from pathlib import Path; '
               'from tests.contact.slots.test_sensor_contact_match import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2])')
    subprocess.run([sys.executable, '-c', command, str(path), backend],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    return np.load(path.with_name(f'{backend}.npy'), allow_pickle=False)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_two_levels(scene, tmp_path, nenv):
    path = tmp_path / 'input.npz'
    reference = freeze(path, scene, nenv)
    for backend in ('sim', 'compiled'):
        np.testing.assert_array_equal(run_child(path, backend), reference)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['ignore_valid', 'round_ids'])
def test_reject_corruption(scene, tmp_path, fault):
    path = tmp_path / 'input.npz'
    reference = freeze(path, scene, 7)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    if fault == 'ignore_valid':
        changed['valid'][:] = True
    else:
        changed['contact_geom'] = changed['contact_geom'].astype(np.float32).astype(np.int32)
    corrupt = tmp_path / 'corrupt.npz'
    np.savez(corrupt, **changed)
    actual = run_child(corrupt, 'sim')
    assert actual.shape == reference.shape
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(actual, reference)
