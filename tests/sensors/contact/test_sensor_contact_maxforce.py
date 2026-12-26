"""Maxforce contact sensor selection against MuJoCo C sensor records, in the reference and in the kernel emitter.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import SensorType
from tests.support import compiled
from tests.support.fixtures import assert_fields


def _scene(cone):
    bodies = ''.join(f'<body pos="{index} 0 {height}"><joint type="slide" axis="0 0 1"/>'
                     f'<geom name="ball{index}" size=".25"/></body>'
                     for index, height in enumerate((.125, .1875, .125)))
    pairs = ''.join(f'<pair geom1="{plane}" geom2="ball{index}" condim="6" friction="2 2 8 1 1"/>'
                    for index, plane in enumerate(('ground', 'ground', 'other')))
    fields = 'found force torque dist pos'
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco><option cone="{cone}"/><default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="ground" type="plane" size="3 3 .1"/>
      <geom name="other" type="plane" size="3 3 .1"/>{bodies}</worldbody><contact>{pairs}</contact>
      <sensor><contact geom1="ground" data="{fields}" reduce="maxforce"/>
      <contact geom1="other" data="{fields}" reduce="maxforce"/>
      <contact geom1="ground" data="{fields}" num="2"/></sensor></mujoco>''')


def _state(mjm, cone, dtype, case):
    state = mujoco.MjData(mjm)
    if case == 'missing':
        state.qpos[:2] = 1
    mujoco.mj_forward(mjm, state)
    if cone == 'elliptic':
        strong, weak = [4, 0, 8, 0, 0, 0], [6, 0, 0, 48, 0, 0]
    else:
        strong, weak = [0, 0, 4, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 6, 0, 0, 0, 0, 0]
    forces = np.array([strong, weak, np.full(len(weak), 100.)])
    if case == 'swap':
        forces[:2] = forces[1::-1]
    elif case == 'tie':
        forces[1] = forces[0] * (1 + 2**-28)
    elif case == 'zero':
        forces[:2] = 0
    for con in state.contact:
        index = con.geom[1] - mjm.geom('ball0').id
        state.efc_force[con.efc_address:con.efc_address + len(weak)] = forces[index].astype(dtype)
    mujoco.mj_sensorAcc(mjm, state)
    return state


def _caller(group, sensors, count, with_ids):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact.sensor_contact_maxforce import kernel as device

    cx = _conv.Context(group)
    matched, wrench = cx.temp(sensors, count), cx.temp(count, 6)
    ids = cx.temp(count, 1, nl.int32) if with_ids else None
    resident = cx.live
    slot, valid = device.emit(cx, matched, wrench, ids)
    assert cx.live == resident + 8 * group * sensors
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    source, found = slot.slot, valid.slot

    @nki.jit
    def kernel(mask, force, original):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=mask)
        nisa.dma_copy(dst=slots[1], src=force)
        if with_ids:
            nisa.dma_copy(dst=slots[2], src=original)
        device.execute_ops(slots, ops)
        result = nl.ndarray(shapes[source], dtype=nl.int32, buffer=nl.shared_hbm)
        active = nl.ndarray(shapes[found], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[source])
        nisa.dma_copy(dst=active, src=slots[found])
        return result, active

    return kernel


def _run(backend, matched, wrench, ids, group, directory, with_ids=True):
    import nki

    from tests.support import kernel_contract_checks as _testing

    envs, sensors, count = matched.shape
    kernel = _caller(group, sensors, count, with_ids)
    size = 128 * group
    outputs = []
    for start in range(0, envs, size):
        indices = np.arange(start, start + size)
        indices[indices >= envs] = 0
        args = tuple(np.ascontiguousarray(array[indices]).reshape(128, group, *array.shape[1:]) for array in
                     (matched.astype('f'), wrench, ids[..., None]))
        if backend == 'sim':
            with _testing.simulator_only():
                out = nki.simulate(kernel)(*args)
                used = min(size, envs - start)
                if used < size:
                    for array in args:
                        array.reshape(size, -1)[used:] = 0
                    changed = nki.simulate(kernel)(*args)
                    for actual, padded in zip(out, changed, strict=True):
                        np.testing.assert_array_equal(actual.reshape(size, -1)[:used], padded.reshape(size, -1)[:used])
        else:
            compiler = compiled.fresh()
            path = directory / str(start)
            path.mkdir()
            neff, out = compiler.compile_trn2(kernel, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size
            compiler.instruction_counts(path)
        outputs.append(tuple(array.reshape(size, sensors) for array in out))
    result = tuple(np.concatenate(parts)[:envs] for parts in zip(*outputs, strict=True))
    for actual, expected in zip(result, select(matched, wrench, ids if with_ids else None), strict=True):
        np.testing.assert_array_equal(actual, expected)
    return result[0], result[1].astype(bool)


@pytest.mark.parametrize('backend,nenv,group', [pytest.param('sim', 1, 1, marks=pytest.mark.simulator),
                                                pytest.param('sim', 129, 1, marks=pytest.mark.simulator),
                                                pytest.param('compiled', 7, 2, marks=pytest.mark.compiled),
                                                pytest.param('compiled', 129, 1, marks=pytest.mark.compiled),
                                                ('reference64', 7, 1)])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_c_record(cone, backend, nenv, group, tmp_path):
    dtype = np.float64 if backend == 'reference64' else np.float32
    mjm = _scene(cone)
    model = put_model(mjm)
    cases = ('base', 'swap', 'missing', 'tie', 'zero', 'torque')
    states = [_state(mjm, cone, dtype, case) for case in cases]
    torque = states[-1]
    address = torque.contact[1].efc_address
    if cone == 'elliptic':
        torque.efc_force[address + 3] += 512
    else:
        torque.efc_force[address + 4:address + 6] += [512, -512]
    mujoco.mj_sensorAcc(mjm, torque)
    base_record = states[0].sensordata.reshape(4, -1)
    torque_record = torque.sensordata.reshape(4, -1)
    np.testing.assert_array_equal(torque_record[:, :4], base_record[:, :4])
    assert not np.array_equal(torque_record[:, 4:7], base_record[:, 4:7])
    states = [states[env % len(cases)] for env in range(nenv)]
    data = put_data(mjm, states, model, dtype)
    matched = match(table(model, (SensorType.CONTACT,)), data.contact_geom, data.contact_cand >= 0)[:, :2]
    wrench = contact_force(model, data)
    ids = np.full(data.contact_cand.shape, -1, np.int32)
    for env, state in enumerate(states):
        ids[env, slot_of_contact(mjm, state, model)] = np.arange(state.ncon)
    matched, wrench, ids = matched[..., ::-1], wrench[:, ::-1], ids[:, ::-1]
    if backend == 'reference64':
        slot, valid = select(matched, wrench, ids)
    else:
        slot, valid = _run(backend, matched, wrench, ids, group, tmp_path)
    np.testing.assert_array_equal(slot[~valid], -1)
    assert np.all((slot[valid] >= 0) & (slot[valid] < matched.shape[-1]))
    envs = np.arange(nenv)[:, None]
    current = np.where(valid, slot, 0)
    record = np.concatenate((matched.sum(axis=-1, keepdims=True).astype(dtype), wrench[envs, current],
                             data.contact_dist[:, ::-1][envs, current, None], data.contact_pos[:, ::-1][envs, current]),
                            axis=-1)
    record = np.where(valid[..., None], record, 0)
    width = record.shape[-1]
    for env, state in enumerate(states):
        expected = state.sensordata[:2 * width].reshape(2, width).copy()
        if dtype == np.float32 and cases[env % len(cases)] in ('tie', 'zero'):
            candidates = state.sensordata[2 * width:].reshape(2, width)
            scores = (candidates[:, 1:4] ** 2).sum(axis=-1)
            assert scores[0] == scores[1]
            closest = np.argmin(abs(candidates[:, -3] - record[env, 0, -3]))
            expected[0] = candidates[closest]
        assert_fields({'valid': valid[env], 'sensordata': record[env]},
                      {'valid': expected[:, 0] > 0, 'sensordata': expected}, 'sensor_acc', dtype=dtype)


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('with_ids', [False, True])
def test_tie_order(backend, with_ids, tmp_path):
    ids = np.array([[2**24 + 1, 2**24, 0]], dtype=np.int32)
    wrench = np.array([[[3, 4, 0, 0, 0, 0], [0, 0, -5, 0, 0, 0], [4, 0, 0, 900, 0, 0]]], dtype=np.float32)
    slot, valid = _run(backend, np.ones((1, 1, 3), bool), wrench, ids, 1, tmp_path, with_ids)
    np.testing.assert_array_equal(slot, [[int(with_ids)]])
    np.testing.assert_array_equal(valid, [[True]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
def test_winning_record(cone, dtype):
    mjm = _scene(cone)
    model = put_model(mjm)
    cases = ('base', 'swap', 'missing', 'tie', 'zero')
    states = [_state(mjm, cone, dtype, case) for case in cases]
    data = put_data(mjm, states, model, dtype)
    matched = match(table(model, (SensorType.CONTACT,)), data.contact_geom, data.contact_cand >= 0)[:, :2]
    wrench = contact_force(model, data)
    ids = np.full(data.contact_cand.shape, -1)
    for env, state in enumerate(states):
        ids[env, slot_of_contact(mjm, state, model)] = np.arange(state.ncon)
    slot, valid = select(matched[..., ::-1], wrench[:, ::-1], ids[:, ::-1])
    np.testing.assert_array_equal(slot[~valid], -1)
    assert np.all((slot[valid] >= 0) & (slot[valid] < wrench.shape[1]))
    slot = wrench.shape[1] - 1 - np.where(valid, slot, 0)
    env = np.arange(data.nenv)[:, None]
    record = np.concatenate((matched.sum(axis=-1, keepdims=True).astype(dtype), wrench[env, slot],
                             data.contact_dist[env, slot, None], data.contact_pos[env, slot]), axis=-1)
    record = np.where(valid[..., None], record, 0)
    width = record.shape[-1]
    for env, (state, case) in enumerate(zip(states, cases, strict=True)):
        expected = state.sensordata[:2 * width].reshape(2, width).copy()
        if case in ('base', 'swap'):
            assert expected[0, -3] == int(case == 'swap')
        if dtype == np.float32 and case in ('tie', 'zero'):
            alternatives = state.sensordata[2 * width:].reshape(2, width)
            scores = (alternatives[:, 1:4] ** 2).sum(axis=-1)
            assert scores[0] == scores[1]
            expected[0] = alternatives[np.argmin(abs(alternatives[:, -3] - record[env, 0, -3]))]
        assert_fields({'valid': valid[env], 'sensordata': record[env]},
                      {'valid': expected[:, 0] > 0, 'sensordata': expected}, 'sensor_acc', dtype=dtype)


@pytest.mark.parametrize('shape', [(7, 2, 0), (0, 2, 3), (1, 2, 3)])
def test_no_matches(shape):
    slot, valid = select(np.zeros(shape, bool), np.zeros((shape[0], shape[2], 6)))
    np.testing.assert_array_equal(slot, np.full(shape[:2], -1))
    np.testing.assert_array_equal(valid, np.zeros(shape[:2], bool))


def test_squared_euclidean_metric():
    wrench = np.array([[[6, 6, 0, 0, 0, 0], [8, 0, 0, 0, 0, 0], [5, 4, 4, 0, 0, 0]]], dtype=np.float32)
    slot, valid = select(np.ones((1, 1, 3), bool), wrench)
    np.testing.assert_array_equal(slot, [[0]])
    np.testing.assert_array_equal(valid, [[True]])
