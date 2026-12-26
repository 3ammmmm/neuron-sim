# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: paired local-force witness.

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.types import SensorType
from tests.constraint.core.test_efc_jac import compile_program
from tests.sensors.contact.test_contact_sensor_reversed_pair import write_pair


def caller(sensors, width, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact import opposite_contact_readings as device

    cx = _conv.Context(group)
    cx.fields['sensordata'] = cx.temp(width, 1)
    inputs = cx.temp(1, 2, nl.int32), cx.temp(1, 1), cx.temp(1, 3), cx.temp(2, 3)
    resident = cx.live
    device.emit(cx, sensors, *inputs)
    assert cx.live == resident and cx.instructions['DMA'] == 0
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(sensordata, geom, valid, force, axes):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((sensordata, geom, valid, force, axes)):
            nisa.dma_copy(dst=slots[index], src=field)
        device.execute_ops(slots, ops)
        out = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[0])
        return out

    names = ('sensordata', 'geom', 'valid', 'force', 'axes')
    cx.instructions['DMA'] += len(names) + 1
    return _conv.Kernel('opposite_contact_readings', names, names[:1], group, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], (np.float32, np.int32, np.float32, np.float32, np.float32))


def samples(swapped):
    first = '<contact geom1="floor" geom2="ball" data="force normal tangent"/>'
    second = '<contact geom1="ball" geom2="floor" data="force normal tangent"/>'
    if swapped:
        first, second = second, first
    mjm = mujoco.MjModel.from_xml_string(f'''
    <mujoco><worldbody>
      <geom name="other" pos="0 0 1" size=".1"/>
      <geom name="floor" type="plane" size="2 2 .1" zaxis=".3 .4 1"/>
      <body><freejoint/><geom name="ball" size=".1"/></body>
    </worldbody><sensor><user dim="1"/>{first}<user dim="4"/>{second}<user dim="2"/></sensor></mujoco>''')
    normal = np.array([.3, .4, 1.])
    loaded = .099 * normal / np.linalg.norm(normal)
    states = []
    for position, load in [(loaded, -35), ([0, 0, 1.199], -22), ([0, 0, 2], -11), (loaded, -9)]:
        state = mujoco.MjData(mjm)
        state.qpos[:3] = np.asarray(position, dtype=np.float32)
        state.qfrc_applied[:3] = np.array([3.123, -2.456, load], dtype=np.float32)
        mujoco.mj_forward(mjm, state)
        state.contact.frame[:] = state.contact.frame.astype(np.float32)
        state.efc_force[:] = state.efc_force.astype(np.float32)
        mujoco.mj_sensorAcc(mjm, state)
        states.append(state)
    assert [state.ncon for state in states] == [1, 1, 0, 1]
    model = put_model(mjm)
    data = put_data(mjm, states, model, np.float32)
    sensors = table(model, (SensorType.CONTACT,))
    valid = data.contact_cand >= 0
    slot = valid.argmax(axis=1)
    index = (np.arange(len(states)), slot)
    geom = data.contact_geom[index]
    force = contact_force(model, data)[index][:, :3]
    axes = data.contact_frame[index][:, :2]
    geom[2], force[2], axes[2] = geom[0], force[0], axes[0]
    numpy_ref = write_pair(model, data).sensordata
    mujoco_reference = np.stack([state.sensordata for state in states])
    start = sensors.sensor_adr[0]
    assert np.all(mujoco_reference[[0, 3], start:start + 3] != 0) and mujoco_reference[0, start] != mujoco_reference[3, start]
    return sensors, (geom, valid.any(axis=1), force, axes), numpy_ref, mujoco_reference


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('swapped', [False, True], ids=['forward-first', 'reverse-first'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_opposite_readings(nenv, swapped, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    sensors, inputs, numpy_ref, mujoco_reference = samples(swapped)
    width = numpy_ref.shape[1]
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group) % len(numpy_ref)
    initial = (1000 + np.arange(len(lanes) * width, dtype=np.float32)).reshape(-1, width)
    kernel = caller(sensors, width, group)
    fields = (initial, *(field[lanes] for field in inputs))
    args = [field.astype(dtype).reshape(shape) for field, shape, dtype in
            zip(fields, kernel.shapes, kernel.dtypes, strict=True)]
    if compiled:
        result, seconds, _ = compile_program(kernel, args, tmp_path / 'compiled')
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel.function)(*args)
    assert result.shape == (128, group, width, 1)
    actual = result.reshape(-1, width)[:nenv]
    guard = ~np.isin(np.arange(width), sensors.address)
    np.testing.assert_array_equal(actual[:, guard], initial[:nenv, guard])
    want_reference, want_c = numpy_ref[lanes[:nenv]], mujoco_reference[lanes[:nenv]]
    for expected in (want_reference, want_c):
        expected[:, guard] = initial[:nenv, guard]
    got = {'sensordata': actual}
    _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': want_reference})
    testing.assert_fields(got, {'sensordata': want_c}, 'sensor_acc', dtype=np.float32)
