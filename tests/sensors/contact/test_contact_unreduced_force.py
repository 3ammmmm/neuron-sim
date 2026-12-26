import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.sensors import contact_unreduced_force_writeback as numpy_ref
from tests.constraint.core.test_efc_jac import compile_program
from tests.sensors.contact.test_force_writeback import XML


def _run(kernel, data, backend, folder):
    from tests.support import kernel_contract_checks as _testing

    if backend == 'nki':
        with _testing.simulator_only():
            return kernel.simulate(data).sensordata
    folder.mkdir()
    args, = kernel.batches(data)
    raw, _, _ = compile_program(kernel, args, folder)
    return raw.reshape(-1, data.sensordata.shape[1])[:data.nenv]


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_force_frames(nenv, cone, backend, tmp_path, record_property):
    from neuron_sim.sensors.contact import contact_unreduced_force as device
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(XML.format(cone=cone))
    model = loader.put_model(mjm).cast(np.float32)
    kernel = device.build(model, (nenv + 127) // 128)
    states = [mujoco.MjData(mjm) for _ in range(nenv)]
    seed = (101 + np.arange(nenv * mjm.nsensordata, dtype=np.float32)).reshape(nenv, -1)
    previous = seed
    for env, state in enumerate(states):
        state.sensordata[:] = seed[env]
        state.qvel[::6] = np.array([.31, 0, -.71], dtype=np.float32) + env % 3

    def interval(name):
        sensor = mjm.sensor(name).id
        start = model.sensor_adr[sensor]
        return slice(start, start + model.sensor_dim[sensor])

    wide, short, reverse = map(interval, ('wide', 'short', 'reverse'))
    guards = np.ones(model.nsensordata, dtype=bool)
    guards[wide] = guards[short] = guards[reverse] = False
    max_c = max_reference = 0.
    for step in range(4):
        for env, state in enumerate(states):
            if step == 1:
                if env % 2 == 0:
                    state.efc_force[state.contact.efc_address[1]] += 63.7
            else:
                state.qpos[2] = np.float32(.6 if env % 2 == 0 and step == 3 else .18)
                state.qpos[16] = np.float32(.6 if env % 2 == 0 and step >= 2 else .21)
                mujoco.mj_forwardSkip(mjm, state, mujoco.mjtStage.mjSTAGE_NONE, 1)
            state.efc_force[:] = state.efc_force.astype(np.float32)
            for contact in state.contact:
                contact.friction[:] = contact.friction.astype(np.float32)
            mujoco.mj_sensorAcc(mjm, state)
        data = loader.put_data(mjm, states, model, np.float32).replace(sensordata=previous)
        if step == 0:
            slots = np.flatnonzero(data.contact_cand[0] >= 0)
            np.testing.assert_array_equal(slots, [1, 2])
            assert data.contact_cand[0, slots[0]] > data.contact_cand[0, slots[1]]
        expected = numpy_ref.run(model, data).sensordata
        reference = np.stack([state.sensordata for state in states])
        actual = _run(kernel, data, backend, tmp_path / str(step))

        _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual}, {'sensordata': expected})
        testing.assert_fields({'sensordata': actual}, {'sensordata': reference}, 'sensor_acc', dtype=np.float32)
        max_c = max(max_c, float(np.abs(actual - reference).max()))
        max_reference = max(max_reference, float(np.abs(actual - expected).max()))
        np.testing.assert_array_equal(actual[:, guards].view(np.uint32), seed[:, guards].view(np.uint32))
        records = actual[:, wide].reshape(nenv, 3, 3)
        np.testing.assert_array_equal(actual[:, short], records[:, 0])
        np.testing.assert_array_equal(actual[:, reverse][:, :3], records[:, 1] * [1, 1, -1])
        np.testing.assert_array_equal(records[:, 2], 0)
        if step == 0:
            assert np.all(records[:, 1, 2] != 0)
            assert np.all(np.any(records[:, 0] != records[:, 1], axis=-1))
        elif step == 1:
            changed = np.any(records != previous[:, wide].reshape(records.shape), axis=2)
            np.testing.assert_array_equal(changed, (np.arange(nenv)[:, None] % 2 == 0) & (np.arange(3) == 1))
        else:
            np.testing.assert_array_equal(records[::2, 1 if step == 2 else 0:], 0)
            assert np.all(records[1::2, 1, 0] > 0)
        previous = actual
    record_property('sbuf_bytes', kernel.sbuf_peak)
    record_property('max_abs_c', max_c)
    record_property('max_abs_reference', max_reference)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_contact_without_active_rows(backend, tmp_path):
    from neuron_sim.sensors.contact import contact_unreduced_force as device
    from tests.support import kernel_contract_checks as _testing

    xml = XML.format(cone='pyramidal').replace('friction=', 'margin=".04" gap=".04" friction=')
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm).cast(np.float32)
    state = mujoco.MjData(mjm)
    state.qpos[2] = np.float32(.34)
    seed = 200 + np.arange(mjm.nsensordata, dtype=np.float32)
    state.sensordata[:] = seed
    mujoco.mj_forwardSkip(mjm, state, mujoco.mjtStage.mjSTAGE_NONE, 1)
    assert list(state.contact.efc_address) == [-1, 0]
    state.efc_force[:] = state.efc_force.astype(np.float32)
    for contact in state.contact:
        contact.friction[:] = contact.friction.astype(np.float32)
    mujoco.mj_sensorAcc(mjm, state)
    data = loader.put_data(mjm, [state], model, np.float32)
    data = data.replace(efc_force=np.where(data.efc_active, data.efc_force, np.nan), sensordata=seed[None])
    actual = _run(device.build(model), data, backend, tmp_path / 'gap')
    expected = numpy_ref.run(model, data).sensordata
    _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual}, {'sensordata': expected})
    testing.assert_fields({'sensordata': actual}, {'sensordata': state.sensordata[None]},
                          'sensor_acc', dtype=np.float32)
    start = model.sensor_adr[mjm.sensor('wide').id]
    np.testing.assert_array_equal(actual[0, start:start + 3], 0)
    assert actual[0, start + 3] > 0
