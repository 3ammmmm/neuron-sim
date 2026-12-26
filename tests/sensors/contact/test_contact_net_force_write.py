"""The net contact force cutoff case with disjoint write intervals."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.core.sensor.reference import run_family
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.types import SensorType
from tests.sensors.contact.test_contact_net_cutoff import net_readings


def _probe(group, sensors, count, width):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.sensors.contact import contact_net_force_write as write
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    target = cx.fields['sensordata'] = cx.temp(width, 1)
    geom = cx.temp(count, 2, nl.int32)
    selected = cx.temp(len(sensors.sensor_id), count)
    frame, force = cx.temp(count, 9), cx.temp(count, 6)
    before = cx.live
    write.emit(cx, sensors, geom, selected, frame, force)
    assert cx.live == before and cx.instructions['DMA'] == 0
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    dest = target.slot

    @nki.jit
    def kernel(initial, geom, selected, frame, force):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((initial, geom, selected, frame, force)):
            nisa.dma_copy(dst=slots[index], src=source)
        write.execute_ops(slots, ops)
        out = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[dest])
        return out

    return kernel, cx.peak


def _samples(cancel):
    box_z = .3125 if cancel else -.0625
    scene = mujoco.MjModel.from_xml_string(f'''
        <mujoco><option cone="elliptic"/><worldbody>
          <geom type="plane" size="1 1 .125"/>
          <geom type="box" size="1 1 .0625" pos="0 0 {box_z}"/>
          <body pos="0 0 .125"><freejoint/><geom name="ball" size=".15625"/></body>
        </worldbody><sensor>
          <clock/><contact name="raw" geom1="ball" reduce="netforce" data="force"/>
          <clock/><contact name="positive" geom1="ball" reduce="netforce" data="force" cutoff="4"/>
          <clock/>
        </sensor></mujoco>''')
    model = put_model(scene)
    sensors = table(model, (SensorType.CONTACT,), 3)
    states, initial = [], []
    for index, load in enumerate((2.17, 3.41, None)):
        state = mujoco.MjData(scene)
        if load is None:
            state.qpos[2] = 3
        mujoco.mj_forward(scene, state)
        assert state.ncon == (0 if load is None else 2)
        if state.ncon:
            np.testing.assert_array_equal((state.contact.geom == scene.geom('ball').id).sum(axis=0), [1, 1])
            state.contact.frame[:] = state.contact.frame.astype(np.float32)
            for record in state.contact:
                assert record.dim == 3 and record.efc_address >= 0
                state.efc_force[record.efc_address:record.efc_address + 3] = (np.float32(load), 0, 0)
        state.sensordata[:] = 100 * (1 + index) + np.arange(scene.nsensordata)
        state.sensordata[sensors.address] = np.nan
        initial.append(state.sensordata.astype(np.float32))
        mujoco.mj_sensorAcc(scene, state)
        raw = state.sensor('raw').data
        np.testing.assert_array_equal(raw, state.sensor('positive').data)
        if cancel or load is None:
            np.testing.assert_array_equal(raw, 0)
        else:
            assert 0 < load < 4 < abs(raw[2])
        states.append(state)
    data = put_data(scene, states, model, np.float32).replace(sensordata=np.stack(initial))
    selected = match(sensors, data.contact_geom, data.contact_cand >= 0)
    numpy_ref = run_family(model, data, 3, {SensorType.CONTACT: net_readings}).sensordata
    duplicate = np.flatnonzero(selected[0, 0])[0]
    slots = np.r_[np.arange(selected.shape[-1]), duplicate]
    selected = np.pad(selected, ((0, 0), (0, 0), (0, 1)))
    inputs = (data.sensordata[..., None], data.contact_geom[:, slots], selected.astype(np.float32),
              data.contact_frame.reshape(*data.contact_dist.shape, 9)[:, slots], contact_force(model, data)[:, slots])
    return sensors, inputs, numpy_ref, np.stack([state.sensordata for state in states])


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('cancel', [True, False], ids=['cancel', 'add'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_net_force_write(nenv, cancel, compiled, tmp_path, monkeypatch):
    import nki

    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    sensors, inputs, numpy_ref, reference = _samples(cancel)
    group = (nenv + 127) // 128
    lanes = np.arange(nenv) % len(reference)
    padded = np.pad(lanes, (0, 128 * group - nenv))
    args = [field[padded].reshape(128, group, *field.shape[1:]) for field in inputs]
    width = reference.shape[-1]
    kernel, peak = _probe(group, sensors, inputs[1].shape[1], width)
    if compiled:
        from tests.support.compiled import compile_trn2

        neff, out = compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            out = nki.simulate(kernel)(*args)
    assert out.shape == (128, group, width, 1) and out.dtype == np.float32
    actual = out.reshape(-1, width)[:nenv]
    tolerances = metrics.Tolerances.load().for_model('*')
    for level, expected in (('kernel', numpy_ref), ('float32', reference)):
        bounds = tolerances.lookup('sensor_acc', 'sensordata', level)
        checked = metrics.check_array('sensordata', actual, expected[lanes].astype(np.float64), *bounds, np.float32)
        assert checked.ok and checked.n == actual.size, checked.line()
    raw, positive = sensors.address.reshape(2, 3)
    np.testing.assert_array_equal(actual[:, raw], actual[:, positive])
    neighbors = np.setdiff1d(np.arange(width), sensors.address)
    np.testing.assert_array_equal(actual[:, neighbors], inputs[0][lanes][:, neighbors, 0])
