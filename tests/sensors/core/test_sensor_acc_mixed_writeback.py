"""Reuse each backend's actual output across two post-solve snapshots."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from tests.runtime.test_boxstack_cg_step import metrics, mjref
from tests.runtime.test_contact_acc_sensor_boundaries import SENSORS, WRITERS, _interval, _solve
from tests.sensors.contact.test_contact_geometry_unreduced import _replay
from tests.support import fixtures as testing


def _model(order):
    sensors = ''.join(SENSORS[name] for name in order.split('-'))
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <default><geom contype="0" conaffinity="0" size=".25"/></default>
      <worldbody>
        <geom name="floor" type="plane" size="4 4 .125"/>
        <geom name="support" type="plane" size="4 4 .125"/>
        <body pos="-1 0 .1875"><freejoint/><geom name="left"/></body>
        <body pos="1 0 .21875"><freejoint/><geom name="right"/></body>
        <body pos="3 0 .1875"><freejoint/><geom name="other"/></body>
        <body name="rotor" pos="2 0 1">
          <joint name="drive" axis="1 2 2"/><geom size=".125" mass="1"/>
        </body>
      </worldbody>
      <contact><pair geom1="floor" geom2="left"/><pair geom1="floor" geom2="right"/>
        <pair geom1="support" geom2="other"/></contact>
      <actuator><motor joint="drive" gear="2"/></actuator>
      <sensor><clock/>{sensors}<clock/></sensor>
    </mujoco>''')


def _check_contacts(mjm, states, model, data):
    records = [mjref.contacts(mjm, state) for state in states]
    replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, record)
              for state, record in zip(states, records, strict=True)]
    match = metrics.match_contacts(mjm, records, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load().for_model('*'), data.dtype.name, data.dtype,
                                   replay=replay)
    assert match.results
    for result in match.results:
        assert result.ok, result.line()


@pytest.mark.parametrize('backend,dtype', [pytest.param('reference', np.float64, marks=pytest.mark.simulator),
                                           pytest.param('nki', np.float32, marks=pytest.mark.simulator),
                                           pytest.param('trn2', np.float32,
                                                        marks=(pytest.mark.simulator, pytest.mark.compiled))])
@pytest.mark.parametrize('order,nenv', [('joint-contact-frame', 7), ('frame-contact-joint', 129),
                                        ('contact-joint-frame', 1)])
def test_mixed_writeback(order, nenv, backend, dtype, tmp_path, record_property):
    from neuron_sim.sensors.core import sensor_acc_mixed_writeback
    from tests.support import kernel_contract_checks as _testing
    mjm = _model(order)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    states = [mujoco.MjData(mjm) for _ in range(nenv)]
    previous = -np.arange(1, 1 + nenv * mjm.nsensordata, dtype=dtype).reshape(nenv, -1)
    for env, state in enumerate(states):
        state.sensordata[:] = previous[env]
    contact = _interval(mjm, 'contact')
    if backend != 'reference':
        kernel = sensor_acc_mixed_writeback.build(model, (nenv + 127) // 128)
        record_property('sbuf_bytes', kernel.sbuf_peak)
    for step, control in enumerate((.31, -.53)):
        counts = np.resize(((2, 1, 2), (1, 0, 2))[step], nenv)
        for env, state in enumerate(states):
            _solve(mjm, state, dtype, counts[env], control * (env + 1))
        reference = np.stack([state.sensordata for state in states])
        previous.setflags(write=False)
        data = loader.put_data(mjm, states, model, dtype).replace(sensordata=previous)
        _check_contacts(mjm, states, model, data)
        numpy_ref = data
        for writer in WRITERS.values():
            # The contact writer is the test-support NumPy oracle (a callable); the other two are segments.
            if callable(writer):
                numpy_ref = writer(model, numpy_ref)
            else:
                numpy_ref = run_segment(model, numpy_ref, writer, device='reference')
        if backend == 'reference':
            actual = numpy_ref.sensordata
        else:
            actual = _replay(kernel, data, backend, tmp_path / str(step))
            _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': actual},
                                          {'sensordata': numpy_ref.sensordata})
            record_property(f'max_abs_reference_{step}', float(np.abs(actual - numpy_ref.sensordata).max()))
        testing.assert_fields({'sensordata': actual}, {'sensordata': reference}, 'sensor_acc', dtype=dtype)
        record_property(f'max_abs_c_{step}', float(np.abs(actual - reference).max()))
        np.testing.assert_array_equal(actual[:, [0, -1]], previous[:, [0, -1]])
        for name in ('joint', 'frame'):
            interval = _interval(mjm, name)
            assert np.all(actual[:, interval] != 0)
            assert np.all(actual[:, interval] != previous[:, interval])
        records = actual[:, contact].reshape(nenv, 2, 3)
        live = np.arange(2) < counts[:, None]
        assert np.all(records[live] != 0)
        np.testing.assert_array_equal(records[~live], 0)
        previous = actual
