from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.support.sensors import contact_sensor_unreduced_geometry as numpy_ref
from tests.support import compiled

XML = '''<mujoco><default><geom contype="0" conaffinity="0"/></default><worldbody>
  <geom name="floor" type="plane" size="8 8 1"/>
  <body pos="-4 0 0"><joint type="slide" name="lift"/><geom name="probe" size=".25"/></body>
  <geom name="base" type="plane" size="8 8 1"/>
  <body pos="1 0 0"><joint type="slide"/><geom name="a" size=".25"/></body>
  <body pos="3 0 0"><joint type="slide"/><geom name="b" size=".25"/></body>
  <body pos="5 0 0"><joint type="slide"/><geom name="c" size=".25"/></body>
</worldbody><contact>
  <pair geom1="base" geom2="probe" condim="1"/><pair geom1="floor" geom2="a" condim="3"/>
  <pair geom1="floor" geom2="b" condim="4"/><pair geom1="floor" geom2="c" condim="1"/>
</contact><sensor>
  <contact geom1="probe" reduce="mindist" data="dist"/>
  <contact name="target" geom2="floor" reduce="none" num="2" data="dist pos normal"/>
  <contact name="witness" geom1="base" geom2="probe" num="1" data="pos normal"/>
  <contact geom1="floor" data="force"/><jointvel joint="lift"/>
</sensor></mujoco>'''


def _replay(kernel, data, backend, folder):
    from tests.support import kernel_contract_checks as _testing

    if backend == 'nki':
        with _testing.simulator_only():
            return kernel.simulate(data).sensordata
    folder.mkdir()
    args, = kernel.batches(data)
    compile_trn2 = compiled.namespace()['compile_trn2']
    neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return output.reshape(-1, data.sensordata.shape[1])[:data.nenv]


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frames(nenv, backend, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.contact import contact_geometry_unreduced as device

    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm)
    states = [mujoco.MjData(mjm) for _ in range(nenv)]
    kernel = device.build(model, (nenv + 127) // 128)
    previous = (101 + np.arange(nenv * model.nsensordata, dtype=np.float32)).reshape(nenv, -1)
    sentinel = previous.copy()
    intervals = []
    guards = np.ones(model.nsensordata, dtype=bool)
    for name in ('target', 'witness'):
        sensor = mjm.sensor(name).id
        start = mjm.sensor_adr[sensor]
        interval = slice(start, start + mjm.sensor_dim[sensor])
        guards[interval] = False
        intervals.append(interval)
    assert intervals[0].stop == intervals[1].start
    heights = ((.12, .16, .20), (.50, .13, .52), (.50, .51, .52))
    max_error = 0.
    for step in range(3):
        phases = (step + np.arange(nenv)) % 3
        for env, state in enumerate(states):
            state.qpos[:] = np.asarray((.10 + .0001 * env + .01 * step, *heights[phases[env]]), dtype=np.float32)
            mujoco.mj_kinematics(mjm, state)
        data = contact_assemble.run(model, loader.put_data(mjm, states, model, np.float32)).replace(sensordata=previous)
        live = data.contact_cand >= 0
        for env in np.flatnonzero(phases == 1):
            used = np.flatnonzero(live[env])
            assert len(used) == 2 and used[-1] > used[0] + 1
        expected = numpy_ref.run(model, data).sensordata
        actual = _replay(kernel, data, backend, tmp_path / str(step))
        np.testing.assert_array_equal(actual[:, guards].view(np.uint32), sentinel[:, guards].view(np.uint32))
        for env, state in enumerate(states):
            mujoco.mj_forward(mjm, state)
            for interval in intervals:
                got, want = actual[env, interval], state.sensordata[interval]
                testing.assert_fields({'sensordata': got}, {'sensordata': want}, 'sensor_pos', dtype=np.float32)
                max_error = max(max_error, float(np.max(np.abs(got - want))))
            tags = ((1, 3), (3,), ())[phases[env]]
            records = actual[env, intervals[0]].reshape(2, 7)
            np.testing.assert_array_equal(records[:len(tags), 1], tags)
            np.testing.assert_array_equal(records[len(tags):], 0)
        _testing.assert_kernel_fields('sensor_pos', '*', {'sensordata': actual}, {'sensordata': expected})
        previous = actual


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_retained_sources_move(backend, tmp_path):
    from neuron_sim.sensors.contact import contact_geometry_unreduced as device

    xml = XML.replace('<worldbody>', '<custom><numeric name="max_contact_points" data="3"/></custom><worldbody>')
    mjm = mujoco.MjModel.from_xml_string(xml.replace('condim="3"', 'condim="1"').replace('condim="4"', 'condim="1"'))
    model = loader.put_model(mjm)
    states = [mujoco.MjData(mjm) for _ in range(2)]
    for state, heights in zip(states, ((.10, .15, .12, .20), (.13, .11, .12, .21)), strict=True):
        state.qpos[:] = np.asarray(heights, dtype=np.float32)
        mujoco.mj_kinematics(mjm, state)
    data = contact_assemble.run(model, loader.put_data(mjm, states, model, np.float32))
    assert data.contact_cand.shape == (2, 3)
    assert len(set(data.contact_cand[0])) == 3
    np.testing.assert_array_equal(np.sort(data.contact_cand[0]), np.sort(data.contact_cand[1]))
    assert not np.array_equal(data.contact_cand[0], data.contact_cand[1])
    actual = _replay(device.build(model), data, backend, tmp_path / 'capped')
    for env, state in enumerate(states):
        mujoco.mj_forward(mjm, state)
        assert state.ncon == 4
        for name in ('target', 'witness'):
            sensor = mjm.sensor(name).id
            start = model.sensor_adr[sensor]
            interval = slice(start, start + model.sensor_dim[sensor])
            testing.assert_fields({'sensordata': actual[env, interval]}, {'sensordata': state.sensordata[interval]},
                                  'sensor_pos', dtype=np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('flags', ['', '<flag contact="disable"/>', '<flag sensor="disable"/>'])
def test_stable_pair_and_guards(flags):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.contact import contact_geometry_unreduced as device

    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option>{flags}</option><worldbody>
      <geom name="floor" type="plane" size="2 2 1"/>
      <body pos="0 0 .20" euler="4 2 0"><freejoint/><geom type="box" size=".4 .4 .35"/></body>
      </worldbody><sensor><clock/><contact name="target" data="pos" num="2"/>
      <contact geom1="floor" data="pos" reduce="mindist"/></sensor></mujoco>''')
    model = loader.put_model(mjm)
    state = mujoco.MjData(mjm)
    state.qpos[:] = state.qpos.astype(np.float32)
    mujoco.mj_forward(mjm, state)
    data = loader.put_data(mjm, [state], model, np.float32)
    seed = (101 + np.arange(model.nsensordata, dtype=np.float32))[None, :]
    with _testing.simulator_only():
        actual = device.build(model).simulate(data.replace(sensordata=seed)).sensordata
    sensor = mjm.sensor('target').id
    start = model.sensor_adr[sensor]
    interval = slice(start, start + model.sensor_dim[sensor])
    expected = seed.astype(np.float64)
    if 'sensor=' not in flags:
        expected[:, interval] = state.sensordata[interval]
    testing.assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_pos', dtype=np.float32)
    if not flags:
        assert state.ncon > 2
        assert np.unique(actual[:, interval].reshape(2, 3), axis=0).shape[0] == 2
    np.testing.assert_array_equal(actual[:, :start], seed[:, :start])
    np.testing.assert_array_equal(actual[:, interval.stop:], seed[:, interval.stop:])
