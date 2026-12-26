"""Recover sensor write sets independently from the compiled MJCF declarations."""

from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.sensors.core.sensor import static as sensor
from neuron_sim.sensors.core.sensor_output_bindings import build
from neuron_sim.sensors.core.sensor_pos_scalar import static as scalar


def _scene(sensors):
    return mj.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom type="plane" name="floor" size="2 2 .1"/>
      <body><joint name="rail" type="slide"/><geom name="ball" size=".1"/>
      <site name="tip" size=".2"/></body></worldbody>
      <actuator><motor name="drive" joint="rail"/></actuator>
      <sensor>{sensors}</sensor></mujoco>''')


def test_empty():
    model = loader.put_model(_scene(''))
    assert build(model, loader.make_data(model, 3)) == ()


@pytest.mark.parametrize('env', [-1, 129])
def test_reject_outside_batch(env):
    model = loader.put_model(_scene('<clock/>'))
    item, = build(model, loader.make_data(model, 129))
    with pytest.raises(ValueError, match='outside batch'):
        item.interval(env)


@pytest.mark.simulator
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('nenv,dtype', [(1, np.float64), (7, np.float32), (129, np.float32), (257, np.float32)])
def test_interleaved_write_sets(reverse, nenv, dtype):
    from neuron_sim.sensors.contact.sensor_contact import kernel as sensor_contact
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    from neuron_sim.sensors.core.sensor_acc_scalar import kernel as sensor_acc_scalar
    from neuron_sim.sensors.core.sensor_pos_frame import kernel as sensor_pos_frame
    from neuron_sim.sensors.core.sensor_pos_scalar import kernel as sensor_pos_scalar
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as sensor_vel_frame
    from neuron_sim.sensors.core.sensor_vel_scalar import kernel as sensor_vel_scalar
    CHANNELS = (
        ('<force site="tip" cutoff=".25"/>', sensor_acc_frame),
        ('<jointpos joint="rail" cutoff=".375"/>', sensor_pos_scalar),
        ('<gyro site="tip"/>', sensor_vel_frame),
        ('<fromto geom1="floor" geom2="ball" cutoff="2"/>', _sensor),
        ('<actuatorfrc actuator="drive" cutoff=".75"/>', sensor_acc_scalar),
        ('<framequat objtype="site" objname="tip"/>', sensor_pos_frame),
        ('<jointvel joint="rail"/>', sensor_vel_scalar),
        ('<force site="tip" cutoff=".5"/>', sensor_acc_frame),
        ('<jointpos joint="rail"/>', sensor_pos_scalar),
        ('<contact geom1="floor" reduce="netforce" data="force torque"/>', sensor_contact),
        ('<framepos objtype="site" objname="tip" cutoff=".125"/>', sensor_pos_frame),
    )
    channels = CHANNELS[::-1] if reverse else CHANNELS
    engine = _scene(''.join(xml for xml, _ in channels))
    model = loader.put_model(engine).cast(dtype)
    states = [mj.MjData(engine) for _ in range(nenv)]
    expected = np.arange(nenv * engine.nsensordata, dtype=dtype).reshape(nenv, -1)
    for state, row in zip(states, expected, strict=True):
        state.sensordata[:] = row
    data = loader.put_data(engine, states, model, dtype)
    bindings = build(model, data)
    assert len(bindings) == engine.nsensor
    coverage = np.zeros(expected.size, dtype=int)
    for sensor_id, (_, kernel) in enumerate(channels):
        item = bindings[sensor_id]
        assert item.sensor_id == sensor_id
        assert item.port is kernel.BINDING
        assert item.port.writes == ('sensordata',)
        assert item.sensor_needstage == engine.sensor_needstage[sensor_id]
        assert item.env_stride == engine.nsensordata
        start, width = int(engine.sensor_adr[sensor_id]), int(engine.sensor_dim[sensor_id])
        assert (item.sensor_adr, item.sensor_dim) == (start, width)
        assert (item.records is not None) == (kernel is sensor_contact)
        for env in range(nenv):
            first = env * engine.nsensordata + start
            assert item.interval(env) == (first, first + width)
            coverage[slice(*item.interval(env))] += 1
    np.testing.assert_array_equal(coverage, 1)
    np.testing.assert_array_equal(data.sensordata, expected, strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cutoff_by_sensor_not_object(dtype):
    engine = _scene('''<gyro site="tip" cutoff=".11"/><gyro site="tip"/>
        <touch site="tip" cutoff=".15"/><gyro site="tip" cutoff=".33"/>
        <framequat objtype="site" objname="tip"/><framexaxis objtype="site" objname="tip"/>
        <contact data="dist"/><fromto geom1="floor" geom2="ball" cutoff="2"/>''')
    engine.sensor_cutoff[4:7] = [.04, .05, .06]
    bindings = build(loader.put_model(engine).cast(dtype))
    modes = ('real', 'none', 'positive', 'real', 'none', 'none', 'none', 'none')
    for sensor_id, (item, mode) in enumerate(zip(bindings, modes, strict=True)):
        assert item.cutoff_source == ('sensor_cutoff', sensor_id)
        assert item.sensor_cutoff == float(dtype(engine.sensor_cutoff[sensor_id]))
        assert item.cutoff_mode == mode


@pytest.mark.parametrize('mode,reduction,num,fields,stage,columns', [
    ('none', 0, 3, 'pos normal', 1, (8, 9, 10, 11, 12, 13)),
    ('mindist', 1, 2, 'dist linvel', 2, (7, 17, 18, 19)),
    ('maxforce', 2, 2, 'found dist', 3, (0, 7)),
    ('netforce', 3, 1, 'force torque', 3, (1, 2, 3, 4, 5, 6)),
])
def test_dynamic_records(mode, reduction, num, fields, stage, columns):
    engine = _scene(f'''<clock/><contact geom1="floor" reduce="{mode}" num="{num}" data="{fields}"/>
        <jointvel joint="rail"/><contact geom1="ball" reduce="{mode}" data="found"/>
        <contact geom1="floor" reduce="{mode}" data="dist"/>''')
    model = loader.put_model(engine)
    data = loader.make_data(model, 2)
    bindings = build(model, data)
    item = bindings[1]
    assert item.sensor_needstage == stage == engine.sensor_needstage[1]
    assert item.sensor_dim == num * len(columns) == engine.sensor_dim[1]
    record = item.records
    assert (record.reduction, record.num, record.columns) == (reduction, num, columns)
    assert record.valid_source == ('contact_cand', 'contact_geom')
    assert (record.group, bindings[3].records.group, bindings[4].records.group) == (0, 1, 0)
    assert bindings[4].records.num == 1
    assert bindings[4].records.columns == (7,)
    data.contact_cand[1] = 0
    assert build(model, data) == bindings


def test_contact_volume_sources():
    item, = build(loader.put_model(_scene('<contact site="tip" data="dist"/>')))
    assert item.records.valid_source == ('contact_cand', 'contact_geom', 'contact_pos', 'site_xpos', 'site_xmat')


@pytest.mark.parametrize('column,row,value', [
    ('sensor_adr', 0, -1), ('sensor_adr', 1, 2), ('sensor_adr', 2, 5),
    ('sensor_dim', 0, 0), ('sensor_dim', 1, -1), ('sensor_dim', 2, 4),
    ('sensor_needstage', 0, 1), ('sensor_needstage', 1, 3), ('sensor_needstage', 2, 2),
])
def test_reject_bad_declarations(column, row, value):
    engine = _scene('<gyro site="tip"/><clock/><force site="tip"/>')
    getattr(engine, column)[row] = value
    with pytest.raises(ValueError, match='interval|stage'):
        build(loader.put_model(engine))


def test_width_mismatch_even_when_dense():
    engine = _scene('<gyro site="tip"/><clock/>')
    engine.sensor_dim[:] = 2, 2
    engine.sensor_adr[1] = 2
    with pytest.raises(ValueError, match='packed layout'):
        build(loader.put_model(engine))


@pytest.mark.parametrize('column,value', [(0, 8), (1, 4), (2, 2)])
def test_contact_record_mismatch(column, value):
    engine = _scene('<contact data="force torque"/>')
    engine.sensor_intprm[0, column] = value
    with pytest.raises(ValueError, match='CONTACT'):
        build(loader.put_model(engine))


def test_contact_stage_mismatch():
    engine = _scene('<contact reduce="maxforce" data="dist"/>')
    engine.sensor_needstage[0] = 1
    with pytest.raises(ValueError, match='CONTACT stage'):
        build(loader.put_model(engine))


@pytest.mark.parametrize('width', [2, 3, 4])
def test_reject_misaligned_batch(width):
    model = loader.put_model(_scene('<gyro site="tip"/>'))
    data = loader.make_data(model, 129)
    buffer = np.zeros((129, 4))[:, :width]
    with pytest.raises(ValueError, match='batch layout'):
        build(model, data.replace(sensordata=buffer))


def test_wrong_kernel_port(monkeypatch):
    monkeypatch.setattr(scalar, 'BINDING', replace(scalar.BINDING, writes=('time',)))
    with pytest.raises(ValueError, match='port'):
        build(loader.put_model(_scene('<clock/>')))


@pytest.mark.parametrize('field', ['address', 'component_cutoff'])
def test_reject_mispacked_components(monkeypatch, field):
    model = loader.put_model(_scene('<gyro site="tip" cutoff=".2"/><gyro site="tip" cutoff=".5"/>'))
    original = sensor.table

    def corrupt(*args):
        packed = original(*args)
        return replace(packed, **{field: getattr(packed, field)[::-1]})

    monkeypatch.setattr(sensor, 'table', corrupt)
    with pytest.raises(ValueError, match='packed layout|cutoff'):
        build(model)
