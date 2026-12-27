"""Independent C references for shared sensor layout and frame utilities.

Then each inline operation gets its own NKI invocation and independent reference.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.sensors.core.sensor import reference as _sensor
from neuron_sim.sensors.core.sensor import reference as numpy_ref
from neuron_sim.sensors.core.sensor import static as sensor
from neuron_sim.sensors.core.sensor_acc_frame import reference as sensor_acc_frame
from neuron_sim.sensors.core.sensor_pos_frame import reference as sensor_pos_frame
from neuron_sim.sensors.core.sensor_vel_frame import reference as sensor_vel_frame
from neuron_sim.types import DisableBit, ObjType, SensorType
from tests.support import compiled
from tests.support import fixtures as testing


XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="body" pos=".2 -.3 1" euler=".2 .3 -.4">
      <joint name="joint" type="hinge" axis="1 2 3"/>
      <inertial pos=".1 .2 -.1" euler=".4 -.3 .2" mass="1" diaginertia=".1 .2 .25"/>
      <geom name="geom" type="box" size=".1 .2 .3" pos=".2 -.1 .3" euler=".3 -.2 .6"/>
      <site name="site" pos="-.2 .4 .1" euler="-.3 .4 .2"/>
      <camera name="camera" pos=".1 .3 .5" euler=".5 .2 -.1"/>
      <camera name="tracking" mode="targetbody" target="target" pos=".1 .3 .5"/>
    </body>
    <body name="target" pos="2 3 4"><geom name="far" size=".1"/></body>
  </worldbody>
  <sensor>
    <jointvel joint="joint" cutoff=".3"/>
    <framepos objtype="site" objname="site" reftype="body" refname="body" cutoff=".2"/>
    <jointpos joint="joint" cutoff=".25"/>
    <framexaxis objtype="geom" objname="geom"/>
    <jointvel joint="joint"/>
    <rangefinder site="site" cutoff=".4"/>
    <framequat objtype="body" objname="body"/>
    <fromto geom1="geom" geom2="far" cutoff="10"/>
    <contact geom1="geom" geom2="far" num="1" data="force" cutoff=".1"/>
  </sensor>
</mujoco>
"""


def setup(dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string(XML)
    sources = testing.states(mjm, nenv, seed=23)
    for index, source in enumerate(sources):
        source.qpos[0] = (-1 if index % 2 else 1) * (.7 + index * .01)
        source.qvel[0] = (-1 if index % 2 else 1) * (1.1 + index * .01)
        mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    return mjm, sources, model, data


def close(actual, expected, dtype, segment="sensor_pos"):
    testing.assert_fields({"sensordata": actual}, {"sensordata": expected}, segment, dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_table(dtype):
    mjm, _, model, _ = setup(dtype, 1)
    kinds = (SensorType.JOINTVEL, SensorType.FRAMEPOS, SensorType.JOINTPOS)
    layout = sensor.table(model, reversed(kinds))
    assert layout is sensor.table(model, (*kinds, kinds[0]))
    np.testing.assert_array_equal(layout.sensor_id, [0, 1, 2, 4])
    np.testing.assert_array_equal(layout.address, [0, 1, 2, 3, 4, 8])
    for name in ("type", "objtype", "objid", "reftype", "refid", "adr", "dim", "cutoff", "datatype"):
        column = getattr(layout, "sensor_" + name)
        np.testing.assert_array_equal(column, getattr(mjm, "sensor_" + name)[layout.sensor_id].astype(column.dtype))
        assert not column.flags.writeable
    assert layout.sensor_cutoff.dtype == dtype
    assert not layout.address.flags.writeable
    assert not layout.component.flags.writeable
    np.testing.assert_array_equal(sensor.table(model, kinds, 1).sensor_id, [1, 2])
    assert len(sensor.table(model, ()).address) == 0
    assert sensor.table(model.cast(np.float64 if dtype == np.float32 else np.float32), kinds) is not layout
    flattened = [kind for family in sensor.FAMILIES.values() for kind in family]
    assert len(flattened) == len(set(flattened)) == len(SensorType)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_put(dtype, nenv):
    _, _, model, data = setup(dtype, nenv)
    before = data.sensordata.copy()
    layout = sensor.table(model, (SensorType.JOINTVEL, SensorType.JOINTPOS))
    values = np.full((nenv, 3), -2, dtype=dtype)
    result = _sensor.put(data, layout, values)
    expected = before.copy()
    expected[:, [0, 4, 8]] = -2
    np.testing.assert_array_equal(result.sensordata, expected)
    np.testing.assert_array_equal(data.sensordata, before)
    assert result.qpos is data.qpos
    assert not np.shares_memory(result.sensordata, data.sensordata)
    empty = sensor.table(model, ())
    np.testing.assert_array_equal(_sensor.put(data, empty, np.empty((nenv, 0), dtype=dtype)).sensordata, before)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cutoff_c(dtype):
    mjm, sources, model, data = setup(dtype, 7)
    original = mjm.sensor_cutoff.copy()
    mjm.sensor_cutoff[:] = 0
    for source in sources:
        mujoco.mj_forward(mjm, source)
    raw = np.stack([source.sensordata.copy() for source in sources]).astype(dtype)
    mjm.sensor_cutoff[:] = original
    layout = sensor.table(model, (SensorType.JOINTPOS, SensorType.JOINTVEL, SensorType.FRAMEPOS,
                                  SensorType.RANGEFINDER, SensorType.FRAMEXAXIS, SensorType.FRAMEQUAT))
    actual = _sensor.apply_cutoff(layout, raw[:, layout.address])
    close(actual, data.sensordata[:, layout.address], dtype)
    assert actual.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cutoff_positive_c(dtype):
    mjm = mujoco.MjModel.from_xml_string('''
      <mujoco><sensor>
        <user dim="3" needstage="pos" datatype="positive" cutoff=".5"/>
        <user dim="3" needstage="pos" datatype="real" cutoff=".5"/>
      </sensor></mujoco>''')
    source = mujoco.MjData(mjm)
    raw = np.array([[-3, .2, 3, -3, .2, 3]], dtype=dtype)
    def user_sensor(model, data, stage):
        data.sensordata[:] = raw[0]
    previous = mujoco.get_mjcb_sensor()
    try:
        mujoco.set_mjcb_sensor(user_sensor)
        mujoco.mj_sensorPos(mjm, source)
    finally:
        mujoco.set_mjcb_sensor(previous)
    model = loader.put_model(mjm).cast(dtype)
    layout = sensor.table(model, (SensorType.USER,))
    actual = _sensor.apply_cutoff(layout, raw)
    close(actual, source.sensordata[None], dtype)
    assert actual[0, 0] == -3


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cutoff_exempt_and_boundaries(dtype):
    _, _, model, _ = setup(dtype, 1)
    def with_cutoff(value):
        arrays = dict(model.arrays, sensor_cutoff=np.full_like(model.sensor_cutoff, value))
        return sensor.table(replace(model, arrays=arrays), tuple(SensorType))

    layout = with_cutoff(.1)
    values = np.full((1, len(layout.address)), -3, dtype=dtype)
    result = _sensor.apply_cutoff(layout, values)
    for index, kind in enumerate(layout.sensor_type):
        packed = layout.component == index
        if kind in (SensorType.CONTACT, SensorType.GEOMFROMTO, SensorType.FRAMEXAXIS, SensorType.FRAMEQUAT):
            np.testing.assert_array_equal(result[:, packed], values[:, packed])
    negative = with_cutoff(-1)
    np.testing.assert_array_equal(_sensor.apply_cutoff(negative, values), values)
    zero = with_cutoff(0)
    np.testing.assert_array_equal(_sensor.apply_cutoff(zero, values), values)
    at_cutoff = layout.sensor_cutoff[layout.component][None].astype(dtype)
    np.testing.assert_array_equal(_sensor.apply_cutoff(layout, at_cutoff), at_cutoff)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_frame_c(dtype, nenv):
    mjm, sources, model, data = setup(dtype, nenv)
    kinds = np.array([ObjType.SITE, ObjType.BODY, ObjType.CAMERA, ObjType.GEOM, ObjType.XBODY,
                      ObjType.SITE, ObjType.CAMERA])
    ids = np.array([0, 1, 0, 0, 1, 0, 1])
    actual = _sensor.frame(model, data, kinds, ids)
    references = []
    for source in sources:
        positions = np.stack([source.site_xpos[0], source.xipos[1], source.cam_xpos[0],
                              source.geom_xpos[0], source.xpos[1], source.site_xpos[0], source.cam_xpos[1]])
        matrices = np.stack([source.site_xmat[0], source.ximat[1], source.cam_xmat[0],
                             source.geom_xmat[0], source.xmat[1], source.site_xmat[0], source.cam_xmat[1]])
        camera_quats = []
        for camera in range(2):
            quat = np.empty(4)
            mujoco.mju_mulQuat(quat, source.xquat[mjm.cam_bodyid[camera]], mjm.cam_quat[camera])
            camera_quats.append(quat)
        quaternions = np.stack([source.site_xquat[0], source.xiquat[1], camera_quats[0],
                                source.geom_xquat[0], source.xquat[1], source.site_xquat[0], camera_quats[1]])
        references.append((positions, matrices.reshape(7, 3, 3), quaternions))
    for index, got in enumerate(actual):
        expected = np.stack([entry[index] for entry in references]) if nenv else np.empty(got.shape)
        close(got, expected, dtype, "sensor_pos_frame")
    single = _sensor.frame(model, data, ObjType.BODY, 1)
    for got, grouped in zip(single, actual, strict=True):
        np.testing.assert_array_equal(got, grouped[:, 1])
    world = _sensor.frame(model, data, ObjType.UNKNOWN, -1)
    np.testing.assert_array_equal(world[0], np.zeros((nenv, 3), dtype=dtype))
    np.testing.assert_array_equal(world[1], np.broadcast_to(np.eye(3), (nenv, 3, 3)))
    np.testing.assert_array_equal(world[2], np.broadcast_to([1, 0, 0, 0], (nenv, 4)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_run_family(dtype):
    mjm, sources, model, data = setup(dtype, 7)
    sentinel = np.full_like(data.sensordata, 17)
    data = data.replace(sensordata=sentinel)

    def jointpos(m, d, layout):
        return d.qpos[:, m.jnt_qposadr[layout.sensor_objid]]

    def jointvel(m, d, layout):
        return d.qvel[:, m.jnt_dofadr[layout.sensor_objid]]

    handlers = {SensorType.JOINTPOS: jointpos, SensorType.JOINTVEL: jointvel}
    position = _sensor.run_family(model, data, 1, handlers)
    result = _sensor.run_family(model, position, 2, handlers)
    expected = sentinel.copy()
    for index, source in enumerate(sources):
        expected[index, [0, 4, 8]] = source.sensordata[[0, 4, 8]]
    close(result.sensordata, expected, dtype)
    np.testing.assert_array_equal(data.sensordata, sentinel)
    assert _sensor.run_family(model, data, 3, handlers) is data
    assert _sensor.run_family(model, data, 1, {}) is data
    mjm.opt.disableflags |= int(DisableBit.SENSOR)
    disabled = loader.put_model(mjm).cast(dtype)
    def forbidden(*args):
        raise AssertionError("disabled handler executed")
    assert _sensor.run_family(disabled, data, 1, {SensorType.JOINTPOS: forbidden}) is data
    assert _sensor.run(disabled, data) is data
    with pytest.raises(NotImplementedError, match="handlers required"):
        _sensor.run(model, data)
    with pytest.raises(NotImplementedError, match="JOINTPOS"):
        _sensor.run_family(model, data, 1, {SensorType.JOINTPOS: None})


def test_invalid_and_empty():
    _, _, model, data = setup(np.float32, 1)
    with pytest.raises(NotImplementedError, match="object type"):
        _sensor.frame(model, data, ObjType.JOINT, 0)
    with pytest.raises(ValueError, match="out of range"):
        _sensor.frame(model, data, ObjType.BODY, -1)
    with pytest.raises(NotImplementedError, match="stage"):
        sensor.table(model, (SensorType.JOINTPOS,), 9)
    layout = sensor.table(model, (SensorType.JOINTPOS,))
    with pytest.raises(ValueError, match="shape"):
        _sensor.put(data, layout, np.zeros((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="dtype"):
        _sensor.put(data, layout, np.zeros((1, 1), dtype=np.float64))
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    empty = loader.put_model(mjm).cast(np.float32)
    empty_data = loader.make_data(empty, 0, dtype=np.float32)
    assert _sensor.run(empty, empty_data) is empty_data
    assert _sensor.run_family(empty, empty_data, 1, {SensorType.JOINTPOS: None}) is empty_data


POSE = (SensorType.FRAMEPOS, SensorType.FRAMEXAXIS, SensorType.FRAMEQUAT)
TYPES = (SensorType.JOINTPOS, SensorType.GYRO, SensorType.TOUCH)
CASES = ('put', 'cutoff', 'frame', 'object_velocity', 'object_acceleration', *POSE)


@pytest.fixture(scope='module')
def scene():
    mjm = testing.model('sensor')
    model = loader.put_model(mjm).cast(np.float32)
    states = testing.states(mjm, 129, seed=71)
    for state in states:
        mujoco.mj_integratePos(mjm, state.qpos, state.qvel, .52)
        mujoco.mj_forward(mjm, state)
    data = loader.put_data(mjm, states, model, np.float32)
    sentinel = np.arange(data.sensordata.size, dtype='f').reshape(data.sensordata.shape) + 100
    return model, data.replace(sensordata=sentinel)


def case_inputs(model, data, group, case):
    from neuron_sim.sensors.core.sensor import kernel as _sensor

    layout = sensor.table(model, (SensorType.FRAMELINVEL,))
    row = np.flatnonzero(layout.sensor_reftype == ObjType.GEOM)[0]
    obj = int(layout.sensor_objtype[row]), int(layout.sensor_objid[row])
    reference = int(layout.sensor_reftype[row]), int(layout.sensor_refid[row])
    args = {}
    if case in ('put', 'cutoff'):
        layout = sensor.table(model, TYPES)
        values = np.random.default_rng(772).normal(size=(data.nenv, len(layout.address))).astype('f')
        args['values'] = values
        if case == 'put':
            expected = numpy_ref.put(data, layout, values).sensordata
        else:
            expected = numpy_ref.apply_cutoff(layout, values)
        kernel = _sensor.build(model, group, operation=case, types=TYPES)
    elif case in POSE:
        pos, mat, quat = numpy_ref.frame(model, data, *obj)
        ref = numpy_ref.frame(model, data, *reference)
        value = pos if case == SensorType.FRAMEPOS else quat if case == SensorType.FRAMEQUAT else mat[..., 0]
        args.update(zip(('pos', 'mat', 'quat'), ref, strict=True), value=value)
        expected = numpy_ref.to_ref(case, value, ref)
        kernel = _sensor.build(model, group, operation='to_ref', kind=case)
    else:
        expected = getattr(numpy_ref, case)(model, data, *obj)
        kernel = _sensor.build(model, group, operation=case, objtype=obj[0], objid=obj[1])
    if not isinstance(expected, tuple):
        expected = (expected,)
    return (kernel, [args[name] if name in args else getattr(data, name) for name in kernel.reads],
            [array.reshape(data.nenv, -1) for array in expected])


def pack(kernel, inputs, count, seed):
    rng = np.random.default_rng(seed)
    arrays = []
    for shape, array in zip(kernel.shapes, inputs, strict=True):
        packed = rng.normal(size=shape).astype('f')
        packed.reshape(128 * kernel.G, -1)[:count] = array[:count].reshape(count, -1)
        arrays.append(packed)
    return arrays


def compare(outputs, expected, count, case):
    from tests.support import kernel_contract_checks as _testing

    if not isinstance(outputs, tuple):
        outputs = (outputs,)
    errors = []
    for out, reference in zip(outputs, expected, strict=True):
        actual = out.reshape(-1, reference.shape[-1])[:count]
        want = reference[:count]
        if case in ('put', 'cutoff'):
            np.testing.assert_array_equal(actual, want)
        else:
            segment = {'object_velocity': 'sensor_vel_frame', 'object_acceleration': 'sensor_acc_frame'}.get(
                case, 'sensor_pos_frame')
            _testing.assert_kernel_fields(segment, 'sensor', {'sensordata': actual}, {'sensordata': want})
        errors.append(np.max(abs(actual - want)))
    return max(errors)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('case', CASES)
def test_simulator(scene, case, count):
    import nki

    from tests.support import kernel_contract_checks as _testing

    group = 2 if count > 128 else 1
    kernel, inputs, expected = case_inputs(*scene, group, case)
    run = nki.simulate(kernel.function)
    with _testing.simulator_only():
        first = run(*pack(kernel, inputs, count, 112))
        second = run(*pack(kernel, inputs, count, 312))
    compare(first, expected, count, case)
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left.reshape(128 * group, -1)[:count], right.reshape(128 * group, -1)[:count])


@pytest.mark.compiled
@pytest.mark.parametrize('group', [1, 4])
@pytest.mark.parametrize('case', CASES)
def test_compiles(scene, case, group, tmp_path):
    from neuron_sim.runtime import conv as _conv

    kernel, inputs, expected = case_inputs(*scene, group, case)
    narrow, _, _ = case_inputs(*scene, 1, case)
    assert kernel.sbuf_peak == group * narrow.sbuf_peak <= _conv.CAPACITY
    compiler = compiled.fresh()
    count = min(scene[1].nenv, 128 * group)
    neff, outputs = compiler.compile_trn2(kernel.function, *pack(kernel, inputs, count, 221),
                                          simulate_compiled=True, artifacts_dir=str(tmp_path))
    assert Path(neff).stat().st_size > 0
    compare(outputs, expected, count, case)


@pytest.mark.simulator
def test_binding_and_static_runs(scene):
    from neuron_sim.sensors.core.sensor import kernel as _sensor

    model, _ = scene
    assert _sensor.BINDING is numpy_ref.BINDING is sensor.BINDING
    for case in ('put', 'cutoff'):
        kernel = _sensor.build(model, operation=case, types=(SensorType.FRAMEQUAT,))
        assert kernel is _sensor.build(model, operation=case, types=(SensorType.FRAMEQUAT,))
        addresses = sensor.table(model, (SensorType.FRAMEQUAT,)).address
        instructions = 1 + np.count_nonzero(np.diff(addresses) != 1) if case == 'put' else 0
        assert kernel.instructions['Vector'] == instructions


@pytest.mark.simulator
@pytest.mark.parametrize('model_path', ['sensor/sensor.xml', 'sensor/model.xml', 'pendula', 'humanoid'])
def test_data_wrapper(model_path):
    from neuron_sim.sensors.core.sensor import kernel as _sensor
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(model_path)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, testing.states(mjm, 7, 981), model, np.float32)
    data = data.replace(sensordata=np.random.default_rng(99).normal(size=data.sensordata.shape).astype('f'))
    kernel = _sensor.build(model)
    binding = numpy_ref.BINDING
    assert (kernel.segment, kernel.reads, kernel.writes) == ('sensor', binding.reads, binding.writes)
    layout = sensor.table(model, set(model.sensor_type))
    want = numpy_ref.put(data, layout, numpy_ref.apply_cutoff(layout, data.sensordata[:, layout.address]))
    # No sensors (nsensordata = 0): sensordata is empty, so nothing launches (Kernel.idle).
    with _testing.simulator_only(launch=bool(model.nsensordata)):
        got = kernel.simulate(data)
    assert got.sensordata.shape == data.sensordata.shape
    np.testing.assert_array_equal(got.sensordata, want.sensordata)
    for group in (1, 4):
        _testing.check_capacity('_sensor', model_path, group)


@pytest.mark.compiled
def test_public_compile():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_compiles('_sensor', 'sensor')


@pytest.mark.simulator
@pytest.mark.parametrize('kind', [ObjType.UNKNOWN, ObjType.BODY, ObjType.XBODY, ObjType.SITE,
                                  ObjType.CAMERA, ObjType.GEOM])
def test_frame_selection(scene, kind):
    import nki

    from neuron_sim.sensors.core.sensor import kernel as _sensor

    model, data = scene
    index = -1 if kind == ObjType.UNKNOWN else 0 if kind == ObjType.CAMERA else 1
    kernel = _sensor.build(model, operation='frame', objtype=kind, objid=index)
    expected = [part.reshape(data.nenv, -1) for part in numpy_ref.frame(model, data, kind, index)]
    inputs = [getattr(data, name) for name in kernel.reads]
    compare(nki.simulate(kernel.function)(*pack(kernel, inputs, 7, 12)), expected, 7, 'frame')


@pytest.mark.simulator
@pytest.mark.parametrize('op', ['object_velocity', 'object_acceleration'])
def test_welded_motion(scene, op):
    import nki

    from neuron_sim.sensors.core.sensor import kernel as _sensor

    model, data = scene
    kind = ObjType.XBODY
    index = 0
    rng = np.random.default_rng(77)
    data = data.replace(cvel=rng.normal(size=data.cvel.shape).astype('f'),
                        cacc=rng.normal(size=data.cacc.shape).astype('f'))
    kernel = _sensor.build(model, operation=op, objtype=kind, objid=index)
    expected = [getattr(numpy_ref, op)(model, data, kind, index)]
    inputs = [getattr(data, name) for name in kernel.reads]
    compare(nki.simulate(kernel.function)(*pack(kernel, inputs, 7, 76)), expected, 7, op)


@pytest.mark.simulator
def test_positive_cutoff():
    import nki

    from neuron_sim.sensors.core.sensor import kernel as _sensor

    mjm = mujoco.MjModel.from_xml_string('<mujoco><sensor><user dim="3" datatype="positive" cutoff=".5"/>'
                                          '</sensor></mujoco>')
    model = loader.put_model(mjm)
    kernel = _sensor.build(model, operation='cutoff', types=(SensorType.USER,))
    values = np.tile(np.array([-1., .25, 1.], 'f'), (128, 1))
    out, = nki.simulate(kernel.function)(values.reshape(kernel.shapes[0]))
    layout = sensor.table(model, (SensorType.USER,))
    np.testing.assert_array_equal(out.reshape(128, 3), numpy_ref.apply_cutoff(layout, values))


def test_independent_pose(scene):
    model, data = scene
    mjm = testing.model('sensor')
    reference = (ObjType.BODY, mjm.body('body2').id)
    for kind in POSE:
        ids = mjm.sensor_type == kind
        mjm.sensor_refid[ids] = reference[1]
        mjm.sensor_reftype[ids] = reference[0]
    referenced = loader.put_model(mjm).cast(np.float32)
    result = sensor_pos_frame.run(referenced, data)
    ref = numpy_ref.frame(model, data, *reference)
    for kind in POSE:
        layout = sensor.table(referenced, (kind,))
        for row, address in enumerate(layout.sensor_adr):
            pos, mat, quat = numpy_ref.frame(model, data, layout.sensor_objtype[row], layout.sensor_objid[row])
            value = pos if kind == SensorType.FRAMEPOS else quat if kind == SensorType.FRAMEQUAT else mat[..., 0]
            relative = numpy_ref.to_ref(kind, value, ref)
            assert abs(relative - value).max() > .05
            np.testing.assert_allclose(relative, result.sensordata[:, address:address + value.shape[-1]], atol=1e-6)


@pytest.mark.parametrize('family,operation,kinds', [
    (sensor_vel_frame, numpy_ref.object_velocity, (SensorType.FRAMEANGVEL, SensorType.FRAMELINVEL)),
    (sensor_acc_frame, numpy_ref.object_acceleration, (SensorType.FRAMEANGACC, SensorType.FRAMELINACC)),
])
def test_independent_motion(scene, family, operation, kinds):
    model, data = scene
    result = family.run(model, data)
    for part, kind in enumerate(kinds):
        layout = sensor.table(model, (kind,))
        rows = np.flatnonzero((layout.sensor_refid == -1) & (layout.sensor_cutoff == 0))
        assert len(rows)
        ids = layout.sensor_objid[rows]
        actual = operation(model, data, layout.sensor_objtype[rows], ids)[..., part * 3:part * 3 + 3]
        columns = layout.sensor_adr[rows, None] + np.arange(3)
        np.testing.assert_allclose(actual, result.sensordata[:, columns], atol=1e-6)
        if part == 1:
            com = data.cvel if operation is numpy_ref.object_velocity else data.cacc
            assert abs(actual - com[:, model.site_bodyid[ids], 3:]).max() > .05
