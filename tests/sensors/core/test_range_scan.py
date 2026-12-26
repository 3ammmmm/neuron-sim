"""Independent C sensor and per-beam references on rounded world poses.

Then both sensor families in the step plan, and the same NKI programs in both simulators, including the
full raster leaf.
"""

import itertools
import math
from dataclasses import replace
from pathlib import Path

import mujoco
import mujoco as mj
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader, plan
from neuron_sim.sensors.core.range_scan import host as range_scan
from neuron_sim.sensors.core.range_scan import reference as numpy_ref
from neuron_sim.sensors.core.range_scan.static import angles, grid
from neuron_sim.sim import Sim
from neuron_sim.types import DisableBit
from tests.runtime.test_touch_plan import XML
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing

reference_XML = '''<mujoco><worldbody>
  <geom type="plane" size="0 0 .1" euler="0 10 0"/>
  <geom type="box" pos="0 0 1" size=".35 .35 .125"/>
  <geom type="sphere" pos="0 0 1.5" size=".12" rgba="1 1 1 0"/>
  <body pos="0 0 2"><joint type="slide" axis="1 0 0"/><joint axis="0 1 0"/>
    <geom size=".15"/><site name="scan"/><site name="down" quat="0 1 0 0"/>
  </body></worldbody><sensor>
  <framepos objtype="site" objname="scan"/><rangefinder site="down"/>
  <clock/><rangefinder site="scan" cutoff=".25"/><rangefinder site="down" cutoff="1.25"/>
  </sensor></mujoco>'''
CAMERA = '''<mujoco><worldbody><geom type="plane" size="0 0 .1"/>
    <camera pos="0 0 3" fovy="90" resolution="7 3"/></worldbody></mujoco>'''
AXES = {'height_scan': ((-.5, 0., .5), (0., .4)),
        'lidar': ((0., math.pi/2, math.pi), (-math.pi/4, .3))}
LIMITS = dict(minimum=1., maximum=2.75)


def scene(dtype, nenv, xml=reference_XML):
    source = mj.MjModel.from_xml_string(xml)
    model = loader.put_model(source).cast(dtype)
    states = []
    for index in range(nenv):
        state = mj.MjData(source)
        if source.nq:
            state.qpos[:] = np.array((index % 4 * .5, index % 3 * .07), dtype=dtype)
        mj.mj_forward(source, state)
        for name in ('geom_xpos', 'geom_xmat', 'site_xpos', 'site_xmat'):
            field = getattr(state, name)
            field[:] = field.astype(dtype)
        mj.mj_sensorPos(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, dtype)
    data.sensordata[:] = np.arange(data.sensordata.size).reshape(data.sensordata.shape) + 50
    expected = data.sensordata.copy()
    for sensor in np.flatnonzero(source.sensor_type == mj.mjtSensor.mjSENS_RANGEFINDER):
        start = source.sensor_adr[sensor]
        addresses = slice(start, start + source.sensor_dim[sensor])
        expected[:, addresses] = [state.sensordata[addresses] for state in states]
    return source, states, model, data, expected


def reference(source, states, dtype, mode):
    columns, rows = AXES[mode]
    shape = (len(states), len(rows), len(columns))
    travel, ids = np.empty(shape), np.empty(shape, np.int32)
    for env, state in enumerate(states):
        rotation = state.site_xmat[0].reshape(3, 3)
        for row, col in itertools.product(range(len(rows)), range(len(columns))):
            horizontal, vertical = columns[col], rows[row]
            if mode == 'height_scan':
                offset, local = (horizontal, vertical, 0), (0, 0, -1)
            else:
                offset = (0, 0, 0)
                local = (math.cos(horizontal)*math.cos(vertical), math.sin(horizontal)*math.cos(vertical),
                         math.sin(vertical))
            point = (state.site_xpos[0] + rotation @ offset).astype(dtype).astype(float)
            direction = (rotation @ local).astype(dtype).astype(float)
            hit = np.empty(1, np.int32)
            value = mj.mj_ray(source, state, point, direction, None, 1, source.site_bodyid[0], hit)
            ids[env, row, col] = hit[0]
            travel[env, row, col] = -1 if hit[0] < 0 else min(2.75, max(1., value))
    return travel, ids


def compare(mode, result, expected):
    distance, ids = result
    testing.assert_fields({'ray_dist': distance, 'ray_geomid': ids},
                          dict(zip(('ray_dist', 'ray_geomid'), expected, strict=True)), 'ray', dtype=distance.dtype)
    np.testing.assert_array_equal(distance[ids < 0], -1)
    assert np.any(distance == (1 if mode == 'height_scan' else 2.75))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_sensor(dtype, nenv):
    _, _, model, data, expected = scene(dtype, nenv)
    result = range_scan.rangefinder(model, data)
    testing.assert_fields({'sensordata': result.sensordata}, {'sensordata': expected}, 'sensor_pos', dtype=dtype)
    np.testing.assert_array_equal(expected[0], [50, 51, 52, .875, 54, -.25, .875])
    np.testing.assert_array_equal(result.sensordata[:, [0, 1, 2, 4, 5]], expected[:, [0, 1, 2, 4, 5]])
    testing.assert_fields({'ray_dist': result.sensordata[:, 3]}, {'ray_dist': expected[:, 3]}, 'ray', dtype=dtype)
    assert data.sensordata[0, 3] == 53


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('mode', AXES)
@pytest.mark.parametrize('nenv', [1, 7])
def test_scans(dtype, mode, nenv):
    source, states, model, data, _ = scene(dtype, nenv)
    result = getattr(range_scan, mode)(model, data, 0, *AXES[mode], **LIMITS)
    compare(mode, result, reference(source, states, dtype, mode))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reference_depth(dtype):
    _, _, model, data, _ = scene(dtype, 2, CAMERA)
    data.raster_depth.fill(17)
    data.cam_xpos[1, 0, 2] = 5
    image = range_scan.depth_camera(model, data)
    expected = np.broadcast_to(np.array([3., 5.])[:, None, None, None], (2, 1, 3, 7))
    testing.assert_fields({'raster_depth': image}, {'raster_depth': expected}, 'raster', dtype=dtype)
    data.cam_xmat[:, 0] = np.diag([1, -1, -1])
    np.testing.assert_array_equal(range_scan.depth_camera(model, data), -1)
    np.testing.assert_array_equal(data.raster_depth, 17)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_tied_surface(dtype):
    xml = reference_XML.replace('<geom type="plane" size="0 0 .1" euler="0 10 0"/>',
                                '<geom type="box" pos="0 0 1" size=".35 .35 .125"/>')
    source, states, model, data, _ = scene(dtype, 1, xml)
    distance, ids = range_scan.height_scan(model, data, 0, [0], [0])
    winner = np.empty(1, np.int32)
    value = mj.mj_ray(source, states[0], np.array([0., 0., 2.]), np.array([0., 0., -1.]), None, 1, 1, winner)
    testing.assert_fields({'ray_dist': distance}, {'ray_dist': np.full(distance.shape, value)}, 'ray', dtype=dtype)
    assert ids.item() in ((0, 1) if dtype == np.float32 else (winner.item(),))


@pytest.mark.parametrize('args', [([], [1]), ([0], [np.nan]), ([[1]], [0])])
def test_invalid_axes(args):
    _, _, model, data, _ = scene(np.float32, 1)
    with pytest.raises(ValueError, match='axes'):
        range_scan.lidar(model, data, 0, *args)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_shared_site_components(device):
    xml = '''<mujoco><worldbody><geom type="plane" size="0 0 .1"/>
        <body pos="0 0 2"><site name="probe" quat="0 1 0 0"/></body></worldbody>
        <sensor><rangefinder site="probe" data="dist depth" cutoff=".5"/>
        <clock/><rangefinder site="probe" data="depth"/></sensor></mujoco>'''
    _, _, model, data, expected = scene(np.float32, 1, xml)
    np.testing.assert_array_equal(expected, [[.5, .5, 52, 2]])
    result = range_scan.rangefinder(model, data, device=device)
    testing.assert_fields({'sensordata': result.sensordata}, {'sensordata': expected}, 'sensor_pos', dtype=np.float32)
    np.testing.assert_array_equal(result.sensordata[:, 2], data.sensordata[:, 2])


def test_sensor_model():
    source = mujoco.MjModel.from_xml_path(str(neuron_sim.asset('sensor/sensor.xml')))
    model = loader.put_model(source)
    steps = plan.build_plan(model).steps
    names = [step.name for step in steps]
    assert names.count('range_scan') == 1
    assert names.index('kinematics') < names.index('range_scan') < names.index('velocity') < names.index('sensor_touch')
    assert steps[names.index('range_scan')].group == 'sensors'
    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    data = loader.put_data(source, [state], model)
    addresses = source.sensor_adr[source.sensor_type == mujoco.mjtSensor.mjSENS_RANGEFINDER]
    data.sensordata[:, addresses] = -50
    result = range_scan.rangefinder(model, data)
    testing.assert_fields({'sensordata': result.sensordata}, {'sensordata': state.sensordata[None]}, 'sensor_pos')


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_disabled(device):
    _, _, model, data, _ = scene(np.float32, 1)
    disabled = replace(model, opt=replace(model.opt, disableflags=model.opt.disableflags | DisableBit.SENSOR))
    assert not any(step.name == 'range_scan' for step in plan.build_plan(disabled).steps)
    np.testing.assert_array_equal(range_scan.rangefinder(disabled, data, device=device).sensordata, data.sensordata)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_forward_refresh(device):
    xml = XML.replace('<site name="pad"', '<site name="pad" quat="0 1 0 0"').replace(
        '</sensor>', '<rangefinder site="pad"/></sensor>')
    source = mujoco.MjModel.from_xml_string(xml)
    sim = Sim(source, 2, device=device, dtype=np.float32)
    sim.forward()
    first = sim.read('sensordata')['sensordata'].copy()
    assert first[0, 0] > 0 and first[0, 1] == .0625
    sim.reset([1], qpos=np.ones((1, 1), np.float32))
    sim.forward()
    second = sim.read('sensordata')['sensordata']
    np.testing.assert_array_equal(second[0], first[0])
    np.testing.assert_array_equal(second[1], [0, 1.0625])


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_empty_world(device):
    xml = '''<mujoco><worldbody><site name="probe"/></worldbody>
             <sensor><rangefinder site="probe"/></sensor></mujoco>'''
    _, _, model, data, expected = scene(np.float32, 1, xml)
    np.testing.assert_array_equal(range_scan.rangefinder(model, data, device=device).sensordata, expected)
    result = range_scan.lidar(model, data, 0, [0, 1], minimum=1, maximum=2, device=device)
    for field in result:
        np.testing.assert_array_equal(field, -1)


def compiled(built, args, folder):
    compiler = compiled_support.fresh()
    with built.compilation(folder):
        path, result = compiler.compile_trn2(built.function, *args, simulate_compiled=True, artifacts_dir=str(folder))
    size = Path(path).stat().st_size
    assert size > 0 and 0 < built.sbuf_allocated <= 212984
    return result


def against_reference(segment, field, actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(segment, '*', {field: actual}, {field: expected})


def sensor_check(model, data, expected, actual):
    testing.assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_pos', dtype=np.float32)
    testing.assert_fields({'ray_dist': actual[:, 3]}, {'ray_dist': expected[:, 3]}, 'ray', dtype=np.float32)
    np.testing.assert_array_equal(actual[:, [0, 1, 2, 4, 5]], expected[:, [0, 1, 2, 4, 5]])
    against_reference('sensor_pos', 'sensordata', actual, numpy_ref.run(model, data).sensordata)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_nki_sensor(nenv):
    from tests.support import kernel_contract_checks as _testing

    _, _, model, data, expected = scene(np.float32, nenv)
    with _testing.simulator_only():
        result = range_scan.rangefinder(model, data, device='sim')
    sensor_check(model, data, expected, result.sensordata)


@pytest.mark.compiled
def test_trn2_sensor(tmp_path):
    from neuron_sim.sensors.core.range_scan import kernel

    _, _, model, data, expected = scene(np.float32, 7)
    built = kernel.build(model)
    output = compiled(built, next(built.batches(data)), tmp_path)
    sensor_check(model, data, expected, output.reshape(128, -1)[:data.nenv])


def scan_check(mode, inputs, result):
    source, states, model, data, _ = inputs
    compare(mode, result, reference(source, states, np.float32, mode))
    expected = getattr(range_scan, mode)(model, data, 0, *AXES[mode], **LIMITS)
    against_reference('ray', 'ray_dist', result[0], expected[0])
    np.testing.assert_array_equal(result[1], expected[1])


@pytest.mark.simulator
@pytest.mark.parametrize('mode', AXES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_nki_scan(mode, nenv):
    from tests.support import kernel_contract_checks as _testing

    inputs = scene(np.float32, nenv)
    with _testing.simulator_only():
        result = getattr(range_scan, mode)(*inputs[2:4], 0, *AXES[mode], device='sim', **LIMITS)
    scan_check(mode, inputs, result)


@pytest.mark.compiled
@pytest.mark.parametrize('mode,make', [('height_scan', grid), ('lidar', angles)])
def test_trn2_scan(tmp_path, mode, make):
    from neuron_sim.sensors.core.range_scan import kernel

    inputs = scene(np.float32, 7)
    model, data = inputs[2:4]
    pattern = make(0, *AXES[mode], **LIMITS)
    built = kernel.build_scan(model, pattern)
    output = compiled(built, next(built.batches(data)), tmp_path)
    scan_check(mode, inputs, tuple(field[:data.nenv].reshape(data.nenv, *pattern.shape) for field in output))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_kernel_depth(tmp_path, level):
    from neuron_sim.render.core.raster import kernel as raster
    from tests.support import kernel_contract_checks as _testing

    _, _, model, data, _ = scene(np.float32, 1, CAMERA)
    data.raster_depth.fill(21)
    if level == 'nki':
        with _testing.simulator_only():
            image = range_scan.depth_camera(model, data, device='sim')
    else:
        built = raster.build(model)
        image = built.render(data, lambda *args: compiled(built, args, tmp_path)).raster_depth
    testing.assert_fields({'raster_depth': image}, {'raster_depth': np.full((1, 1, 3, 7), 3.)},
                          'raster', dtype=np.float32)
    against_reference('raster', 'raster_depth', image, range_scan.depth_camera(model, data))
    if level == 'nki':
        data.cam_xmat[:, 0] = np.diag([1, -1, -1])
        with _testing.simulator_only():
            refreshed = range_scan.depth_camera(model, data, device='sim')
        np.testing.assert_array_equal(refreshed, -1)
        np.testing.assert_array_equal(data.raster_depth, 21)


@pytest.mark.simulator
def test_nki_wrong_axis_detected(monkeypatch):
    from neuron_sim.sensors.core.range_scan import kernel

    _, _, model, data, expected = scene(np.float32, 1)
    original = kernel._trace

    def wrong(cx, model, site, local=None):
        original(cx, model, 0, local)

    monkeypatch.setattr(kernel, '_trace', wrong)
    wrong_output = kernel.build(model).simulate(data).sensordata
    with pytest.raises(AssertionError):
        sensor_check(model, data, expected, wrong_output)


@pytest.mark.simulator
def test_nki_surface_and_refresh():
    _, _, model, data, _ = scene(np.float32, 1)
    data.site_xpos[0, 0, 2] = 1.125
    for height, expected in [(1.125, 0.), (1.625, .5)]:
        data.site_xpos[0, 0, 2] = height
        distance, ids = range_scan.height_scan(model, data, 0, [0], [0], device='sim')
        np.testing.assert_array_equal(ids, 1)
        testing.assert_fields({'ray_dist': distance}, {'ray_dist': np.full(distance.shape, expected)},
                              'ray', dtype=np.float32)
