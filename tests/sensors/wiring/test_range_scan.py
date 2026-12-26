"""range_scan as a query: lidar rings, height grids and camera depth images of a box on a floor.

A probe body slides along X above the floor, 0.25 m short of a box in the second environment. Its site
``ring`` sits at the height of the box centre (lidar), ``above`` 1.5 m higher (height grid), and ``down``
carries a rangefinder sensor that the step still computes. Two cameras look straight down at bare floor,
so every pixel has the same axial depth.
"""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.errors import (CameraError, InvalidArgumentError, InvalidTypeError, OptionsError, OutOfRangeError,
                               UnknownNameError)
from neuron_sim.sensors.solver import OPERATORS
from neuron_sim.sim import Sim, element_id
from tests.support import fixtures

XML = '''<mujoco><option gravity="0 0 0"/><worldbody>
    <geom name="floor" type="plane" size="0 0 .1"/>
    <geom name="box" type="box" pos="1 0 .5" size=".25 .25 .25"/>
    <camera name="top" pos="-3 0 3" fovy="30" resolution="8 6"/>
    <camera name="low" pos="3 0 2" fovy="30" resolution="8 6"/>
    <body name="probe" pos="0 0 .5">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <geom type="sphere" size=".05" contype="0" conaffinity="0"/>
      <site name="ring"/>
      <site name="above" pos="0 0 1.5"/>
      <site name="down" pos="0 0 1.5" quat="0 1 0 0"/>
    </body>
  </worldbody>
  <sensor><rangefinder name="alt" site="down"/></sensor></mujoco>'''
SLIDE = (0.0, -0.25)
RING = np.linspace(0.0, 2 * math.pi, 8, endpoint=False)
X, Y = (-0.5, 0.9), (0.0, 0.1)
ROBOT = '''<mujoco model="bot"><worldbody>
    <body name="probe" pos="0 0 .5">
      <geom type="sphere" size=".05" contype="0" conaffinity="0"/>
      <site name="ring"/>
    </body></worldbody></mujoco>'''


def probe(device='cpu', nenv=2):
    """The probe model with the slide of each environment from ``SLIDE``, kinematics up to date."""
    sim = Sim(XML, nenv, device, np.float32)
    sim.write(qpos=np.array(SLIDE[:nenv], np.float32)[:, None])
    sim.forward()
    return sim


def ids(sim, kind, name):
    return element_id(sim._model, kind, name)


def test_range_scan_is_a_query_row():
    stage = OPERATORS['range_scan']
    assert stage.mode == 'query'
    assert dict(stage.reads) == {'sim': 'sim', 'device': 'device'}


def test_rangefinder_sensors_still_run_in_the_step():
    sim = probe()
    assert_allclose(sim.sensor('alt')[:, 0], [2.0, 2.0], atol=1e-5)
    height = sim.query('range_scan', scan='height', site='above', x=[0.0], y=[0.0])
    assert_allclose(height['distance'][:, 0, 0], sim.sensor('alt')[:, 0], atol=1e-5)


def test_lidar_ring():
    sim = probe()
    result = sim.query('range_scan', scan='lidar', site='ring', azimuth=RING)
    assert set(result) == {'distance', 'geom'}
    distance, geom = result['distance'], result['geom']
    assert distance.shape == geom.shape == (2, 1, len(RING))
    assert distance.dtype == np.float32 and geom.dtype == np.int32
    box = ids(sim, 'geom', 'box')
    assert_array_equal(geom[:, 0, 0], [box, box])
    assert_allclose(distance[:, 0, 0], [0.75, 1.0], atol=1e-5)
    assert_array_equal(geom[:, 0, 1:], -1)
    assert_array_equal(distance[:, 0, 1:], -1)


def test_lidar_equals_the_host_function():
    sim = probe()
    host = ops.locate('range_scan', 'host')
    elevation = (0.0, -math.pi / 2)
    result = sim.query('range_scan', scan='lidar', site='ring', azimuth=RING, elevation=elevation)
    distance, geom = host.lidar(sim._model, sim._data, ids(sim, 'site', 'ring'), RING, elevation,
                                device='reference')
    assert_array_equal(result['distance'], distance)
    assert_array_equal(result['geom'], geom)
    assert result['distance'].shape == (2, 2, len(RING))
    assert_array_equal(result['geom'][:, 1], ids(sim, 'geom', 'floor'))
    assert_allclose(result['distance'][:, 1], 0.5, atol=1e-5)


def test_height_grid():
    sim = probe()
    result = sim.query('range_scan', scan='height', site='above', x=X, y=Y)
    distance, geom = result['distance'], result['geom']
    assert distance.shape == geom.shape == (2, len(Y), len(X))
    floor, box = ids(sim, 'geom', 'floor'), ids(sim, 'geom', 'box')
    assert_array_equal(geom[0], [[floor, box], [floor, box]])
    assert_array_equal(geom[1], floor)
    assert_allclose(distance[0], [[2.0, 1.25], [2.0, 1.25]], atol=1e-5)
    assert_allclose(distance[1], 2.0, atol=1e-5)
    expected = ops.locate('range_scan', 'host').height_scan(sim._model, sim._data, ids(sim, 'site', 'above'), X, Y)
    assert_array_equal(distance, expected[0])
    assert_array_equal(geom, expected[1])


@pytest.mark.parametrize('bounds,hits', [(dict(maximum=0.5), [0.5, 0.5]), (dict(minimum=0.9), [0.9, 1.0]),
                                         (dict(minimum=0.8, maximum=0.9), [0.8, 0.9])])
def test_hits_are_clamped_and_misses_stay_minus_one(bounds, hits):
    sim = probe()
    result = sim.query('range_scan', scan='lidar', site='ring', azimuth=RING, **bounds)
    assert_allclose(result['distance'][:, 0, 0], hits, atol=1e-6)
    assert_array_equal(result['geom'][:, 0, 0], ids(sim, 'geom', 'box'))
    assert_array_equal(result['distance'][:, 0, 1:], -1)
    assert_array_equal(result['geom'][:, 0, 1:], -1)


def test_env_ids_select_rows():
    sim = probe()
    everything = sim.query('range_scan', scan='height', site='above', x=X, y=Y)
    chosen = sim.query('range_scan', scan='height', site='above', x=X, y=Y, env_ids=[1, 0, 1])
    for key in ('distance', 'geom'):
        assert_array_equal(chosen[key], everything[key][[1, 0, 1]])
    depth = sim.query('range_scan', scan='depth', camera='low', env_ids=[1])['depth']
    assert depth.shape == (1, 6, 8)


def test_poses_are_those_of_the_last_kinematics_until_refresh():
    sim = probe()
    sim.write(qpos=np.full((2, 1), 0.1, np.float32))
    stale = sim.query('range_scan', scan='lidar', site='ring', azimuth=[0.0])
    assert_allclose(stale['distance'][:, 0, 0], [0.75, 1.0], atol=1e-5)
    fresh = sim.query('range_scan', scan='lidar', site='ring', azimuth=[0.0], refresh=True)
    assert_allclose(fresh['distance'][:, 0, 0], [0.65, 0.65], atol=1e-5)
    assert_allclose(sim.read('site_xpos')['site_xpos'][:, ids(sim, 'site', 'ring'), 0], [0.1, 0.1], atol=1e-6)


def test_depth_of_every_camera_and_of_one():
    sim = probe()
    every = sim.query('range_scan', scan='depth')
    assert set(every) == {'depth'}
    assert every['depth'].shape == (2, 2, 6, 8)
    assert_array_equal(every['depth'], sim.query('batch_camera')['raster_depth'])
    assert_allclose(every['depth'][:, ids(sim, 'camera', 'top')], 3.0, rtol=1e-5)
    assert_allclose(every['depth'][:, ids(sim, 'camera', 'low')], 2.0, rtol=1e-5)
    for camera in ('low', ids(sim, 'camera', 'low')):
        one = sim.query('range_scan', scan='depth', camera=camera)['depth']
        assert one.shape == (2, 6, 8)
        assert_array_equal(one, every['depth'][:, ids(sim, 'camera', 'low')])
    assert_array_equal(sim.query('range_scan', scan='depth', camera='top')['depth'],
                       sim.camera('top').render(rgb=False, depth=True)['depth'])


def bot_scene(*names):
    scene = ns.Scene()
    scene.add_plane()
    scene.add_box((0.5, 0.5, 0.5), pos=(1, 0, 0.5))
    for index, name in enumerate(names):
        scene.add_robot(ROBOT, name=name, pos=(0, 2 * index, 0))
    return scene.build(nenv=2)


def test_scene_site_found_by_its_short_name():
    sim = bot_scene('bot')
    short = sim.query('range_scan', scan='lidar', site='ring', azimuth=RING)
    full = sim.query('range_scan', scan='lidar', site='bot/ring', azimuth=RING)
    by_id = sim.query('range_scan', scan='lidar', site=ids(sim, 'site', 'bot/ring'), azimuth=RING)
    for key in ('distance', 'geom'):
        assert_array_equal(short[key], full[key])
        assert_array_equal(short[key], by_id[key])
    assert_array_equal(short['geom'][:, 0, 0], ids(sim, 'geom', 'box'))
    assert_allclose(short['distance'][:, 0, 0], 0.75, atol=1e-5)


def test_scene_short_name_shared_by_two_robots_needs_the_full_name():
    sim = bot_scene('left', 'right')
    with pytest.raises(UnknownNameError, match='ambiguous'):
        sim.query('range_scan', scan='lidar', site='ring', azimuth=RING)
    left = sim.query('range_scan', scan='lidar', site='left/ring', azimuth=[0.0])
    right = sim.query('range_scan', scan='lidar', site='right/ring', azimuth=[0.0])
    assert_array_equal(left['geom'], ids(sim, 'geom', 'box'))
    assert_array_equal(right['geom'], -1)
    assert_array_equal(right['distance'], -1)


@pytest.mark.parametrize('arguments,match', [
    (dict(scan='radar'), 'scan kind'),
    (dict(scan='lidar', azimuth=RING), 'needs site'),
    (dict(scan='lidar', site='ring'), 'needs azimuth'),
    (dict(scan='height', site='above', x=X), 'needs y'),
    (dict(scan='lidar', site='ring', azimuth=RING, x=X), 'does not take x'),
    (dict(scan='height', site='above', x=X, y=Y, camera='top'), 'does not take camera'),
    (dict(scan='depth', site='ring'), 'does not take site'),
    (dict(scan='height', site='above', x=X, y=Y, elevation=(0.3,)), 'does not take elevation'),
    (dict(scan='depth', minimum=0.1), 'does not take minimum'),
    (dict(scan='depth', maximum=5.0), 'does not take maximum'),
])
def test_scan_kind_and_missing_arguments_are_options_errors(arguments, match):
    sim = probe()
    with pytest.raises(OptionsError, match=match):
        sim.query('range_scan', **arguments)


@pytest.mark.parametrize('arguments', [
    dict(scan='lidar', site='ring', azimuth=[]),
    dict(scan='lidar', site='ring', azimuth=[[0.0]]),
    dict(scan='lidar', site='ring', azimuth=[0.0], elevation=[math.nan]),
    dict(scan='height', site='above', x=X, y=Y, minimum=2.0, maximum=1.0),
    dict(scan='height', site='above', x=X, y=Y, minimum=-1.0),
])
def test_bad_axes_and_bounds_are_invalid_arguments(arguments):
    sim = probe()
    with pytest.raises(InvalidArgumentError) as caught:
        sim.query('range_scan', **arguments)
    assert isinstance(caught.value, ValueError)
    assert isinstance(caught.value.__cause__, ValueError)


def test_names_ids_and_types_are_checked():
    sim = probe()
    with pytest.raises(UnknownNameError):
        sim.query('range_scan', scan='lidar', site='nowhere', azimuth=RING)
    with pytest.raises(OutOfRangeError):
        sim.query('range_scan', scan='lidar', site=99, azimuth=RING)
    with pytest.raises(UnknownNameError):
        sim.query('range_scan', scan='depth', camera='nowhere')
    with pytest.raises(OutOfRangeError):
        sim.query('range_scan', scan='lidar', site='ring', azimuth=RING, env_ids=[2])
    with pytest.raises(InvalidTypeError):
        sim.query('range_scan', scan='lidar', site='ring', azimuth=RING, maximum='far')


def test_depth_needs_a_camera():
    sim = Sim('<mujoco><worldbody><geom type="plane" size="0 0 .1"/>'
              '<body pos="0 0 1"><freejoint/><geom size=".1"/></body></worldbody></mujoco>', 1)
    with pytest.raises(CameraError):
        sim.query('range_scan', scan='depth')


@pytest.mark.simulator
def test_simulator_matches_cpu():
    cpu, simulator = probe('cpu'), probe('simulator')
    scans = (dict(scan='lidar', site='ring', azimuth=RING, elevation=(0.0, -math.pi / 2), minimum=0.6, maximum=0.9),
             dict(scan='height', site='above', x=X, y=Y))
    for arguments in scans:
        expected, actual = cpu.query('range_scan', **arguments), simulator.query('range_scan', **arguments)
        assert_array_equal(actual['geom'], expected['geom'])
        assert_array_equal(actual['distance'][actual['geom'] < 0], -1)
        fixtures.assert_fields({'ray_dist': actual['distance']}, {'ray_dist': expected['distance']}, 'ray',
                               dtype=np.float32)
    expected, actual = cpu.query('range_scan', scan='depth'), simulator.query('range_scan', scan='depth')
    fixtures.assert_fields({'raster_depth': actual['depth']}, {'raster_depth': expected['depth']}, 'raster',
                           dtype=np.float32)
