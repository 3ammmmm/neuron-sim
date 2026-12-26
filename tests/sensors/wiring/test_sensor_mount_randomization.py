"""sensor_mount_randomization as a tool: per-environment mount errors of the model's sites, placed on the bodies."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.sensors.wiring.test_body_id_checks import NBODY, NENV, scene
from tests.sensors.wiring.test_depth_point_view import camera_sim


def _draw(model, nenv, seed):
    rng = np.random.default_rng(seed)
    return dict(group_samples=rng.random((nenv, model.nbody, 6), dtype=np.float32), group_bounds=(-.02, .02),
                sensor_samples=rng.random((nenv, model.nsite, 6), dtype=np.float32), sensor_bounds=(-.01, .01))


def test_sensor_mount_randomization_draws_and_places_mounts():
    model, sim = camera_sim(lighting=False)
    draw = _draw(model, 3, 5)
    result = sim.tool('sensor_mount_randomization', **draw)
    nominal = (model.site_pos.astype(np.float32), model.site_quat.astype(np.float32), model.site_bodyid)
    pos, quat = ops.reference('sensor_mount_randomization')(*nominal, **draw)
    state = sim.read('xpos', 'xquat')
    world = ops.reference('sensor_mount_randomization', 'sensor_mount_world')(pos, quat, model.site_bodyid,
                                                                             state['xpos'], state['xquat'])
    for name, value in zip(('pos', 'quat', 'world_pos', 'world_quat'), (pos, quat, *world), strict=True):
        assert_array_equal(result[name], value, err_msg=name)
    assert np.any(result['pos'] != nominal[0])


def test_sensor_mount_randomization_resample_and_restore():
    """The previous result is the next call's current; selected environments are redrawn or restored."""
    model, sim = camera_sim(lighting=False)
    first = sim.tool('sensor_mount_randomization', **_draw(model, 3, 5))
    selected = np.array([False, True, False])
    current = (first['pos'], first['quat'])
    again = sim.tool('sensor_mount_randomization', **_draw(model, 3, 6), current=current, selected=selected)
    assert_array_equal(again['pos'][~selected], first['pos'][~selected])
    assert np.any(again['pos'][selected] != first['pos'][selected])
    restored = sim.tool('sensor_mount_randomization', current=(again['pos'], again['quat']), selected=selected,
                        restore=True)
    assert_array_equal(restored['pos'][1], model.site_pos.astype(np.float32))
    assert_array_equal(restored['quat'][1], model.site_quat.astype(np.float32))
    assert_array_equal(restored['pos'][~selected], first['pos'][~selected])


def test_sensor_mount_randomization_takes_one_site_as_a_scalar():
    """One site given as a name or an id is the same as a list of that one site."""
    sim = scene()
    rng = np.random.default_rng(0)
    draw = dict(group_samples=rng.random((NENV, NBODY, 6), dtype=np.float32), group_bounds=(-.02, .02),
                sensor_samples=rng.random((NENV, 1, 6), dtype=np.float32), sensor_bounds=(-.01, .01))
    listed = sim.tool('sensor_mount_randomization', sites=['imu'], **draw)
    for sites in ('imu', 0):
        single = sim.tool('sensor_mount_randomization', sites=sites, **draw)
        for name in ('pos', 'quat', 'world_pos', 'world_quat'):
            assert single[name].shape == listed[name].shape == (NENV, 1, 4 if 'quat' in name else 3)
            assert_array_equal(single[name], listed[name], err_msg=name)
