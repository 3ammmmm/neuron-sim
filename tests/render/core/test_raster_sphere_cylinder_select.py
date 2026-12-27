"""Nearest sphere or cylinder hit per lane, against MuJoCo's ray-geom distances.

Each case is one unnormalised world-space ray and one pose of the two geoms; the expected winner is the nearer
of ``mju_rayGeom`` for the sphere and the cylinder, and (-1, -1) when neither is hit.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.render.core.test_raster_setup import execute

WORLD = '''<mujoco><worldbody>
  <geom name="cylinder" type="cylinder" size=".5 1" pos="0 0 -6"/>
  <geom name="sphere" type="sphere" size=".75" pos="2 0 -5"/>
</worldbody></mujoco>'''

# (ray origin, aim point, sphere position, cylinder position, cylinder z-axis, expected winner); the ray direction
# is the aim point minus the origin, unnormalised.
CASES = (
    ((0, 0, 0), (2, 0, -5), (2, 0, -5), (0, 0, -6), (0, 0, 1), 'sphere'),
    ((0, 0, 0), (0, 0, -6), (2, 0, -5), (0, 0, -6), (0, 0, 1), 'cylinder'),
    ((0, 0, 0), (.3, .1, -6), (2, 0, -5), (0, 0, -6), (1, 0, 0), 'cylinder'),
    ((0, 0, 0), (0, 0, -1), (0, 0, -3), (0, 0, -6), (0, 0, 1), 'sphere'),
    ((0, 0, 0), (0, 0, -1), (0, 0, -9), (0, 0, -6), (0, 0, 1), 'cylinder'),
    ((0, 0, 0), (1, 1, -1), (2, 0, -5), (0, 0, -6), (0, 0, 1), None),
    ((1, -2, .5), (.35, -.3, -5), (.25, -.5, -5), (3, 3, -6), (0, 1, 1), 'sphere'),
    ((1, -2, .5), (.1, -.2, -4.6), (3, 3, -6), (0, 0, -4.5), (1, -1, 0), 'cylinder'),
)


def rotation(axis):
    """A rotation matrix whose third column is ``axis``."""
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    helper = np.array([1., 0, 0]) if abs(z[0]) < .9 else np.array([0., 1, 0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


@pytest.fixture(scope='module')
def scene():
    mjm = mujoco.MjModel.from_xml_string(WORLD)
    return mjm, loader.put_model(mjm).cast(np.float32)


def sample(mjm, case):
    """The kernel inputs of one case and its expected (depth, geom ID) from MuJoCo in float64."""
    origin, aim, sphere_pos, cylinder_pos, axis, visible = case
    sphere, cylinder = mjm.geom('sphere').id, mjm.geom('cylinder').id
    poses = {sphere: (np.asarray(sphere_pos, float), np.eye(3)),
             cylinder: (np.asarray(cylinder_pos, float), rotation(axis))}
    origin = np.asarray(origin, float)
    direction = np.asarray(aim, float) - origin
    depth = {gid: mujoco.mju_rayGeom(position, matrix.ravel(), mjm.geom_size[gid], origin, direction,
                                     int(mjm.geom_type[gid]))
             for gid, (position, matrix) in poses.items()}
    hits = {gid: value for gid, value in depth.items() if value >= 0}
    winner = min(hits, key=lambda gid: (hits[gid], gid)) if hits else -1
    assert winner == (mjm.geom(visible).id if visible else -1)
    if len(hits) == 2:
        assert abs(hits[sphere] - hits[cylinder]) > .01
    rows = [poses[sphere], poses[cylinder]]
    inputs = (origin, direction, np.stack([row[0] for row in rows]), np.stack([row[1].ravel() for row in rows]))
    return inputs, (winner, hits[winner] if winner >= 0 else -1.)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def results(request, scene, tmp_path_factory):
    from neuron_sim.render.core import raster_sphere_cylinder_select as kernel
    from tests.support import kernel_contract_checks as _testing

    mjm, model = scene
    samples = [sample(mjm, case) for case in CASES]
    runs = []
    for count in (129, 7, 1):
        built = kernel.build(model, (count + 127) // 128)
        args = []
        for index, (shape, dtype) in enumerate(zip(built.shapes, built.dtypes, strict=True)):
            values = np.asarray([entry[0][index] for entry in samples], dtype=dtype)
            args.append(values[np.arange(shape[0] * shape[1]) % len(samples)].reshape(shape))
        folder = tmp_path_factory.mktemp(request.param)
        if request.param == 'nki':
            with _testing.simulator_only():
                depth, geomid = execute(built, args, False, folder)
        else:
            depth, geomid = execute(built, args, True, folder)
        runs.append((count, depth.reshape(-1)[:count], geomid.reshape(-1)[:count], [entry[1] for entry in samples]))
    return runs


@pytest.mark.parametrize('case', range(len(CASES)))
def test_select(results, case):
    from tests.support import kernel_contract_checks as _testing

    for count, depth, geomid, expected in results:
        if case >= count:
            continue
        lanes = slice(case, None, len(CASES))
        winner, distance = expected[case]
        assert geomid.dtype == np.int32 and depth.dtype == np.float32
        np.testing.assert_array_equal(geomid[lanes], winner)
        if winner == -1:
            np.testing.assert_array_equal(depth[lanes], -1.)
        else:
            _testing.assert_kernel_fields('raster', 'ray', {'raster_depth': depth[lanes]},
                                          {'raster_depth': np.full(depth[lanes].shape, distance, np.float32)})


@pytest.mark.simulator
def test_build_checks_the_geoms(scene):
    from neuron_sim.render.core import raster_sphere_cylinder_select as kernel

    _, model = scene
    with pytest.raises(ValueError, match='expected SPHERE'):
        kernel.build(model, sphere_id=0)
    with pytest.raises(ValueError, match='expected CYLINDER'):
        kernel.build(model, cylinder_id=1)
