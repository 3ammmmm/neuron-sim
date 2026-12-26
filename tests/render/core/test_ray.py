# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray_test.py (MuJoCo 4.1.0).
# Changes: C reference, batching and extra geometry tests.
"""World-space ray aggregation against independent MuJoCo C calls.

Then scaled equal-depth rays against individual and combined MuJoCo 4.1.0 mj_ray calls, scaled world rays and
individual candidates against mj_ray, the ray kernel in the NKI simulator and as a trn2 compiled program,
sphere roots at and near zero through the primitive and the nearest-hit kernels, the same strict C
comparisons through both production kernel paths, and a replay of the complete ray reduction after
exchanging the depths of two bodies.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import mujoco as mj
import numpy as np
import pytest

from neuron_sim.primitives.ray_prim.reference import ray_sphere
from neuron_sim.render.core.ray import reference as ray
from neuron_sim.render.core.ray import reference as numpy_ref
from neuron_sim.render.core.ray.static import BINDING
from neuron_sim.runtime import layout, loader
from neuron_sim.runtime.layout_render import RAY_MISS_T
from neuron_sim.types import GeomType
from tests.render.core import test_ray_direction_scale as gate
from tests.render.core import test_ray_family_reduction as mixed
from tests.render.core import test_ray_surface_order as surface
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture(name='ray')
def reference_ray():
    from neuron_sim.render.core.ray import reference as ray

    return ray


def setup(mjm=None, dtype=np.float64, nenv=1):
    mjm = testing.model("ray") if mjm is None else mjm
    sources = testing.staged(mjm, testing.states(mjm, nenv, seed=501), "mj_kinematics")
    model = loader.put_model(mjm).cast(dtype)
    return mjm, sources, model, loader.put_data(mjm, sources, model, dtype)


def mujoco_reference(mjm, sources, pnt, vec, geomgroup=None, flg_static=True, bodyexclude=-1):
    pnt, vec = np.broadcast_arrays(pnt, vec)
    if pnt.ndim < 3:
        pnt, vec = pnt.reshape(-1, 1, 3), vec.reshape(-1, 1, 3)
    pnt, vec = (np.broadcast_to(value, (len(sources), *value.shape[1:])) for value in (pnt, vec))
    dist = np.empty(pnt.shape[:-1])
    geomid = np.empty(pnt.shape[:-1], dtype=np.int32)
    mask = None if geomgroup is None else np.asarray(geomgroup, dtype=np.uint8)
    for env, source in enumerate(sources):
        for index in range(pnt.shape[1]):
            hit = np.empty(1, dtype=np.int32)
            dist[env, index] = mujoco.mj_ray(mjm, source, pnt[env, index].astype(np.float64),
                                            vec[env, index].astype(np.float64), mask,
                                            flg_static, bodyexclude, hit)
            geomid[env, index] = hit[0]
    return {"ray_dist": dist, "ray_geomid": geomid}


def check(scene, pnt, vec, expected=None, **options):
    from neuron_sim.render.core.ray import reference as ray

    mjm, sources, model, data = scene
    pnt, vec = np.asarray(pnt, dtype=model.dtype), np.asarray(vec, dtype=model.dtype)
    dist, geomid = ray.ray(model, data, pnt, vec, **options)
    want = mujoco_reference(mjm, sources, pnt, vec, **options)
    if pnt.ndim < 3:
        want = {name: value[:, 0] for name, value in want.items()}
    testing.assert_fields({"hit": dist >= 0}, {"hit": want["ray_dist"] >= 0}, "ray", dtype=model.dtype)
    testing.assert_fields({"ray_dist": dist, "ray_geomid": geomid}, want, "ray", dtype=model.dtype)
    assert dist.dtype == model.dtype
    assert geomid.dtype == np.int32
    if expected is not None:
        np.testing.assert_array_equal(geomid, np.broadcast_to(expected, geomid.shape))
    return dist, geomid


def test_ray_nothing(dtype):
    check(setup(dtype=dtype), [12.146, 1.865, 3.895], [0, 0, -1], -1)


def test_ray_no_geom_return_contract(dtype):
    scene = setup(dtype=dtype)
    empty = check(scene, [2, 1, 3], [.1, .2, -1], -1, geomgroup=(0,) * 6)
    hit = check(scene, [2, 1, 3], [.1, .2, -1], 0)
    assert tuple(value.dtype for value in empty) == tuple(value.dtype for value in hit)


def test_ray_plane(dtype):
    scene = setup(dtype=dtype)
    check(scene, [2, 1, 3], [.1, .2, -1], 0)
    check(scene, [0, 0, -.5], [.1, .2, -1], -1)


def test_ray_sphere(dtype):
    check(setup(dtype=dtype), [0, 0, 1.6], [.1, .2, -1], 1)


def test_ray_capsule(dtype):
    scene = setup(dtype=dtype)
    check(scene, [.5, 1, 1.6], [0, .05, -1], 2)
    check(scene, [-.5, 1, .05], [0, .05, 1], 2)
    check(scene, [0, 1, .75], [1, 0, 0], 2)


def test_ray_box(dtype):
    scene = setup(dtype=dtype)
    check(scene, [1, 0, 1.6], [0, .05, -1], 3)
    check(scene, [1, 0, .05], [0, .05, 1], 3)


def test_ray_mesh(dtype):
    scene = setup(dtype=dtype)
    check(scene, [2, 2, 2], [-1, -1, -1], 4)
    check(scene, [4, 2, 2], [2, 1, 1], -1)
    check(scene, [4, 2, 2], [-2, -1, -1], 5)


def test_ray_geomgroup(dtype):
    scene = setup(dtype=dtype)
    check(scene, [2, 1, 3], [.1, .2, -1], 0, geomgroup=(1, 0, 0, 0, 0, 0))
    check(scene, [2, 1, 3], [.1, .2, -1], -1, geomgroup=(0,) * 6)


def test_ray_flg_static(dtype):
    check(setup(dtype=dtype), [2, 1, 3], [.1, .2, -1], -1, flg_static=False)


@pytest.mark.parametrize("exclude", [0, (0,), (0, 1)])
def test_ray_bodyexclude(dtype, exclude, ray):
    scene = setup(dtype=dtype)
    pnt, vec = np.asarray([2, 1, 3], dtype=dtype), np.asarray([.1, .2, -1], dtype=dtype)
    dist, geomid = ray.ray(scene[2], scene[3], pnt, vec, bodyexclude=exclude)
    want = mujoco_reference(scene[0], scene[1], pnt, vec, bodyexclude=0)
    testing.assert_fields({"ray_dist": dist, "ray_geomid": geomid},
                          {name: value[:, 0] for name, value in want.items()}, "ray", dtype=dtype)
    np.testing.assert_array_equal(geomid, [-1])


def test_ray_invisible(dtype):
    mjm = testing.model("ray")
    mjm.geom_rgba[:] = 0
    check(setup(mjm, dtype), [2, 1, 3], [.1, .2, -1], -1)


@pytest.mark.parametrize("material_alpha,geom_alpha,expected", [(0, 1, -1), (1, 0, 0)])
def test_ray_material_visibility(dtype, material_alpha, geom_alpha, expected):
    mjm = mujoco.MjModel.from_xml_string(f"""<mujoco><asset>
      <material name="mat" rgba="1 1 1 {material_alpha}"/></asset><worldbody>
      <geom type="sphere" size="1" material="mat" rgba="1 1 1 {geom_alpha}"/>
      </worldbody></mujoco>""")
    check(setup(mjm, dtype), [0, 0, 3], [0, 0, -1], expected)


@pytest.mark.parametrize("kind", ["cylinder", "ellipsoid"])
def test_ray_cylinder_and_ellipsoid(dtype, kind):
    mjm = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
      <geom type="{kind}" size=".6 .9 .7" euler="23 41 57"/>
      </worldbody></mujoco>""")
    scene = setup(mjm, dtype, 4)
    check(scene, [[[0, 0, 3], [3, 0, 0], [0, 0, 0], [3, 3, 3]]],
          [[[0, 0, -2], [-1, 0, 0], [0, 0, 1], [1, 0, 0]]])


def test_ray_tie_uses_lowest_geomid(dtype):
    mjm = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="box" size="1 1 1"/><geom type="sphere" size="1"/>
      <geom type="sphere" size="1"/></worldbody></mujoco>""")
    check(setup(mjm, dtype), [0, 0, 3], [0, 0, -1], 0)


@pytest.mark.parametrize("speed", [.25, 1., 4.])
def test_ray_distant_sphere_precision(dtype, speed):
    mjm = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="sphere" size="1"/></worldbody></mujoco>""")
    check(setup(mjm, dtype), [1000, .8, 0], [-speed, 0, 0], 0)


@pytest.mark.parametrize("nenv", [7, 129])
def test_ray_many_environments(dtype, nenv):
    scene = setup(dtype=dtype, nenv=nenv)
    check(scene, [[[0, 0, 1.6], [1, 0, 1.6], [2, 1, 3]]], [[[0, 0, -1]]], [[1, 3, 5]])


@pytest.mark.parametrize("nenv,nray", [(0, 3), (1, 0), (7, 17), (129, 3)])
def test_ray_empty_and_batch_contract(dtype, nenv, nray, ray):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    _, _, model, data = setup(mjm, dtype, nenv)
    pnt = np.zeros((nenv, nray, 3), dtype=dtype)
    vec = np.ones_like(pnt)
    output = ray.run(model, data.replace(ray_pnt=pnt, ray_vec=vec))
    testing.assert_fields({"ray_dist": output.ray_dist, "ray_geomid": output.ray_geomid},
                          {"ray_dist": np.full((nenv, nray), -1.),
                           "ray_geomid": np.full((nenv, nray), -1, dtype=np.int32)}, "ray", dtype=dtype)


def mixed_scene():
    ray_only = ' contype="0" conaffinity="0"'
    bodies = "".join(f'<body pos="{index * 2} 0 1"><freejoint/>'
                     f'<geom type="{kind}" size=".4 .6 .5"'
                     f'{ray_only if kind in ("ellipsoid", "cylinder") else ""}/></body>'
                     for index, kind in enumerate(("sphere", "capsule", "ellipsoid", "cylinder", "box")))
    return mujoco.MjModel.from_xml_string(f"""<mujoco><asset>
      <mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
      <hfield name="terrain" nrow="5" ncol="7" size="2 1 1 .3"/>
      </asset><worldbody><geom type="plane" size="20 20 .1" pos="0 0 -2"/>
      {bodies}<body pos="-3 0 0"><freejoint/><geom type="mesh" mesh="tetra"/></body>
      <body pos="-5 0 0"><freejoint/><geom type="mesh" mesh="tetra"/></body>
      <geom type="hfield" hfield="terrain" pos="0 4 0" euler="5 10 20"{ray_only}/>
      <geom type="hfield" hfield="terrain" pos="5 4 0"{ray_only}/>
      </worldbody></mujoco>""")


def test_ray_four_environments_different_poses(dtype, ray):
    from neuron_sim.render.core.ray.static import groups

    mjm = mixed_scene()
    rng = np.random.default_rng(10505)
    mjm.hfield_data[:] = rng.uniform(.1, .9, mjm.nhfielddata)
    sources = testing.states(mjm, 4, seed=555)
    for source in sources:
        mujoco.mj_integratePos(mjm, source.qpos, source.qvel, .5)
    sources = testing.staged(mjm, sources, "mj_kinematics")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    targets = data.geom_xpos[:, 1:]
    offset = rng.normal(size=(4, 128, 3)).astype(dtype) * dtype(3)
    pnt = np.concatenate((targets + np.asarray([0, 0, 3], dtype=dtype), offset), axis=1)
    vec = np.concatenate((np.broadcast_to(np.asarray([0, 0, -2], dtype=dtype), targets.shape),
                          -offset + np.asarray([1, 0, .2], dtype=dtype)), axis=1)
    data = data.replace(ray_pnt=pnt, ray_vec=vec)
    before = {field.name: getattr(data, field.name).copy() for field in fields(data)
              if isinstance(getattr(data, field.name), np.ndarray)}
    output = ray.run(model, data)
    want = mujoco_reference(mjm, sources, pnt, vec)
    testing.assert_fields({"ray_dist": output.ray_dist, "ray_geomid": output.ray_geomid}, want, "ray", dtype=dtype)
    np.testing.assert_array_equal(output.ray_dist >= 0, want["ray_dist"] >= 0)
    assert output is not data
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(data, name), original)
        if name not in ray.BINDING.writes:
            assert getattr(output, name) is getattr(data, name)
    assert not np.array_equal(data.geom_xmat[0], data.geom_xmat[1])
    table = groups(model)
    assert table is groups(model)
    assert all(not ids.flags.writeable for _, ids, _ in table)
    assert len(next(ids for kind, ids, _ in table if kind == GeomType.MESH)) == 2
    assert len(next(ids for kind, ids, _ in table if kind == GeomType.HFIELD)) == 2


def test_ray_welded_static_and_group_clipping(dtype):
    mjm = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><body>
      <geom type="sphere" size="1"/><body><geom type="sphere" size="1" pos="3 0 0"/></body>
      </body><body pos="6 0 0"><freejoint/><geom type="sphere" size="1" group="5"/>
      </body></worldbody></mujoco>""")
    mjm.geom_group[:] = [-2, 8, 9]
    scene = setup(mjm, dtype)
    check(scene, [[[0, 0, 3], [3, 0, 3], [6, 0, 3]]], [[[0, 0, -1]]],
          [[-1, -1, 2]], flg_static=False, geomgroup=(0, 0, 0, 0, 0, 1))
    check(scene, [[[0, 0, 3], [3, 0, 3], [6, 0, 3]]], [[[0, 0, -1]]],
          [[0, -1, -1]], geomgroup=(1, 0, 0, 0, 0, 0))


@pytest.mark.parametrize("kind", ["SDF", "flex"])
def test_ray_build_rejects_unsupported_named_geometry(kind):
    from neuron_sim.runtime.layout_render import RayOptions
    from neuron_sim.render.core.ray.static import groups

    _, _, model, _ = setup()
    arrays, sizes = dict(model.arrays), dict(model.sizes)
    if kind == "SDF":
        arrays["geom_type"] = np.full(model.ngeom, GeomType.SDF, dtype=np.int32)
    else:
        sizes["nflex"] = 1
        arrays["name_flexadr"] = model.name_geomadr[:1]
    model = replace(model, arrays=arrays, sizes=sizes)
    with pytest.raises(NotImplementedError, match=f"{kind}.*plane"):
        groups(model, RayOptions(geomgroup=(0,) * 6))


def test_ray_invalid_inputs(dtype, ray):
    _, _, model, data = setup(dtype=dtype)
    with pytest.raises(ValueError, match="vector length"):
        ray.ray(model, data, np.zeros(3, dtype=dtype), np.zeros(3, dtype=dtype))
    with pytest.raises(ValueError, match="six group flags"):
        ray.ray(model, data, np.zeros(3, dtype=dtype), np.ones(3, dtype=dtype), geomgroup=(1, 0))
    with pytest.raises(NotImplementedError, match="geom type"):
        ray.ray_geom(np.ones(3, dtype=dtype), np.zeros(3, dtype=dtype), np.ones(3, dtype=dtype), GeomType.SDF)


def test_ray_geom_local_contract(dtype, ray):
    for kind in (GeomType.SPHERE, GeomType.CYLINDER):
        size = np.ones(3, dtype=dtype)
        pnt = np.asarray([[0, 0, 3], [3, 0, 3]], dtype=dtype)
        vec = np.asarray([0, 0, -1], dtype=dtype)
        dist = ray.ray_geom(size, pnt, vec, kind)
        testing.assert_fields({"ray_dist": dist}, {"ray_dist": np.asarray([2., -1.])}, "ray", dtype=dtype)


SCALES = tuple(1.5 if scale == 2 else scale for scale in gate.SCALES)
SWEEP = np.linspace(1.25, 1.75, 81)


@pytest.fixture(params=[np.float64, np.float32])
def reference_dtype(request):
    return request.param


def _check(mjm, model, data):
    reference = mixed._reference(mjm, data, None)
    output = ray.run(model, data)
    assert output.ray_dist.dtype == data.ray_vec.dtype
    mixed._check((output.ray_dist, output.ray_geomid), reference, data.ray_vec.dtype)
    return reference


def test_interleaved_probes(reference_dtype):
    mjm, model, data, slots = gate._scene(len(gate.POSES), 9, reference_dtype)
    vectors = data.ray_vec.copy()
    vectors[:, slots] = vectors[:, None, slots[0]] * np.asarray(SCALES, reference_dtype)[:, None, None]
    data = data.replace(ray_vec=vectors)
    depth, ids, candidates = _check(mjm, model, data)
    lane = slots[SCALES.index(1.5), 0]
    np.testing.assert_array_equal(ids[:4, lane], [gate.SPHERE, gate.MESH, gate.TERRAIN, gate.TERRAIN])
    assert candidates[3, lane, gate.SPHERE] == depth[3, lane] < candidates[3, lane, gate.MESH]
    np.testing.assert_array_equal(ids[:, slots[:, 1]], -1)
    for geom, mask in enumerate(np.eye(6, dtype=np.uint8)[:mjm.ngeom]):
        dist, selected = ray.ray(model, data, data.ray_pnt, vectors, geomgroup=mask)
        expected = candidates[..., geom]
        gate._close(dist, expected)
        np.testing.assert_array_equal(selected, np.where(expected >= 0, geom, -1))
        if reference_dtype == np.float64 and geom in (gate.TERRAIN, gate.SPHERE):
            assert dist[3, lane] == depth[3, lane]


def test_depth_crossing(reference_dtype):
    offsets = np.arange(-21, 22, dtype=reference_dtype) / 4096
    mjm, model, data, slots = gate._scene(len(offsets), 9, reference_dtype)
    positions = data.geom_xpos.copy()
    positions[:, gate.MESH, 2] = -1
    positions[:, gate.SPHERE, 2] = -.5 + offsets
    lane = slots[0, 0]
    points = np.broadcast_to(data.ray_pnt[3, lane], (len(offsets), len(SWEEP), 3))
    vectors = data.ray_vec[:, [lane]] * SWEEP.astype(reference_dtype)[:, None]
    _, ids, _ = _check(mjm, model, data.replace(geom_xpos=positions, ray_pnt=points, ray_vec=vectors))
    np.testing.assert_array_equal(ids[offsets < 0], gate.TERRAIN)
    np.testing.assert_array_equal(ids[offsets > 0], gate.SPHERE)
    assert set(ids[offsets == 0].ravel()) == {gate.TERRAIN, gate.SPHERE}


@pytest.mark.parametrize('below', [False, True])
def test_common_rotations(reference_dtype, below):
    quats = np.random.default_rng(921).normal(size=(48, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    rotations = np.empty((len(quats), 3, 3))
    for matrix, quat in zip(rotations, quats, strict=True):
        mj.mju_quat2Mat(matrix.ravel(), quat)
    rotations = rotations.astype(reference_dtype)
    mjm, model, data, slots = gate._scene(len(quats), 9, reference_dtype)
    lane = slots[0, 0]
    positions = data.geom_xpos[3].copy()
    origin = data.ray_pnt[3, lane].copy()
    direction = data.ray_vec[3, lane].copy()
    if below:
        positions[gate.MESH, 2] = 1
        positions[gate.SPHERE, 2] = mjm.geom_size[gate.SPHERE, 0] - mjm.hfield_size[0, 3]
        origin[2] *= -1
        direction[2] *= -1
    points = rotations @ origin
    directions = rotations @ direction
    rotated = data.replace(geom_xpos=positions @ rotations.transpose(0, 2, 1),
                           geom_xmat=rotations[:, None] @ data.geom_xmat[3],
                           ray_pnt=np.broadcast_to(points[:, None], (len(quats), len(SWEEP), 3)),
                           ray_vec=directions[:, None] * SWEEP.astype(reference_dtype)[:, None])
    _check(mjm, model, rotated)


@pytest.mark.parametrize('other', ['sphere', 'box'])
@pytest.mark.parametrize('reverse', [False, True])
def test_declaration_order(reference_dtype, other, reverse):
    geoms = ['<geom name="moving" type="sphere" size=".5" pos="0 0 -.5" group="0"/>',
             f'<geom name="fixed" type="{other}" size="1 1 1" pos="0 0 -1" group="1"/>']
    if reverse:
        geoms.reverse()
    mjm = mj.MjModel.from_xml_string(f'<mujoco><worldbody>{"".join(geoms)}</worldbody></mujoco>')
    source = mj.MjData(mjm)
    mj.mj_kinematics(mjm, source)
    model = loader.put_model(mjm).cast(reference_dtype)
    data = loader.put_data(mjm, [source], model, reference_dtype)
    vectors = SWEEP.astype(reference_dtype)[:, None] * np.array([0, 0, -1], reference_dtype)
    data = data.replace(ray_pnt=np.broadcast_to(np.array([0, 0, 4], reference_dtype), (1, len(SWEEP), 3)),
                        ray_vec=vectors[None])
    moving = mjm.geom('moving').id
    for offset in (-.125, 0, .125):
        positions = data.geom_xpos.copy()
        positions[:, moving, 2] += offset
        _, ids, candidates = _check(mjm, model, data.replace(geom_xpos=positions))
        assert np.all(candidates >= 0)
        if offset:
            np.testing.assert_array_equal(ids, moving if offset > 0 else 1 - moving)
        else:
            ties = candidates[..., 0] == candidates[..., 1]
            assert ties.any()
            np.testing.assert_array_equal(ids[ties], 0)


@pytest.fixture(params=[np.float64, np.float32])
def reference_scene(request):
    mjm, model, data, slots = gate._scene(len(gate.POSES), 9, request.param)
    vectors = data.ray_vec.copy()
    vectors[:, slots] = vectors[:, slots[0], :][:, None] * np.asarray(SCALES, request.param)[:, None, None]
    return mjm, model, data.replace(ray_vec=vectors), slots


def _compare(mjm, model, data, groups=None):
    dtype = data.ray_vec.dtype
    reference = mixed._reference(mjm, data, groups)
    result = ray.ray(model, data, data.ray_pnt, data.ray_vec, geomgroup=groups)
    assert result[0].dtype == dtype
    mixed._check(result, reference, dtype)
    return reference


def test_original_probes(reference_scene):
    mjm, model, data, slots = reference_scene
    depth, ids, candidates = _compare(mjm, model, data)
    lane = slots[SCALES.index(1.5), 0]
    assert ids[3, lane] == gate.TERRAIN
    assert depth[3, lane] == candidates[3, lane, gate.SPHERE]
    np.testing.assert_array_equal(ids[:3, lane], [gate.SPHERE, gate.MESH, gate.TERRAIN])
    np.testing.assert_array_equal(ids[:, slots[:, [1, 7]]], -1)
    assert np.all((candidates[0, slots[:, 8]] >= 0).sum(axis=-1) == 1)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_single_environment_near_and_exit(dtype):
    mjm, model, data, slots = gate._scene(1, 9, dtype)
    lanes = slots[0, [0, 2, 5]]
    data = data.replace(ray_pnt=data.ray_pnt[:, lanes], ray_vec=data.ray_vec[:, lanes] * 1.5)
    depth, ids, _ = _compare(mjm, model, data)
    np.testing.assert_array_equal(ids, gate.SPHERE)
    gate._close(depth.astype(dtype), np.array([[1.25, .4, .0625]]) / 1.5)


@pytest.mark.parametrize('geom', [gate.TERRAIN, gate.MESH, gate.SPHERE])
def test_isolated_roots(reference_scene, geom):
    mjm, model, data, slots = reference_scene
    depth, _, _ = _compare(mjm, model, data, np.eye(6, dtype=np.uint8)[geom])
    if geom == gate.SPHERE:
        lane = slots[SCALES.index(1.5), 0]
        assert depth[3, lane] == data.ray_pnt[3, lane, 2].item() / 1.5


@pytest.mark.parametrize('axis', [0, 2])
def test_boundary_grid(reference_scene, axis):
    mjm, model, data, slots = reference_scene
    dtype = data.ray_vec.dtype
    scales, offsets = np.meshgrid(np.linspace(1.45, 1.55, 25, dtype=dtype), np.arange(-12, 13, dtype=dtype) / 2048)
    origin = slots[0, 0]
    points = np.repeat(data.ray_pnt[:, origin:origin + 1], scales.size, axis=1)
    points[..., axis] += offsets.ravel()
    vectors = data.ray_vec[:, origin, None] * scales.reshape(-1, 1)
    _, ids, _ = _compare(mjm, model, data.replace(ray_pnt=points, ray_vec=vectors))
    if axis == 0:
        assert set(ids[4]) == {gate.SPHERE, gate.TERRAIN}


def _rotations():
    rng = np.random.default_rng(1426)
    quats = rng.normal(size=(8, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    yield from quats
    for half_angle in rng.uniform(0, np.pi, 2):
        yield np.array([np.cos(half_angle), 0, 0, np.sin(half_angle)])


@pytest.mark.parametrize('quat', list(_rotations()))
def test_rotated_competition(reference_scene, quat):
    mjm, model, data, slots = reference_scene
    rotation = np.empty((3, 3))
    mj.mju_quat2Mat(rotation.ravel(), quat)
    rotation = rotation.astype(data.ray_vec.dtype)
    lanes = slots[:, [0, 3, 6]].ravel()
    rotated = data.replace(geom_xpos=data.geom_xpos @ rotation.T, geom_xmat=rotation @ data.geom_xmat,
                           ray_pnt=data.ray_pnt[:, lanes] @ rotation.T, ray_vec=data.ray_vec[:, lanes] @ rotation.T)
    _compare(mjm, model, rotated)


def scene(geoms, nenv=1, assets=''):
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><asset>{assets}</asset><worldbody>{geoms}</worldbody></mujoco>')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    return mjm, source, model, loader.put_data(mjm, [source]*nenv, model, np.float32)


def vertical(data, height, nray):
    point = np.zeros((data.nenv, nray, 3), np.float32)
    point[..., 2] = height
    direction = np.zeros_like(point)
    direction[..., 2] = -1
    direction[:, 1::2, 2] = 1
    return data.replace(ray_pnt=point, ray_vec=direction)


@pytest.mark.simulator
@pytest.mark.parametrize('extra', ['', '<geom type="plane" size="1 1 .1" pos="4 0 0"/>'])
def test_extreme_same_payload(extra):
    from neuron_sim.render.core.ray import kernel as ray

    mjm, source, model, data = scene('<geom type="plane" size="0 0 .1"/>' + extra)
    data = vertical(data, RAY_MISS_T, 128)
    index = np.empty(1, np.int32)
    for lane, expected in enumerate(((RAY_MISS_T, 0), (-1., -1))):
        dist = mujoco.mj_ray(mjm, source, data.ray_pnt[0, lane].astype('d'), data.ray_vec[0, lane].astype('d'),
                             None, True, -1, index)
        assert (dist, index[0]) == expected
    for result in (numpy_ref.run(model, data), ray.build(model).simulate(data)):
        np.testing.assert_array_equal(result.ray_dist, np.tile([RAY_MISS_T, -1], (1, 64)))
        np.testing.assert_array_equal(result.ray_geomid, np.tile([0, -1], (1, 64)))


@pytest.mark.simulator
@pytest.mark.parametrize(('geom', 'asset', 'height', 'expected'), [
    ('', '', 3., -1.), ('<geom type="plane" size="0 0 .1"/>', '', 0., 0.),
    ('<geom type="box" size="1 1 1"/><geom type="sphere" size="1"/>', '', 3., 2.),
    ('<geom type="cylinder" size=".5 1"/>', '', 2., 1.),
    ('<geom type="mesh" mesh="m"/>', '<mesh name="m" vertex="-1 -1 1  1 -1 1  0 1 1  0 0 0"/>', 2., 1.),
    ('<geom type="hfield" hfield="h"/>', '<hfield name="h" size="1 1 1 .1" nrow="3" ncol="3"/>', 2., 2.),
])
def test_candidates(geom, asset, height, expected):
    from neuron_sim.render.core.ray import kernel as ray

    _, _, model, data = scene(geom, assets=asset)
    result = ray.build(model).simulate(vertical(data, height, 48))
    np.testing.assert_allclose(result.ray_dist, np.tile([expected, -1], (1, 24)), atol=1e-6)
    np.testing.assert_array_equal(result.ray_geomid, np.tile([0 if geom else -1, -1], (1, 24)))


@pytest.mark.simulator
@pytest.mark.parametrize(('kwargs', 'expected'), [({'flg_static': False}, (1.5, 1)),
                                                 ({'bodyexclude': [1]}, (1., 0)),
                                                 ({'geomgroup': (0, 0, 0, 1, 0, 0)}, (1.5, 1))])
def test_build_filter(kwargs, expected):
    from neuron_sim.render.core.ray import kernel as ray

    _, _, model, data = scene('<geom type="plane" size="0 0 .1"/><body pos="0 0 -1"><freejoint/>'
                              '<geom type="sphere" size=".5" group="3"/></body>')
    result = ray.build(model, **kwargs).simulate(vertical(data, 1., 48))
    np.testing.assert_array_equal(result.ray_dist, np.tile([expected[0], -1], (1, 24)))
    np.testing.assert_array_equal(result.ray_geomid, np.tile([expected[1], -1], (1, 24)))


@pytest.mark.simulator
def test_binding_cache_capacity_and_public_padding():
    from neuron_sim.render.core.ray import kernel as ray
    from neuron_sim.runtime import conv as _conv

    assert ray.BINDING is BINDING is numpy_ref.BINDING
    _, _, model, data = scene('<geom type="plane" size="0 0 .1"/>', 4)
    data = vertical(data, 1., 256)
    data.geom_xpos[:, 0, 2] = -np.arange(4)
    kernel = ray.build(model, 4, nenv=4, nray=256)
    assert kernel is ray.build(model, 4, nenv=4, nray=256)
    assert kernel is not ray.build(model, 4, nenv=1, nray=256)
    padded, valid = layout.pad(data, 1)
    normal = kernel.simulate(data)
    padded.ray_pnt[~valid] = 0
    changed = kernel.simulate(padded)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(normal, name), getattr(changed, name)[valid])
    np.testing.assert_array_equal(normal.ray_dist[:, 0], np.arange(1, 5))
    for name in ('ray', 'humanoid', 'convex'):
        sample = loader.put_model(testing.model(name))
        for width in (1, 4):
            assert 0 < ray.sbuf_bytes(sample, width) <= _conv.CAPACITY
        with pytest.raises(_conv.CapacityError):
            ray.build(sample, 4096)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', ['ray', 'humanoid', 'convex', 'extreme'])
def test_compiled_model(name, tmp_path):
    from neuron_sim.render.core.ray import kernel as ray
    from tests.support import kernel_contract_checks as _testing

    if name == 'extreme':
        _, _, model, data = scene('<geom type="plane" size="0 0 .1"/><geom type="plane" size="1 1 .1" pos="4 0 0"/>')
        data = vertical(data, RAY_MISS_T, 128)
    else:
        mjm = testing.model(name)
        sources = testing.staged(mjm, testing.states(mjm, 1, seed=105), 'mj_kinematics')
        model = loader.put_model(mjm)
        data = vertical(loader.put_data(mjm, sources, model, np.float32), 6., 128)
        targets = np.resize(np.flatnonzero(model.geom_type != 0), 128)
        jitter = np.random.default_rng(105).uniform(-.03, .03, (128, 2))
        data.ray_pnt[0, :, :2] = data.geom_xpos[0, targets, :2] + jitter
    expected = numpy_ref.run(model, data)
    if name != 'extreme':
        assert np.any(expected.ray_geomid > 0) and np.any(expected.ray_geomid == -1)
    kernel = ray.build(model)
    args = next(kernel.batches(data))
    compiler = compiled_support.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    want = {key: getattr(expected, key) for key in BINDING.writes}
    got = {key: array.reshape(1, 128) for key, array in zip(BINDING.writes, outputs, strict=True)}
    kernel.simulate(data)
    if name == 'extreme':
        for key in BINDING.writes:
            np.testing.assert_array_equal(got[key], want[key])
    else:
        _testing.assert_kernel_fields('ray', name, got, want)


def floats(bits):
    return np.array(bits, np.uint32).view(np.float32)


ORIGIN = floats([1035489771, 772997120, 828768256])
RADIUS = np.float32(.09)
OUTSIDE = np.nextafter(RADIUS, np.float32(1))
CASES = (
    (ORIGIN, floats([1065807697, 3195706479, 1056693112]), True),
    (ORIGIN, floats([1065807697, 3198229356, 1056693112]), True),
    ([OUTSIDE, 0, 0], [1, 0, 0], False),
    ([OUTSIDE, 0, 0], [0, 1, 0], False),
    ([0, 0, 0], [1, 0, 0], True),
    ([OUTSIDE, *ORIGIN[1:]], floats([1065807697, 3195706479, 1056693112]), False),
    ([OUTSIDE, *ORIGIN[1:]], floats([1065807697, 3198229356, 1056693112]), False),
    ([OUTSIDE, 0, 0], [2259, 0, 0], False),
    (floats([1035489771, 3006529536, 847249408]), floats([1065328320, 3204858245, 3179579690]), True),
    (floats([1035489771, 857735168, 3001024512]), floats([1065328320, 1059720888, 3179579692]), True),
    (floats([1035489771, 857735168, 3001024512]), floats([1065328320, 1057374597, 3179579688]), True),
    ([RADIUS, 0, 0], [1, 0, 0], True),
)


@pytest.fixture(scope='module', params=[1, 4], ids=['G1', 'G4'])
def batch(request):
    group = request.param
    _, _, model, data = scene('<geom type="sphere" size=".09"/>' * 2)
    index = np.arange(128 * group) % len(CASES)
    points, directions = (np.asarray([case[axis] for case in CASES], np.float32)[index] for axis in (0, 1))
    data = data.replace(ray_pnt=points[None], ray_vec=directions[None])
    expected = ray_sphere(model.geom_size[0], points, directions)
    return group, model, data, index, expected


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    return request.param


@pytest.fixture(scope='module', params=['primitive', 'nearest'])
def results(batch, backend, request, tmp_path_factory):
    import nki

    from neuron_sim.primitives.ray_prim import kernel as _ray_prim
    from neuron_sim.render.core.ray import kernel as ray
    from tests.support import kernel_contract_checks as _testing

    group, model, data, index, expected = batch
    if request.param == 'primitive':
        kernel = _ray_prim.build(model, group)
        args = tuple(np.broadcast_to(field.reshape(group, 128, 3).transpose(1, 0, 2)[..., None], shape).copy()
                     for field, shape in zip((data.ray_pnt, data.ray_vec), kernel.shapes, strict=True))
    else:
        kernel = ray.build(model, group)
        args = next(kernel.batches(data))
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    else:
        compiler = compiled_support.fresh()
        directory = tmp_path_factory.mktemp(f'{request.param}-G{group}')
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(directory),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    if request.param == 'primitive':
        np.testing.assert_array_equal(outputs[..., 0], outputs[..., 1])
        distance = outputs[..., :1]
        geomid = None
    else:
        distance, geomid = outputs
        geomid = geomid.swapaxes(0, 1).reshape(-1)
    return index, expected, distance.swapaxes(0, 1).reshape(-1), geomid


@pytest.mark.parametrize('case', range(len(CASES)), ids=['original-1', 'original-2', 'outward', 'tangent',
                                                        'inside', 'outside-1', 'outside-2', 'scaled-outward',
                                                        'state1005', 'state1049-col6', 'state1049-col8', 'surface'])
def test_root(results, case):
    from tests.support import kernel_contract_checks as _testing

    index, expected, distance, geomid = results
    lanes = index == case
    hit = CASES[case][2]
    np.testing.assert_array_equal(expected[lanes] >= 0, hit)
    if geomid is None:
        np.testing.assert_array_equal(distance[lanes] != RAY_MISS_T, hit)
    else:
        np.testing.assert_array_equal(geomid[lanes], 0 if hit else -1)
    if hit:
        _testing.assert_kernel_fields('ray', 'ray', {'ray_dist': distance[lanes]}, {'ray_dist': expected[lanes]})
        if case in (0, 1, 8, 9, 10):
            assert np.all(distance[lanes] > 0.)
        elif case == 11:
            np.testing.assert_array_equal(distance[lanes], 0.)
    else:
        np.testing.assert_array_equal(distance[lanes], RAY_MISS_T if geomid is None else -1)


@pytest.fixture(scope='module')
def execute(backend, tmp_path_factory):
    from neuron_sim.render.core.ray import kernel as ray
    from tests.support import kernel_contract_checks as _testing

    results = {}

    def run(case):
        if case not in results:
            mjm, model, data = surface.scene(case, np.float32)
            kernel = ray.build(model, G=min(data.nenv, 32), nenv=data.nenv, nray=data.ray_pnt.shape[1])
            result = mixed._execute(kernel, data, backend, tmp_path_factory.mktemp(case))
            reference = mixed._reference(mjm, data, None)
            surface.check(data, result, reference)
            if case == 'probes':
                surface.check_scales(data, result[0], reference)
            cpu = surface.ray.run(model, data)
            _testing.assert_kernel_fields('ray', '*', {'ray_dist': result[0]}, {'ray_dist': cpu.ray_dist})
            results[case] = result
        return results[case]

    return run


def test_minimal(execute):
    _, ids = execute('minimal')
    assert ids.item() == 1


@pytest.mark.parametrize('index', range(len(surface.SCALES)))
def test_probes(execute, index):
    _, ids = execute('probes')
    lane = 9 * index
    assert ids[4, lane + 6] == 2
    assert ids[3, lane] in (0, 2)
    np.testing.assert_array_equal(ids[:, lane + 1], -1)


@pytest.mark.parametrize('index', range(len(surface.HEIGHTS)))
def test_scan(execute, index):
    _, ids = execute('scan')
    width = len(surface.SWEEP)
    block = ids[:, index * width:(index + 1) * width]
    assert set(block[len(surface.OFFSETS):].ravel()) == {0, 1}
    np.testing.assert_array_equal(block[:len(surface.OFFSETS)][surface.OFFSETS >= 2.**-21], 1)
    np.testing.assert_array_equal(block[:len(surface.OFFSETS)][surface.OFFSETS <= -2.**-21], 0)


XML = '''<mujoco><worldbody>
  <body><joint type="slide" axis="1 0 0"/><geom type="box" size=".375 .5 .5"/></body>
  <body><joint type="slide" axis="1 0 0"/><geom type="sphere" size=".625"/></body>
</worldbody></mujoco>'''


def cast_ray(mjm, source, point, direction, exclude=-1):
    geomid = np.empty(1, np.int32)
    distance = mujoco.mj_ray(mjm, source, point.astype('d'), direction.astype('d'), None, True, exclude, geomid)
    return distance, geomid[0]


def freeze(path, nenv=129):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    sources = []
    for env in range(nenv):
        source = mujoco.MjData(mjm)
        depths = (2.1234567 + env / 1024, 5.2345678 + env / 512)
        source.qpos[:] = depths[::-1] if env % 2 else depths
        mujoco.mj_kinematics(mjm, source)
        sources.append(source)
    poses = loader.put_data(mjm, sources, model, np.float32)
    points = np.full((nenv, 2, 3), .123456789, np.float32)
    directions = np.zeros_like(points)
    directions[:, 0, 0] = directions[:, 1, 1] = 1
    data = poses.replace(ray_pnt=points, ray_vec=directions)
    inputs = {name: getattr(data, name) for name in BINDING.reads}
    dist = np.empty(points.shape[:2], np.float32)
    geomid = np.empty(dist.shape, np.int32)
    far_dist = np.empty(nenv, np.float32)
    far_id = np.empty(nenv, np.int32)
    for env, source in enumerate(sources):
        source.geom_xpos[:] = data.geom_xpos[env]
        source.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        for lane in range(points.shape[1]):
            dist[env, lane], geomid[env, lane] = cast_ray(mjm, source, points[env, lane], directions[env, lane])
        winner = geomid[env, 0]
        assert winner == env % 2 and dist[env, 0] > 1
        assert (dist[env, 1], geomid[env, 1]) == (-1, -1)
        far_dist[env], far_id[env] = cast_ray(mjm, source, points[env, 0], directions[env, 0],
                                             mjm.geom_bodyid[winner])
        assert far_id[env] == 1 - winner and far_dist[env] > dist[env, 0] + 2
    expected = {'ray_dist': dist, 'ray_geomid': geomid}
    reference = numpy_ref.run(model, data)
    writes = {name: getattr(reference, name) for name in BINDING.writes}
    testing.assert_fields(writes, expected, 'ray', dtype=np.float32)
    np.savez(path, xml=XML, **inputs, **writes, **{f'c_{key}': value for key, value in expected.items()},
             far_dist=far_dist, far_id=far_id)


def compiled(kernel, data, directory):
    compiler = compiled_support.fresh()
    nray = data.ray_pnt.shape[1]
    assert 0 < nray <= 128
    chunks = {name: [] for name in kernel.writes}
    for index, ports in enumerate(kernel.batches(data)):
        neff, outputs = compiler.compile_trn2(kernel.function, *ports, simulate_compiled=True,
                                              artifacts_dir=str(directory / f'batch{index}'))
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.writes, outputs, strict=True):
            assert tile.shape == (128, kernel.G, 1, 1)
            chunks[name].append(tile[:nray, :, 0, 0].T)
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


def replay(path, nenv, backend, directory):
    from neuron_sim.render.core.ray import kernel as ray
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        model = loader.put_model(mujoco.MjModel.from_xml_string(packet['xml'].item())).cast(np.float32)
        data = loader.make_data(model, nenv, np.float32).replace(**{key: packet[key][:nenv] for key in BINDING.reads})
        kernel = ray.build(model, G=min(32, nenv), nenv=nenv, nray=data.ray_pnt.shape[1])
        if backend == 'nki':
            with _testing.simulator_only():
                result = kernel.simulate(data)
            actual = {key: getattr(result, key) for key in kernel.writes}
        else:
            assert backend == 'compiled'
            actual = compiled(kernel, data, directory)
        expected = {key: packet[key][:nenv] for key in BINDING.writes}
        c_expected = {key: packet[f'c_{key}'][:nenv] for key in BINDING.writes}
    _testing.assert_kernel_fields('ray', '*', actual, expected)
    _testing.assert_kernel_fields('ray', '*', actual, c_expected)
    return actual, expected


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    path = tmp_path_factory.mktemp('inputs') / 'ray.npz'
    freeze(path)
    return path


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_replay(packet, nenv, backend, tmp_path):
    replay(packet, nenv, backend, tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('field,far', [('ray_dist', 'far_dist'), ('ray_geomid', 'far_id')])
def test_reject_farther_write(packet, field, far, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    actual, expected = replay(packet, 7, 'nki', tmp_path)
    with np.load(packet, allow_pickle=False) as archive:
        actual[field][:2, 0] = archive[far][:2]
    with pytest.raises(AssertionError, match=field):
        _testing.assert_kernel_fields('ray', '*', actual, expected)
