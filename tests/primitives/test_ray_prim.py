# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Primitive rays compared independently with MuJoCo 4.1.0 C.

Then the primitive ray kernel in the NKI simulator and as a trn2 compiled program against the NumPy functions.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.ray_prim import reference as ray
from neuron_sim.primitives.ray_prim import reference as numpy_ref
from neuron_sim.types import GeomType, Model, Option
from tests.support import compiled
from tests.support.fixtures import assert_fields

SHAPES = ("plane", "sphere", "capsule", "ellipsoid", "box")
SIZES = ((1, 2, .1), (1, 0, 0), (.5, 1, 0), (1, 2, .5), (1, 2, .5))


@pytest.fixture(params=(np.float32, np.float64), ids=("float32", "float64"))
def dtype(request):
    return request.param


def reference_check(got, want, dtype):
    got, want = np.asarray(got), np.asarray(want, dtype=np.float64)
    assert got.shape == want.shape
    assert got.dtype == np.dtype(dtype)
    assert_fields({"hit": got >= 0}, {"hit": want >= 0}, "ray", dtype=dtype)
    assert_fields({"ray_dist": got}, {"ray_dist": want}, "ray", dtype=dtype)


def compare(shape, size, pnt, vec, dtype):
    size, pnt, vec = np.broadcast_arrays(*(np.asarray(value, dtype=dtype) for value in (size, pnt, vec)))
    got = getattr(ray, "ray_" + shape)(size, pnt, vec)
    want = np.empty(pnt.shape[:-1], dtype=np.float64)
    geomtype = getattr(mujoco.mjtGeom, "mjGEOM_" + shape.upper())
    for index in np.ndindex(want.shape):
        want[index] = mujoco.mju_rayGeom(np.zeros(3), np.eye(3).ravel(), size[index].astype(np.float64),
                                         pnt[index].astype(np.float64), vec[index].astype(np.float64), geomtype)
    reference_check(got, want, dtype)
    return got


def upstream(shape, points, vectors, dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="plane" size="4 4 4" type="plane"/>
      <geom name="sphere" pos="0 0 1" size=".5" type="sphere"/>
      <geom name="capsule" pos="0 1 1" quat="0 .3826834 0 .9238795" size=".25 .5" type="capsule"/>
      <geom name="box" pos="1 0 1" quat="0 .3826834 0 .9238795" size=".5 .25 .3" type="box"/>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geomid = model.geom(shape).id
    rotation = data.geom_xmat[geomid].reshape(3, 3)
    pnt, vec = np.asarray(points, dtype=dtype), np.asarray(vectors, dtype=dtype)
    vec /= np.linalg.norm(vec, axis=-1, keepdims=True)
    pnt = ((pnt - data.geom_xpos[geomid]) @ rotation).astype(dtype)
    vec = (vec @ rotation).astype(dtype)
    return compare(shape, model.geom_size[geomid], pnt, vec, dtype)


def test_ray_plane(dtype):
    got = upstream("plane", ((2, 1, 3), (0, 0, -.5)), ((.1, .2, -1), (.1, .2, -1)), dtype)
    assert got[0] >= 0 and got[1] == -1


def test_ray_sphere(dtype):
    assert upstream("sphere", (0, 0, 1.6), (.1, .2, -1), dtype) >= 0


def test_ray_capsule(dtype):
    got = upstream("capsule", ((.5, 1, 1.6), (-.5, 1, .05), (0, 1, .75)),
                   ((0, .05, -1), (0, .05, 1), (1, 0, 0)), dtype)
    assert np.all(got >= 0)


def test_ray_box(dtype):
    got = upstream("box", ((1, 0, 1.6), (1, 0, .05)), ((0, .05, -1), (0, .05, 1)), dtype)
    assert np.all(got >= 0)


@pytest.mark.parametrize("shape,size", tuple(zip(SHAPES[1:], SIZES[1:], strict=True)))
def test_inside_away_and_surface(shape, size, dtype):
    got = compare(shape, size, ((0, 0, 0), (3, 0, 0), (size[0], 0, 0)),
                  ((2, 0, 0), (1, 0, 0), (1, 0, 0)), dtype)
    reference_check(got, (size[0] / 2, -1, 0), dtype)


def test_finite_plane_boundaries(dtype):
    pnt = ((1, 2, 1), (1.01, 2, 1), (0, 2.01, 1), (0, 0, 0), (0, 0, -1), (0, 0, 1))
    vec = ((0, 0, -1),) * 5 + ((0, 0, 1),)
    reference_check(compare("plane", (1, 2, 0), pnt, vec, dtype), (1, -1, -1, 0, -1, -1), dtype)
    reference_check(compare("plane", (0, -1, 0), (100, 200, 1), (0, 0, -2), dtype), .5, dtype)


def test_tangent_double_root(dtype):
    reference_check(compare("sphere", (1, 0, 0), (-2, 1, 0), (1, 0, 0), dtype), 2, dtype)
    reference_check(ray._ray_quad(dtype(1), dtype(-2), dtype(4)), 2, dtype)


def test_negative_discriminant(dtype):
    reference_check(compare("sphere", (1, 0, 0), (-2, 1.25, 0), (1, 0, 0), dtype), -1, dtype)
    reference_check(ray._ray_quad(dtype(1), dtype(-2), dtype(5)), -1, dtype)


def test_reference_degenerate_direction(dtype):
    for speed in (0, 1e-8):
        reference_check(compare("sphere", (1, 0, 0), (-2, 0, 0), (speed, 0, 0), dtype), -1, dtype)
    reference_check(ray._ray_quad(dtype(1e-16), dtype(-2e-8), dtype(3)), -1, dtype)


def test_quad_root_selection_and_threshold(dtype):
    a = np.array((1, 1, 1, 1, 1e-15, 1e-16, -1), dtype=dtype)
    b = np.array((-2, 0, 2, -1, -1e-15, -1e-16, 0), dtype=dtype)
    c = np.array((3, -1, 3, 0, 0, 0, 1), dtype=dtype)
    reference_check(ray._ray_quad(a, b, c), (1, 1, -1, 0, 0, -1, -1), dtype)


def test_capsule_valid_hemispheres(dtype):
    pnt = ((0, 0, 0), (0, 0, 3), (0, 0, -3), (0, 0, 1.25), (0, 0, -1.25),
           (-2, .5, 0), (-2, .5, 1), (-2, .5, -1), (2, 0, 3))
    vec = ((0, 0, 1), (0, 0, -1), (0, 0, 1), (0, 0, -1), (0, 0, 1),
           (1, 0, 0), (1, 0, 0), (1, 0, 0), (-1, 0, -2))
    compare("capsule", (.5, 1, 0), pnt, vec, dtype)


@pytest.mark.parametrize("shape,size", tuple(zip(SHAPES, SIZES, strict=True)))
@pytest.mark.parametrize("batch", ((1, 1), (3, 7)))
def test_batch_c_reference(shape, size, batch, dtype):
    rng = np.random.default_rng(2701)
    pnt = rng.uniform(-3, 3, (*batch, 3)).astype(dtype)
    vec = rng.normal(size=(*batch, 3)).astype(dtype)
    vec[0, 0] = 0
    compare(shape, size, pnt, vec, dtype)
    compare(shape, size, pnt, -pnt, dtype)


@pytest.mark.parametrize("shape,size", tuple(zip(SHAPES, SIZES, strict=True)))
def test_cross_broadcast_and_input_unchanged(shape, size, dtype):
    pnt = np.array([[[-3, 0, 1]], [[0, 0, 0]], [[3, 0, 1]]], dtype=dtype)
    vec = np.array(((1, 0, 0), (-1, 0, 0), (0, 0, -1), (0, 0, 1),
                    (1, 1, 1), (-1, -1, -1), (0, 0, 0)), dtype=dtype)
    size = np.broadcast_to(np.array(size, dtype=dtype), (3, 1, 3)).copy()
    originals = [value.copy() for value in (size, pnt, vec)]
    want = compare(shape, size, pnt, vec, dtype)
    got = getattr(ray, "ray_" + shape)(size, pnt, vec)
    assert got.shape == (3, 7)
    reference_check(got, want, dtype)
    for actual, original in zip((size, pnt, vec), originals, strict=True):
        np.testing.assert_array_equal(actual, original)


def test_box_faces_edges_and_parallel(dtype):
    pnt = np.array(((3, 0, 0), (-3, 0, 0), (0, 3, 0), (0, -3, 0), (0, 0, 3), (0, 0, -3),
                    (-3, 1, 1), (-3, 1.01, 1), (1, 0, 0), (0, 0, 0)), dtype=dtype)
    vec = np.array(((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1),
                    (1, 0, 0), (1, 0, 0), (0, 1, 0), (1e-8, 0, 0)), dtype=dtype)
    compare("box", (1, 1, 1), pnt, vec, dtype)


def test_plane_direction_threshold(dtype):
    threshold = dtype(mujoco.mjMINVAL)
    vec = np.zeros((4, 3), dtype=dtype)
    vec[:, 2] = (0, threshold, -threshold / 2, -threshold * 2)
    compare("plane", (0, 0, 0), (0, 0, 1), vec, dtype)


KINDS = (GeomType.PLANE, GeomType.SPHERE, GeomType.CAPSULE, GeomType.ELLIPSOID, GeomType.BOX)


def build(model, G=1):
    from neuron_sim.primitives.ray_prim import kernel as _ray_prim

    return _ray_prim.build(model, G=G)


def model_for(kinds, count=4):
    kinds = np.repeat(kinds, count)
    sizes = np.random.default_rng(102).uniform(.65, 1.5, (len(kinds), 3)).astype('f')
    sizes[0] = 1
    sizes[(kinds == GeomType.PLANE) & (np.arange(len(kinds)) % 2 == 1), 0] = 0
    return Model(Option(), {'ngeom': len(kinds)}, {'geom_size': sizes, 'geom_type': kinds}, {}, np.float32)


def inputs(kernel, seed):
    rng = np.random.default_rng(seed)
    point, direction = (rng.normal(size=kernel.shapes[0]).astype('f') for _ in range(2))
    direction[::3] = -point[::3]
    return point, direction


def reference(model, point, direction):
    parts = []
    start = 0
    for kind in KINDS:
        sizes = model.geom_size[model.geom_type == kind]
        if len(sizes):
            section = slice(start, start + len(sizes))
            local = (np.moveaxis(array[..., section], 2, -1) for array in (point, direction))
            parts.append(getattr(numpy_ref, 'ray_' + kind.name.lower())(sizes, *local))
            start += len(sizes)
    return np.concatenate(parts, axis=-1)[:, :, None, :]


def check(actual, expected):
    from neuron_sim.runtime.layout_render import RAY_MISS_T
    from tests.support import kernel_contract_checks as _testing

    assert RAY_MISS_T == np.finfo(np.float32).max
    hits = expected >= 0
    np.testing.assert_array_equal(actual < RAY_MISS_T, hits)
    np.testing.assert_array_equal(actual[~hits], RAY_MISS_T)
    _testing.assert_kernel_fields('ray', 'ray', {'ray_dist': actual[hits]}, {'ray_dist': expected[hits]})
    return abs(actual[hits] - expected[hits]).max(initial=0.)


def simulate(kernel, point, direction):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return nki.simulate(kernel.function)(point, direction)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', KINDS, ids=lambda kind: kind.name.lower())
def test_random_family(kind):
    model = model_for([kind])
    kernel = build(model)
    point, direction = inputs(kernel, 102 + kind)
    expected = reference(model, point, direction)
    assert np.all((expected >= 0).any(axis=0)) and np.all((expected < 0).any(axis=0))
    check(simulate(kernel, point, direction), expected)


@pytest.mark.simulator
def test_sphere_candidates():
    kernel = build(model_for([GeomType.SPHERE], 1))
    point = np.tile([[-2, 1, 0], [2, 0, 0], [0, 0, 0], [-2, 2, 0]], (32, 1)).astype('f').reshape(kernel.shapes[0])
    direction = np.zeros_like(point)
    direction[:, :, 0] = 1.
    actual = simulate(kernel, point, direction)
    expected = np.tile(np.array([2., -1., 1., -1.], 'f'), 32).reshape(actual.shape)
    check(actual, expected)
    check(simulate(kernel, point, direction * 0), np.full_like(actual, -1))


@pytest.mark.simulator
def test_surface_zero_root():
    kernel = build(model_for([GeomType.SPHERE], 1))
    point, direction = inputs(kernel, 6)
    point[:] = 0
    point[:, :, 0] = 1
    np.testing.assert_array_equal(simulate(kernel, point, direction), 0.)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', [GeomType.SPHERE, GeomType.CAPSULE, GeomType.ELLIPSOID, GeomType.BOX])
def test_kernel_degenerate_direction(kind):
    kernel = build(model_for([kind], 1))
    point = np.zeros(kernel.shapes[0], 'f')
    direction = np.zeros_like(point)
    point[:, :, 0] = -2
    direction[:, :, 0] = 1e-8
    check(simulate(kernel, point, direction), np.full((128, 1, 1, 1), -1, 'f'))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_environment_isolation(nenv):
    model = model_for(KINDS)
    kernel = build(model, G=4)
    for start in range(0, nenv, kernel.G):
        point, direction = inputs(kernel, 410 + start)
        count = min(nenv - start, kernel.G)
        normal = simulate(kernel, point, direction)[:, :count]
        check(normal, reference(model, point[:, :count], direction[:, :count]))
        if count != kernel.G:
            point[:, count:] = 0
            direction[:, count:] = 0
            np.testing.assert_array_equal(simulate(kernel, point, direction)[:, :count], normal)


@pytest.mark.compiled
@pytest.mark.parametrize(('group', 'seed'), [(1, 101), (4, 1003)])
def test_combined_trn2(tmp_path, group, seed):
    model = model_for(KINDS)
    kernel = build(model, G=group)
    point, direction = inputs(kernel, seed)
    compiler = compiled.fresh()
    neff, result = compiler.compile_trn2(kernel.function, point, direction, artifacts_dir=str(tmp_path),
                                         simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    check(result, reference(model, point, direction))


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        _testing.check_capacity('_ray_prim', 'ray', group)
        for kind in KINDS:
            single = build(model_for([kind]), G=group)
            assert single.sbuf_peak <= _conv.CAPACITY
        kernel = build(model_for(KINDS), G=group)
        assert kernel.sbuf_peak <= _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match='bytes/partition exceeds 212984'):
        build(model_for(KINDS), G=128)
