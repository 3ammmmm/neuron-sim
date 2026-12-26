"""Analytic segment checks and independent MuJoCo C shadow queries, then the kernel against the reference.

The kernel cases check finite shadow segments against analytic cases, the reference and MuJoCo C.
"""

from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.render.lighting.shadow_visibility.reference import shadow_visibility as reference
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing

SURFACE = '<geom type="box" size="5 5 .5" pos="0 0 -.5"/>'
SPHERE = '<geom type="sphere" size=".25" pos="0 0 1"/>'


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def reference_query():
    from neuron_sim.render.lighting.shadow_visibility.reference import shadow_visibility

    return shadow_visibility


def reference_scene(dtype, geoms, nenv=1):
    mjm = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{geoms}</worldbody></mujoco>")
    sources = [mujoco.MjData(mjm) for _ in range(nenv)]
    for source in sources:
        mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    return model, data, mjm, sources


def reference_check(result, dtype, visible, dist, geomid):
    assert result.visible.dtype == np.bool_
    assert result.ray_geomid.dtype == np.int32
    expected = {
        "visible": np.asarray(visible, bool),
        "ray_dist": np.asarray(dist, float),
        "ray_geomid": np.asarray(geomid, np.int32),
    }
    testing.assert_fields(result._asdict(), expected, "ray", dtype=dtype)


@pytest.mark.parametrize("height, distance", [(1, .75), (2, 1.75), (2.25, -1), (3, -1), (-1, -1)])
def test_segment_endpoints(reference_query, dtype, height, distance):
    model, data, _, _ = reference_scene(dtype, SURFACE + f'<geom type="sphere" size=".25" pos="0 0 {height}"/>')
    result = reference_query(model, data, [[[0, 0, 0]]], 0, True, light_xpos=[0, 0, 2])
    reference_check(result, dtype, [[distance < 0]], [[distance]], [[-1 if distance < 0 else 1]])


def test_owner_and_nearby_sibling_on_same_body(reference_query, dtype):
    gap = 2**-20
    sibling = f'<geom type="box" size=".125 .125 .125" pos="0 0 {.125 + gap}"/>'
    model, data, _, _ = reference_scene(dtype, SURFACE + sibling)
    assert model.geom_bodyid[0] == model.geom_bodyid[1]
    result = reference_query(model, data, [[[0, 0, 0], [1, 0, 0]]], 0, True, light_xdir=[0, 0, -7])
    reference_check(result, dtype, [[False, True]], [[gap, -1]], [[1, -1]])


def test_rounded_surface_self_hit_and_multiple_owners(reference_query, dtype):
    model, data, _, _ = reference_scene(dtype, SURFACE + SPHERE)
    inside = np.nextafter(dtype(1.25), dtype(1))
    result = reference_query(model, data, [[[0, 0, 0], [0, 0, inside]]], [[0, 1]], True, light_xpos=[0, 0, 2])
    reference_check(result, dtype, [[False, True]], [[.75, -1]], [[1, -1]])


def test_other_zero_hit_does_not_hide_blocker(reference_query, dtype):
    model, data, _, _ = reference_scene(dtype, SURFACE * 2 + SPHERE)
    result = reference_query(model, data, [[[0, 0, 0]]], 0, True, light_xpos=[0, 0, 2])
    reference_check(result, dtype, [[False]], [[.75]], [[2]])


def test_direction_is_opposite_emission_and_unbounded(reference_query, dtype):
    model, data, _, _ = reference_scene(dtype, SURFACE + '<geom type="sphere" size="1" pos="0 0 100"/>')
    result = reference_query(model, data, np.zeros((1, 3, 3)), 0, True,
                             light_xdir=[[[0, 0, -.5], [0, 0, 1], [0, 0, 0]]])
    reference_check(result, dtype, [[False, True, False]], [[99, -1, -1]], [[1, -1, -1]])


def test_invalid_and_coincident_lanes(reference_query, dtype):
    model, data, _, _ = reference_scene(dtype, SURFACE + SPHERE)
    points = np.zeros((1, 5, 3), dtype=dtype)
    points[0, 1] = np.nan
    lights = np.zeros_like(points)
    lights[0, 1:, 2] = 2
    with np.errstate(all="raise"):
        result = reference_query(model, data, points, [[0, 0, -1, 0, 0]], [[1, 0, 1, 0, 1]], light_xpos=lights)
    reference_check(result, dtype, [[True, False, False, False, False]], [[-1, -1, -1, -1, .75]],
                    [[-1, -1, -1, -1, 1]])


def test_move_in_out_and_past_light(reference_query, dtype):
    model, data, _, _ = reference_scene(dtype, SURFACE + SPHERE)
    for center, distance in [((1, 0, 1), -1), ((0, 0, 1), .75), ((0, 0, 3), -1), ((0, 0, 1), .75), ((1, 0, 1), -1)]:
        positions = data.geom_xpos.copy()
        positions[0, 1] = center
        frame = data.replace(geom_xpos=positions)
        result = reference_query(model, frame, [[[0, 0, 0]]], 0, True, light_xpos=[0, 0, 2])
        reference_check(result, dtype, [[distance < 0]], [[distance]], [[1 if distance > 0 else -1]])


def test_same_samples_different_environments(reference_query, dtype):
    model, data, _, _ = reference_scene(dtype, SURFACE + SPHERE, 3)
    positions = data.geom_xpos.copy()
    positions[1, 1, 0] = 1
    positions[2, 1, 2] = 3
    frame = data.replace(geom_xpos=positions)
    points = [[[0, 0, 0], [1, 0, 0]]]
    result = reference_query(model, frame, points, 0, True, light_xpos=[[[0, 0, 2], [1, 0, 2]]])
    reference_check(result, dtype, [[False, True], [True, False], [True, True]],
                    [[.75, -1], [-1, .75], [-1, -1]], [[1, -1], [-1, 1], [-1, -1]])


@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("directional", [False, True])
def test_batched_against_c(reference_query, dtype, nenv, directional):
    geoms = SURFACE + '<geom type="sphere" size=".317" group="1"/>'
    geoms += '<geom type="box" size=".23 .41 .12" euler="13 0 19" group="1"/>'
    model, data, mjm, sources = reference_scene(dtype, geoms, nenv)
    rng = np.random.default_rng(2105)
    positions = data.geom_xpos.copy()
    positions[:, 1:] = rng.uniform([-.5, -.1, .5], [.5, .1, 2.8], (nenv, 2, 3))
    data = data.replace(geom_xpos=positions)
    points = np.zeros((nenv, 9, 3), dtype=dtype)
    points[..., 0] = np.linspace(-1, 1, 9)
    lights = rng.uniform([-.2, -.1, 1.8], [.2, .1, 2.2], (nenv, 3)).astype(dtype)
    options = {"light_xdir": -lights} if directional else {"light_xpos": lights}
    result = reference_query(model, data, points, 0, True, **options)

    mjm.geom_size[:] = model.geom_size
    mjm.geom_rbound[:] = model.geom_rbound
    mask = np.array([0, 1, 1, 1, 1, 1], np.uint8)
    dist = np.full(points.shape[:2], -1.)
    ids = np.full(points.shape[:2], -1, np.int32)
    for env, source in enumerate(sources):
        source.geom_xpos[:] = positions[env]
        source.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        for sample, point in enumerate(points[env]):
            origin = point.astype(np.float64)
            vec = lights[env].astype(np.float64)
            if not directional:
                vec -= origin
            hit = np.empty(1, np.int32)
            param = mujoco.mj_ray(mjm, source, origin, vec, mask, True, -1, hit)
            if param > 0 and (directional or param < 1):
                dist[env, sample] = param * np.linalg.norm(vec)
                ids[env, sample] = hit[0]
    reference_check(result, dtype, ids == -1, dist, ids)


def test_tied_blockers_against_c(reference_query, dtype):
    model, data, mjm, sources = reference_scene(dtype, SURFACE + SPHERE * 2)
    result = reference_query(model, data, [[[0, 0, 0]]], 0, True, light_xpos=[0, 0, 2])
    mjm.geom_group[0] = 1
    hit = np.empty(1, np.int32)
    distance = mujoco.mj_ray(mjm, sources[0], np.zeros(3), np.array([0., 0., 1.]),
                             np.array([1, 0, 0, 0, 0, 0], np.uint8), True, -1, hit)
    assert distance == .75
    if dtype == np.float32:
        assert result.ray_geomid.item() in (1, 2)
        hit[0] = result.ray_geomid.item()
    reference_check(result, dtype, [[False]], [[distance]], [[hit[0]]])


OWNER = '<geom type="plane" size="0 0 .1" group="1"/>'
ORIGIN = np.zeros((1, 1, 3), np.float32)


def kernel_scene(geoms=SPHERE, nenv=1, assets='', dtype=np.float32):
    xml = f'<mujoco><asset>{assets}</asset><worldbody>{OWNER}{geoms}</worldbody></mujoco>'
    mjm = mujoco.MjModel.from_xml_string(xml)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * nenv, model, dtype)
    return model, data, mjm, source


def kernel_check(result, expected):
    from tests.support import kernel_contract_checks as _testing

    assert result.visible.dtype == np.bool_
    assert result.ray_geomid.dtype == np.int32
    _testing.assert_kernel_fields('ray', '*', result._asdict(), expected._asdict())
    miss = result.ray_geomid == -1
    assert np.all(result.ray_dist[miss] == -1)
    assert np.all(result.ray_dist[~miss] > 0)


def kernel_query(model, data, points, owner=0, valid=True, **light):
    from neuron_sim.render.lighting.shadow_visibility import kernel as shadow

    expected = reference(model, data, points, owner, valid, **light)
    result = shadow.shadow_visibility(model, data, points, owner, valid, **light)
    kernel_check(result, expected)
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('center,blocked', [((0, 0, 1), True), ((0, 0, 2.25), False), ((0, 0, 3), False),
                                            ((0, 0, -1), False), ((1, 0, 1), False)])
def test_segment(center, blocked):
    model, data, _, _ = kernel_scene()
    data.geom_xpos[0, 1] = center
    result = kernel_query(model, data, ORIGIN, light_xpos=[0, 0, 2])
    assert result.visible.item() is not blocked
    assert result.ray_geomid.item() == (1 if blocked else -1)
    assert result.ray_dist.item() == (.75 if blocked else -1)


@pytest.mark.simulator
def test_same_direction_only_distance_changes():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.lighting.shadow_visibility import kernel as shadow

    model, data, _, _ = kernel_scene()
    kernel = shadow.build(model)
    assert kernel is shadow.build(model)
    lights = np.zeros((1, 5, 3), np.float32)
    lights[0, :, 2] = [0, .5, .75, np.nextafter(np.float32(.75), np.float32(1)), 4]
    points = np.zeros_like(lights)
    with _testing.simulator_only():
        result = kernel.simulate(data, points, 0, True, light_xpos=lights)
    kernel_check(result, reference(model, data, points, 0, True, light_xpos=lights))
    np.testing.assert_array_equal(result.visible, [[True, True, True, False, False]])


@pytest.mark.simulator
def test_directional_sign_zero_and_no_cutoff():
    model, data, _, _ = kernel_scene()
    data.geom_xpos[0, 1, 2] = 100
    result = kernel_query(model, data, np.zeros((1, 3, 3)), light_xdir=[[[0, 0, -.25], [0, 0, 1], [0, 0, 0]]])
    np.testing.assert_array_equal(result.visible, [[False, True, False]])
    np.testing.assert_array_equal(result.ray_dist, [[99.75, -1, -1]])


@pytest.mark.simulator
def test_validity_and_nonfinite_lanes():
    model, data, _, _ = kernel_scene()
    points = np.zeros((1, 8, 3), np.float32)
    lights = np.zeros_like(points)
    lights[..., 2] = 2
    lights[0, 1, 2] = np.inf
    points[0, 2, 0] = np.nan
    lights[0, 3, 1] = -np.inf
    lights[0, 6] = 0
    result = kernel_query(model, data, points, [0, 0, 0, 0, -1, 2, 0, 0], [0, 1, 1, 1, 1, 1, 1, 1], light_xpos=lights)
    np.testing.assert_array_equal(result.visible, [[False] * 6 + [True, False]])
    np.testing.assert_array_equal(result.ray_geomid, [[-1] * 7 + [1]])


@pytest.mark.simulator
def test_skip_owner_and_zero_root_not_whole_body():
    zero = '<geom type="box" size="1 1 .5" pos="0 0 -.5"/>'
    model, data, _, _ = kernel_scene(zero + SPHERE + '<geom type="sphere" size=".25" pos="0 0 2"/>')
    assert np.all(model.geom_bodyid == 0)
    points = np.zeros((1, 3, 3), np.float32)
    points[0, 2, 2] = np.nextafter(np.float32(1.25), np.float32(1))
    result = kernel_query(model, data, points, [0, 2, 2], light_xpos=[0, 0, 3])
    np.testing.assert_array_equal(result.ray_geomid, [[2, 3, 3]])


@pytest.mark.simulator
def test_no_origin_epsilon():
    gap = 2.**-20
    model, data, _, _ = kernel_scene(f'<geom type="box" size=".125 .125 .125" pos="0 0 {.125 + gap}"/>')
    result = kernel_query(model, data, ORIGIN, light_xdir=[0, 0, -7])
    assert result.ray_dist.item() == gap


def c_ray(mjm, source, point, vector):
    hit = np.empty(1, np.int32)
    mask = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    distance = mujoco.mj_ray(mjm, source, point.astype('d'), vector.astype('d'), mask, True, -1, hit)
    return distance, hit.item()


@pytest.mark.simulator
@pytest.mark.parametrize('kind,size,asset', [
    ('plane', 'size="0 0 .1"', ''), ('sphere', 'size=".25"', ''), ('capsule', 'size=".25 .5"', ''),
    ('ellipsoid', 'size=".5 .25 .75"', ''), ('box', 'size=".5 .25 .75"', ''),
    ('cylinder', 'size=".25 .5"', ''),
    ('mesh', 'mesh="tet"', '<mesh name="tet" vertex="-1 -1 1  1 -1 1  0 1 1  0 0 0"/>'),
    ('hfield', 'hfield="hf"', '<hfield name="hf" size="1 1 1 .1" nrow="3" ncol="3"/>'),
])
def test_shape_against_c(kind, size, asset):
    model, data, mjm, source = kernel_scene(f'<geom type="{kind}" {size}/>', assets=asset)
    point = np.array([.0625, .03125, 3], np.float32)
    source.geom_xpos[:] = data.geom_xpos[0]
    source.geom_xmat[:] = data.geom_xmat[0].reshape(-1, 9)
    distance, hit = c_ray(mjm, source, point, np.array([0, 0, -1]))
    assert hit == 1 and distance > 0
    result = kernel_query(model, data, point[None, None], light_xpos=point - [0, 0, 5])
    testing.assert_fields(result._asdict(), {'ray_dist': [[distance]], 'ray_geomid': [[hit]], 'visible': [[False]]},
                          'ray', dtype=np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('directional', [False, True])
def test_environment_layout_and_multiple_lights(nenv, directional):
    from neuron_sim.render.lighting.shadow_visibility import kernel as shadow

    model, data, mjm, source = kernel_scene(SPHERE + '<geom type="box" size=".2 .3 .15" euler="13 0 19"/>', nenv)
    rng = np.random.default_rng(121)
    data.geom_xpos[:, 1:] = rng.uniform([-.6, -.1, .6], [.6, .1, 2.8], (nenv, 2, 3))
    data.geom_xpos[0, 1] = [0, 0, 1]
    if nenv > 1:
        data.geom_xpos[-1, 1:, 0] = 4
    points = np.zeros((1, 5, 3), np.float32)
    points[0, :, 0] = [-1, -.5, 0, .5, 1]
    lights = rng.uniform([-.1, -.1, 1.8], [.1, .1, 2.2], (nenv, 3)).astype(np.float32)
    options = {'light_xdir': -lights} if directional else {'light_xpos': lights}
    expected = reference(model, data, points, 0, True, **options)
    kernel = shadow.build(model, G=2)
    with patch.object(kernel, 'simulate_batch', wraps=kernel.simulate_batch) as launch:
        result = kernel.simulate(data, points, 0, True, **options)
    assert launch.call_count == (nenv * 5 + 255) // 256
    kernel_check(result, expected)
    distances = np.full((nenv, 5), -1.)
    ids = np.full((nenv, 5), -1, np.int32)
    mjm.geom_size[:] = model.geom_size
    mjm.geom_rbound[:] = model.geom_rbound
    for env in range(nenv):
        source.geom_xpos[:] = data.geom_xpos[env]
        source.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        for sample, point in enumerate(points[0]):
            vec = lights[env].astype('d')
            if not directional:
                vec -= point
            param, hit = c_ray(mjm, source, point, vec)
            if param > 0 and (directional or param < 1):
                distances[env, sample] = param * np.linalg.norm(vec)
                ids[env, sample] = hit
    assert ids[0, 2] == 1
    if nenv > 1:
        assert ids[-1, 2] == -1
    testing.assert_fields(result._asdict(), {'visible': ids == -1, 'ray_dist': distances, 'ray_geomid': ids},
                          'ray', dtype=np.float32)


@pytest.mark.simulator
def test_tie_on_rounded_input():
    from neuron_sim.render.lighting.shadow_visibility import kernel as shadow

    point = np.array([0, 0, .1], np.float32)
    almost = '<geom type="sphere" size=".25" pos="0 0 1.00000001"/>'
    for dtype in (np.float64, np.float32):
        model, data, mjm, source = kernel_scene(almost + SPHERE, dtype=dtype)
        source.geom_xpos[:] = data.geom_xpos[0]
        assert (source.geom_xpos[1, 2] == source.geom_xpos[2, 2]) == (dtype == np.float32)
        distance, hit = c_ray(mjm, source, point, np.array([0, 0, 1]))
        args = (model, data, point[None, None], 0, True)
        results = [reference(*args, light_xpos=[0, 0, 2])]
        if dtype == np.float32:
            results.append(shadow.shadow_visibility(*args, light_xpos=[0, 0, 2]))
        for result in results:
            assert result.ray_geomid.item() in ((1, 2) if dtype == np.float32 else (hit,))
            expected = {'visible': [[False]], 'ray_dist': [[distance]]}
            testing.assert_fields(result._asdict(), expected, 'ray', dtype=dtype)


@pytest.mark.simulator
def test_zero_root_after_float32_rounding():
    model, data, mjm, source = kernel_scene(SPHERE)
    point = np.array([0, 0, .75 - 1e-9], np.float32)
    distance, hit = c_ray(mjm, source, point, np.array([0, 0, 1]))
    assert (distance, hit) == (0, 1)
    result = kernel_query(model, data, point[None, None], light_xpos=[0, 0, 2])
    assert result.visible.item() and result.ray_geomid.item() == -1


@pytest.mark.simulator
def test_empty_samples_and_light_contract():
    from neuron_sim.render.lighting.shadow_visibility import kernel as shadow

    model, data, _, _ = kernel_scene(nenv=7)
    kernel = shadow.build(model)
    empty = np.empty((1, 0, 3), np.float32)
    assert kernel.simulate(data, empty, 0, True, light_xpos=[1, 2, 3]).visible.shape == (7, 0)
    for options in ({}, {'light_xpos': [0, 0, 1], 'light_xdir': [0, 0, -1]}):
        with pytest.raises(ValueError, match='exactly one'):
            kernel.simulate(data, ORIGIN, 0, True, **options)


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_shadow(tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.shadow_visibility import kernel as shadow

    model, data, _, _ = kernel_scene()
    lights = np.zeros((1, 128, 3), np.float32)
    lights[0, :, 2] = np.resize([.5, .75, 1, 2, -1, 0], 128)
    points = np.zeros_like(lights)
    points[0, 3::6, 0] = .125
    points[0, 4::6, 0] = np.nan
    kernel = shadow.build(model)
    assert 0 < shadow.sbuf_bytes(model, 4) <= _conv.CAPACITY
    args = next(kernel.batches(data, points, 0, True, light_xpos=lights))
    compiler = compiled_support.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    visible, distance, blocker = (output.reshape(1, 128) for output in outputs)
    compiled = shadow.ShadowVisibility(visible.astype(bool), distance, blocker)
    expected = reference(model, data, points, 0, True, light_xpos=lights)
    for actual in (kernel.simulate(data, points, 0, True, light_xpos=lights), compiled):
        kernel_check(actual, expected)
