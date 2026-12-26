"""Strict C ordering when distinct contacts share a float32 projection.
"""

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.render.core.ray import reference as numpy_ref
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_render import RayOptions
from tests.render.core import test_ray_family_reduction as mixed
from tests.render.core import test_ray_surface_order as surface

SPEEDS = np.arange(4, 37) / 16
GAPS = np.exp2(np.arange(-30, -14))
PLANES = """<mujoco><worldbody>
  <geom type="plane" size="0 0 .1"/>
  <geom type="plane" size="0 0 .1" group="1"/>
</worldbody></mujoco>"""


def planes(dtype):
    gaps = np.r_[0, np.tile(np.r_[-GAPS, GAPS], 4)]
    count = len(gaps)
    quats = np.random.default_rng(2773).standard_normal((count, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    rotations = np.empty((count, 3, 3))
    for matrix, quat in zip(rotations, quats, strict=True):
        mj.mju_quat2Mat(matrix.ravel(), quat)
    normal = rotations[:, :, 2]
    positions = np.ones((count, 2, 3))
    positions[:, 1] += normal * gaps[:, None]
    points = 1 + rotations @ [.03125, 0, .125]
    vectors = -normal[:, None] * SPEEDS[:, None]
    mjm = mj.MjModel.from_xml_string(PLANES)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [mj.MjData(mjm)] * count, model, dtype)
    return mjm, model, data.replace(
        geom_xpos=positions.astype(dtype), geom_xmat=np.repeat(rotations[:, None], 2, axis=1).astype(dtype),
        ray_pnt=np.broadcast_to(points[:, None], vectors.shape).astype(dtype), ray_vec=vectors.astype(dtype),
    )


def spheres(dtype):
    mjm, model, base = surface.scene('minimal', dtype)
    offsets = np.arange(-16, 17) * 2.**-21
    source = mj.MjData(mjm)
    mj.mj_forward(mjm, source)
    data = loader.put_data(mjm, [source] * len(offsets), model, dtype)
    positions = data.geom_xpos.copy()
    positions[:, 1, 2] = -.5 + offsets
    shape = (len(offsets), len(SPEEDS), 3)
    return mjm, model, data.replace(geom_xpos=positions, ray_pnt=np.broadcast_to(base.ray_pnt, shape),
                                    ray_vec=np.broadcast_to(base.ray_vec * (SPEEDS / 2).astype(dtype)[:, None], shape))


def scene(case, dtype):
    if case == 'planes':
        return planes(dtype)
    if case == 'spheres':
        return spheres(dtype)
    return surface.scene(case, dtype)


def verify(data, result, reference, cpu):
    from tests.support import kernel_contract_checks as _testing

    surface.check(data, result, reference)
    _testing.assert_kernel_fields('ray', '*', {'ray_dist': result[0]}, {'ray_dist': cpu.ray_dist})


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.render.core.ray import kernel as ray

    results = {}

    def run(case):
        if case not in results:
            for dtype in (np.float64, np.float32):
                mjm, model, data = scene(case, dtype)
                reference = mixed._reference(mjm, data, None)
                cpu = numpy_ref.run(model, data)
                surface.check(data, (cpu.ray_dist, cpu.ray_geomid), reference)
            kernel = ray.build(model, G=min(data.nenv, 32), nenv=data.nenv, nray=data.ray_pnt.shape[1])
            actual = mixed._execute(kernel, data, request.param, tmp_path_factory.mktemp(case))
            verify(data, actual, reference, cpu)
            results[case] = model, data, actual, reference
        return results[case]

    return run


def test_projection_collision(execute):
    model, data, (_, chosen), (depth, _, candidates) = execute('planes')
    times, keys = numpy_ref._candidates(model, data, data.ray_pnt, data.ray_vec, RayOptions())
    np.testing.assert_array_equal(candidates[56, 3], [.2857143007287263, .28571397279685723])
    np.testing.assert_array_equal(times[56, 3], [.2857142686843872, .28571397066116333])
    np.testing.assert_array_equal(keys[56, 3], .7061785459518433)
    old = keys.argmin(-1)
    wrong = np.take_along_axis(candidates, old[..., None], axis=-1)[..., 0] != depth
    np.testing.assert_array_equal(np.flatnonzero(wrong.any(1)), [56, 87])
    np.testing.assert_array_equal(wrong.sum(1)[[56, 87]], [10, 13])
    assert np.flatnonzero(wrong[56])[0] == 3
    np.testing.assert_array_equal(chosen[wrong], 1)


@pytest.mark.parametrize('fault', ['farther', 'scale', 'tie'])
def test_identity_and_scale(execute, fault):
    _, data, (distance, chosen), reference = execute('planes')
    values, ids = distance.copy(), chosen.copy()
    if fault == 'tie':
        ids[0] = 1 - ids[0]
        surface.check(data, (values, ids), reference)
        return
    if fault == 'farther':
        ids[56, 3] = 0
    else:
        values[56, 3] *= SPEEDS[3]
    with pytest.raises(AssertionError, match='strict nearest' if fault == 'farther' else 'ray_dist'):
        surface.check(data, (values, ids), reference)


@pytest.mark.parametrize('index', range(len(surface.SCALES)))
def test_probes(execute, index):
    _, data, (distance, chosen), reference = execute('probes')
    lane = 9 * index + 6
    assert chosen[4, lane] == 2
    if surface.SCALES[index] == 2:
        np.testing.assert_array_equal(reference[2][4, lane], [8, 8.500000003021631, 7.999999523162842])
    surface.check_scales(data, distance, reference)


def test_minimal(execute):
    _, _, (_, chosen), (depth, _, _) = execute('minimal')
    assert (chosen.item(), depth.item()) == (1, 7.999999523162842)


def test_sphere_crossing(execute):
    _, data, (_, chosen), (depth, _, candidates) = execute('spheres')
    np.testing.assert_array_equal(chosen[:16], 0)
    np.testing.assert_array_equal(chosen[17:], 1)
    np.testing.assert_array_equal(candidates[16, :, 0], candidates[16, :, 1])
    assert data.ray_vec[18, 28, 2] == -2 and depth[18, 28] == 7.999999523162842
