from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.render.core.ray_launch_extent import bind_ray_extent


@pytest.fixture(scope="module")
def scene():
    source = mujoco.MjModel.from_xml_string("<mujoco/>")
    return source, loader.put_model(source).cast(np.float32)


@pytest.fixture(scope="module")
def kernel(scene):
    from neuron_sim.render.core.ray import kernel as ray

    return ray.build(scene[1], G=3, nenv=129, nray=257)


def _request(nenv, nray):
    shape = (nenv, nray, 3)
    return SimpleNamespace(nenv=nenv, dtype=np.dtype("float32"), ray_pnt=np.zeros(shape, np.float32),
                           ray_vec=np.ones(shape, np.float32))


def _check(extent, nenv, nray):
    assert extent.capacity == (129, 257)
    assert (extent.nenv, extent.nray) == (nenv, nray)
    assert list(extent.environments) == list(range(nenv))
    assert list(extent.rays) == list(range(nray))
    expected = {(env, slot) for env in range(nenv) for slot in range(nray)}
    written = np.zeros((256, 384), dtype=bool)
    written[extent.commit] = True
    assert set(zip(*written.nonzero(), strict=True)) == expected


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 4, 128, 129])
@pytest.mark.parametrize("nray", [0, 1, 127, 128, 129, 257])
def test_commit_set(kernel, nenv, nray):
    _check(bind_ray_extent(kernel, _request(nenv, nray)), nenv, nray)


@pytest.mark.simulator
def test_reuse_with_previous_results(scene, kernel):
    source, model = scene
    data = loader.put_data(source, [mujoco.MjData(source)] * 4, model, np.float32)
    previous = []
    for width in (257, 2, 129, 0, 128, 1, 0, 257):
        request = _request(4, width)
        data = data.replace(ray_pnt=request.ray_pnt, ray_vec=request.ray_vec)
        extent = bind_ray_extent(kernel, data)
        _check(extent, 4, width)
        previous.append((extent, width))
        data = data.replace(ray_dist=np.full((4, width), 8, np.float32), ray_geomid=np.full((4, width), 5, np.int32))
    for extent, width in previous:
        _check(extent, 4, width)


@pytest.mark.simulator
def test_changing_environment_tail(kernel):
    for nenv in (129, 0, 4, 128, 1, 129):
        _check(bind_ray_extent(kernel, _request(nenv, 3)), nenv, 3)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,nray", [(130, 1), (1, 258), (0, 258), (130, 0)])
def test_over_capacity(kernel, nenv, nray):
    with pytest.raises(ValueError, match="capacity"):
        bind_ray_extent(kernel, _request(nenv, nray))


@pytest.mark.simulator
@pytest.mark.parametrize("shape", [(3,), (4, 3), (1, 5, 3), (4, 2, 4), (4, 5, 3, 1)])
def test_invalid_input_shape(kernel, shape):
    request = _request(4, 5)
    request.ray_pnt = request.ray_vec = np.ones(shape, np.float32)
    with pytest.raises(ValueError, match="matching"):
        bind_ray_extent(kernel, request)


@pytest.mark.simulator
@pytest.mark.parametrize("field", ["ray_pnt", "ray_vec"])
def test_disagreeing_inputs(kernel, field):
    request = _request(4, 5)
    setattr(request, field, np.empty((4, 1, 3), np.float32))
    with pytest.raises(ValueError, match="matching"):
        bind_ray_extent(kernel, request)
    setattr(request, field, np.empty((4, 5, 3), np.float64))
    with pytest.raises(TypeError, match="float32"):
        bind_ray_extent(kernel, request)


@pytest.mark.parametrize("shape", [None, (-1, 5), (4, -1), (4, True), (4.5, 5)])
def test_invalid_build(shape):
    with pytest.raises((TypeError, ValueError)):
        bind_ray_extent(SimpleNamespace(batch_shape=shape), _request(1, 1))


@pytest.mark.simulator
def test_zero_capacity(scene):
    from neuron_sim.render.core.ray import kernel as ray

    kernel = ray.build(scene[1], nenv=4, nray=0)
    extent = bind_ray_extent(kernel, _request(4, 0))
    assert extent.capacity == (4, 0)
    assert not extent.rays
    with pytest.raises(ValueError, match="capacity"):
        bind_ray_extent(kernel, _request(4, 1))
