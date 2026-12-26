"""Analytic and independent MuJoCo checks of moving-axis observations.

Runtime XBODY queries on NKI and the trn2 compiler simulator.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.sensors.observation.view_moving_axes.reference import view_moving_axes
from neuron_sim.sensors.observation.view_moving_axes.reference import view_moving_axes as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(scope="module")
def scene():
    return mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body><freejoint/><geom size=".1" pos=".2 -.1 .1"/>
        <body pos="1 2 0"><geom size=".1"/></body>
        <body pos="-.3 .1 .4"><joint axis="1 -2 3"/><geom size=".1" pos="0 .2 0"/></body>
      </body>
      <body pos="1 2 3"><freejoint/><geom size=".1" pos="0 .2 .1"/></body>
    </worldbody></mujoco>""")


def _batch(scene, sources, dtype):
    model = loader.put_model(scene).cast(dtype)
    data = loader.put_data(scene, sources, model, dtype=dtype)
    for field in (data.xpos, data.xquat, data.cvel, data.subtree_com):
        field.flags.writeable = False
    return model, data


def _check(actual, expected):
    expected = np.broadcast_to(np.asarray(expected, np.float64), actual.shape)
    error = np.abs(actual.astype(np.float64) - expected) / (1 + np.abs(expected))
    ratio = np.max(error, initial=0) / (16 * np.finfo(actual.dtype).eps)
    assert ratio <= 1


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("obs,axis,projection,rate,speed", [
    (4, [2, 0, 0], 1, 4, 3),
    (4, [-2, 0, 0], -1, -4, -3),
    (4, [0, 3, 0], 2, -2, -1),
    (4, [0, 0, 1], 3, 0, -2),
    (2, [1, 0, 0], 1, 0, 0),
    (1, [0, 1, 0], 0, 0, 0),
])
def test_rotating_reference(scene, dtype, obs, axis, projection, rate, speed):
    source = mujoco.MjData(scene)
    source.qvel[5] = 2
    source.qvel[-3:] = [3, -1, 0]
    mujoco.mj_forward(scene, source)
    model, data = _batch(scene, [source] * 129, dtype)
    result = view_moving_axes(model, data, 1, obs, np.tile(axis, (129, 1)))
    assert result.valid.shape == (129,) and result.valid.all()
    np.testing.assert_array_equal(result.world_axis, np.tile(np.sign(axis), (129, 1)))
    for actual, expected in zip(result[1:4], (projection, rate, speed), strict=True):
        assert actual.dtype == dtype and actual.shape == (129,)
        _check(actual, expected)


def _sources(scene, count):
    rng = np.random.default_rng(257)
    sources = []
    for _ in range(count):
        source = mujoco.MjData(scene)
        mujoco.mj_integratePos(scene, source.qpos, rng.normal(size=scene.nv), .35)
        source.qvel[:] = rng.uniform(-.4, .4, scene.nv)
        mujoco.mj_forward(scene, source)
        source.cvel[0] = 17
        sources.append(source)
    return sources


def _reference(scene, source, ref, obs, axis):
    direction = np.empty(3)
    mujoco.mju_rotVecQuat(direction, axis / np.linalg.norm(axis), source.xquat[ref])
    velocities = np.empty((2, 6))
    for body, velocity in zip((ref, obs), velocities, strict=True):
        mujoco.mj_objectVelocity(scene, source, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
    delta = source.xpos[obs] - source.xpos[ref]
    relative = velocities[1] - velocities[0]
    linear = relative[3:] - np.cross(velocities[0, :3], delta)
    return np.r_[direction, direction @ delta, direction @ linear, direction @ relative[:3]]


@pytest.mark.parametrize("dtype,count", [(np.float64, 7), (np.float32, 129)])
def test_per_env_multiple_tasks(scene, dtype, count):
    sources = _sources(scene, count)
    model, data = _batch(scene, sources, dtype)
    ref = np.arange(count) % scene.nbody
    obs = (ref[:, None] + np.arange(1, 5)) % scene.nbody
    axes = np.random.default_rng(91).normal(size=(count, 4, 3)).astype(dtype)
    axes.flags.writeable = False
    result = view_moving_axes(model, data, ref, obs, axes)
    expected = np.array([[_reference(scene, source, ref[env], body, axes[env, task].astype(float))
                          for task, body in enumerate(obs[env])] for env, source in enumerate(sources)])
    assert result.valid.dtype == np.bool_ and result.valid.all()
    assert result.world_axis.dtype == dtype and result.world_axis.shape == axes.shape
    _check(result.world_axis, expected[..., :3])
    for index, field in enumerate(result[1:4], 3):
        assert field.shape == obs.shape and field.dtype == dtype
        _check(field, expected[..., index])


def test_position_difference(scene):
    sources = _sources(scene, 7)
    model, data = _batch(scene, sources, np.float64)
    axes = np.broadcast_to(np.eye(3), (7, 3, 3))
    ref = np.array([1, 3, 4, 2, 0, 3, 4])
    obs = np.array([4, 2, 3, 0, 1, 4, 1])
    result = view_moving_axes(model, data, ref, obs, axes)
    step = np.finfo(float).eps ** .2
    probe = mujoco.MjData(scene)
    for env, source in enumerate(sources):
        samples = []
        for multiple in (-2, -1, 1, 2):
            probe.qpos[:] = source.qpos
            mujoco.mj_integratePos(scene, probe.qpos, source.qvel, multiple * step)
            mujoco.mj_kinematics(scene, probe)
            delta = probe.xpos[obs[env]] - probe.xpos[ref[env]]
            samples.append(delta @ probe.xmat[ref[env]].reshape(3, 3))
        derivative = np.array([1, -8, 8, -1]) @ samples / (12 * step)
        bound = 16 * np.finfo(float).eps / step * (1 + np.max(np.abs(samples), axis=0))
        assert np.all(np.abs(result.projection_rate[env] - derivative) <= bound)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_invalid_slots_and_extreme_scales(scene, dtype):
    source = mujoco.MjData(scene)
    source.qvel[-6:] = [1, 2, 3, -1, 0, 0]
    mujoco.mj_forward(scene, source)
    model, data = _batch(scene, [source] * 129, dtype)
    axes = np.zeros((129, 8, 3), dtype)
    axes[..., 0] = [0, np.nan, np.inf, 1, 1, 1, np.finfo(dtype).tiny, -np.finfo(dtype).max]
    ref = np.tile([0, 0, 0, -1, scene.nbody, 0, 0, 0], (129, 1))
    obs = np.full(ref.shape, 4, np.uint64)
    obs[:, 5] = np.iinfo(np.uint64).max
    with np.errstate(all="raise"):
        result = view_moving_axes(model, data, ref, obs, axes)
    np.testing.assert_array_equal(result.valid, np.broadcast_to(np.arange(8) >= 6, ref.shape))
    for field in result[:-1]:
        np.testing.assert_array_equal(field[:, :6], 0)
    np.testing.assert_array_equal(result.world_axis[:, 6:], np.tile([[1, 0, 0], [-1, 0, 0]], (129, 1, 1)))
    _check(result.projection[:, 6:], [1, -1])
    _check(result.projection_rate[:, 6:], [1, -1])
    _check(result.angular_speed[:, 6:], [-1, 1])


@pytest.mark.parametrize("shape", [(0, 3), (0, 2, 3), (1, 0, 3)])
def test_empty(scene, shape):
    model, data = _batch(scene, _sources(scene, shape[0]), np.float32)
    result = view_moving_axes(model, data, 0, 1, np.empty(shape))
    assert result.world_axis.shape == shape
    assert all(field.shape == shape[:-1] for field in result[1:])


@pytest.mark.parametrize("ref,shape,error", [
    (True, (1, 3), TypeError), (1.5, (1, 3), TypeError), ([1, 2], (1, 3), ValueError),
    (0, (2, 3), ValueError), (0, (1, 2), ValueError), (0, (3,), ValueError),
])
def test_bad_request(scene, ref, shape, error):
    model, data = _batch(scene, _sources(scene, 1), np.float64)
    with pytest.raises(error):
        view_moving_axes(model, data, ref, 1, np.ones(shape))


kernel_scene = scene


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.view_moving_axes import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    calls = []
    if request.param == 'trn2':
        compiler = compiled_support.fresh()
        compile_neff = compiler._compile_bir_to_neff

        def with_stats(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
            assert compiled.target == 'trn2'
            return compiled

        def launch(kernel, *args):
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            calls.append(kernel)
            return outputs

        monkeypatch.setattr(compiler, '_compile_bir_to_neff', with_stats)
        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)

    def check(model, data, ref, obs, axes):
        expected = reference(model, data, ref, obs, axes)
        if request.param == 'nki':
            with simulator_only():
                result = device.view_moving_axes(model, data, ref, obs, axes)
        else:
            before = len(calls)
            result = device.view_moving_axes(model, data, ref, obs, axes)
            assert len(calls) - before == (data.nenv + 127) // 128
            assert all(kernel is calls[0] for kernel in calls)
        np.testing.assert_array_equal(result.valid, expected.valid, strict=True)
        for actual, want in zip(result[:-1], expected[:-1], strict=True):
            assert actual.dtype == want.dtype == np.float32 and actual.shape == want.shape
            np.testing.assert_array_equal(actual[~expected.valid].view(np.uint32), 0)
            _check(actual, want)
        return result

    return check


@pytest.mark.simulator
@pytest.mark.parametrize('ref,obs,axis,values', [
    (1, 4, [2, 0, 0], [1, 4, 3]),
    (1, 4, [-2, 0, 0], [-1, -4, -3]),
    (1, 4, [0, 3, 0], [2, -2, -1]),
    (1, 2, [1, 0, 0], [1, 0, 0]),
    (1, 1, [0, 1, 0], [0, 0, 0]),
], ids=['forward', 'reverse', 'transverse', 'corotation', 'same'])
def test_signed_motion(kernel_scene, run, ref, obs, axis, values):
    source = mujoco.MjData(kernel_scene)
    source.qvel[5] = 2
    source.qvel[-3:] = [3, -1, 0]
    mujoco.mj_forward(kernel_scene, source)
    model, data = _batch(kernel_scene, [source], np.float32)
    result = run(model, data, ref, obs, np.array([axis], np.float32))
    assert result.valid.all()
    _check(result.world_axis, np.sign(axis))
    _check(np.stack(result[1:4], axis=-1), values)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [7, 129])
def test_dynamic_pairs(kernel_scene, run, count):
    model, data = _batch(kernel_scene, _sources(kernel_scene, count), np.float32)
    ref = np.arange(count) % kernel_scene.nbody
    obs = (ref[:, None] + [1, 1, 3]) % kernel_scene.nbody
    axes = np.random.default_rng(125).normal(size=(count, 3, 3)).astype(np.float32)
    axes[:, 1] = -axes[:, 0]
    result = run(model, data, ref, obs, axes)
    assert result.valid.all()
    for field in result[:-1]:
        _check(field[:, 0], -field[:, 1])


@pytest.mark.simulator
def test_switch_reference(kernel_scene, run):
    from neuron_sim.sensors.observation.view_moving_axes import kernel as device

    model, data = _batch(kernel_scene, _sources(kernel_scene, 7), np.float32)
    axes = np.tile([1., -2., 3.], (7, 1))
    kernel = device.build(model)
    first = run(model, data, 1, 4, axes)
    second = run(model, data, 3, 4, axes)
    assert device.build(model) is kernel
    for left, right in zip(first[:-1], second[:-1], strict=True):
        assert np.any(left != right)


@pytest.mark.simulator
def test_isolation(kernel_scene, run):
    model, data = _batch(kernel_scene, _sources(kernel_scene, 7), np.float32)
    axes = np.zeros((7, 9, 3), np.float32)
    limits = np.finfo(np.float32)
    axes[..., 0] = [0, 1, 1, 1, 1, 1, limits.tiny, -limits.max, limits.smallest_subnormal]
    axes[:, 1, 1] = np.nan
    axes[:, 2, 2] = -np.inf
    ref = np.tile([1, 1, 1, -1, kernel_scene.nbody, 1, 0, 1, 3], (7, 1))
    obs = np.full(ref.shape, 4, np.uint64)
    obs[:, 5] = 2**32 + 1
    result = run(model, data, ref, obs, axes)
    np.testing.assert_array_equal(result.valid, np.broadcast_to(np.arange(9) >= 6, ref.shape))
