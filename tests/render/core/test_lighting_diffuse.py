"""Analytic float32 lighting checks, including compiled trn2 simulation.

Then a replay of the scheduled trn2 lighting program with fresh runtime ports, and analytic and independent
scalar checks of the reference diffuse lighting.
"""

import math
import os
import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.render.core.lighting_diffuse import reference as lighting_diffuse
from neuron_sim.render.core.lighting_diffuse import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

DIR = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
POINT = mujoco.mjtLightType.mjLIGHT_POINT
SPOT = mujoco.mjtLightType.mjLIGHT_SPOT


def scene(kinds, shape=(1, 1)):
    pose = (shape[0], len(kinds), 3)
    normal = np.zeros((*shape, 3), np.float32)
    normal[..., 2] = 1
    return dict(position=np.zeros_like(normal), normal=normal, valid=np.ones(shape, bool),
                material_diffuse=np.ones_like(normal), light_xpos=np.full(pose, [0, 0, 2], np.float32),
                light_xdir=np.full(pose, [0, 0, -1], np.float32), light_type=np.array(kinds, np.int32),
                light_active=np.ones(len(kinds), bool), light_diffuse=np.ones((len(kinds), 3), np.float32))


def check(inputs, expected, total=None):
    from neuron_sim.render.core.lighting_diffuse import kernel as lighting_diffuse

    actual = lighting_diffuse.run(**inputs)
    reference = numpy_ref.run(**inputs)
    if total is None:
        total = expected.sum(axis=-2)
    for result, other, analytic in zip(actual, reference, (expected, total), strict=True):
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result, other, strict=True)
        np.testing.assert_array_equal(result, analytic, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize("kind", [DIR, POINT, SPOT])
def test_front_back_side_and_invalid(kind):
    inputs = scene([kind], (1, 5))
    inputs["normal"][0, 1:4] = [[0, 0, -1], [0, 1, 0], [-1, 0, 0]]
    inputs["material_diffuse"][0, 4] = np.nan
    inputs["valid"][0, 4] = False
    if kind == DIR:
        inputs["light_xpos"][:] = [0, 0, -8]
        inputs["light_attenuation"] = np.array([[1, 1, 1]], np.float32)
    elif kind == POINT:
        inputs["light_xdir"] *= -1
    expected = np.zeros((1, 5, 1, 3), np.float32)
    expected[0, 0] = 1
    check(inputs, expected)


@pytest.mark.simulator
@pytest.mark.parametrize("kind", [POINT, SPOT])
@pytest.mark.parametrize("coefficients,value", [([2, 1, 1], .125), ([0, 0, 0], 0), ([1, -1, 0], 0)])
def test_coincident_and_attenuation(kind, coefficients, value):
    inputs = scene([kind], (7, 2))
    inputs["position"][:, 0] = [0, 0, 2]
    inputs["light_attenuation"] = np.array([coefficients], np.float32)
    expected = np.zeros((7, 2, 1, 3), np.float32)
    expected[:, 1] = value
    check(inputs, expected)


@pytest.mark.simulator
def test_channels_and_unclipped_sum():
    inputs = scene([POINT, DIR, SPOT, DIR], (1,))
    inputs["light_diffuse"][:] = [[1, .5, 0], [1, 1, 1], [.5, 0, 1], [0, 1, .5]]
    inputs["light_active"][1] = False
    inputs["material_diffuse"][:] = [1, .25, .5]
    expected = np.array([[[1, .125, 0], [0, 0, 0], [.5, 0, .5], [0, .25, .25]]], np.float32)
    check(inputs, expected, np.array([[1.5, .375, .75]], np.float32))


@pytest.mark.simulator
def test_cone_boundary_exponent_and_disabled_cutoff():
    inputs = scene([SPOT] * 6)
    inputs["light_xdir"][0, :2] = [np.sqrt(.75), 0, -.5]
    inputs["light_xdir"][0, 2:4] = [0, 0, 1]
    inputs["light_xdir"][0, 4] = [1, 0, 0]
    inputs["light_xdir"][0, 5] = [np.sqrt(.9375), 0, -.25]
    inputs["light_cutoff"] = np.array([75, 45, 90, 180, 90, 90], np.float32)
    inputs["light_exponent"] = np.array([2, 2, 0, 7, 0, .5], np.float32)
    expected = np.empty((1, 1, 6, 3), np.float32)
    expected[0, 0, :, :] = np.array([.25, 0, 0, 1, 1, .5])[:, None]
    check(inputs, expected)


@pytest.mark.simulator
def test_default_spot():
    inputs = scene([SPOT, SPOT])
    inputs["light_xdir"][0] = [[np.sqrt(.75), 0, -.5], [np.sqrt(.4375), 0, -.75]]
    expected = np.zeros((1, 1, 2, 3), np.float32)
    expected[..., 1, :] = .75**10
    check(inputs, expected)


@pytest.mark.simulator
def test_oblique_translation():
    inputs = scene([POINT, DIR], (1, 3))
    inputs["position"][0] = [[1, 2, 3], [4, 2, 7], [1, 2, 11]]
    inputs["normal"][0, 1:] = [[-1, 0, 0], [0, 0, -1]]
    inputs["light_xpos"][0, 0] = [4, 2, 7]
    inputs["light_xdir"][0, 1] = [1, 0, 0]
    expected = np.zeros((1, 3, 2, 3), np.float32)
    expected[0, [0, 2], 0] = 4 / 5
    expected[0, 1, 1] = 1
    check(inputs, expected)
    inputs["position"] += [8, -4, 2]
    inputs["light_xpos"] += [8, -4, 2]
    check(inputs, expected)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,group", [(1, 1), (7, 4), (129, 1)])
def test_runtime_ports_and_last_environment(nenv, group, monkeypatch):
    import nki

    from neuron_sim.render.core.lighting_diffuse import kernel as lighting_diffuse
    from neuron_sim.runtime import conv as _conv

    inputs = scene([DIR, POINT, SPOT], (nenv, 2, 3))
    inputs["light_diffuse"][:] = [[1, .5, 0], [.5, 1, .25], [0, 0, 1]]
    inputs["light_attenuation"] = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0]], np.float32)
    data = SimpleNamespace(nenv=nenv, **inputs)
    leaf = lighting_diffuse.build(data, group, rows=6)
    assert isinstance(leaf, _conv.Kernel)
    assert leaf.sbuf_peak <= _conv.CAPACITY
    launches = []
    simulate = nki.simulate

    def launch(function):
        assert function is leaf.function
        launches.append(function)
        return simulate(function)

    monkeypatch.setattr(nki, "simulate", launch)
    expected = np.empty((nenv, 2, 3, 3, 3), np.float32)
    expected[:] = [[1, .5, 0], [.25, .5, .125], [0, 0, 1]]
    for step in range(3):
        if step == 1:
            data.light_xpos[-1, 1, 2] = 4
            expected[-1, ..., 1, :] *= .5
        if step == 2:
            data.light_xdir[0, 0] *= -1
            expected[0, ..., 0, :] = 0
            data.valid[-1, 1, 2] = False
            expected[-1, 1, 2] = 0
            data.material_diffuse[-1, 0, 0] *= .5
            expected[-1, 0, 0] *= .5
            data.normal[-1, 0, 1] *= -1
            expected[-1, 0, 1] = 0
            if nenv == 1:
                expected[0, 0, 1, 0] = [1, .5, 0]
            data.position[-1, 1, 1, 2] = 2
            expected[-1, 1, 1, 1] *= 2
            expected[-1, 1, 1, 2] = 0
        per_light, total = leaf.simulate(data)
        np.testing.assert_array_equal(per_light, expected, strict=True)
        np.testing.assert_array_equal(total, expected.sum(axis=-2), strict=True)
        for got, want in zip((per_light, total), numpy_ref.run(**inputs), strict=True):
            np.testing.assert_array_equal(got, want, strict=True)
    assert len(launches) == 3 * ((nenv + 128 * group - 1) // (128 * group))


@pytest.mark.simulator
@pytest.mark.parametrize("shape,count", [((7, 2), 0), ((0, 2), 2), ((1, 0), 2), ((129, 2, 3), 2)])
def test_empty_or_invalid(shape, count):
    inputs = scene([DIR, POINT][:count], shape)
    inputs["valid"][:] = False
    inputs["material_diffuse"][:] = np.nan
    check(inputs, np.zeros((*shape, count, 3), np.float32))


@pytest.mark.simulator
@pytest.mark.parametrize("shape", [(1, 1), (0, 2)])
def test_unsupported_even_if_off(shape):
    from neuron_sim.render.core.lighting_diffuse import kernel as lighting_diffuse

    inputs = scene([3], shape)
    inputs["light_active"][:] = False
    with pytest.raises(NotImplementedError, match="unsupported light_type"):
        lighting_diffuse.run(**inputs)


@pytest.mark.simulator
def test_reject_double_precision():
    from neuron_sim.render.core.lighting_diffuse import kernel as lighting_diffuse

    inputs = scene([POINT])
    inputs["position"] = inputs["position"].astype(np.float64)
    with pytest.raises(TypeError, match="float32"):
        lighting_diffuse.run(**inputs)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("group", [1, 4])
def test_compiled_mixed(group, tmp_path):
    from neuron_sim.render.core.lighting_diffuse import kernel as lighting_diffuse
    from neuron_sim.runtime import conv as _conv

    inputs = scene([DIR, POINT, SPOT], (7, 3))
    inputs["light_xdir"][:, 2] = [np.sqrt(.75), 0, -.5]
    inputs["light_cutoff"] = np.array([0, 0, 75], np.float32)
    inputs["light_exponent"] = np.array([0, 0, 2], np.float32)
    inputs["light_attenuation"] = np.array([[0, 0, 0], [2, 1, 1], [1, 0, 0]], np.float32)
    inputs["light_diffuse"][:] = [[1, .5, 0], [.5, 1, .25], [0, 0, 1]]
    inputs["position"][:, 1, 2] = 2
    inputs["valid"][:, 2] = False
    inputs["light_xpos"][-1, 1, 2] = -2
    data = SimpleNamespace(nenv=7, **inputs)
    leaf = lighting_diffuse.build(data, group, rows=3)
    compiler = compiled_support.namespace()
    neff, outputs = compiler["compile_trn2"](leaf.function, *next(leaf.batches(data)),
                                             artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert leaf.instructions["DMA"] == 8
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    for compiled, simulated, reference in zip(outputs, leaf.simulate(data), numpy_ref.run(**inputs), strict=True):
        np.testing.assert_array_equal(simulated, reference, strict=True)
        np.testing.assert_array_equal(compiled.reshape(-1, *reference.shape[1:])[:7], reference, strict=True)


def frame(kinds, nenv):
    inputs = scene(kinds, (nenv, 4))
    colors = {DIR: [1, .5, .25], POINT: [.5, 1, .25], SPOT: [.25, .5, 1]}
    attenuation = {DIR: [0, 0, 0], POINT: [2, 1, 1], SPOT: [0, 1, 0]}
    inputs['light_diffuse'][:] = [colors[kind] for kind in kinds]
    inputs['light_attenuation'] = np.array([attenuation[kind] for kind in kinds], np.float32)
    inputs['light_cutoff'] = np.full(len(kinds), 75, np.float32)
    inputs['light_exponent'] = np.full(len(kinds), 2, np.float32)
    for index, kind in enumerate(kinds):
        if kind == DIR:
            inputs['light_xpos'][:, index, 2] = -8
        elif kind == POINT:
            inputs['light_xdir'][:, index] = [1, 0, 0]
        else:
            inputs['light_xpos'][:, index, 2] = 4
            inputs['light_xdir'][:, index] = [np.sqrt(.75), 0, -.5]
    inputs['material_diffuse'][:, 1, :] = (np.arange(nenv)[:, None] + 1) / 256
    inputs['normal'][:, 2, 2] = -1
    inputs['valid'][:, 3] = False
    return inputs


@pytest.fixture(scope='module', params=[(DIR,), (POINT,), (SPOT,), (POINT, DIR, SPOT)],
                ids=['directional', 'point', 'spot', 'mixed'])
def program(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.render.core.lighting_diffuse import kernel as lighting_diffuse
    from neuron_sim.runtime import conv as _conv

    kinds = request.param
    inputs = frame(kinds, 1)
    leaf = lighting_diffuse.build(SimpleNamespace(**inputs), G=1, rows=4)
    assert leaf.output_names == ('per_light', 'total')
    folder = tmp_path_factory.mktemp('lighting')
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    assert os.environ['NEURON_PLATFORM_TARGET_OVERRIDE'] == 'trn2'
    assert os.environ['NEURON_LOGICAL_NC_CONFIG'] == '1'
    args = next(leaf.batches(SimpleNamespace(nenv=1, **inputs)))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= _conv.CAPACITY
    for output, reference in zip(first, numpy_ref.run(**inputs), strict=True):
        np.testing.assert_array_equal(output.reshape(128, *reference.shape[1:])[:1], reference, strict=True)

    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    compiler = Path(find_spec('neuronxcc').origin).parent
    driver = compiler / 'starfish/bin/walrus_driver'
    tables = compiler / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(2)]

    def replay(*ports):
        for name, value in zip(leaf.input_names, ports, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return kinds, leaf, replay


def kernel_check(program, inputs):
    kinds, leaf, replay = program
    nenv = len(inputs['valid'])
    expected = numpy_ref.run(**inputs)
    launches = []

    def launch(*ports):
        outputs = replay(*ports)
        start = len(launches) * 128
        indices = np.arange(start, start + 128)
        indices[indices >= nenv] = 0
        for value, reference, width in zip(outputs, expected, (3 * len(kinds), 3), strict=True):
            assert value.shape == (128, 1, 4, width)
            assert np.isfinite(value).all()
            np.testing.assert_array_equal(value, reference[indices].reshape(value.shape), strict=True)
        launches.append(outputs)
        return outputs

    with patch.object(leaf, 'simulate_batch', launch):
        actual = leaf.simulate(SimpleNamespace(nenv=nenv, **inputs))
    assert len(launches) == (nenv + 127) // 128
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, reference, strict=True)
    per_light, total = actual
    np.testing.assert_array_equal(total, per_light.sum(axis=-2), strict=True)
    return per_light


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_light_binding_and_replay(program, nenv):
    kinds, _, _ = program
    inputs = frame(kinds, nenv)
    before = kernel_check(program, inputs)
    assert (before[:, 0] > 0).all()
    if len(kinds) > 1:
        assert before[0, 0, :, 0].sum() > 1
    for index, kind in enumerate(kinds):
        if kind == DIR:
            inputs['light_xpos'][-1, index] = [8, 4, 2]
        elif kind == POINT:
            inputs['light_xpos'][-1, index, 2] = 4
        else:
            inputs['light_xdir'][-1, index] = [1, 0, 0]
    moved = kernel_check(program, inputs)
    for index, kind in enumerate(kinds):
        if kind == DIR:
            np.testing.assert_array_equal(moved[..., index, :], before[..., index, :], strict=True)
        elif kind == POINT:
            assert (0 < moved[-1, 0, index]).all()
            assert (moved[-1, 0, index] < before[-1, 0, index]).all()
        else:
            assert not moved[-1, :, index].any()

    if SPOT in kinds:
        inputs['light_xdir'][-1, kinds.index(SPOT)] = [0, 0, -1]
    if DIR in kinds:
        inputs['light_xdir'][-1, kinds.index(DIR)] = [np.sqrt(.75), 0, -.5]
    inputs['normal'][-1, 2, 2] = 1
    inputs['material_diffuse'][-1, 1] = [.25, .75, .5]
    inputs['position'][-1, 3, 2] = 2
    inputs['valid'][-1, 3] = True
    changed = kernel_check(program, inputs)
    assert not np.array_equal(changed[-1], moved[-1])


REFERENCE_DIR = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
REFERENCE_POINT = mujoco.mjtLightType.mjLIGHT_POINT
REFERENCE_SPOT = mujoco.mjtLightType.mjLIGHT_SPOT


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_scene(dtype, kinds, shape=(1, 1)):
    count = len(kinds)
    pose = (shape[0], count, 3)
    return dict(
        position=np.zeros((*shape, 3), dtype),
        normal=np.broadcast_to(np.array([0, 0, 1], dtype), (*shape, 3)).copy(),
        valid=np.ones(shape, bool),
        material_diffuse=np.ones((*shape, 3), dtype),
        light_xpos=np.broadcast_to(np.array([0, 0, 2], dtype), pose).copy(),
        light_xdir=np.broadcast_to(np.array([0, 0, -1], dtype), pose).copy(),
        light_type=np.array(kinds, np.int32),
        light_active=np.ones(count, bool),
        light_diffuse=np.ones((count, 3), dtype),
    )


def reference_check(inputs, expected, total):
    with np.errstate(all="raise"):
        actual, summed = lighting_diffuse.run(**inputs)
    for result, reference in ((actual, expected), (summed, total)):
        assert result.dtype == inputs["position"].dtype
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result, np.asarray(reference, dtype=result.dtype), strict=True)


@pytest.mark.parametrize("kind", [REFERENCE_DIR, REFERENCE_POINT, REFERENCE_SPOT])
def test_same_point_opposite_and_side_normals(dtype, kind):
    inputs = reference_scene(dtype, [kind], (1, 4))
    inputs["normal"][0, 1:] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    if kind == REFERENCE_DIR:
        inputs["light_xpos"][:] = [0, 0, -5]
        inputs["light_attenuation"] = np.array([[2, 1, 1]], dtype)
    elif kind == REFERENCE_POINT:
        inputs["light_xdir"][:] = [0, 0, 1]
    expected = np.zeros((1, 4, 3), dtype)
    expected[0, 0] = 1
    reference_check(inputs, expected[..., None, :], expected)


def test_environment_local_positions(dtype):
    inputs = reference_scene(dtype, [REFERENCE_POINT], (3, 1))
    inputs["light_xpos"][:, 0] = [[0, 0, 4], [0, 0, -2], [0, 0, 1]]
    inputs["light_attenuation"] = np.array([[0, 1, 0]], dtype)
    expected = np.array([[[0.25] * 3], [[0] * 3], [[1] * 3]], dtype)
    reference_check(inputs, expected[..., None, :], expected)


def test_environment_local_directions(dtype):
    inputs = reference_scene(dtype, [REFERENCE_DIR], (2, 1))
    inputs["light_xdir"][1] = [1, 0, 0]
    expected = np.array([[[1] * 3], [[0] * 3]], dtype)
    reference_check(inputs, expected[..., None, :], expected)


def test_channels_switches_and_unclipped_sum(dtype):
    inputs = reference_scene(dtype, [REFERENCE_POINT, REFERENCE_DIR, REFERENCE_DIR], (1, 2))
    inputs["light_diffuse"][:] = [[1, 0.5, 0], [1, 1, 1], [0.5, 0, 1]]
    inputs["light_active"][1] = False
    inputs["material_diffuse"][0, 0] = [1, 0.25, 0.5]
    inputs["valid"][0, 1] = False
    expected = np.zeros((1, 2, 3, 3), dtype)
    expected[0, 0] = [[1, 0.125, 0], [0, 0, 0], [0.5, 0, 0.5]]
    reference_check(inputs, expected, [[[1.5, 0.125, 0.5], [0, 0, 0]]])


@pytest.mark.parametrize("kind", [REFERENCE_POINT, REFERENCE_SPOT])
def test_zero_distance_and_quadratic_attenuation(dtype, kind):
    inputs = reference_scene(dtype, [kind], (1, 2))
    inputs["position"][0, 0] = [0, 0, 2]
    inputs["light_attenuation"] = np.array([[0, 2, 1]], dtype)
    expected = np.array([[[0] * 3, [0.125] * 3]], dtype)
    reference_check(inputs, expected[..., None, :], expected)


def test_spot_cone_and_exponent(dtype):
    inputs = reference_scene(dtype, [REFERENCE_SPOT, REFERENCE_SPOT, REFERENCE_SPOT])
    inputs["light_xdir"][0, :2] = [math.sqrt(0.75), 0, -0.5]
    inputs["light_xdir"][0, 2] = [0, 0, 1]
    inputs["light_cutoff"] = np.array([75, 45, 90], dtype)
    inputs["light_exponent"] = np.array([2, 2, 0], dtype)
    reference_check(inputs, [[[[0.25] * 3, [0] * 3, [0] * 3]]], [[[0.25] * 3]])


@pytest.mark.parametrize("shape,count", [((7, 2), 0), ((0, 2), 2), ((1, 0), 2), ((129, 2, 3), 2)])
def test_reference_empty_or_invalid(dtype, shape, count):
    inputs = reference_scene(dtype, [REFERENCE_DIR, REFERENCE_POINT][:count], shape)
    inputs["valid"][:] = False
    inputs["material_diffuse"][:] = np.nan
    reference_check(inputs, np.zeros((*shape, count, 3)), np.zeros((*shape, 3)))


def test_oblique_scalar_reference_and_translation(dtype):
    inputs = reference_scene(dtype, [REFERENCE_POINT, REFERENCE_DIR], (2, 3))
    inputs["position"][:] = [[1, 2, 3], [4, 2, 7], [1, 2, 11]]
    inputs["normal"][:] = [[0, 0, 1], [-1, 0, 0], [0, 0, -1]]
    inputs["light_xpos"][:, 0] = [[4, 2, 7], [1, 2, 7]]
    inputs["light_xdir"][:, 1] = [1, 0, 0]
    inputs["light_diffuse"][:] = [[0.5, 1, 0.25], [0.25, 0, 1]]
    inputs["material_diffuse"][:] = [[1, 0.5, 1], [0.5, 1, 1], [0.25, 0.5, 0.5]]
    expected = np.zeros((2, 3, 2, 3), dtype)
    total = np.zeros((2, 3, 3), dtype)
    for env, sample in np.ndindex(2, 3):
        point = inputs["position"][env, sample].tolist()
        normal = inputs["normal"][env, sample].tolist()
        source = inputs["light_xpos"][env, 0].tolist()
        distance = math.dist(source, point)
        projection = sum(normal[axis] * (source[axis] - point[axis]) for axis in range(3))
        factors = (max(0, projection / distance) if distance else 0, max(0, -normal[0]))
        for channel in range(3):
            material = float(inputs["material_diffuse"][env, sample, channel])
            for index, factor in enumerate(factors):
                color = float(inputs["light_diffuse"][index, channel])
                expected[env, sample, index, channel] = material * color * factor
            total[env, sample, channel] = math.fsum(expected[env, sample, :, channel])
    reference_check(inputs, expected, total)
    inputs["position"] += [8, -4, 2]
    inputs["light_xpos"] += [8, -4, 2]
    reference_check(inputs, expected, total)
