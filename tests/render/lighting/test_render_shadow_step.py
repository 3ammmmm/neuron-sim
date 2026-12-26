"""Analytic pinhole receivers and independent sphere/segment tests, then the kernel against the reference.

The kernel cases replay complete current-frame launches, including camera, light and raster updates.
"""

import json
import os
import subprocess
from importlib.metadata import distribution
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.render.lighting.render_shadow_step import static as contract
from neuron_sim.render.lighting.render_shadow_step import reference as shadow
from neuron_sim.render.lighting.render_shadow_step import reference as numpy_ref
from tests.support import compiled as compiled_support

CAMERA = '<camera pos="0 0 2.5" fovy="90" resolution="7 5"/>'
PLANE = '<geom type="plane" size="0 0 .1"/>'
SUN = '<light type="directional" dir="-1 0 -1"/>'
POINT = '<light type="point" pos="0 1 7"/>'


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, world, count=1):
    source = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{world}</worldbody></mujoco>')
    state = mujoco.MjData(source)
    mujoco.mj_forward(source, state)
    model = loader.put_model(source).cast(dtype)
    return model, loader.put_data(source, [state] * count, model, dtype)


def check(actual, expected):
    error = np.abs(actual.astype(np.float64) - expected) / (np.abs(expected) + 1)
    ratio = error.max() / (16 * np.finfo(actual.dtype).eps)
    assert ratio <= 1


def test_two_cameras_full_images(dtype):
    rotated = '<camera pos="1 0 2.5" xyaxes="0 1 0 -1 0 0" fovy="90" resolution="7 5"/>'
    sphere = '<geom type="sphere" pos=".5 1 3.5" size=".45"/>'
    model, data = scene(dtype, CAMERA + rotated + PLANE + sphere + SUN + POINT)
    result = shadow.run(model, data)
    assert shadow.BINDING is contract.BINDING
    assert result.position.dtype == result.ray_dist.dtype == dtype
    assert result.visibility.dtype == result.valid.dtype == np.bool_
    assert result.ray_geomid.dtype == result.light_id.dtype == np.int32
    np.testing.assert_array_equal(result.light_id, [0, 1])
    assert result.valid.all()
    np.testing.assert_array_equal(result.data.raster_geomid, 0)
    check(result.data.raster_depth, 2.5)
    row, col = np.indices((5, 7), dtype=np.float64)
    zero = np.zeros_like(row)
    first = np.stack((col - 3, 2 - row, zero), axis=-1)
    second = np.stack((row - 1, col - 3, zero), axis=-1)
    surface = np.stack((first, second))
    check(result.position[0], surface)
    delta = [.5, 1, 3.5] - surface
    for slot, toward in enumerate((np.array([1., 0., 1.]), [0, 1, 7] - surface)):
        unit = toward / np.linalg.norm(toward, axis=-1, keepdims=True)
        along = np.sum(delta * unit, axis=-1)
        chord2 = .45**2 - np.sum((delta - along[..., None] * unit)**2, axis=-1)
        assert np.min(np.abs(chord2)) > 16 * np.finfo(np.float32).eps
        blocked = chord2 > 0
        assert blocked.any() and not blocked.all()
        np.testing.assert_array_equal(result.visibility[0, ..., slot], ~blocked)
        np.testing.assert_array_equal(result.ray_geomid[0, ..., slot], np.where(blocked, 1, -1))
        check(result.ray_dist[0, ..., slot], np.where(blocked, along - np.sqrt(np.maximum(chord2, 0)), -1))


def test_moving_blocker_and_fresh_depth(dtype):
    sphere = '<geom type="sphere" pos="1 0 1" size=".25"/>'
    model, data = scene(dtype, CAMERA + PLANE + sphere + SUN, 7)
    before = shadow.run(model, data)
    assert not before.visibility[:, 0, 2, 3, 0].any()
    check(before.ray_dist[:, 0, 2, 3, 0], np.sqrt(2) - .25)
    moved = data.geom_xpos.copy()
    moved[::2, 1, 0] = 0
    after = shadow.run(model, before.data.replace(geom_xpos=moved))
    even = np.arange(7) % 2 == 0
    np.testing.assert_array_equal(after.visibility[:, 0, 2, 3, 0], even)
    np.testing.assert_array_equal(after.data.raster_geomid[:, 0, 2, 3], even.astype(np.int32))
    check(after.data.raster_depth[:, 0, 2, 3], np.where(even, 1.25, 2.5))
    check(after.position[:, 0, 2, 3, 2], np.where(even, 1.25, 0))
    np.testing.assert_array_equal(before.data.raster_geomid[:, 0, 2, 3], 0)
    np.testing.assert_array_equal(data.raster_depth, -1)


def test_offscreen_nearest_blocker(dtype):
    far = '<geom type="sphere" pos="0 0 6" size=".5"/>'
    near = '<geom type="sphere" pos="0 0 4" size=".5"/>'
    model, data = scene(dtype, CAMERA + PLANE + far + near + '<light type="directional" dir="0 0 -1"/>')
    original = shadow.run(model, data)
    for count, owner, distance in ((0, 2, 3.5), (1, 1, 5.5), (2, -1, -1)):
        centers = data.geom_xpos.copy()
        centers[:, 3 - count:, 0] = 10
        result = shadow.run(model, original.data.replace(geom_xpos=centers))
        np.testing.assert_array_equal(result.data.raster_depth, original.data.raster_depth)
        assert result.ray_geomid[0, 0, 2, 3, 0] == owner
        assert result.visibility[0, 0, 2, 3, 0] == (owner == -1)
        check(result.ray_dist[0, 0, 2, 3, 0], distance)


def test_reordered_lights_and_switches(dtype):
    sphere = '<geom type="sphere" pos="1 0 1" size=".25"/>'
    switches = '<light type="directional" dir="-1 0 -1" castshadow="false"/><light active="false"/>'
    model, data = scene(dtype, CAMERA + PLANE + sphere + SUN + POINT + switches)
    ids = [3, 1, 0, 2]
    result = shadow.run(model, data, light_id=ids)
    np.testing.assert_array_equal(result.light_id, ids)
    np.testing.assert_array_equal(result.visibility[0, 0, 2, 3], [False, True, False, True])
    np.testing.assert_array_equal(result.ray_geomid[0, 0, 2, 3], [-1, -1, 1, -1])
    for slot, light in enumerate(ids):
        single = shadow.run(model, result.data, light_id=[light])
        np.testing.assert_array_equal(single.visibility[..., 0], result.visibility[..., slot])


def test_source_endpoint(dtype):
    camera = '<camera pos="0 0 1" resolution="1 1"/>'
    sphere = '<geom type="sphere" pos="0 0 2.25" size=".25"/>'
    spot = '<light type="spot" pos="0 0 2"/>'
    model, data = scene(dtype, camera + PLANE + sphere + spot, 129)
    centers = data.geom_xpos.copy()
    centers[:, 1, 2] += np.sign(np.arange(129) - 64) * .125
    result = shadow.run(model, data.replace(geom_xpos=centers))
    nearest = centers[:, 1, 2].astype(np.float64) - .25
    edge = np.abs(nearest - 2) < 16 * np.finfo(np.float32).eps * (2 + 1)
    assert edge.sum() == 1 and edge.mean() <= .01
    visible = result.visibility.ravel()
    assert np.isin(visible[edge], [False, True]).all()
    compare = ~edge if dtype == np.float32 else np.ones_like(edge)
    np.testing.assert_array_equal(visible[compare], nearest[compare] >= 2)
    np.testing.assert_array_equal(result.ray_geomid.ravel(), np.where(visible, -1, 1))
    check(result.ray_dist.ravel(), np.where(visible, -1, nearest))


def test_current_camlight_poses(dtype):
    body = '<body pos="2 0 2"><light type="point"/></body>'
    sphere = '<geom type="sphere" pos="1 0 1" size=".25"/>'
    model, data = scene(dtype, CAMERA + PLANE + sphere + body, 2)
    xpos = data.xpos.copy()
    xpos[1, 1, 0] = -2
    current = data.replace(xpos=xpos, cam_xmat=np.zeros_like(data.cam_xmat), light_xpos=np.zeros_like(data.light_xpos))
    result = shadow.run(model, current)
    np.testing.assert_array_equal(result.visibility[:, 0, 2, 3, 0], [False, True])
    np.testing.assert_array_equal(result.data.light_xpos[:, 0, 0], [2, -2])
    np.testing.assert_array_equal(current.cam_xmat, 0)


def test_unobstructed_and_background(dtype):
    camera = '<camera pos="0 0 4.5" resolution="19 9" fovy="90"/>'
    model, data = scene(dtype, camera + '<geom type="plane" size="8.25 3.25 .1"/>' + SUN)
    result = shadow.run(model, data)
    row, col = np.indices((9, 19))
    expected = (abs(row - 4) <= 3) & (abs(col - 9) <= 8)
    np.testing.assert_array_equal(result.valid[0, 0], expected)
    np.testing.assert_array_equal(result.visibility[0, 0, ..., 0], expected)
    np.testing.assert_array_equal(result.position[~result.valid], 0)
    np.testing.assert_array_equal(result.ray_dist, -1)
    np.testing.assert_array_equal(result.ray_geomid, -1)


def test_reference_no_lights(dtype):
    model, data = scene(dtype, CAMERA + PLANE)
    result = shadow.run(model, data)
    assert result.valid.all() and result.visibility.shape == (1, 1, 5, 7, 0)
    assert result.light_id.size == 0
    for invalid in ([-1], [0], [0.5], [[0]]):
        with pytest.raises(ValueError, match='light_id'):
            shadow.run(model, data, light_id=invalid)


EPS = 16 * float(np.finfo(np.float32).eps)
SECOND = '<camera pos="1 0 2.5" xyaxes="0 1 0 -1 0 0" fovy="90" resolution="7 5"/>'
SPHERE = '<geom type="sphere" pos="1 0 1" size=".25"/>'
LIGHTS = ('<body pos="2 0 2"><light type="point"/></body><light type="directional" dir="0 0 -1"/>'
          '<light active="false"/><light type="point" pos="2 0 2" castshadow="false"/>')
WORLD = CAMERA + SECOND + PLANE + SPHERE + '<geom type="sphere" pos="0 0 4" size=".5"/>' + SUN + LIGHTS
CENTER = (slice(None), 0, 2, 3)


def report(stage, graph, folder, helper, elapsed):
    from neuron_sim.runtime import conv as _conv

    intervals = sorted((loc['addr'], loc['addr'] + loc['dims'][1]) for alloc in graph['allocations']
                       for loc in alloc['memorylocations'] if loc['type'] == 'SB' and not loc.get('runtime_reserved'))
    used = end = 0
    for start, stop in intervals:
        used += max(0, stop - max(start, end))
        end = max(stop, end)
    assert 'UNKNOWN(0xd4)' in helper['instruction_counts'](folder)
    assert 0 < used <= _conv.CAPACITY and 0 < stage.sbuf_peak <= _conv.CAPACITY


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    helper = compiled_support.namespace()
    root = distribution('neuronx-cc').locate_file('neuronxcc')
    cache = {}

    def launch(stage, *args):
        if stage.function not in cache:
            folder = tmp_path_factory.mktemp(stage.segment)
            started = perf_counter()
            with _config.neuron_cc_flags('--internal-print-after=hbm_usage'):
                neff, outputs = helper['compile_trn2'](stage.function, *args, artifacts_dir=str(folder),
                                                       simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            work = folder / 'sg00'
            program, = work.glob('bir_debug.*after-hbm_usage*.json')
            graph, = json.loads(program.read_text())['functions']
            memory = [item for item in graph['allocations'] if item.get('Skind') != 'register']
            report(stage, dict(graph, allocations=memory), folder, helper, perf_counter() - started)
            names = [item['debug']['tensor_name'] for item in memory if item['kind'] == 'ExternalInput']
            paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(outputs))]
            command = [root / 'starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim', '--enable-birsim=true',
                       '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}', '--jobs=1',
                       f'--act-root-json={root}/pwp/pwp_bin_trainium/act_info.json']
            cache[stage.function] = work, names, paths, command
            return outputs
        work, names, paths, command = cache[stage.function]
        for name, value in zip(names, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        result = subprocess.run(command, cwd=work, check=True, capture_output=True, text=True, timeout=60,
                                env=dict(os.environ, OMP_NUM_THREADS='1'))
        assert 'bir_sim_0 finished' in result.stdout + result.stderr
        return tuple(np.load(path) for path in paths)

    return launch


def compare(got, want, threshold=None):
    from neuron_sim.render.lighting.render_shadow_step import kernel

    ratios = {}
    for name in (*kernel.BINDING.writes, *want._fields[1:]):
        actual, target = (getattr(frame.data if name in kernel.BINDING.writes else frame, name)
                          for frame in (got, want))
        assert actual.shape == target.shape and actual.dtype == target.dtype, name
        if threshold is not None and name in ('visibility', 'ray_geomid', 'ray_dist'):
            actual, target = actual[~threshold], target[~threshold]
        if target.dtype != np.float32:
            assert_array_equal(actual, target, err_msg=name)
            continue
        if name in ('position', 'ray_dist', 'raster_depth'):
            fixed = ~want.valid if name == 'position' else target == -1
            assert_array_equal(actual[fixed], target[fixed])
        reference = target.astype(np.float64)
        ratio = abs(actual - reference) / (EPS * (1 + abs(reference)))
        ratios[name] = float(ratio.max(initial=0))
        assert ratios[name] <= 1, ratios


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def render(request):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.lighting.render_shadow_step import kernel

    models = {}
    compiled_launch = request.getfixturevalue('compiled') if request.param == 'trn2' else None

    def run(world=WORLD, count=1, ids=None, update=None, threshold=None):
        if (world, count) not in models:
            model, data = scene(np.float32, world, count)
            models.setdefault(world, model)
            models[world, count] = data
        model, data = models[world], models[world, count]
        if update:
            data = update(data)
        want = numpy_ref.run(model, data, light_id=ids)
        context = (patch.object(_conv.Kernel, 'simulate_batch', compiled_launch) if compiled_launch
                   else _testing.simulator_only())
        with context:
            assert kernel.BINDING is numpy_ref.BINDING
            assert kernel.build(model) is kernel.build(model)
            got = kernel.run(model, data, light_id=ids)
        compare(got, want, threshold)
        return got

    return run


def test_reordered_duplicate_lights(render):
    frame = render(ids=[2, 4, 0, 3, 1, 4])
    assert_array_equal(frame.visibility[CENTER][0], [False, False, False, True, False, False])
    assert_array_equal(frame.ray_geomid[CENTER][0], [-1, 1, 1, -1, 2, 1])


def test_move_occluder(render):
    before = render(count=7, ids=[0])
    centers = before.data.geom_xpos.copy()
    centers[::2, 1, 0] = 0
    after = render(count=7, ids=[0], update=lambda _: before.data.replace(geom_xpos=centers))
    even = np.arange(7) % 2 == 0
    assert_array_equal(after.data.raster_geomid[CENTER], even.astype(np.int32))
    assert_array_equal(after.visibility[CENTER][:, 0], even)
    assert_array_equal(before.data.raster_geomid[CENTER], 0)


def test_move_light(render):
    def move(data):
        xpos = data.xpos.copy()
        xpos[1::2, 1, 0] = -2
        return data.replace(xpos=xpos, light_xpos=np.zeros_like(data.light_xpos))

    frame = render(count=7, ids=[4, 0], update=move)
    assert_array_equal(frame.visibility[CENTER][:, 0], np.arange(7) % 2 == 1)
    assert_array_equal(frame.visibility[CENTER][:, 1], False)


@pytest.mark.parametrize('height,owner', [(3., 1), (6., 2)])
def test_offscreen_nearest(render, height, owner):
    def move(data):
        centers = data.geom_xpos.copy()
        centers[:, 1] = [0, 0, height]
        return data.replace(geom_xpos=centers)

    frame = render(ids=[1], update=move)
    assert frame.ray_geomid[CENTER].item() == owner
    assert frame.ray_dist[CENTER].item() == min(height - .25, 3.5)


def test_camera_rotation(render):
    frame = render(ids=[0])
    assert_array_equal(frame.position[0, 0, 0, 0], [-3, 2, 0])
    assert np.all(abs(frame.position[0, 1, 0, 0] - [-1, -3, 0]) <= EPS * np.array([2, 4, 1]))


def test_poison_previous_images(render):
    def stale(data):
        return data.replace(raster_depth=np.full_like(data.raster_depth, 90),
                            raster_geomid=np.full_like(data.raster_geomid, 2), cam_xmat=np.zeros_like(data.cam_xmat),
                            flags=data.flags + 8, overflow_count=data.overflow_count + 2**24 + 1)

    frame = render(ids=[1, 0], update=stale)
    assert_array_equal(frame.data.raster_depth[CENTER], 2.5)
    assert_array_equal(frame.ray_geomid[CENTER][0], [2, 1])


def test_empty_selection(render):
    frame = render(ids=[])
    assert frame.visibility.shape == (1, 2, 5, 7, 0) and frame.valid.all()


def test_empty_scene(render):
    frame = render(CAMERA + SUN)
    assert not frame.valid.any() and not frame.visibility.any()
    assert_array_equal(frame.ray_geomid, -1)


def test_kernel_no_lights(render):
    frame = render(CAMERA + PLANE)
    assert frame.valid.all() and frame.light_id.size == 0


def test_partial_tiles(render):
    camera = '<camera pos="0 0 4.5" resolution="19 9" fovy="90"/>'
    frame = render(camera + '<geom type="plane" size="8.25 3.25 .1"/>' + SUN)
    row, col = np.indices((9, 19))
    inside = (abs(row - 4) <= 3) & (abs(col - 9) <= 8)
    assert_array_equal(frame.visibility[0, 0, ..., 0], inside)


def test_source_endpoint_tail(render):
    world = ('<camera pos="0 0 1" resolution="1 1"/>' + PLANE +
             '<geom type="sphere" pos="0 0 2.25" size=".25"/><light type="spot" pos="0 0 2"/>')
    nearest = 2 + np.sign(np.arange(129) - 64) * .125
    edge = abs(nearest - 2) < EPS * 3
    assert edge.sum() == 1 and edge.mean() <= .01

    def move(data):
        centers = data.geom_xpos.copy()
        centers[:, 1, 2] = nearest + .25
        return data.replace(geom_xpos=centers)

    frame = render(world, 129, update=move, threshold=edge.reshape(129, 1, 1, 1, 1))
    visible = frame.visibility.ravel()
    assert_array_equal(visible[~edge], nearest[~edge] >= 2)
    assert_array_equal(frame.ray_geomid.ravel(), np.where(visible, -1, 1))
    assert_array_equal(frame.ray_dist.ravel(), np.where(visible, -1, nearest))
