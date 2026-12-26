"""Follow named objects through fixed-layout public step plans, not through old slots."""

import os
from inspect import signature
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import step_extension
from neuron_sim.render.lighting import step_lighting, step_shadow
from neuron_sim.render.export import step_pose_export
from neuron_sim.render.texture import step_texture
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.sim import Sim
from tests.render.export.test_render_object_remap import CAMERAS, LIGHTS, PAINT, _reference
from tests.render.export.test_pose_projection import compiled as compile_image
from tests.render.lighting.test_render_shadow_step import compiled as compiled

CHAIN = RenderChain((*step_lighting.LIGHTING.bindings, step_texture.CHAIN.bindings[-1]))
IMAGES = {item.segment for item in CHAIN.bindings}
LEAVES = IMAGES | {'kinematics', 'com_pos', 'camlight', 'render_shadow_step', 'shadow_lighting', 'render_pose_export'}
ORDERS = (('floor', 'ruby', 'lime'), ('floor', 'lime', 'ruby'))
FRAMES = ((0, -.5, .5), (1, -.5, .5), (1, 3., -.5), (0, .5, -.5))
WIDTH = 7


def _paint(layout, name):
    return 'iris' if layout and name == 'ruby' else name


def _scene(layout):
    assets = ''.join(f'<texture name="t_{name}" type="2d" builtin="flat" width="2" height="2"/>'
                     f'<material name="m_{name}" texture="t_{name}" rgba="{rgb} 1" specular="0"/>'
                     for name, (rgb, _) in PAINT.items())
    bodies = ''.join(f'''<body name="b_{name}" pos="0 0 .5"><joint name="{name}" type="slide" axis="1 0 0"/>
        <geom name="{name}" size=".21 .3 .125" material="m_{_paint(layout, name)}"/></body>'''
                     for name in ORDERS[layout][1:])
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><option gravity="0 0 0" timestep=".015625"/>
      <default><geom type="box" contype="0" conaffinity="0"/><camera resolution="{WIDTH} 1" fovy="14"/>
      <light type="directional" castshadow="true" ambient=".03 .04 .05" specular="0 0 0"/></default>
      <asset>{assets}</asset><worldbody><camera name="front" pos="0 0 2"/>
      <camera name="roll" pos=".13 0 2" xyaxes="-1 0 0 0 -1 0"/>
      <light name="warm" dir="-1 0 -1" diffuse=".87 .32 .16"/>
      <light name="cool" dir="1 0 -1" diffuse=".13 .48 .91"/>
      <geom name="floor" pos="0 0 -.125" size="2 1 .125" material="m_floor"/>{bodies}</worldbody></mujoco>''')
    for name, (_, color) in PAINT.items():
        start = source.tex_adr[source.texture('t_' + name).id]
        source.tex_data[start:start + 12] = np.tile(color, 4)
    return source


def _simulation(source, count, device):
    template = Sim(source)
    step_pose_export.enable(template)
    export, = step_extension.declarations(template._model)
    sim = Sim(source, count, device)
    uv = np.full((count, 2, 1, WIDTH, 2), .5, np.float32)
    step_extension.enable(sim, CHAIN, step_shadow.SHADOW, export, raster_uv=uv)
    return sim


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
def engine(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    simulate = _conv.Kernel.simulate_batch
    programs, calls = {}, []
    lower = request.getfixturevalue('compiled') if request.param == 'trn2' else None

    def launch(kernel, *args):
        name = kernel.segment
        if name not in LEAVES:
            return simulate(kernel, *args)
        calls.append(name)
        if lower is None and name == 'render_pose_export':
            with _testing.simulator_only():
                return simulate(kernel, *args)
        if lower is None:
            return simulate(kernel, *args)
        if name not in IMAGES:
            return lower(kernel, *args)
        key = kernel.function
        if key not in programs:
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            folder = tmp_path_factory.mktemp(name)
            reads = tuple(signature(key.func).parameters)
            first, programs[key] = compile_image(kernel, reads, args, folder)
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and 'bir_sim finished' in log
            return first
        return programs[key](*args)

    with patch.object(_conv.Kernel, 'simulate_batch', launch), patch.dict(os.environ, OMP_NUM_THREADS='1'):
        yield calls


def _step(sim, order):
    sim.step()
    pose = step_pose_export.read(sim)
    result = sim.read(*CHAIN.outputs)
    result.update({key: value for key, value in step_extension.read_state(sim).items() if key.startswith('shadow_')})
    for key in ('raster_geomid', 'shadow_geomid', 'shadow_ray_geomid'):
        ids = result[key]
        assert ids.dtype.kind == 'i' and np.all((-1 <= ids) & (ids < len(order)))
        result[key] = np.array((*order, ''))[ids]
    return pose, result


@pytest.fixture(scope='module', params=[1, 7, 129])
def sequence(engine, request):
    count = request.param
    sources = [_scene(layout) for layout in range(2)]
    pairs = [(_simulation(source, count, 'sim'), _simulation(source, count, 'reference')) for source in sources]
    frames = []
    for tick, (layout, ruby, lime) in enumerate(FRAMES):
        source, order = sources[layout], ORDERS[layout]
        sim, numpy_ref = pairs[layout]
        offset = np.arange(count, dtype=np.float32) / 8192
        centers = {'ruby': ruby + offset, 'lime': lime - offset}
        qpos = np.stack([centers[name] for name in order[1:]], axis=1)
        sim.write(qpos=qpos, qvel=np.full_like(qpos, .125), time=np.full(count, tick * source.opt.timestep, np.float32))
        entry = sim.read('qpos', 'qvel', 'time')
        engine.clear()
        pose, result = _step(sim, order)
        assert set(engine) == LEAVES and engine.count('render_pose_export') == (count + 127) // 128
        assert engine.count('raster') >= 4 and engine.count('render_texture_step') == (count + 127) // 128
        numpy_ref.write(**entry)
        replay, expected = _step(numpy_ref, order)
        frames.append((source, entry, pose, result, replay, expected))
    return frames


def _check(actual, expected):
    maximum = 0.
    for field, target in expected.items():
        value = actual[field]
        assert value.shape == target.shape, field
        if target.dtype.kind != 'f':
            equal(value, target, err_msg=field)
            continue
        assert value.dtype == np.float32 and np.isfinite(value).all(), field
        reference = target.astype(float)
        ratio = np.abs(value - reference) / ((1 + abs(reference)) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1, (field, ratio.max())
        maximum = max(maximum, float(ratio.max()))


def _camera(source, state, layout, camera, shadow):
    ref = _reference(source, state, camera, ORDERS[layout])
    assert not ref['near'].any()
    owner, normal = ref['owner'], ref['raster_normal']
    assert ref['valid'].all()
    albedo = np.empty_like(normal)
    for name in ORDERS[layout]:
        rgb, texture = PAINT[_paint(layout, name)]
        color = np.fromstring(rgb, sep=' ')
        albedo[owner == name] = color if shadow else color * np.array(texture) / 255
    response = np.broadcast_to(source.light_ambient.astype(float).sum(0), normal.shape).copy()
    for index, lamp in enumerate(LIGHTS):
        slot = source.light(lamp).id
        cosine = np.maximum(0., normal @ -state.light_xdir[slot])
        if shadow:
            cosine *= ref['visibility'][..., index]
        response += cosine[..., None] * source.light_diffuse[slot]
    if not shadow:
        return dict(raster_geomid=owner, raster_depth=ref['raster_depth'], raster_normal=normal,
                    raster_rgb=albedo * response)
    scale = 2 * np.tan(np.deg2rad(source.cam_fovy[camera]) / 2)
    rays = np.zeros_like(normal)
    rays[..., 0] = (np.arange(WIDTH) - WIDTH // 2) * scale
    rays[..., 2] = -1
    world = rays @ state.cam_xmat[camera].reshape(3, 3).T
    position = state.cam_xpos[camera] + world * ref['raster_depth'][..., None]
    return dict(shadow_geomid=owner, shadow_ray_geomid=ref['blocker'], shadow_visibility=ref['visibility'],
                shadow_position=position, shadow_rgb=albedo * response)


def _mujoco_reference(source, entry, layout, objects):
    states, images = [], []
    for qpos, qvel in zip(entry['qpos'], entry['qvel'], strict=True):
        state = mujoco.MjData(source)
        state.qpos[:], state.qvel[:] = qpos, qvel
        mujoco.mj_step(source, state)
        views = [_camera(source, state, layout, source.camera(name).id, False) for name in CAMERAS]
        mujoco.mj_forward(source, state)
        for view, name in zip(views, CAMERAS, strict=True):
            view.update(_camera(source, state, layout, source.camera(name).id, True))
        images.append(views)
        states.append(state)
    poses = {}
    for field, width in (('xpos', (3,)), ('xmat', (3, 3))):
        poses[field] = np.array([[getattr(getattr(state, 'camera' if obj.kind == 'cam' else obj.kind)(obj.name),
                                        field).reshape(width) for obj in objects] for state in states])
    return poses, {key: np.array([[view[key] for view in views] for views in images]) for key in images[0][0]}


def test_publication_and_pixels(sequence):
    versions = [0, 0]
    for (layout, _, _), (source, entry, pose, result, replay, expected) in zip(FRAMES, sequence, strict=True):
        objects = []
        for kind, names in (('body', ('world', *['b_' + name for name in ORDERS[layout][1:]])),
                            ('geom', ORDERS[layout]), ('cam', CAMERAS)):
            for slot, name in enumerate(names):
                body = slot if kind == 'body' else int(getattr(source, kind + '_bodyid')[slot])
                objects.append((len(objects), kind, slot, name, body, True))
        assert pose.objects == replay.objects == tuple(objects)
        equal(pose.frame, versions[layout])
        versions[layout] += 1
        equal(pose.updated, True)
        equal(pose.generation, 0)
        equal(pose.time, entry['time'] + source.opt.timestep)
        _check(pose._asdict(), {key: value for key, value in replay._asdict().items() if key != 'objects'})
        _check(result, expected)
        poses, images = _mujoco_reference(source, entry, layout, pose.objects)
        _check(pose._asdict(), poses)
        _check(result, images)


def test_identity_transitions(sequence):
    first, reordered, outside, swapped = [frame[3] for frame in sequence]
    for key in ('raster_geomid', 'shadow_geomid', 'shadow_ray_geomid'):
        equal(first[key], reordered[key])
        assert not np.any(outside[key] == 'ruby')
        for name, other in (('ruby', 'lime'), ('lime', 'ruby')):
            mask = first[key] == name
            assert mask.reshape(len(mask), -1).any(axis=1).all()
            equal(swapped[key][mask], other)
    ruby = first['raster_geomid'] == 'ruby'
    assert np.all(np.any(first['raster_rgb'][ruby] != reordered['raster_rgb'][ruby], axis=-1))


@pytest.mark.parametrize('field', ['raster_rgb', 'shadow_ray_geomid'])
def test_reject_wrong_identity(sequence, field):
    source, entry, pose, result, _, expected = sequence[1]
    damaged = result.copy()
    if field == 'raster_rgb':
        old = source.geom_matid.copy()
        source.geom_matid[:] = sequence[0][0].geom_matid
        try:
            stale = _simulation(source, len(pose.time), 'reference')
            stale.write(**entry)
            damaged[field] = _step(stale, ORDERS[1])[1][field]
        finally:
            source.geom_matid[:] = old
    else:
        damaged[field] = result[field][:, ::-1]
    with pytest.raises(AssertionError, match=field):
        _check(damaged, expected)
