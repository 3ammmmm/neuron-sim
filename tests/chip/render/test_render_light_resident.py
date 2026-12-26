"""Named, independently measured Trainium views of a moving two-light scene."""

import json
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from functools import partial

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import step_extension
from neuron_sim.render.export import step_pose_export
from neuron_sim.render.lighting import step_shadow
from neuron_sim.sim import Sim
from neuron_sim.render.texture.render_texture_step.static import texture_resources
from neuron_sim.render.lighting import step_lighting
from neuron_sim.render.texture import step_texture
from neuron_sim.render.export import step_pose_export as poses
from tests.support.cases import render_identity as identity
from tests.render.texture import test_render_identity_reorder_step as reorder
from tests.support import extension_case_runner as gate
from tests.support.cases import render_reset as restart
from tests.io.reset import test_reset_render_version_step

pytestmark = pytest.mark.chip

CAPABILITY = 'render_identity'


def _render_light_resident_build(model):
    from neuron_sim.render.lighting import render_light_resident

    return render_light_resident.build(model)


CHAIN = step_extension.ResidentChain(reorder.CHAIN.bindings, groups=(
    (tuple(item.segment for item in reorder.CHAIN.bindings[:2]), _render_light_resident_build),))
SEGMENTS = ['raster_surfaces', 'render_light_step', 'render_texture_step', 'step_pose_publish',
            'step_shadow', 'shadow_lighting']
IDS = ('raster_geomid', 'shadow_geomid', 'shadow_ray_geomid')
OUTPUTS = (*CHAIN.outputs, *step_shadow.BINDING.writes, 'pose_render_xpos', 'pose_render_xmat',
           'pose_render_time', 'pose_frame', 'pose_updated', 'qpos', 'qvel', 'time')
SCENES = (('original', 0, 'ruby'), ('reordered', 1, 'ruby'), ('repainted', 1, 'iris'))


def _names(source, objects):
    names = [''] * source.ngeom
    for index, obj in enumerate(objects):
        assert obj.index == index and obj.visible
        if obj.kind == 'geom':
            assert source.geom(obj.name).id == obj.model_id and not names[obj.model_id], 'object mapping'
            names[obj.model_id] = obj.name
    assert set(names) == set(identity.OBJECTS)
    return names


def _reference(source, objects, paint, entry):
    names = _names(source, objects)
    state = mujoco.MjData(source)
    positions, velocities = [], []
    for row, velocity, force in zip(entry['qpos'], entry['qvel'], entry['qfrc_applied'], strict=True):
        state.qpos[:], state.qvel[:], state.qfrc_applied[:] = row, velocity, force
        mujoco.mj_step(source, state)
        positions.append(state.qpos.copy())
        velocities.append(state.qvel.copy())
    endpoint = np.array(positions, np.float32)
    motion = dict(qpos=entry['qpos'], qvel=np.array(velocities, np.float32))
    poses, images = reorder._mujoco_reference(source, motion, int(paint == 'iris'), objects)
    case = identity.IdentityFrame('endpoint', 'enter', tuple(names), paint, source, dict(qpos=endpoint))
    with redirect_stdout(sys.stderr):
        target = identity.reference(case)
    for key, field in [('shadow_geomid', 'owner'), ('shadow_ray_geomid', 'blocker'),
                       ('shadow_visibility', 'visibility')]:
        np.testing.assert_array_equal(images[key], target[field])
    for key in IDS:
        images[key] = np.asarray([names.index(name) if name else -1 for name in images[key].flat],
                                 np.int32).reshape(images[key].shape)
    uv = entry['raster_uv']
    for name in names:
        mask = images['raster_geomid'] == source.geom(name).id
        base = np.array(reorder.PAINT[paint if name == 'ruby' else name][1])
        texel = (uv[mask] * 2).astype(int) @ [1, 2]
        images['raster_rgb'][mask] *= (base - texel[:, None] * [3, 7, 11]) / base
    time = entry['time'] + np.float32(source.opt.timestep)
    frame = np.zeros_like(entry['pose_frame'])
    frame[:, 0] = np.rint(time / source.opt.timestep)
    images.update(qpos=endpoint, qvel=motion['qvel'], time=time, pose_render_time=time,
                  pose_frame=frame, pose_updated=np.ones_like(entry['pose_updated']),
                  pose_render_xpos=poses['xpos'], pose_render_xmat=poses['xmat'])
    expected = {key: value.astype(np.float32) if value.dtype.kind == 'f' else value
                for key, value in images.items()}
    return expected, {key: dict(kind='float' if value.dtype.kind == 'f' else 'exact')
                      for key, value in expected.items()}


def _scene(layout, paint):
    source = reorder._scene(layout)
    source.geom_matid[source.geom('ruby').id] = source.material('m_' + paint).id
    for name, (_, color) in reorder.PAINT.items():
        start = source.tex_adr[source.texture('t_' + name).id]
        source.tex_data[start:start + 12] = (color - np.arange(4)[:, None] * [3, 7, 11]).ravel()
    return source


def _resources(source, model, names, paint):
    paints = [paint if name == 'ruby' else name for name in names]
    materials = [source.material('m_' + name).id for name in paints]
    textures = [source.texture('t_' + name).id for name in paints]
    np.testing.assert_array_equal(model.geom_matid, materials, err_msg='material table')
    np.testing.assert_array_equal(texture_resources(model).geom_texture,
                                  [sorted(set(textures)).index(slot) for slot in textures], err_msg='texture table')


def cases(capability, seed):
    if capability != CAPABILITY:
        raise ValueError('expected render_identity')
    nenv = 7
    offset = np.random.default_rng(seed).permutation(nenv).astype(np.float32) / 8192
    for name, layout, paint in SCENES:
        source = _scene(layout, paint)
        template = Sim(source, nenv, 'trn')
        step_pose_export.enable(template)
        objects = step_pose_export.read(template).objects
        names = _names(source, objects)
        _resources(source, template._model, names, paint)
        initial = step_extension.read_state(template)
        extensions = (*step_extension.declarations(template._model), CHAIN, step_shadow.SHADOW)
        qpos = np.zeros((nenv, source.nq), np.float32)
        force = np.zeros_like(qpos)
        for obj, sign in [('ruby', -1), ('lime', 1)]:
            slot = source.joint(obj).qposadr[0]
            qpos[:, slot] = sign * (.5 - offset)
            force[:, slot] = sign * .25 * source.body('b_' + obj).mass[0] / source.opt.timestep**2
        shape = (nenv, source.ncam, 1, reorder.WIDTH, 2)
        initial['raster_uv'] = np.full(shape, .25, np.float32)
        frames = []
        for index, scale in enumerate((0, 1, -2, 1)):
            uv = np.full(shape, .25, np.float32)
            uv[..., 0] += .5 * (index % 2)
            uv[..., 1] += .5 * (index // 2)
            frames.append(dict(qfrc_applied=force * scale, raster_uv=uv))
        yield dict(name=name, capability=capability, nenv=nenv, source=source, extensions=extensions,
                   initial=initial, inputs=dict(qpos=qpos, qvel=np.zeros_like(qpos)), frames=frames,
                   segments=SEGMENTS, models={}, outputs=OUTPUTS, reference=partial(_reference, source, objects, paint))


def _aligned(source, pose, actual):
    lookup = np.array([*_names(source, pose.objects), ''])
    result = {key: actual[key] for key in (*CHAIN.outputs, *step_shadow.BINDING.writes)}
    for key in IDS:
        ids = result[key]
        assert ids.dtype == np.int32 and np.all((-1 <= ids) & (ids < source.ngeom)), key
        result[key] = lookup[ids]
    slots = {obj.name: obj.index for obj in pose.objects if obj.kind == 'geom'}
    for field in ('xpos', 'xmat'):
        value = getattr(pose, field)
        np.testing.assert_array_equal(value, actual['pose_render_' + field])
        result[field] = value[:, [slots[name] for name in identity.OBJECTS]]
    return result


@pytest.fixture(scope='module')
def sequence():
    histories = {}
    for case in cases(CAPABILITY, 19):
        sim, _ = gate.warm_up(case)
        sim.reset()
        sim.write(**case['inputs'])
        history = histories[case['name']] = []
        for index, frame in enumerate(case['frames']):
            sim.write(**frame)
            entry = sim.read(*gate._entry_fields(case))
            expected, rules = case['reference'](entry)
            gate.measure(sim, case['nenv'], SEGMENTS)
            pose = step_pose_export.read(sim)
            actual = sim.read(*OUTPUTS)
            gate.compare(actual, expected, rules, case['nenv'])
            np.testing.assert_array_equal(pose.frame, index + 1)
            np.testing.assert_array_equal(pose.generation, 0)
            np.testing.assert_array_equal(pose.updated, True)
            np.testing.assert_array_equal(pose.time, actual['time'])
            history.append(_aligned(case['source'], pose, actual))
    return histories


def test_reordered(sequence):
    for original, reordered in zip(sequence['original'], sequence['reordered'], strict=True):
        reorder._check(reordered, original)
        for key in IDS:
            assert {'ruby', 'lime'} <= set(original[key].flat)


def test_repaint(sequence):
    for before, after in zip(sequence['reordered'], sequence['repainted'], strict=True):
        for key in (*IDS, 'shadow_visibility', 'xpos', 'xmat'):
            np.testing.assert_array_equal(before[key], after[key])
        for field, owner in [('raster_rgb', 'raster_geomid'), ('shadow_rgb', 'shadow_geomid')]:
            changed = np.any(before[field] != after[field], axis=-1)
            np.testing.assert_array_equal(changed, before[owner] == 'ruby')


def test_occlusion_and_uv(sequence):
    for first, moved, back, last in sequence.values():
        for key in ('shadow_geomid', 'shadow_ray_geomid', 'shadow_visibility', 'shadow_rgb', 'xpos'):
            np.testing.assert_array_equal(first[key], back[key])
            np.testing.assert_array_equal(first[key], last[key])
        floor = (first['shadow_geomid'] == 'floor') & (moved['shadow_geomid'] == 'floor')
        changed = floor[..., None] & (first['shadow_visibility'] != moved['shadow_visibility'])
        assert np.all(changed.any(axis=(1, 2, 3)))
        np.testing.assert_array_equal(first['raster_geomid'], moved['raster_geomid'])
        assert np.all(first['raster_rgb'] != moved['raster_rgb'])
        np.testing.assert_array_equal(moved['shadow_geomid'], back['raster_geomid'])


@pytest.mark.parametrize('fault,field', [('light', 'shadow_visibility'), ('previous', 'shadow_ray_geomid'),
                                          ('object', 'raster_geomid'), ('texture', 'raster_rgb'),
                                          ('paint', 'shadow_rgb')])
def test_reject_wrong_frame(sequence, fault, field):
    first, current = sequence['repainted'][:2]
    if fault == 'light':
        bad = current[field][..., ::-1]
    elif fault == 'object':
        bad = np.where(current[field] == 'ruby', 'lime', np.where(current[field] == 'lime', 'ruby', current[field]))
    elif fault == 'paint':
        bad = sequence['reordered'][1][field]
    else:
        bad = first[field]
    with pytest.raises(AssertionError, match=field):
        reorder._check({**current, field: bad}, current)


def test_reject_swapped_materials():
    source = _scene(1, 'iris')
    names = reorder.ORDERS[1]
    _resources(source, Sim(source)._model, names, 'iris')
    source.geom_matid[1:] = source.geom_matid[:0:-1].copy()
    with pytest.raises(AssertionError, match='material table'):
        _resources(source, Sim(source)._model, names, 'iris')


def test_reject_wrong_publication_map():
    source = _scene(1, 'iris')
    template = Sim(source)
    step_pose_export.enable(template)
    objects = step_pose_export.read(template).objects
    assert tuple(_names(source, objects)) == reorder.ORDERS[1]
    swapped = {'ruby': 'lime', 'lime': 'ruby'}
    broken = tuple(obj._replace(name=swapped.get(obj.name, obj.name)) for obj in objects)
    with pytest.raises(AssertionError, match='object mapping'):
        _names(source, broken)


KEYS = (*test_reset_render_version_step.KEYS, ('geom', 2), ('body', 2))
STATE = ('qpos', 'qvel', 'time')
POSE = ('pose_render_xpos', 'pose_render_xmat', 'pose_render_time', 'pose_frame', 'pose_generation', 'pose_updated')
RENDER_RESET_OUTPUTS = (*STATE, *POSE, 'cam_xpos', 'cam_xmat', *test_reset_render_version_step.IMAGES, *test_reset_render_version_step.SHADOW)
RENDER_RESET_SEGMENTS = ('step_pose_publish', 'raster_surfaces', 'render_light_step', 'render_texture_step',
                         'step_shadow', 'render_shadow_step', 'shadow_lighting')


def _source():
    fovy = np.degrees(2 * np.arctan(.25))
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" timestep="{restart.DT}"><flag constraint="disable"/></option>
      <asset><texture name="grid" type="2d" builtin="flat" width="2" height="2"/>
        <material name="mat" texture="grid" rgba=".5 .5 .5 1" specular="0"/></asset>
      <worldbody>
        <geom name="floor" type="box" pos="0 -1.453125 -.125" size="3 1.5 .125" material="mat"/>
        <geom name="north" type="box" pos="0 1.546875 -.125" size="3 1.5 .125" material="mat"/>
        <light type="point" pos="0 0 4" diffuse="1 0 0" ambient="0 .125 0" specular="0 0 0"/>
        <light type="point" pos="1 0 4" diffuse="0 0 1" ambient="0 .125 0" specular="0 0 0"/>
        <body name="slider" pos="0 0 2"><joint type="slide" axis="1 0 0"/>
          <geom name="sphere" size=".21875"/></body>
        <body name="rig"><joint type="slide" axis="0 1 0"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          <camera name="front" pos="0 0 1" resolution="3 1" fovy="{fovy}"/>
          <camera name="side" pos=".25 0 1" xyaxes="0 1 0 -1 0 0" resolution="3 1" fovy="{fovy}"/>
        </body>
      </worldbody></mujoco>''')
    model.tex_data[:] = np.arange(12) * 17 + 32
    return model


def _objects(source, qpos):
    rows = []
    for position in qpos:
        row = mujoco.MjData(source)
        row.qpos[:] = position
        mujoco.mj_forward(source, row)
        rows.append(row)
    owner, _ = restart._images(source, rows)
    objects = [[getattr(row, kind)(index) for kind, index in KEYS] for row in rows]
    xpos = np.array([[obj.xpos for obj in group] for group in objects])
    xmat = np.array([[obj.xmat.reshape(3, 3) for obj in group] for group in objects])
    return owner, xpos, xmat


def _render_reset_reference(source, entry, generation=None):
    start, velocity = entry['qpos'], entry['qvel']
    end = start + restart.DT * velocity
    time = entry['time'] + restart.DT
    image = test_reset_render_version_step._image(source, start, entry['raster_uv'])
    image['raster_geomid'] = _objects(source, start)[0]
    owner, xpos, xmat = _objects(source, end)
    _, _, points, direct, _ = test_reset_render_version_step._surface(source, end)
    sphere = source.geom('sphere')
    centers = np.broadcast_to(source.body('slider').pos + sphere.pos, (len(end), 3)).copy()
    centers[:, 0] += end[:, 0]
    labels, alternate = test_reset_render_version_step.segment_labels(points[..., None, :], source.light_pos,
        centers[:, None, None, None, None, None], sphere.size[:1], np.array([sphere.id], np.int32), np.float32)
    equal(labels, alternate)
    visible = labels == -1
    rgb = .5 * (source.light_ambient.sum(axis=0) + (direct * visible) @ source.light_diffuse)
    frame = np.zeros_like(entry['pose_frame'])
    frame[:, 0] = entry['time'] / restart.DT
    epoch = np.zeros_like(frame)
    if generation is not None:
        epoch[:, 0] = generation
    expected = dict(image, qpos=end, qvel=velocity, time=time, pose_render_time=time, pose_render_xpos=xpos,
                    pose_render_xmat=xmat, pose_frame=frame, pose_generation=epoch,
                    pose_updated=np.ones(len(end), np.int32), shadow_position=points, shadow_geomid=owner,
                    shadow_visibility=visible, shadow_ray_geomid=labels, shadow_rgb=rgb)
    rules = {}
    for name, value in expected.items():
        if value.dtype.kind == 'f':
            expected[name] = value.astype(np.float32)
            rules[name] = dict(kind='float')
        else:
            rules[name] = dict(kind='exact')
    return expected, rules


def _case(seed, count=7):
    from neuron_sim.render.export import pose_export_resident
    from neuron_sim.render.lighting import render_light_resident

    source = _source()
    template = Sim(source, count, device='trn')
    poses.enable(template, KEYS)
    initial = pose_export_resident.build(template._model, keys=KEYS).initial_state(count)
    passes = step_lighting.LIGHTING.bindings
    group = tuple(binding.segment for binding in passes)
    chain = step_extension.ResidentChain((*passes, step_texture.CHAIN.bindings[-1]),
                                         groups=((group, render_light_resident.build),))
    uv = np.empty((count, 2, 1, 3, 2), np.float32)
    uv[..., 0] = [.25, .5, .75]
    uv[..., 1] = np.array([.25, .75])[None, :, None, None]
    extensions = (*step_extension.declarations(template._model), step_shadow.SHADOW, chain)
    return dict(name='sliders', capability='render_reset', source=source, nenv=count,
                inputs=test_reset_render_version_step._values(np.random.default_rng(seed).permutation(count), False),
                initial=dict(initial, raster_uv=uv), outputs=RENDER_RESET_OUTPUTS, reference=partial(_render_reset_reference, source),
                extensions=extensions, segments=RENDER_RESET_SEGMENTS, frames=({}, {}, {}, {}))


def render_reset_cases(capability, seed):
    assert capability == 'render_reset'
    yield _case(seed)


def _operations(case, seed):
    count = case['nenv']
    first = list(restart.schedule(seed, count, [6, 2, 0]))
    second = list(restart.schedule(seed, count, [5, 1, 3]))
    for tick, op in enumerate(first + second[2:]):
        ids = op.reset_ids
        values = case['inputs'] if tick == 0 else test_reset_render_version_step._values(ids, True)
        yield replace(op, reset=values)


def _trajectory(case, seed):
    sim, allocations = gate.warm_up(case)
    count = case['nenv']
    fields = (*RENDER_RESET_OUTPUTS, 'ctrl', 'raster_uv')
    samples, history = [], []
    generation = np.zeros(count, np.int32)
    for tick, op in enumerate(_operations(case, seed)):
        ids = op.reset_ids
        before = sim.read(*fields)
        if ids.size:
            sim.reset(ids, **op.reset)
        entry = sim.read(*fields)
        restart.check_reset(op, before, entry)
        if ids.size:
            for name in POSE:
                equal(entry[name][ids], case['initial'][name][ids], strict=True, err_msg=name)
            for spec in step_shadow.SHADOW.state:
                equal(entry[spec.name][ids], spec.zero, err_msg=spec.name)
            for name in test_reset_render_version_step.IMAGES:
                equal(entry[name][ids], -1 if name in ('raster_depth', 'raster_geomid') else 0, err_msg=name)
        equal(entry['raster_uv'], case['initial']['raster_uv'])
        mask = np.zeros(count, np.int32)
        if tick:
            mask[ids] = 1
        generation += mask
        sim.write(pose_reset=mask)
        expected, rules = case['reference'](entry, generation)
        sample = gate.measure(sim, count, case['segments'])
        actual = sim.read(*RENDER_RESET_OUTPUTS)
        sample.update(reset_ids=ids.tolist(), entry_sha256={name: gate.digest(value) for name, value in entry.items()},
                      checks=gate.compare(actual, expected, rules, count))
        frame = poses.read(sim)
        equal(frame.generation, generation)
        equal(frame.frame, entry['time'] / restart.DT)
        equal(frame.time, actual['time'])
        assert frame.updated.all()
        assert tuple((obj.kind, obj.model_id) for obj in frame.objects) == KEYS
        if tick:
            keep = mask == 0
            previous = history[-1][0]
            equal(previous['pose_render_time'][keep], entry['time'][keep])
            equal(previous['shadow_geomid'][keep], actual['raster_geomid'][keep])
            for name in ('xpos', 'xmat'):
                test_reset_render_version_step._check(name, actual['cam_' + name][keep], previous['pose_render_' + name][keep][:, [3, 0]])
        samples.append(sample)
        history.append((actual, expected, rules))
    return dict(warmup_allocations=allocations, frames=samples), history


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    case = _case(0)
    levels, histories = {}, {}
    folder = tmp_path_factory.mktemp('render_reset')
    for level in ('3', '4'):
        levels[level], histories[level] = _trajectory(case, 0)
    record = dict(capability=case['capability'], device='trn', nenv=case['nenv'], seed=0,
                  required_segments=case['segments'], levels=levels)
    (folder / 'render_reset_capability.json').write_text(json.dumps(record, allow_nan=False, indent=2))
    return histories


@pytest.mark.parametrize('level', ['3', '4'])
def test_indexed_motion(runs, level):
    frames = [item[0] for item in runs[level]]
    for tick in (2, 4):
        selected = frames[tick]['pose_frame'][:, 0] == 0
        assert selected.any() and not selected.all()
        equal(frames[tick + 1]['time'][selected], 2 * restart.DT)
        assert np.any(frames[tick - 1]['shadow_visibility'][selected] != frames[tick]['shadow_visibility'][selected])
        assert np.any(frames[tick - 1]['shadow_geomid'][selected] != frames[tick]['shadow_geomid'][selected])


@pytest.mark.parametrize('field', ['pose_render_xpos', 'shadow_geomid', 'shadow_visibility', 'shadow_rgb',
                                   'raster_geomid', 'raster_rgb', 'cam_xmat'])
def test_reject_wrong_epoch_or_camera(runs, field):
    for history in runs.values():
        actual, expected, rules = history[4]
        corrupt = actual[field].copy()
        if field in ('raster_rgb', 'cam_xmat'):
            corrupt[1] = corrupt[1, ::-1].copy()
        else:
            corrupt[1] = history[3][0][field][1]
        assert not np.array_equal(corrupt, actual[field])
        with pytest.raises(ValueError, match=field):
            gate.compare(dict(actual, **{field: corrupt}), expected, rules, len(corrupt))


@pytest.mark.parametrize('row', [1, 4])
def test_reject_stale_textured_rgb(runs, row):
    for history in runs.values():
        actual, expected, rules = history[4]
        rgb = actual['raster_rgb'].copy()
        rgb[row] = history[3][0]['raster_rgb'][row]
        with pytest.raises(ValueError, match='raster_rgb'):
            gate.compare(dict(actual, raster_rgb=rgb), expected, rules, len(rgb))
