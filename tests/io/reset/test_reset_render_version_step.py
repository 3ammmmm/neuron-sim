"""Compare entry images and endpoint publications across a partial reset."""

from collections import Counter
from contextlib import nullcontext
from inspect import signature
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.io.reset import step_index_reset
from neuron_sim.render.lighting import step_lighting, step_shadow
from neuron_sim.render.texture import step_texture
from neuron_sim.render.export import step_pose_export as poses
from neuron_sim.runtime.render_chain import IMAGES, RenderChain
from neuron_sim.sim import Sim
from tests.render.export.test_pose_projection import compiled as compile_image
from tests.support.cases.shadow_step_reference import segment_labels
from tests.render.lighting.test_render_shadow_step import compiled as compiled

LEAVES = {'kinematics', 'com_pos', 'camlight', 'render_pose_export', 'raster', 'render_shadow_step', 'shadow_lighting'}
PASSES = {'render_light_step', 'render_texture_step'}
KEYS = (('cam', 1), ('geom', 1), ('body', 1), ('cam', 0), ('geom', 0))
SHADOW = step_shadow.SHADOW.binding.writes
BOUND = 16 * float(np.finfo(np.float32).eps)


@pytest.fixture(scope='module')
def source():
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" timestep=".125"><flag contact="disable"/></option>
      <asset><texture name="grid" type="2d" builtin="flat" width="2" height="2"/>
        <material name="mat" texture="grid" rgba=".5 .5 .5 1" specular="0"/></asset>
      <worldbody>
        <geom name="floor" type="box" pos="0 0 -.125" size="3 3 .125" material="mat"/>
        <light type="point" pos="0 0 4" diffuse="1 0 0" ambient="0 .125 0" specular="0 0 0"/>
        <light type="point" pos="1 0 4" diffuse="0 0 1" ambient="0 .125 0" specular="0 0 0"/>
        <body name="slider" pos="0 0 2"><joint type="slide" axis="1 0 0"/>
          <geom name="sphere" size=".21875"/></body>
        <body name="rig"><joint type="slide" axis="0 1 0"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          <camera name="front" pos="0 0 1" resolution="3 1" fovy="{np.degrees(2*np.arctan(.25))}"/>
          <camera name="side" pos=".25 0 1" xyaxes="0 1 0 -1 0 0" resolution="3 1"
                  fovy="{np.degrees(2*np.arctan(.25))}"/></body>
      </worldbody></mujoco>''')
    model.tex_data[:] = np.arange(12) * 17 + 32
    return model


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=(pytest.mark.simulator, pytest.mark.compiled))])
def backend(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    simulate = _conv.Kernel.simulate_batch
    execute = simulate if request.param == 'nki' else request.getfixturevalue('compiled')
    calls = Counter()
    images = {}

    def launch(stage, *args):
        if stage.segment in LEAVES | PASSES | {'indexed_reset_step'}:
            calls[stage.segment] += 1
            if request.param == 'trn2' and stage.segment in PASSES:
                if stage.function not in images:
                    folder = tmp_path_factory.mktemp(stage.segment)
                    reads = tuple(signature(stage.function.func).parameters)
                    first, images[stage.function] = compile_image(stage, reads, args, folder)
                    log = (folder / 'log-neuron-cc.txt').read_text()
                    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
                    assert 0 < stage.sbuf_peak <= _conv.CAPACITY
                    return first
                return images[stage.function](*args)
            return execute(stage, *args)
        return simulate(stage, *args)

    with patch.object(_conv.Kernel, 'simulate_batch', launch):
        yield calls, _testing.simulator_only if request.param == 'nki' else nullcontext


@pytest.fixture(scope='module')
def models(source):
    template = Sim(source)
    poses.enable(template, KEYS)
    chain = RenderChain((*step_lighting.LIGHTING.bindings, step_texture.CHAIN.bindings[-1]))
    return {indexed: step_extension.with_extensions(template._model, step_shadow.SHADOW,
                                                    *(() if indexed else (chain,))) for indexed in (False, True)}


def _values(ids, reset):
    offset = ids / 1024
    position = np.stack((.75 + offset if reset else -.25 + offset, offset - .125 * reset), axis=1)
    velocity = np.broadcast_to(((-1 if reset else 1), .25), position.shape)
    return dict(qpos=position.astype(np.float32), qvel=velocity.astype(np.float32))


def _check(name, actual, expected):
    assert actual.shape == expected.shape, name
    if expected.dtype.kind != 'f':
        equal(actual, expected, strict=True, err_msg=name)
        return 0.
    assert actual.dtype == np.float32, name
    reference = expected.astype(np.float64)
    ratio = np.max(np.abs(actual - reference) / (BOUND * (1 + np.abs(reference))))
    assert ratio <= 1, (name, ratio)
    return float(ratio)


def _step(sim, calls, guard, indexed):
    replay = launcher.run_plan(sim._model, sim._data, device='reference')
    calls.clear()
    with guard():
        sim.step()
    records = launcher.last_run()['steps']
    assert [item['segment'] for item in records[-2:]] == ['step_pose_export', 'step_shadow']
    assert all(item['execution'] == 'simulator' for item in records[-2:])
    assert LEAVES | (set() if indexed else PASSES) <= calls.keys()
    assert calls['render_pose_export'] == (sim._data.nenv + 127) // 128
    frame = poses.read(sim)
    state = step_extension.read_state(sim)
    image = {name: state[name] for name in SHADOW}
    if not indexed:
        image.update(sim.read(*IMAGES, 'cam_xpos', 'cam_xmat'))
    maximum = max(_check(name, value, getattr(replay, name)) for name, value in image.items())
    for name in ('time', 'xpos', 'xmat'):
        maximum = max(maximum, _check(name, getattr(frame, name), getattr(replay, 'pose_render_' + name)))
    return frame, image


@pytest.fixture(scope='module', params=[(1, [0], False), (7, [5, 1], False), (129, [128, 0, 127], False),
                                       (129, [128, 0, 127, 128], True)], ids=['single', 'partial', 'tail', 'indexed'])
def sequence(request, source, models, backend):
    count, selection, indexed = request.param
    calls, guard = backend
    ids = np.asarray(selection)
    env = np.arange(count)
    selected = np.isin(env, ids)
    sim = Sim(source, count, 'sim')
    start = _values(env, False)
    sim.reset(**start)
    sim._model = models[indexed]
    uv = np.empty((count, 2, 1, 3, 2), np.float32)
    uv[..., 0] = [.25, .5, .75]
    uv[..., 1] = np.array([.25, .75])[None, :, None, None]
    sim._data = step_extension.bind_batch(sim._model, sim._data, **({} if indexed else {'raster_uv': uv}))
    with guard():
        sim._data = launcher.run_segment(sim._model, sim._data, 'step_pose_export', device='sim')
    before, old = _step(sim, calls, guard, indexed)
    change = _values(ids, True)
    with guard():
        if indexed:
            change['qpos'][0] *= -1
            receipt = step_index_reset.reset(sim, ids, **change)
            order = np.full(count, -1, np.int64)
            order[ids] = np.arange(len(ids))
            equal(receipt.selected, selected, strict=True)
            equal(receipt.request_index, order, strict=True)
            assert calls['indexed_reset_step'] == 2
        else:
            poses.reset(sim, ids, **change)
    reset = poses.read(sim)
    held = step_extension.read_state(sim)
    moved = start['qpos'] + source.opt.timestep * start['qvel']
    entry = moved.copy()
    velocity = start['qvel'].copy()
    entry[ids], velocity[ids] = change['qpos'], change['qvel']
    equal(sim.read('qpos')['qpos'], entry)
    equal(sim.read('qvel')['qvel'], velocity)
    first, image = _step(sim, calls, guard, indexed)
    return SimpleNamespace(before=before, old=old, reset=reset, held=held, first=first, image=image, indexed=indexed,
                           selected=selected, entry=entry, end=entry + source.opt.timestep * velocity, uv=uv,
                           start=start['qpos'], moved=moved)


def _poses(source, frame, qpos, rows):
    data = mujoco.MjData(source)
    positions, rotations = [], []
    for row in qpos[rows]:
        data.qpos[:] = row
        mujoco.mj_forward(source, data)
        objects = [getattr(data, kind)(index) for kind, index in KEYS]
        positions.append([obj.xpos.copy() for obj in objects])
        rotations.append([obj.xmat.copy().reshape(3, 3) for obj in objects])
    offsets = {'body': 0, 'geom': source.nbody, 'cam': source.nbody + source.ngeom}
    for obj, (kind, index) in zip(frame.objects, KEYS, strict=True):
        model_object = getattr(source, kind)(index)
        body = index if kind == 'body' else int(model_object.bodyid[0])
        assert obj == (offsets[kind] + index, kind, index, model_object.name, body, True)
    return max(_check('published position', frame.xpos[rows], np.array(positions)),
               _check('published rotation', frame.xmat[rows], np.array(rotations)))


def _view(qpos):
    camera = np.zeros((len(qpos), 2, 3))
    camera[:, 1, 0] = .25
    camera[..., 1] = qpos[:, 1, None]
    camera[..., 2] = 1
    rotation = np.array([np.eye(3), [[0, -1, 0], [1, 0, 0], [0, 0, 1]]])
    rays = np.array([[-.5, 0, -1], [0, 0, -1], [.5, 0, -1]])
    points = camera[:, :, None, None] + np.einsum('cij,pj->cpi', rotation, rays)[:, None]
    return camera, np.broadcast_to(rotation, (len(qpos), 2, 3, 3)), points


def _surface(source, qpos):
    camera, rotation, points = _view(qpos)
    lights = source.light_pos
    delta = lights - points[..., None, :]
    direct = delta[..., 2] / np.linalg.norm(delta, axis=-1)
    shape = points.shape[:-1]
    owner = np.full(shape, source.geom('floor').id, np.int32)
    return camera, rotation, points, direct, owner


def _image(source, qpos, uv):
    camera, rotation, points, direct, owner = _surface(source, qpos)
    lit = .5 * (source.light_ambient.sum(axis=0) + direct @ source.light_diffuse)
    grid = source.tex_data.reshape(2, 2, 3) / 255.
    left, right = grid[:, 0], grid[:, 1]
    weight = 2 * uv[..., :1] - .5
    texture = left[:, None, None] + weight * (right - left)[:, None, None]
    return dict(cam_xpos=camera, cam_xmat=rotation, raster_geomid=owner, raster_depth=np.ones(owner.shape),
                raster_normal=np.broadcast_to([0., 0., 1.], points.shape), raster_rgb=lit * texture)


def _shadow(source, image, qpos):
    _, _, points, direct, owner = _surface(source, qpos)
    sphere = source.geom('sphere')
    centers = np.broadcast_to(source.body('slider').pos + sphere.pos, (len(qpos), 3)).copy()
    centers[:, 0] += qpos[:, 0]
    labels, alternate = segment_labels(points[..., None, :], source.light_pos, centers[:, None, None, None, None, None],
                                       sphere.size[:1], np.array([sphere.id], np.int32), np.float32)
    equal(labels, alternate, err_msg='unexpected boundary')
    visibility = labels == -1
    assert visibility.any() and not visibility.all()
    rgb = .5 * (source.light_ambient.sum(axis=0) + (direct * visibility) @ source.light_diffuse)
    expected = dict(shadow_position=points, shadow_geomid=owner, shadow_visibility=visibility,
                    shadow_ray_geomid=labels, shadow_rgb=rgb)
    return max(_check(name, image[name], value) for name, value in expected.items())


def test_versions(source, sequence):
    case = sequence
    selected = case.selected
    zero = np.zeros(len(selected), np.int64)
    all_rows = np.ones_like(selected)
    generation = zero if case.indexed else selected.astype(np.int64)
    reset_frame = np.where(selected, -int(case.indexed), 1)
    for frame, number, epoch, updated, ticks in (
        (case.before, zero + 1, zero, all_rows, zero + 1),
        (case.reset, reset_frame, generation, ~selected if case.indexed else selected, ~selected),
        (case.first, reset_frame + 1, generation, all_rows, 2 - selected.astype(int)),
    ):
        equal(frame.generation, epoch, strict=True)
        equal(frame.frame, number, strict=True)
        equal(frame.updated, updated, strict=True)
        equal(frame.time, (ticks * source.opt.timestep).astype(np.float32), strict=True)
    maximum = _poses(source, case.before, case.moved, slice(None))
    rows = ~selected if case.indexed else slice(None)
    max(maximum, _poses(source, case.reset, case.entry, rows),
        _poses(source, case.first, case.end, slice(None)))


def test_reset_history(sequence):
    for name in ('xpos', 'xmat', 'time'):
        previous = getattr(sequence.before, name)
        current = getattr(sequence.reset, name)
        equal(current[~sequence.selected], previous[~sequence.selected], strict=True, err_msg=name)
        if sequence.indexed:
            equal(current[sequence.selected], np.zeros_like(previous[sequence.selected]), strict=True, err_msg=name)
    for spec in step_shadow.SHADOW.state:
        expected = sequence.old[spec.name].copy()
        if sequence.indexed:
            expected[sequence.selected] = spec.zero
        equal(sequence.held[spec.name], expected, strict=True, err_msg=spec.name)


def test_views_and_shadows(source, sequence):
    case = sequence
    maximum = max(_shadow(source, case.old, case.moved), _shadow(source, case.image, case.end))
    changed = case.old['shadow_visibility'] != case.image['shadow_visibility']
    assert changed[case.selected].any(axis=(2, 3, 4)).all()
    if not case.indexed:
        for image, position in ((case.old, case.start), (case.image, case.entry)):
            expected = _image(source, position, case.uv)
            maximum = max(maximum, *(_check(name, image[name], value) for name, value in expected.items()))


def test_stale_publication(source, sequence):
    case = sequence
    _poses(source, case.first, case.end, slice(None))
    stale = case.first.xpos.copy()
    stale[case.selected] = case.before.xpos[case.selected]
    with pytest.raises(AssertionError, match='published position'):
        _poses(source, case.first._replace(xpos=stale), case.end, slice(None))


def test_wrong_image(source, sequence):
    case = sequence
    _shadow(source, case.image, case.end)
    rgb = case.image['shadow_rgb'].copy()
    if case.selected.all():
        rgb[:, 1] = case.old['shadow_rgb'][:, 1]
    else:
        neighbor = np.flatnonzero(~case.selected & np.roll(case.selected, -1))[0]
        rgb[neighbor, 1] = 0
    with pytest.raises(AssertionError, match='shadow_rgb'):
        _shadow(source, dict(case.image, shadow_rgb=rgb), case.end)
