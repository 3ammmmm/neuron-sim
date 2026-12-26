"""Recover named surfaces across model rebuilds and fixed-layout publications."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.render.texture.render_texture_step.static import texture_resources
from neuron_sim.render.export.render_pose_export.reference import RenderPosePublisher
from tests.render.lighting import test_render_composite_reference as composite
from tests.support.cases.render_composite_reference import _box

PAINT = {
    'floor': ('.67 .71 .83', (151, 174, 221)),
    'ruby': ('.94 .48 .35', (237, 71, 53)),
    'lime': ('.42 .85 .37', (83, 219, 91)),
    'iris': ('.56 .39 .92', (104, 65, 243)),
}
CAMERAS = ('front', 'roll')
LIGHTS = ('warm', 'cool')
ORDERS = [('floor', 'ruby', 'lime'), ('floor', 'lime', 'ruby')] + [('floor', 'iris', 'ruby')] * 4


def _scene(order, hidden, reverse, tilt):
    def join(parts):
        return ''.join(parts[::-1] if reverse else parts)

    textures = join([f'<texture name="t_{name}" type="2d" builtin="flat" width="2" height="2"/>'
                     for name in PAINT])
    materials = join([f'<material name="m_{name}" texture="t_{name}" rgba="{rgb} 1" specular="0"/>'
                      for name, (rgb, _) in reversed(PAINT.items())])
    cameras = join(['<camera name="front" pos=".07 -.09 2.7"/>',
                    '<camera name="roll" pos="-.28 .18 2.5" euler="0 0 23"/>'])
    lights = join(['<light name="warm" dir="-.95 .24 -1" diffuse=".87 .32 .16"/>',
                   '<light name="cool" dir=".75 -.32 -1" diffuse=".13 .48 .91"/>'])
    bodies = []
    for name in order:
        if name == 'floor':
            pos, size, angle = '0 0 -.08', '2.3 1.62 .08', 0
        else:
            pos = '-.61 .12 .72' if name == 'ruby' else '.64 -.14 .72'
            size, angle = '.38 .33 .19', tilt if name == 'ruby' else -tilt
        surface = 'rgba="0 0 0 0"' if name == hidden else f'material="m_{name}"'
        bodies.append(f'''<body name="b_{name}" pos="{pos}"><joint name="{name}" type="slide" axis="1 0 0"/>
          <geom name="{name}" type="box" size="{size}" axisangle="1 2 3 {angle}" {surface}/></body>''')
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><default><camera resolution="13 9" fovy="74"/>
        <light type="directional" castshadow="true" ambient=".03 .04 .05"/></default>
        <asset>{textures}{materials}</asset><worldbody>{cameras}{lights}{join(bodies)}</worldbody></mujoco>''')
    for name, (_, color) in PAINT.items():
        start = source.tex_adr[source.texture('t_' + name).id]
        source.tex_data[start:start + 12] = np.tile(color, 4)
    return source


def _reference(source, state, camera, active):
    width, height = source.cam_resolution[camera]
    row, col = np.indices((height, width))
    scale = 2 * np.tan(np.deg2rad(source.cam_fovy[camera]) / 2) / height
    local = np.stack(((col + .5 - width / 2) * scale, (height / 2 - row - .5) * scale, -np.ones_like(row)), -1)
    eye = state.cam_xpos[camera]
    rays = local @ state.cam_xmat[camera].reshape(3, 3).T
    boxes = {name: (state.geom(name).xpos, state.geom(name).xmat.reshape(3, 3), source.geom(name).size)
             for name in active}
    depth = np.full(row.shape, np.inf)
    owner = np.full(row.shape, '', dtype='U5')
    normal = np.zeros_like(rays)
    near = np.zeros(row.shape, bool)
    for name, box in boxes.items():
        distance, face, edge = _box(eye, rays, *box)
        hit = distance < depth
        depth[hit], owner[hit], normal[hit] = distance[hit], name, face[hit]
        near |= edge
    valid = owner != ''
    depth[~valid] = -1
    points = eye + depth[..., None] * rays
    texture = np.zeros_like(rays)
    albedo = np.zeros_like(rays)
    for name in active:
        mask = owner == name
        texture[mask] = np.array(PAINT[name][1]) / 255
        albedo[mask] = texture[mask] * source.material('m_' + name).rgba[:3]
    blockers, direct = [], []
    for lamp in LIGHTS:
        index = source.light(lamp).id
        toward = np.broadcast_to(-state.light_xdir[index], rays.shape)
        nearest = np.full(row.shape, np.inf)
        blocker = np.full_like(owner, '')
        for name, box in boxes.items():
            distance, _, edge = _box(points, toward, *box)
            other = valid & (owner != name)
            near |= other & edge
            hit = other & (distance < nearest)
            nearest[hit], blocker[hit] = distance[hit], name
        cosine = np.maximum(0, (normal * toward).sum(-1))
        direct.append(albedo * source.light_diffuse[index] * (cosine * (blocker == ''))[..., None])
        blockers.append(blocker)
    blocker = np.stack(blockers, -1)
    ambient = albedo * source.light_ambient.astype(float).sum(0)
    return dict(owner=owner, blocker=blocker, texture=texture, sampled=valid, valid=valid,
                visibility=valid[..., None] & (blocker == ''), raster_depth=depth, raster_normal=normal,
                direct=np.stack(direct, -2), raster_rgb=ambient + sum(direct), near=near)


def _check(actual, expected, dtype):
    worst = 0.
    for field, target in expected.items():
        value = actual[field]
        assert value.shape == target.shape
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value, target, err_msg=field)
            continue
        assert value.dtype == dtype and np.isfinite(value).all()
        if field == 'raster_depth':
            testing.assert_fields(actual, {field: target}, 'raster', dtype=dtype)
            np.testing.assert_array_equal(value[target == -1], -1)
            continue
        np.testing.assert_array_equal(value[target == 0], 0, err_msg=field)
        bound = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-9
        ratio = np.max(abs(value.astype(float) - target) / (1 + abs(target))) / bound
        assert ratio <= 1, (field, ratio)
        worst = max(worst, ratio)


def _frame(source, model, previous, publisher, step, hidden, dtype):
    count = previous.nenv
    joints = np.zeros_like(previous.qpos)
    phase = np.arange(count) * .0009
    for name in ORDERS[step]:
        if name != 'floor':
            sign = 1 if name == 'ruby' else -1
            joints[:, source.joint(name).qposadr[0]] = sign * (phase + (.39 if step == 5 else 0))
    time = np.full(count, step / 16, dtype=dtype)
    frame, images = composite._compose(model, previous.replace(qpos=joints, time=time))
    tags = np.full(count, step)
    poses = publisher.publish(frame, tags, np.zeros_like(tags))
    np.testing.assert_array_equal(poses.updated, True)
    np.testing.assert_array_equal(poses.time, time)
    np.testing.assert_array_equal(poses.frame, tags)
    np.testing.assert_array_equal(poses.generation, 0)
    names = [source.geom(index).name for index in range(source.ngeom)]
    active = set(ORDERS[step]) - {hidden}
    used = sorted(source.texture('t_' + name).id for name in active)
    resources = texture_resources(model)
    for index, name in enumerate(names):
        mid = source.material('m_' + name).id if name in active else -1
        assert model.geom_matid[index] == mid
        compact = used.index(source.texture('t_' + name).id) if name in active else -1
        assert resources.geom_texture[index] == compact
    cameras = [source.camera(name).id for name in CAMERAS]
    lights = [source.light(name).id for name in LIGHTS]
    lookup = np.array([*names, ''])
    actual = {key: value[:, cameras] for key, value in images.items()}
    for field in ('raster_geomid', 'ray_geomid'):
        assert np.all((actual[field] >= -1) & (actual[field] < source.ngeom))
    actual['owner'] = lookup[actual['raster_geomid']]
    actual['blocker'] = lookup[actual['ray_geomid'][..., lights]]
    actual['visibility'] = actual['visibility'][..., lights]
    actual['direct'] = actual['direct'][..., lights, :]
    state = mujoco.MjData(source)
    expected = []
    positions, rotations = [], []
    for row in joints:
        state.qpos[:] = row
        mujoco.mj_forward(source, state)
        expected.append([_reference(source, state, camera, active) for camera in cameras])
        positions.append(np.concatenate((state.xpos, state.geom_xpos, state.cam_xpos)))
        rotations.append(np.concatenate((state.xmat, state.geom_xmat, state.cam_xmat)).reshape(-1, 3, 3))
    target = {key: np.array([[view[key] for view in pair] for pair in expected]) for key in expected[0][0]}
    near = target.pop('near')
    assert near.sum() * 100 <= near.size
    table = []
    for kind, size in [('body', source.nbody), ('geom', source.ngeom), ('cam', source.ncam)]:
        for index in range(size):
            obj = getattr(source, 'camera' if kind == 'cam' else kind)(index)
            body = index if kind == 'body' else obj.bodyid[0]
            table.append((len(table), kind, index, obj.name, body, kind != 'geom' or obj.name in active))
    assert poses.objects == tuple(reversed(table))
    target.update(xpos=np.array(positions)[:, ::-1], xmat=np.array(rotations)[:, ::-1])
    actual.update(xpos=poses.xpos, xmat=poses.xmat)
    _check(actual, target, dtype)
    assert set(np.unique(actual['owner'])) == active | {''}
    assert active - {'floor'} <= set(np.unique(actual['blocker']))
    named = {key: actual[key] for key in target if key not in ('xpos', 'xmat')}
    for slot, obj in enumerate(poses.objects):
        named[obj.kind, obj.name, 'xpos'] = poses.xpos[:, slot]
        named[obj.kind, obj.name, 'xmat'] = poses.xmat[:, slot]
    return frame, named


def _sequence(count, dtype, tilt, reverse):
    cache = {}
    previous = None
    for step, order in enumerate(ORDERS):
        hidden = 'ruby' if step == 3 else None
        if (order, hidden) not in cache:
            source = _scene(order, hidden, reverse, tilt)
            model = loader.put_model(source).cast(dtype)
            if previous is None:
                previous = loader.make_data(model, count, dtype=dtype)
            keys = [(kind, index) for kind, size in [('body', model.nbody), ('geom', model.ngeom), ('cam', model.ncam)]
                    for index in range(size)]
            cache[order, hidden] = source, model, RenderPosePublisher(model, previous, keys[::-1])
        source, model, publisher = cache[order, hidden]
        previous, named = _frame(source, model, previous, publisher, step, hidden, dtype)
        yield named


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('tilt', [17, -29])
def test_remap_sequence(dtype, count, tilt):
    frames = []
    for normal, reverse in zip(_sequence(count, dtype, tilt, False), _sequence(count, dtype, tilt, True), strict=True):
        assert normal.keys() == reverse.keys()
        _check(normal, reverse, dtype)
        frames.append(normal)
    initial, swapped, replaced, hidden, restored, moved = frames
    for key in initial:
        np.testing.assert_array_equal(initial[key], swapped[key])
    for key in replaced:
        np.testing.assert_array_equal(replaced[key], restored[key])
    for key in ('owner', 'blocker'):
        np.testing.assert_array_equal(np.where(swapped[key] == 'lime', 'iris', swapped[key]), replaced[key])
        assert not np.array_equal(restored[key], moved[key])
        assert 'ruby' not in hidden[key]
    np.testing.assert_array_equal(swapped['raster_depth'], replaced['raster_depth'])
    for key in ('texture', 'direct', 'raster_rgb'):
        assert not np.array_equal(swapped[key], replaced[key])
    assert not np.array_equal(restored['geom', 'ruby', 'xpos'], moved['geom', 'ruby', 'xpos'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['texture', 'blocker'])
def test_reject_old_slot(dtype, field, monkeypatch):
    sequence = _sequence(1, dtype, 17, False)
    captured = []
    if field == 'texture':
        def stale_texture(model):
            resources = texture_resources(model)
            captured.append(resources.geom_texture)
            return resources._replace(geom_texture=captured[0])

        monkeypatch.setattr(composite, 'texture_resources', stale_texture)
    else:
        run = composite.render_shadow_step.run

        def stale_shadow(model, data):
            shadow = run(model, data)
            captured.append(shadow.ray_geomid.copy())
            return shadow._replace(ray_geomid=captured[0])

        monkeypatch.setattr(composite.render_shadow_step, 'run', stale_shadow)
    next(sequence)
    with pytest.raises(AssertionError, match=field):
        next(sequence)
