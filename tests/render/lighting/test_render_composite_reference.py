"""Compose the current NumPy reference passes without feeding them intermediates of the independent case."""

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.render.lighting.render_light_step.static import LIGHT_FIELDS, materials
from neuron_sim.render.texture.render_texture_step.static import texture_resources
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.render.core.material_lighting import reference as material_lighting
from neuron_sim.render.lighting.render_shadow_step import reference as render_shadow_step
from neuron_sim.render.texture.texture_mip_sample.reference import sample_texture_mip
from tests.support.cases.render_composite_reference import reference, scene, trajectory


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _compose(model, data):
    shadow = render_shadow_step.run(model, kinematics.run(model, data))
    frame = shadow.data
    owner = frame.raster_geomid
    batch = np.arange(frame.nenv)[:, None, None, None]
    offset = shadow.position - frame.geom_xpos[batch, owner]
    local = np.einsum('...i,...ij->...j', offset, frame.geom_xmat[batch, owner])
    resources = texture_resources(model)
    texid = np.where(shadow.valid, resources.geom_texture[owner], -1)
    uv = local[..., :2] / (2 * model.geom_size[owner, :2])
    uv[..., 1] *= -1
    uv = np.where((texid >= 0)[..., None], uv + .5, 0)
    texture, sampled = sample_texture_mip(resources.layout, resources.textures, texid, uv,
                                          np.zeros_like(frame.raster_depth), shadow.valid)
    base, specular, shininess = materials(model)
    view = frame.cam_xpos[:, :, None, None] - shadow.position
    lights = {name: getattr(model, name) for name in LIGHT_FIELDS}
    irradiance = model.light_ambient[model.light_active].sum(axis=0)

    def shade(active, ambient):
        lights['light_active'] = active
        rgb, valid = material_lighting.material_lighting(
            shadow.position, frame.raster_normal, view, shadow.valid, base[owner], specular[owner],
            shininess[owner], texture, sampled, shadow.visibility, ambient=ambient,
            light_xpos=frame.light_xpos, light_xdir=frame.light_xdir, **lights)
        np.testing.assert_array_equal(valid, shadow.valid)
        return rgb

    direct = np.stack([shade(model.light_active & (shadow.light_id == index), np.zeros_like(irradiance))
                       for index in range(model.nlight)], axis=-2)
    ambient = shade(np.zeros_like(model.light_active), irradiance)
    frame = frame.replace(raster_rgb=shade(model.light_active, irradiance))
    images = {key: getattr(frame, key) for key in ('raster_geomid', 'raster_depth', 'raster_normal', 'raster_rgb')}
    images.update(position=shadow.position, valid=shadow.valid, uv=uv, texture=texture, sampled=sampled,
                  visibility=shadow.visibility, ray_geomid=shadow.ray_geomid, direct=direct, ambient=ambient)
    return frame, images


def _check(images, expected, dtype):
    near = expected['near']
    assert near.sum() * 100 <= near.size
    if dtype == np.float64:
        near = np.zeros_like(near)
    alternate = near & (images['raster_geomid'] != expected['raster_geomid'])
    ratios = {}
    for name, actual in images.items():
        target = expected[name]
        assert actual.shape == target.shape
        if target.dtype.kind != 'f':
            target = target.copy()
            target[alternate] = expected['open_' + name][alternate]
            np.testing.assert_array_equal(actual, target, strict=True, err_msg=name)
            continue
        assert actual.dtype == dtype and np.isfinite(actual).all()
        actual, target = actual[~near], target[~near]
        if name == 'raster_depth':
            np.testing.assert_array_equal(actual[~expected['valid'][~near]], -1)
        elif name == 'position':
            np.testing.assert_array_equal(actual[~expected['valid'][~near]], 0)
        else:
            np.testing.assert_array_equal(actual[target == 0], 0, err_msg=name)
        bound = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-9
        ratio = abs(actual.astype(float) - target) / ((1 + abs(target)) * bound)
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1, (name, ratios[name], np.unravel_index(ratio.argmax(), ratio.shape))


def _run(source, joints, dtype, previous=None):
    model = loader.put_model(source).cast(dtype)
    if previous is None:
        previous = loader.make_data(model, len(joints), dtype=dtype)
    inputs = previous.replace(qpos=np.asarray(joints, dtype=dtype))
    frame, images = _compose(model, inputs)
    _check(images, reference(source, inputs.qpos), dtype)
    return frame, images


@pytest.mark.parametrize('change,joints,texture', [
    ('lamp', [0, 0, 1.73, 0], 0),
    ('blocker', [0, .94, 0, 0], 0),
    ('texture', [0, 0, 0, 0], 1),
    ('camera', [0, 0, 0, -.68], 0),
    ('receiver', [.38, 0, 0, 0], 0),
    ('combined', [-.32, .83, 1.41, .59], 1),
])
def test_frame_change(dtype, change, joints, texture):
    previous, before = _run(scene(), np.zeros((1, 4)), dtype)
    _, after = _run(scene(texture), [joints], dtype, previous)
    assert np.any(before['raster_rgb'] != after['raster_rgb'])
    if change in ('lamp', 'texture'):
        for key in ('raster_geomid', 'position', 'uv'):
            np.testing.assert_array_equal(after[key], before[key])
    if change == 'lamp':
        np.testing.assert_array_equal(after['direct'][..., 0, :], before['direct'][..., 0, :])
        assert np.any(after['visibility'][..., 1] != before['visibility'][..., 1])
    if change == 'texture':
        np.testing.assert_array_equal(after['visibility'], before['visibility'])
        plain = ~before['sampled']
        np.testing.assert_array_equal(after['raster_rgb'][plain], before['raster_rgb'][plain])
        assert np.any(after['texture'] != before['texture'])
    if change == 'camera':
        for key in before:
            np.testing.assert_array_equal(after[key][:, 0], before[key][:, 0])
    if change in ('blocker', 'combined'):
        assert np.any((before['raster_geomid'] == 1) & after['sampled'])
        common = before['sampled'] & after['sampled']
        assert np.any(before['visibility'][common] != after['visibility'][common], axis=0).all()
    if change == 'receiver':
        common = before['sampled'] & after['sampled']
        assert np.any(before['uv'][common] != after['uv'][common])


def test_image_edges_and_light_order(dtype):
    _, images = _run(scene(), [[0, 0, 0, 0], [0, .94, 0, 0]], dtype)
    valid = images['valid']
    border = np.ones_like(valid)
    border[..., 1:-1, 1:-1] = False
    assert (valid & border).any() and (~valid & border).any()
    assert (valid[..., :-1] != valid[..., 1:]).any()
    coords = images['uv'][images['sampled']]
    assert (coords < (.125, 1 / 6)).any(axis=0).all()
    assert (coords > (.875, 5 / 6)).any(axis=0).all()
    for slot in range(2):
        single = images['sampled'] & images['visibility'][..., slot] & ~images['visibility'][..., 1 - slot]
        assert single.any()
        assert (images['direct'][single, slot, :] > 0).all()
        np.testing.assert_array_equal(images['direct'][single, 1 - slot, :], 0)


def test_continuous_frames(dtype):
    previous = None
    for texture, joints in trajectory():
        previous, _ = _run(scene(texture), joints, dtype, previous)


@pytest.mark.parametrize('fault', ['double_material', 'wrong_light', 'previous_pose'])
def test_reject_incorrect_composite(dtype, fault, monkeypatch):
    source = scene()
    model = loader.put_model(source).cast(dtype)
    previous, _ = _run(source, np.zeros((1, 4)), dtype)
    joints = np.array([[.23, .83, 1.41, .59]], dtype=dtype)
    inputs = previous.replace(qpos=joints)
    if fault == 'previous_pose':
        current = kinematics.run

        def stale_geometry(model, data):
            return current(model, data).replace(geom_xpos=previous.geom_xpos, geom_xmat=previous.geom_xmat)

        monkeypatch.setattr(kinematics, 'run', stale_geometry)
    else:
        original = material_lighting.material_lighting

        def broken_lighting(*args, **kwargs):
            position, normal, view, valid, base, specular, shininess, texture, sampled, visibility = args
            if fault == 'double_material':
                base = base * base
            else:
                visibility = visibility[..., ::-1]
            return original(position, normal, view, valid, base, specular, shininess, texture,
                            sampled, visibility, **kwargs)

        monkeypatch.setattr(material_lighting, 'material_lighting', broken_lighting)
    _, images = _compose(model, inputs)
    with pytest.raises(AssertionError, match='raster_rgb'):
        _check({'raster_rgb': images['raster_rgb'], 'raster_geomid': images['raster_geomid']},
               reference(source, joints), dtype)
