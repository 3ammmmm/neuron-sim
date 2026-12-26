from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.sphere_ellipsoid_epa import sphere_ellipsoid_epa
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.narrowphase.test_sphere_ellipsoid_epa import assert_epa_batch, match_deep

AXES = (.4, .23, .15)
OFFSET = (.2, -.1, .3)
GEOMETRY = (
    (AXES, OFFSET), (AXES, (.2, 0., 0.)), (AXES, (0., 0., .5)), (AXES, (.9, 0., 0.)),
    (AXES, (-.34, .12, .26)), ((.29, .41, .19), OFFSET), ((.51, .24, .33), OFFSET),
)


def _scene(index, dtype):
    axes, fraction = GEOMETRY[index] if 0 <= index < len(GEOMETRY) else GEOMETRY[0]
    center, rotation = np.zeros(3), np.eye(3)
    radius = .087
    if index >= len(GEOMETRY):
        rng = np.random.default_rng([149, index])
        quat = rng.standard_normal(4)
        mujoco.mju_quat2Mat(rotation.ravel(), quat / np.linalg.norm(quat))
        if index > len(GEOMETRY):
            center = rng.uniform(-.2, .2, 3)
            fraction = rng.uniform(-.49, .49, 3)
            radius = rng.uniform(.05, .13)
    sphere = center + rotation @ (np.array(AXES) * fraction)
    if index == len(GEOMETRY):
        sphere = np.array(AXES) * OFFSET
    if index == -1:
        sphere = np.array([1., 0., 0.])
    sizes = ' '.join(str(float(dtype(value))) for value in axes)
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option ccd_iterations="35" ccd_tolerance="1e-6">
      <flag nativeccd="enable"/></option><worldbody><geom type="ellipsoid" size="{sizes}"/>
      <body><freejoint/><geom type="sphere" size="{float(dtype(radius))}"/></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[:3] = sphere.astype(dtype)
    mujoco.mj_kinematics(model, data)
    data.geom_xpos[0] = center.astype(dtype)
    data.geom_xmat[0] = rotation.ravel().astype(dtype)
    mujoco.mj_collision(model, data)
    assert data.ncon == int(index >= 0)
    if data.ncon:
        assert tuple(data.contact[0].geom) == (1, 0) and data.contact[0].dist < -model.geom_size[1, 0]
    return data, (sphere.astype(dtype), dtype(radius), center.astype(dtype), rotation.astype(dtype),
                  np.asarray(axes, dtype))


@pytest.mark.parametrize('index', range(128), ids=['off-axis', 'long-axis-tie', 'short-axis-half', 'long-axis-near-tip',
                                                  'eccentricity', 'axes-a', 'axes-b', 'rotation',
                                                  *(f'random-{index}' for index in range(8, 128))])
def test_deep_reference_float64(index):
    data, inputs = _scene(index, np.float64)
    valid, dist, pos, frame = sphere_ellipsoid_epa(*inputs)
    assert valid
    contact = data.contact[0]
    assert_fields(dict(contact_dist=dist, contact_pos=pos, contact_frame=frame),
                  dict(contact_dist=contact.dist, contact_pos=contact.pos, contact_frame=contact.frame.reshape(3, 3)),
                  'narrowphase_sphere_ellipsoid', dtype=np.float64)


@pytest.mark.simulator
def test_inline_ownership():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_native_deep as deep

    cx = _conv.Context(2)
    inputs = [cx.temp(1, width) for width in (3, 1, 3, 9, 3)]
    initial = cx.live
    outputs = deep.emit(cx, *inputs)
    assert [tile.shape for tile in outputs] == [(1, width) for width in (1, 1, 3, 9)]
    for tile in outputs:
        cx.release(tile)
    assert cx.live == initial and not cx.instructions['DMA']
    assert all(tile.slot not in cx.free for tile in inputs)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
def test_device(count, level, monkeypatch, tmp_path):
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_native_deep as deep
    from tests.support.mujoco_reference import kernel_compare

    scenes = [_scene(index if index != 128 else -1, np.float32) for index in range(count)]
    group = (count + 127) // 128
    kernel = deep.build(scenes[0][0].model, group)
    batch = tuple(map(np.stack, zip(*(inputs for _, inputs in scenes), strict=True)))
    lanes = np.arange(128 * group) % count
    args = [field[lanes].reshape(shape) for field, shape in zip(batch, kernel.shapes, strict=True)]
    if level == 1:
        with kernel_compare.SimWatch(str(Path(deep.__file__).resolve().parents[3])) as watch:
            outputs = kernel.simulate_batch(*args)
        assert all(item.ok for item in watch.verdict())
    else:
        outputs, seconds, counts = compile_program(kernel, args, tmp_path)
    for tile, width, dtype in zip(outputs, (1, 1, 3, 9), (np.int32, np.float32, np.float32, np.float32), strict=True):
        assert tile.shape == (128, group, 1, width) and tile.dtype == dtype
    numpy_ref = sphere_ellipsoid_epa(*batch)
    assert_epa_batch(numpy_ref, count, np.float32)
    actual = tuple(tile.reshape(128 * group, -1)[:count] for tile in outputs)
    for source, tier in ((numpy_ref, 'float32'), (actual, 'float32' if level == 1 else 'kernel')):
        maxima = {}
        for index, (data, _) in enumerate(scenes):
            valid, dist, pos, frame = (field[index] for field in source)
            assert valid.item() == data.ncon
            if not data.ncon:
                assert not any(np.any(field) for field in (dist, pos, frame))
                continue
            match = match_deep(data, dist, pos, frame, tier)
            for result in match.results:
                if result.kind == 'value' and result.n:
                    maxima[result.field] = max(maxima.get(result.field, 0.), result.err)


@pytest.mark.simulator
def test_interior_mask_is_borrowed():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase import sphere_ellipsoid_native_deep as deep

    cx = _conv.Context(2)
    inputs = [cx.temp(1, width) for width in (3, 1, 3, 9, 3)]
    flags = cx.temp(2, 1)
    initial = cx.live
    outputs = deep.emit(cx, *inputs, interior=flags.rows(1, 1))
    assert [tile.shape for tile in outputs] == [(1, width) for width in (1, 1, 3, 9)]
    for tile in outputs:
        cx.release(tile)
    assert cx.live == initial and flags.slot not in cx.free
    with pytest.raises(ValueError, match='one interior flag'):
        deep.emit(cx, *inputs, interior=flags)
