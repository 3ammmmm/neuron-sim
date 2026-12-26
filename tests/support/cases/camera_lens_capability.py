"""Mixed optics on one resident step, checked against angle geometry and mj_ray."""

from dataclasses import replace
from functools import partial
from types import ModuleType

import mujoco
import numpy as np

from neuron_sim import ops
from neuron_sim.render.core.camera_lens.host import Lens
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.step_extension import StepExtension
from neuron_sim.types import Binding

XML = """<mujoco><option timestep="0.25" gravity="0 0 0"><flag contact="disable"/></option>
<worldbody><geom type="plane" size="0 0 .1"/>
<body pos="0 0 3"><joint type="slide" axis="1 0 0"/>
<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
<camera resolution="12 8" fovy="90"/>
<camera resolution="12 8" fovy="90" xyaxes="0 1 0 -1 0 0"/></body>
<body pos="0 0 1"><joint type="slide" axis="1 0 0"/><geom size=".5" mass="1"/></body>
</worldbody></mujoco>"""
PIXELS = ((5.5, 3.5), (7.5, 2.5), (9.5, 3.5), (10, 3.5), (11.5, 3.5),
          (12, 3.5), (5.5, -.5), (5.5, 4.5), (2.5, 6.5))
POINTS = ((0, 0, -2), (.5, -.5, -1), (1, 0, 0), (1.49, 0, -1), (1.51, 0, -1),
          (0, 0, 1), (0, 0, 0), (0, .5, -2), (-1, 1, -.125))
GRID = np.indices((12, 18)).reshape(2, -1).T
COUNT = len(PIXELS) + len(GRID)
LENSES = {1: Lens('fisheye', 1.)}
PROJECT = Binding('mixed_project', ('cam_xpos', 'cam_xmat', 'world_points'), ('image_xy', 'point_valid'))
INVERSE = Binding('mixed_inverse', ('cam_xpos', 'cam_xmat', 'image_samples'), ('origins', 'directions', 'pixel_valid'))
HITS = Binding('mixed_hits', ('geom_xpos', 'geom_xmat', 'origins', 'directions'), ('hit_dist', 'hit_id'))


def _build(binding, model, G=1):
    from neuron_sim.render.core.camera_lens import kernel as camera_lens
    from neuron_sim.render.core.ray import kernel as ray
    if binding == HITS:
        kernel = ray.build_resident(model, model.ncam * COUNT)
    else:
        kernel = camera_lens.build(model, G, lenses=LENSES, count=COUNT, projection=binding == PROJECT)
    return replace(kernel, segment=binding.segment, reads=binding.reads, writes=binding.writes)


def _extension(binding, **widths):
    name = ops.label(binding.segment, 'kernel')
    module = ModuleType(name)
    module.BINDING = binding
    module.build = partial(_build, binding)
    ops.provide(binding.segment, 'kernel', module)
    state = tuple(FieldSpec(field, ('ncam', COUNT, *tail), 'int' if field == 'hit_id' else 'real', 'advance', field)
                  for field, tail in widths.items())
    return StepExtension(binding, 'advance', state)


def geometry(model, data, points, pixels):
    rotation = data.cam_xmat.reshape(2, 3, 3)
    center = data.cam_xpos[:, None]
    local = (points - center) @ rotation
    radius = np.linalg.norm(local[..., :2], axis=-1)
    depth = -local[..., 2]
    angle = np.arctan2(radius, depth)
    scale = np.stack((4 * np.tan(angle[0]), 4 * np.tan(angle[1] / 2)))
    offset = local[..., :2] * [1, -1] * (scale / np.where(radius, radius, 1))[..., None]
    visible = np.stack(((depth[0] > 0) & (abs(offset[0]) <= [6, 4]).all(-1),
                        (depth[1] >= 0) & ((radius[1] > 0) | (depth[1] > 0))))
    delta = pixels.astype(float) - [5.5, 3.5]
    radial = np.linalg.norm(delta, axis=-1)
    valid = np.stack(((abs(delta[0]) <= [6, 4]).all(-1), radial[1] <= 4))
    theta = np.arctan(radial / 4) * np.array([[1], [2]])
    planar = delta * [1, -1] * (np.sin(theta) / np.where(radial, radial, 1))[..., None]
    axial = -np.cos(theta)
    axial[1, radial[1] == 4] = 0
    vectors = np.dstack((planar, axial)) @ rotation.transpose(0, 2, 1)
    directions = np.where(valid[..., None], vectors, 0).astype(pixels.dtype)
    origins = np.where(valid[..., None], center, 0).astype(pixels.dtype)
    distances = np.full(valid.shape, -1, pixels.dtype)
    ids = np.full(valid.shape, -1, np.int32)
    for camera, sample in zip(*np.nonzero(valid), strict=True):
        index = camera, sample
        distances[index] = mujoco.mj_ray(model, data, origins[index], directions[index], None, True, -1,
                                         ids[camera, sample:sample + 1])
    return dict(image_xy=np.where(visible[..., None], offset + [5.5, 3.5], 0).astype(points.dtype),
                point_valid=visible.astype(points.dtype), pixel_valid=valid.astype(pixels.dtype),
                directions=directions, origins=origins, hit_id=ids, hit_dist=distances)


def reference(entry):
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    rows = []
    for index, position in enumerate(entry['qpos']):
        data.qpos[:] = position
        mujoco.mj_forward(model, data)
        rows.append(geometry(model, data, entry['world_points'][index], entry['image_samples'][index]))
    expected = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    expected.update(qpos=entry['qpos'] + .25 * entry['qvel'], time=entry['time'] + .25)
    rules = {name: dict(kind='float' if name in ('image_xy', 'directions', 'hit_dist') else 'exact')
             for name in expected}
    return expected, rules


def cases(capability, seed):
    if capability != 'camera_lens':
        raise ValueError('expected camera_lens')
    extensions = (_extension(PROJECT, world_points=(3,), image_xy=(2,), point_valid=()),
                  _extension(INVERSE, image_samples=(2,), origins=(3,), directions=(3,), pixel_valid=()),
                  _extension(HITS, hit_dist=(), hit_id=()))
    lane = np.random.default_rng(seed).permutation(7).astype(np.float32) / 32
    position = np.column_stack((lane, lane - .125))
    velocity = np.full_like(position, [.5, 2])
    slopes = (GRID - [5.5, 8.5]) / [4, 10]
    field = np.column_stack((slopes, -np.ones(len(slopes))))
    points = np.tile(np.vstack((POINTS, field)).astype(np.float32), (len(lane), 2, 1, 1))
    points[:, 1, :, :2] = points[:, 1, :, :2] @ np.array([[0, 1], [-1, 0]])
    points[..., 0] += lane[:, None, None]
    points[..., 2] += 3
    patch = [5.5, 3.5] + (1.5 + GRID / 20) * np.where(GRID % 2, -1, 1)
    pixels = np.tile(np.vstack((PIXELS, patch)).astype(np.float32), (len(lane), 2, 1, 1))
    frames = []
    for frame in range(3):
        samples = points.copy()
        samples[..., 0] += frame / 8
        samples[:, :, 1, 1] += frame / 16
        frames.append(dict(world_points=samples, image_samples=np.roll(pixels, frame, axis=2)))
    yield dict(name='mixed_motion', capability=capability, source=XML, nenv=len(lane), extensions=extensions,
               segments=[item.binding.segment for item in extensions], models={}, frames=frames,
               inputs=dict(qpos=position, qvel=velocity, time=np.zeros(len(lane), np.float32)),
               outputs=['qpos', 'time', *PROJECT.writes, *INVERSE.writes, *HITS.writes], reference=reference)
