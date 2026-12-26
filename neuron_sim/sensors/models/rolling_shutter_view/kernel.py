"""Sparse rolling-shutter samples on an absolute two-frame timeline."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.sensors.models.rolling_camera_projection import kernel as projection
from neuron_sim.runtime.conv import gather_static
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('rolling_shutter_view', ('poses', 'local_points', 'views', 'frame_times', 'rows'),
                  ('row_time', 'time_valid', 'xy', 'depth', 'valid', 'bad'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
RollingShutterView = namedtuple('RollingShutterView', ('time', *BINDING.writes[1:-1]))


@dataclass(frozen=True)
class Scene:
    cameras: int
    bodies: int
    points: int
    height: int
    requests: int
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(cam_pose, body_pose, local_points, intrinsics, frame_times, height, rows, *,
         exposure_start, line_delay, exposure=0., direction=1, near=0.):
    """Pack endpoints and raw shutter controls, without expanding poses per row."""
    camera, body = np.asarray(cam_pose), np.asarray(body_pose)
    if camera.dtype != np.float32 or body.dtype != np.float32:
        raise TypeError('expected float32 poses')
    if (any(value.ndim != 4 or value.shape[2:] != (2, 7) for value in (camera, body))
            or camera.shape[0] != body.shape[0]):
        raise ValueError('expected matching batches of xyz,wxyz pose pairs')
    env, cameras = camera.shape[:2]
    bodies = body.shape[1]
    rows = np.asarray(rows)
    if (not isinstance(height, (int, np.integer)) or height < 1 or rows.ndim != 1 or not rows.size
            or rows.dtype.kind not in 'iu' or not ((rows >= 0) & (rows < height)).all()):
        raise ValueError('expected nonempty integer rows in [0,height)')
    points = np.asarray(local_points, np.float32)
    lens = np.asarray(intrinsics, np.float32)
    frames = np.asarray(frame_times, np.float32)
    if points.ndim < 2 or points.shape[-1] != 3 or lens.shape[-1:] != (4,) or frames.shape[-1:] != (2,):
        raise ValueError('expected (P,3) points, four intrinsics and two times')
    count = points.shape[-2]
    points = np.broadcast_to(points, (env, bodies, count, 3))
    lens = np.broadcast_to(lens, (env, cameras, 4))
    frames = np.broadcast_to(frames, (env, 2))
    controls = np.stack([np.broadcast_to(np.asarray(value, np.float32), (env, cameras))
                         for value in (exposure_start, line_delay, exposure, near, direction)], axis=-1)
    if not (all(np.isfinite(value).all() for value in (frames, lens, controls)) and (lens[..., :2] > 0).all()
            and (controls[..., 1:4] >= 0).all() and (abs(controls[..., 4]) == 1).all()):
        raise ValueError('invalid calibration or shutter settings')
    sample = (env, cameras, rows.size)
    projected = (*sample, bodies, count)
    data = _Data(env, np.float32, np.concatenate((camera, body), axis=1), points,
                 np.concatenate((lens, controls), axis=-1), frames, np.broadcast_to(rows, (env, rows.size)),
                 np.empty(sample, np.float32), np.empty(sample, bool), np.empty((*projected, 2), np.float32),
                 np.empty(projected, np.float32), np.empty(projected, bool), np.empty(env, bool))
    return Scene(cameras, bodies, count, int(height), rows.size), data


def _timing(cx, scene, views):
    rows = gather_static(cx, cx.fields['rows'], list(range(scene.requests)) * scene.cameras)
    reverse = cx.binary('lt', views.cols(8), 0.)
    bottom = cx.binary('fill', rows, float(scene.height - 1))
    cx.issue('sub', bottom, bottom, rows)
    index = cx.select(reverse, bottom, rows)
    _math._release(cx, rows, reverse, bottom)
    time = cx.binary('mul', index, views.cols(5))
    cx.issue('add', time, views.cols(4), time)
    half = cx.binary('scale', views.cols(6), .5)
    cx.issue('add', time, time, half)
    _math._release(cx, index, half)
    frames = gather_static(cx, cx.fields['frame_times'], [0] * time.shape[0])
    start, stop = frames.cols(0), frames.cols(1)
    covered = cx.binary('greater', stop, start)
    for left, right in ((start, time), (time, stop)):
        outside = cx.binary('greater', left, right)
        inside = cx.binary('lt', outside, .5)
        cx.issue('mul', covered, covered, inside)
        _math._release(cx, outside, inside)
    span = cx.binary('sub', stop, start)
    elapsed = cx.binary('sub', time, start)
    safe = cx.select(covered, span, 1.)
    offset = cx.select(covered, elapsed, 0.)
    ratio = emit_div(cx, offset, safe)
    before_end = cx.binary('greater', stop, time)
    fraction = cx.select(before_end, ratio, covered)
    _math._release(cx, frames, span, elapsed, safe, offset, before_end, ratio)
    return time, covered, fraction


def _poses(cx, scene, fraction):
    samples = scene.cameras * scene.requests
    cameras = [index // scene.requests for index in range(samples)]
    bodies = list(range(scene.cameras, scene.cameras + scene.bodies))
    endpoints = projection._endpoints(cx, cx.fields['poses'])
    expanded = gather_static(cx, endpoints, cameras + bodies * samples)
    cx.release(endpoints)
    body_times = [index // scene.bodies for index in range(samples * scene.bodies)]
    times = gather_static(cx, fraction, list(range(samples)) + body_times)
    sampled = projection._sample(cx, expanded, times)
    packed = _math._join(cx, sampled, expanded.cols(18))
    _math._release(cx, expanded, times, sampled)
    return packed


def emit(cx, scene):
    samples = scene.cameras * scene.requests
    views = gather_static(cx, cx.fields['views'], [index // scene.requests for index in range(samples)])
    time, covered, fraction = _timing(cx, scene, views)
    poses = _poses(cx, scene, fraction)
    cx.release(fraction)
    markers = scene.bodies * scene.points
    sample_idx = [index // markers for index in range(samples * markers)]
    point_idx = list(range(markers)) * samples
    body = gather_static(cx, poses, [samples + index // scene.points for index in range(samples * markers)])
    points = gather_static(cx, cx.fields['local_points'], point_idx)
    good = projection._finite(cx, points)
    local = projection._masked(cx, points, good)
    cx.release(points)
    world = _math.emit_rotate(cx, local, body.cols(3, 4))
    cx.issue('add', world, world, body.cols(0, 3))
    cx.issue('mul', good, good, body.cols(7))
    _math._release(cx, body, local)
    cam = gather_static(cx, poses, sample_idx)
    cx.release(poses)
    cx.issue('mul', good, good, cam.cols(7))
    cx.issue('sub', world, world, cam.cols(0, 3))
    inverse = _math.emit_quat_inv(cx, cam.cols(3, 4))
    cx.release(cam)
    space = _math.emit_rotate(cx, world, inverse)
    _math._release(cx, world, inverse)
    finite = projection._finite(cx, space)
    cx.issue('mul', good, good, finite)
    lens = gather_static(cx, views, sample_idx)
    _math._release(cx, views, finite)
    xy, depth, valid = projection._project(cx, space, lens, good)
    _math._release(cx, space, lens)
    active = gather_static(cx, covered, sample_idx)
    cx.issue('mul', valid, valid, active)
    visible_xy = projection._masked(cx, xy, active)
    visible_depth = cx.select(active, depth, 0.)
    _math._release(cx, active, xy, depth)
    return time, covered, visible_xy, visible_depth, valid, projection._any_bad(cx, good)


def build(m, G=1):
    if any(type(size) is not int or size < 1 for size in (m.cameras, m.bodies, m.points, m.height, m.requests)):
        raise ValueError('expected positive static dimensions')
    cx = _conv.Context(G)
    sizes = ((m.cameras + m.bodies, 14), (m.bodies * m.points, 3), (m.cameras, 9), (1, 2), (m.requests, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    outputs = tuple(tile.slot for tile in emit(cx, m))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(poses, local_points, views, frame_times, rows):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((poses, local_points, views, frame_times, rows)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index, slot in enumerate(outputs):
            dtype = nl.int32 if index == 1 or index >= 4 else nl.float32
            output = nl.ndarray(shapes[slot], dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            result.append(output)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)])


def run(cam_pose, body_pose, local_points, intrinsics, frame_times, height, rows, **kwargs):
    scene, data = bind(cam_pose, body_pose, local_points, intrinsics, frame_times, height, rows, **kwargs)
    if scene.cameras and scene.bodies and scene.points:
        result, _ = _conv.run_segment(scene, data, BINDING.segment)
        return RollingShutterView(*(getattr(result, name) for name in BINDING.writes[:-1]))
    result = None
    if scene.cameras:
        # Row times and their coverage do not depend on the bodies: compute them with a placeholder body.
        pose, point = projection._placeholder(data.nenv)
        padded, padded_data = bind(cam_pose, pose, point, intrinsics, frame_times, height, rows, **kwargs)
        result, _ = _conv.run_segment(padded, padded_data, BINDING.segment)
    values = projection._empty(data, result, BINDING.writes[:-1], BINDING.writes[2:5])
    return RollingShutterView(*(values[name] for name in BINDING.writes[:-1]))
