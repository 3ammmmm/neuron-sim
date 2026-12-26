"""Row-driven rolling shutter projection for standalone float32 scenes."""

from collections import namedtuple
from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime.conv import gather_static
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('rolling_camera_projection', ('poses', 'local_points', 'views', 'rows'),
                  ('row_time', 'cam_pos', 'cam_quat', 'world', 'xy', 'depth', 'valid', 'bad'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
RollingProjection = namedtuple('RollingProjection', ('time', *BINDING.writes[1:]))


@dataclass(frozen=True)
class Scene:
    cameras: int
    objects: int
    points: int
    height: int


def bind(cam_pose, object_pose, local_points, intrinsics, height, *, offset=0., span=1., direction=1, near=0.,
         rows=None):
    """Pack raw endpoints and calibration only. Rows may be permuted per environment."""
    if cam_pose.dtype != np.float32 or object_pose.dtype != np.float32:
        raise TypeError('expected float32 poses')
    if cam_pose.ndim != 4 or object_pose.ndim != 4:
        raise ValueError('expected camera and object pose pairs')
    env, cameras = cam_pose.shape[:2]
    objects = object_pose.shape[1]
    if cam_pose.shape != (env, cameras, 2, 7) or object_pose.shape != (env, objects, 2, 7):
        raise ValueError('expected pairs of xyz,wxyz poses')
    points = np.asarray(local_points, np.float32)
    if points.ndim < 2 or points.shape[-1] != 3 or not isinstance(height, (int, np.integer)) or height < 1:
        raise ValueError('expected (P,3) points and positive height')
    height = int(height)
    count = points.shape[-2]
    points = np.broadcast_to(points, (env, objects, count, 3))
    lens = np.asarray(intrinsics, np.float32)
    if lens.shape[-1:] != (4,):
        raise ValueError('expected (fx, fy, cx, cy) per camera')
    lens = np.broadcast_to(lens, (env, cameras, 4))
    params = np.stack([np.broadcast_to(np.asarray(value, np.float32), (env, cameras))
                       for value in (offset, span, direction, near)], axis=-1)
    start, length, sign, clip = np.moveaxis(params, -1, 0)
    if not (np.isfinite(lens).all() and (lens[..., :2] > 0).all() and np.isfinite(clip).all()
            and (clip >= 0).all() and (start >= 0).all() and (length >= 0).all() and (start + length <= 1).all()
            and ((sign == 1) | (sign == -1)).all()):
        raise ValueError('invalid readout or calibration')
    if rows is None:
        rows = np.arange(height, dtype=np.float32)
    rows = np.broadcast_to(np.asarray(rows, np.float32), (env, height))
    if not ((rows >= 0) & (rows < height) & (rows == rows.astype(np.int32))).all():
        raise ValueError('expected integer row indices within the image')
    sample = (env, cameras, height)
    projected = (*sample, objects, count)
    data = _Data(env, np.float32, np.concatenate((cam_pose, object_pose), axis=1), points,
                 np.concatenate((lens, params), axis=-1), rows, np.empty(sample, np.float32),
                 np.empty((*sample, 3), np.float32), np.empty((*sample, 4), np.float32),
                 np.empty((*projected, 3), np.float32), np.empty((*projected, 2), np.float32),
                 np.empty(projected, np.float32), np.empty(projected, bool), np.empty(env, bool))
    return Scene(cameras, objects, count, height), data


def _finite(cx, tile):
    magnitude = cx.binary('abs', tile)
    finite = cx.binary('lt', magnitude, float('inf'))
    cx.release(magnitude)
    result = cx.temp(tile.shape[0], 1)
    cx.issue('min_cols', result, finite)
    cx.release(finite)
    return result


def _masked(cx, value, mask):
    result = cx.temp(*value.shape)
    cx.issue('fill', result, result, 0.)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), mask)
    return result


def _endpoints(cx, poses):
    count = poses.shape[0]
    finite = _finite(cx, poses)
    clean = _masked(cx, poses, finite)
    quat = cx.temp(2 * count, 4)
    for index in range(2):
        cx.issue('copy', quat.rows(index * count, count), clean.cols(7 * index + 3, 4))
    negative = cx.binary('abs', quat)
    cx.issue('neg', negative, negative)
    scale = cx.temp(2 * count, 1)
    cx.issue('min_cols', scale, negative)
    cx.release(negative)
    nonzero = cx.binary('lt', scale, 0.)
    for index in range(2):
        cx.issue('mul', finite, finite, nonzero.rows(index * count, count))
    cx.issue('neg', scale, scale)
    safe = cx.select(nonzero, scale, 1.)
    _math._release(cx, scale, nonzero)
    divisor = _math._join(cx, safe, safe, safe, safe)
    scaled = emit_div(cx, quat, divisor)
    _math._release(cx, quat, divisor, safe)
    unit = _math._normalize_quat(cx, scaled)
    cx.release(scaled)
    first, last = unit.rows(0, count), unit.rows(count, count)
    inverse = _math.emit_quat_inv(cx, first)
    delta = _math.emit_quat_mul(cx, inverse, last)
    cx.release(inverse)
    flip = cx.binary('lt', delta.cols(0), 0.)
    for value in (delta, last):
        opposite = cx.binary('neg', value)
        for col in range(4):
            cx.issue('copy_if', value.cols(col), opposite.cols(col), flip)
        cx.release(opposite)
    cx.release(flip)
    axis, sine = emit_normalize3(cx, delta.cols(1, 3))
    angle = emit_atan2(cx, sine, delta.cols(0))
    cx.issue('scale', angle, angle, 2.)
    packed = _math._join(cx, clean.cols(0, 3), clean.cols(7, 3), first, last, axis, angle, finite)
    _math._release(cx, clean, unit, delta, axis, sine, angle, finite)
    return packed


def _sample(cx, endpoints, time):
    angle = cx.binary('mul', endpoints.cols(17), time)
    turn = _math.emit_axis_angle_to_quat(cx, endpoints.cols(14, 3), angle)
    first = endpoints.cols(6, 4)
    rotation = _math.emit_quat_mul(cx, first, turn)
    _math._release(cx, angle, turn)
    for op, threshold, source in [('le', 0., first), ('ge', 1., endpoints.cols(10, 4))]:
        at_end = cx.binary(op, time, threshold)
        for col in range(4):
            cx.issue('copy_if', rotation.cols(col), source.cols(col), at_end)
        cx.release(at_end)
    complement = cx.binary('fill', time, 1.)
    cx.issue('sub', complement, complement, time)
    position = _math._scale(cx, complement, endpoints.cols(0, 3))
    final = _math._scale(cx, time, endpoints.cols(3, 3))
    cx.issue('add', position, position, final)
    pose = _math._join(cx, position, rotation)
    result = _masked(cx, pose, endpoints.cols(18))
    _math._release(cx, pose, position, rotation, final, complement)
    return result


def _time(cx, views, rows, height):
    reverse = cx.binary('lt', views.cols(6), 0.)
    backwards = cx.binary('fill', rows, float(height - 1))
    cx.issue('sub', backwards, backwards, rows)
    fraction = cx.select(reverse, backwards, rows)
    _math._release(cx, reverse, backwards)
    if height == 1:
        cx.issue('fill', fraction, fraction, .5)
    else:
        last = cx.binary('ge', fraction, float(height - 1))
        cx.issue('scale', fraction, fraction, 1. / (height - 1))
        one = cx.binary('fill', fraction, 1.)
        cx.issue('copy_if', fraction, one, last)
        _math._release(cx, last, one)
    cx.issue('mul', fraction, fraction, views.cols(5))
    cx.issue('add', fraction, fraction, views.cols(4))
    return fraction


def _project(cx, camera, views, good):
    depth = cx.binary('neg', camera.cols(2))
    visible = cx.binary('greater', depth, views.cols(7))
    cx.issue('mul', visible, visible, good)
    safe = cx.select(visible, depth, 1.)
    xy = cx.temp(camera.shape[0], 2)
    for col in range(2):
        ratio = emit_div(cx, camera.cols(col), safe)
        cx.issue('mul', ratio, ratio, views.cols(col))
        cx.issue('sub' if col else 'add', xy.cols(col), views.cols(col + 2), ratio)
        cx.release(ratio)
    cx.release(safe)
    finite = _finite(cx, xy)
    projected_ok = cx.select(visible, finite, 1.)
    cx.issue('mul', good, good, projected_ok)
    cx.issue('mul', visible, visible, finite)
    result = _masked(cx, xy, visible), cx.select(visible, depth, 0.), visible
    _math._release(cx, xy, depth, projected_ok, finite)
    return result


def _any_bad(cx, good):
    while good.shape[0] > 1:
        size = good.shape[0] // 2
        pairs = cx.binary('mul', good.rows(0, size), good.rows(size, size))
        if good.shape[0] % 2:
            cx.issue('mul', pairs.rows(0, 1), pairs.rows(0, 1), good.rows(2 * size, 1))
        cx.release(good)
        good = pairs
    bad = cx.binary('lt', good, .5)
    cx.release(good)
    return bad


def emit(cx, scene):
    height, objects, points = scene.height, scene.objects, scene.points
    samples = scene.cameras * height
    views = gather_static(cx, cx.fields['views'], [row // height for row in range(samples)])
    rows = gather_static(cx, cx.fields['rows'], list(range(height)) * scene.cameras)
    time = _time(cx, views, rows, height)
    cx.release(rows)
    indices = [row // height for row in range(samples)] + list(range(scene.cameras, scene.cameras + objects)) * samples
    endpoints = _endpoints(cx, cx.fields['poses'])
    expanded = gather_static(cx, endpoints, indices)
    cx.release(endpoints)
    times = gather_static(cx, time, list(range(samples)) + [row // objects for row in range(samples * objects)])
    poses = _sample(cx, expanded, times)
    cx.release(times)
    packed = _math._join(cx, poses, expanded.cols(18))
    _math._release(cx, expanded, poses)
    cam = packed.rows(0, samples)
    cam_pos = cx.binary('copy', cam.cols(0, 3))
    cam_quat = cx.binary('copy', cam.cols(3, 4))
    count = samples * objects * points
    view_idx = [index // (objects * points) for index in range(count)]
    obj = gather_static(cx, packed, [samples + index // points for index in range(count)])
    camera = gather_static(cx, cam, view_idx)
    cx.release(packed)
    point_ok = _finite(cx, cx.fields['local_points'])
    clean_points = _masked(cx, cx.fields['local_points'], point_ok)
    point_idx = list(range(objects * points)) * samples
    local = gather_static(cx, clean_points, point_idx)
    cx.release(clean_points)
    world = _math.emit_rotate(cx, local, obj.cols(3, 4))
    cx.issue('add', world, world, obj.cols(0, 3))
    cx.release(local)
    good = _finite(cx, world)
    input_ok = gather_static(cx, point_ok, point_idx)
    cx.issue('mul', good, good, input_ok)
    _math._release(cx, point_ok, input_ok)
    cx.issue('mul', good, good, obj.cols(7))
    cx.release(obj)
    clean = _masked(cx, world, good)
    cx.release(world)
    cx.issue('mul', good, good, camera.cols(7))
    relative = cx.binary('sub', clean, camera.cols(0, 3))
    inverse = _math.emit_quat_inv(cx, camera.cols(3, 4))
    cx.release(camera)
    space = _math.emit_rotate(cx, relative, inverse)
    _math._release(cx, relative, inverse)
    finite = _finite(cx, space)
    cx.issue('mul', good, good, finite)
    cx.release(finite)
    lens = gather_static(cx, views, view_idx)
    cx.release(views)
    xy, depth, valid = _project(cx, space, lens, good)
    _math._release(cx, space, lens)
    return time, cam_pos, cam_quat, clean, xy, depth, valid, _any_bad(cx, good)


def build(m: Scene, G=1):
    if any(type(size) is not int or size < 1 for size in (m.cameras, m.objects, m.points, m.height)):
        raise ValueError('positive static scene dimensions required')
    cx = _conv.Context(G)
    sizes = ((m.cameras + m.objects, 14), (m.objects * m.points, 3), (m.cameras, 8), (m.height, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    outputs = tuple(tile.slot for tile in emit(cx, m))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(poses, local_points, views, rows):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((poses, local_points, views, rows)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for index, slot in enumerate(outputs):
            dtype = nl.int32 if index >= 6 else nl.float32
            output = nl.ndarray(shapes[slot], dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            result.append(output)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(sizes)])


def _placeholder(env):
    """One resting body at the origin, standing in for an empty body or point selection."""
    pose = np.zeros((env, 1, 2, 7), np.float32)
    pose[..., 3] = 1.
    return pose, np.zeros((1, 3), np.float32)


def _empty(data, result, names, per_point):
    """Outputs for an empty selection: per-point fields keep their zero-size shapes; nothing is bad.

    ``result`` holds the per-row fields computed with a placeholder body, or is None without cameras.
    """
    values = {name: getattr(data if result is None or name in per_point else result, name) for name in names}
    if 'bad' in values:
        values['bad'] = np.zeros(data.nenv, bool)
    return values


def run(cam_pose, object_pose, local_points, intrinsics, height, **kwargs):
    scene, data = bind(cam_pose, object_pose, local_points, intrinsics, height, **kwargs)
    if scene.cameras and scene.objects and scene.points:
        result = build(scene).simulate(data)
        return RollingProjection(*(getattr(result, name) for name in BINDING.writes))
    result = None
    if scene.cameras:
        # Row times and camera poses do not depend on the bodies: compute them with a placeholder body.
        pose, point = _placeholder(data.nenv)
        padded, padded_data = bind(cam_pose, pose, point, intrinsics, height, **kwargs)
        result = build(padded).simulate(padded_data)
    values = _empty(data, result, BINDING.writes, BINDING.writes[3:7])
    return RollingProjection(*(values[name] for name in BINDING.writes))
