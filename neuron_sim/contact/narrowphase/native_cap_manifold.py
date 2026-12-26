# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
"""Local native cap records, from the face branch of the native cylinder pair (MuJoCo 4.1.0 engine_collision_gjk.c: polygonClip).
"""

import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.contact.narrowphase import cylinder_cap_four as _cylinder_cap_four
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.cylinder_cap_four import execute_ops as execute_ops
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _frame, _masked_write

OPERATOR = Operator(
    name="native_cap_manifold",
    summary="Primary record and four clipped cap records of a native cylinder cap contact.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, primary, contour, count, origin, plane, direction, margin):
    """Borrow the primary (valid, dist, pos, frame) and raw clipped xyz ring.

    All tiles have prefix [128,G]. Primary fields have one row, widths
    1/1/3/9. contour is [3,W], count its depth-filtered prefix before cyclic
    deduplication. origin is a point on the reference face; plane/direction
    are outward unit normals of reference/incident caps. margin is [1,1].
    Supply count=0 when clipping is disabled or no cap face was selected.

    Return owned valid[5,1], count[1,1] (int32), dist[5,1], pos[5,3],
    frame[5,9]. Slot 0 retains the primary, 1:5 hold the native manifold,
    not libccd perturbations. This local count is not the final C ncon.
    """
    primary_valid, *primary_fields = primary
    indices, selected = _cylinder_cap_four.emit(cx, contour, count)
    gather_ids = cx.temp(1, 4, nl.uint32)
    cx.issue('copy', gather_ids, indices)
    cx.release(indices)
    points = cx.temp(3, 4)
    for axis in range(3):
        cx.ops.append(('cap_gather', points.rows(axis, 1).ref(), contour.rows(axis, 1).ref(), gather_ids.ref()))
        cx.instructions['GpSimd'] += cx.G
    cx.release(gather_ids)

    valid = cx.temp(5, 1, nl.int32)
    total = cx.temp(1, 1, nl.int32)
    fields = tuple(cx.temp(5, width) for width in (1, 3, 9))
    cx.issue('copy', valid.rows(0, 1), primary_valid)
    cx.issue('copy', total, primary_valid)
    for target, source in zip(fields, primary_fields, strict=True):
        _masked_write(cx, target.rows(0, 1), source, primary_valid, 0.)

    depth_field, pos_field, frame_field = fields
    inside = cx.binary('fill', margin, 0.)
    for corner in range(4):
        slot = corner + 1
        point = _math._join(cx, *(points.rows(axis, 1).cols(corner) for axis in range(3)))
        delta = cx.binary('sub', origin, point)
        offset = _math.emit_dot3(cx, delta, plane)
        shift = _math._scale(cx, offset, plane)
        depth = _math.emit_dot3(cx, shift, direction)
        cx.issue('copy', depth_field.rows(slot, 1), depth)
        cx.issue('add', point, point, shift)
        half = cx.binary('scale', depth, -.5)
        position = _math.emit_scale_add(cx, point, half, direction)
        cx.issue('copy', pos_field.rows(slot, 1), position)
        scale = cx.binary('sub', depth, margin)
        normal = _math._scale(cx, scale, direction)
        frame = _frame(cx, normal)
        cx.issue('copy', frame_field.rows(slot, 1), frame)
        below = cx.binary('lt', scale, 0.)
        cx.issue('mul', below, below, selected.cols(corner))
        cx.issue('add', inside, inside, below)
        _math._release(cx, point, delta, offset, shift, depth, half, position, scale, normal, frame, below)
    cx.release(points)
    cx.issue('ge', inside, inside, 1.)
    cx.issue('mul', inside, inside, primary_valid)
    zero = cx.binary('fill', inside, 0.)
    for corner in range(4):
        mask = valid.rows(corner+1, 1)
        cx.issue('mul', mask, inside, selected.cols(corner))
        cx.issue('add', total, total, mask)
        inactive = cx.binary('le', mask, 0.)
        for field in fields:
            row = field.rows(corner+1, 1)
            for col in range(row.shape[1]):
                cx.issue('copy_if', row.cols(col), zero, inactive)
        cx.release(inactive)
    _math._release(cx, inside, selected, zero)
    return valid, total, *fields
