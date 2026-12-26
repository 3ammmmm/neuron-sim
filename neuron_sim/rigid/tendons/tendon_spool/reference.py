# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py, mjx/mujoco/mjx/_src/support.py, src/engine/engine_util_misc.c (MuJoCo 4.1.0).
# Changes: batched spool and idler paths. C winding and tangent semantics. batched chain validity checks.
"""A hinge selects the winding branch; straight segments transmit its moment."""

import numpy as np

from neuron_sim.primitives.support import reference as _support
from neuron_sim.rigid.tendons.tendon_chain.reference import (
    _clear,
    _compact,
    _dp,
    _funnel,
    _norm,
    _sweep,
    _tangents,
    _wrap_chain,
)
from neuron_sim.rigid.tendons.tendon_wrap.reference import _angle, _dot, _normalize


def _round_turns(value):
    magnitude = np.abs(value)
    whole = np.floor(magnitude)
    rounded = np.copysign(whole + (magnitude - whole >= 0.5), value)
    return np.clip(rounded, -2147483648, 2147483647)


def _select(mask, first, second):
    return tuple(np.where(mask.reshape((mask.size,) + (1,) * (left.ndim - 1)), left, right)
                 for left, right in zip(first, second, strict=True))


def _path(points, side, graph, *, paid=False):
    if not side.shape[1]:
        start, end, direction = _tangents(points, graph.radius, graph.orient)
        seq = np.broadcast_to(graph.elem, points.shape[:2])
        return seq, start[:, 0, 1:], end[:, 0, 1:], direction[:, 0, 1:], points[:, :0, 0]
    if not paid:
        return _wrap_chain(points, side, graph)
    return _paid_path(points, side, graph)


def _paid_path(points, side, graph):
    """Trace tangents from the anchor, but measure polyline windings from the drum center."""
    elem, radii, orient = graph.elem, graph.radius, graph.orient
    circle, radius = graph.circle, radii[1:-1:2]
    centers = points[:, 1:-1]
    poly = np.concatenate((np.zeros_like(points[:, :1]), centers + radius[:, None] * _normalize(side - centers),
                           points[:, -1:]), axis=1)
    pre = np.cumsum(_sweep(centers[:, :, None], poly[:, None, :-1], poly[:, None, 1:]), axis=2)
    pre = np.pad(pre, ((0, 0), (0, 0), (1, 0)))
    local = np.where(pre[:, circle, circle + 2] > pre[:, circle, circle], 2 * circle + 1, 2 * circle + 2)
    local = np.pad(local, ((0, 0), (0, 1)), constant_values=elem.size - 1)
    contained = (_norm(centers[:, :, None] - centers[:, None]) + radius[:, None] <= radius) & graph.contains_tiebreak
    keep = ((radius >= 1e-15) & ~np.any(contained, axis=2) & (_norm(centers - points[:, :1]) >= radius)
            & (_norm(centers - points[:, -1:]) >= radius))
    nodes, guide = points[:, elem], poly[:, elem]
    start, end, direction = _tangents(nodes, radii, orient)
    wind = pre[:, :, elem]
    enabled = np.pad(keep, ((0, 0), (1, 1)), constant_values=True)[:, elem]
    valid = enabled[:, :, None] & enabled[:, None] & graph.forward
    between = valid.copy()
    def clears(origin, rad, guide0, first, last, guide1, winding):
        turn = _sweep(origin, guide0, first) + _sweep(origin, first, last) + _sweep(origin, last, guide1)
        return (np.abs(turn - winding) < np.pi) & _clear(origin, rad, first, last)

    for slot in circle:
        clear = clears(centers[:, slot, None, None], radius[slot], guide[:, :, None], start, end, guide[:, None],
                       wind[:, slot, None, :] - wind[:, slot, :, None])
        relevant = keep[:, slot, None, None] & (elem[:, None] != slot + 1) & (elem != slot + 1)
        valid &= ~relevant | clear
        between &= ~(relevant & (elem[:, None] < slot + 1) & (slot + 1 < elem)) | clear
    env = np.arange(points.shape[0])

    def lifted(node, prev, nxt):
        slot = graph.node_circle[node]
        return clears(centers[env, slot], radius[slot], guide[env, prev], start[env, prev, nxt], end[env, prev, nxt],
                      guide[env, nxt], wind[env, slot, nxt] - wind[env, slot, prev])

    funnel = _funnel(local, keep, lifted)
    prefix = wind[:, graph.node_circle]
    incoming = prefix.swapaxes(1, 2) + (_sweep(nodes[:, None], guide[:, :, None], start)
                                        + _sweep(nodes[:, None], start, end))
    outgoing = prefix - (_sweep(nodes[:, :, None], start, end) + _sweep(nodes[:, :, None], end, guide[:, None]))
    batch = env[:, None]

    def pieces(path):
        packed = np.take_along_axis(path, _compact(path), axis=1)
        seq = np.pad(np.where(packed != 0, packed, elem.size - 1), ((0, 0), (1, 1)))
        seq[:, -1] = elem.size - 1
        prev, mid, nxt = seq[:, :-2], seq[:, 1:-1], seq[:, 2:]
        arc = np.where(packed != 0, outgoing[batch, mid, nxt] - incoming[batch, prev, mid], 0)
        edge = batch, seq[:, :-1], seq[:, 1:]
        consistent = np.all(valid[edge] | (edge[1] == edge[2]), axis=1) & np.all(orient[mid] * arc >= -1e-15, axis=1)
        return consistent, elem[seq], start[edge], end[edge], direction[edge], radii[mid] * np.abs(arc)

    args = _norm(end - start), incoming, outgoing, radii, orient
    found, full = _dp(valid, *args)
    partial, inner = _dp(between, *args)
    fallback = np.where(keep, local[:, :-1], 0)
    path = np.where(pieces(funnel)[0][:, None], funnel,
                    np.where(found[:, None], full, np.where(partial[:, None], inner, fallback)))
    return pieces(path)[1:]


def _planar(points, side, radius, predicted, graphs, paid_graph):
    """Select wound or paid-out paths, with one reserved slot for the drum."""
    anchor, ref = points[:, 0], points[:, 2]
    angle = _angle(anchor, ref)
    wind = angle + (2 * np.pi) * _round_turns((predicted - angle) / (2 * np.pi))
    positive = wind > 0
    winding_path = _select(positive, *(_path(points[:, 1:], side, graph) for graph in graphs))
    seq, start = winding_path[:2]
    sign = np.where(positive, radius, -radius)
    square = _dot(anchor, anchor)
    safe = np.where(square >= 1e-15, square, 1)
    perp = np.stack((-anchor[:, 1], anchor[:, 0]), axis=1)
    tangent = (anchor * radius**2 + perp * (sign * np.sqrt(np.maximum(0, square - radius**2)))[:, None]) / safe[:, None]
    entry = np.where((square > radius**2)[:, None], tangent, anchor * (radius / np.sqrt(safe))[:, None])
    drum_angle = wind - _angle(anchor, entry) - _angle(start[:, 0], ref)
    active_idler = seq[:, 1] != points.shape[1] - 2
    valid = (square >= 1e-15) & (radius >= 1e-15) & (active_idler | (_dot(points[:, -1], points[:, -1]) >= radius**2))
    wound = valid & (np.where(positive, drum_angle, -drum_angle) > 0)
    paid_path = _path(np.concatenate((points[:, :1], points[:, 2:]), axis=1), side, paid_graph, paid=True)
    seq, start, end, direction, arc = _select(wound, winding_path, paid_path)
    seq = np.pad(seq + 1, ((0, 0), (1, 0)))
    seq[:, 1] = wound
    drum_entry = np.where(wound[:, None], entry, anchor)
    drum_arc = np.where(wound, radius * np.abs(drum_angle), 0)
    return (seq, np.concatenate((anchor[:, None], start), axis=1), np.concatenate((drum_entry[:, None], end), axis=1),
            np.pad(direction, ((0, 0), (1, 0), (0, 0))), np.concatenate((drum_arc[:, None], arc), axis=1))


def length_moment(m, d, sites, geom, side, bodies, mask, joint, qadr, initial, graphs, paid_graph):
    frame, origin = d.geom_xmat[:, geom[0]], d.geom_xpos[:, geom[:1]]
    world = np.concatenate((d.site_xpos[:, sites[:1]], d.geom_xpos[:, geom], d.site_xpos[:, sites[1:]]), axis=1)
    points = np.einsum('eki,eij->ekj', world - origin, frame)
    guides = np.einsum('eki,eij->ekj', d.site_xpos[:, side] - origin, frame)
    prediction = initial + (d.qpos[:, qadr] - m.qpos0[qadr])
    prediction = np.where(_dot(frame[:, :, 2], d.xaxis[:, joint]) < 0, prediction, -prediction)
    seq, start, end, direction, arc = _planar(points[..., :2], guides[..., :2], m.geom_size[geom[0], 0],
                                              prediction, graphs, paid_graph)
    arc = np.pad(arc, ((0, 0), (1, 0)))
    straight = _norm(end - start)
    planar = np.sum(arc + straight, axis=1, keepdims=True)
    height = points[:, -1:, 2] - points[:, :1, 2]
    slope = np.where(planar > 1e-15, height / np.where(planar > 1e-15, planar, 1), 0)
    arrival = np.cumsum(arc + straight, axis=1)
    departure = np.pad(arrival[:, :-1], ((0, 0), (1, 0))) + arc
    env = np.arange(d.nenv)[:, None]

    def endpoint(xy, cumulative, index):
        local = np.concatenate((xy, (points[:, :1, 2] + slope * cumulative)[..., None]), axis=-1)
        point = np.einsum('ekj,eij->eki', local, frame) + origin
        point = np.where(((index == 0) | (index == bodies.size - 1))[..., None], world[env, index], point)
        ordered = np.zeros_like(world)
        ordered[env, index] = point
        jac, _ = _support.jac(m, d, ordered, bodies)
        return point, jac[env, index]

    prev, nxt = seq[:, :-1], seq[:, 1:]
    first, jac0 = endpoint(start, departure, prev)
    last, jac1 = endpoint(end, arrival, nxt)
    delta = last - first
    length = _norm(delta)
    tiny = length < 1e-15
    tangent = np.concatenate((direction, np.broadcast_to(slope, length.shape)[..., None]), axis=-1)
    tangent = np.einsum('ekj,eij->eki', tangent, frame) / np.hypot(1, slope)[..., None]
    vec = np.where(tiny[..., None], tangent, delta / np.where(tiny, 1, length)[..., None])
    moment = np.where(mask[prev] ^ mask[nxt], np.einsum('ekvi,eki->ekv', jac1 - jac0, vec), 0)
    return np.sum(length + arc * np.hypot(1, slope), axis=1), np.sum(moment, axis=1)
