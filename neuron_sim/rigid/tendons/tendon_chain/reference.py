# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py, mjx/mujoco/mjx/_src/smooth.py, src/engine/engine_util_misc.c (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops. batched tendon lengths and moments. masked funnel verification.
"""Cylinder chain wrapping in the plane of the first cylinder."""

import numpy as np

from neuron_sim.primitives.support import reference as _support
from neuron_sim.rigid.tendons.tendon_wrap.reference import _angle, _dot, _normalize


def _norm(vector):
    return np.hypot.reduce(vector, axis=-1)


def _sweep(center, start, end):
    return _angle(start - center, end - center)


def _clear(center, radius, start, end):
    edge, offset = end - start, center - start
    square = _dot(edge, edge)
    frac = np.clip(_dot(offset, edge) / np.where(square > 0, square, 1), 0, 1)
    nearest = offset - frac[..., None] * edge
    return _dot(nearest, nearest) >= radius * radius


def _tangents(center, radius, orient):
    delta = center[:, None] - center[:, :, None]
    dist = _norm(delta)
    signed = orient * radius
    offset = signed[:, None] - signed[None, :]
    far = dist > 1e-15
    ratio = np.where(far, np.clip(offset, -dist, dist) / np.where(far, dist, 1),
                     np.where(offset < 0, dist.dtype.type(-1), dist.dtype.type(1)))
    phi = np.arctan2(delta[..., 1], delta[..., 0]) + np.arcsin(ratio)
    direction = np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    normal = np.stack((direction[..., 1], -direction[..., 0]), axis=-1)
    start = center[:, :, None] + signed[:, None, None] * normal
    end = center[:, None] + signed[None, :, None] * normal
    pinch = (np.abs(ratio) >= 1) & (orient[:, None] * orient < 0)
    common = (center[:, :, None] * radius[None, :, None] + center[:, None] * radius[:, None, None])
    common /= np.where(pinch, radius[:, None] + radius, 1)[..., None]
    return np.where(pinch[..., None], common, start), np.where(pinch[..., None], common, end), direction


def _compact(nodes):
    """Stable active-first order; the kernel must produce the same order by prefix-sum compaction."""
    return np.argsort(nodes == 0, axis=1, kind='stable')


def _funnel(local, keep, lifted):
    """C's two queues of locally oriented nodes, with a separate apex per environment."""
    nenv, count = keep.shape
    env = np.arange(nenv)
    queues = np.zeros((nenv, 2, count + 2), dtype=int)
    head = np.zeros((nenv, 2), dtype=int)
    tail = np.zeros_like(head)
    apex = np.zeros(nenv, dtype=int)
    path = np.zeros((nenv, count + 2), dtype=int)
    for slot in range(count + 1):
        node = local[:, slot]
        side = (node % 2 == 0).astype(int)
        enabled = keep[:, slot] if slot < count else True
        first, last = head[env, side], tail[env, side]
        for _ in range(slot):
            tip = queues[env, side, np.maximum(last - 1, 0)]
            prev = np.where(last > first + 1, queues[env, side, np.maximum(last - 2, 0)], apex)
            last -= enabled & (last > first) & lifted(tip, prev, node)
        other = 1 - side
        cursor = head[env, other]
        for _ in range(slot):
            tip = queues[env, other, cursor]
            advance = enabled & (last == first) & (cursor < tail[env, other]) & ~lifted(tip, apex, node)
            apex = np.where(advance, tip, apex)
            pos = (tip + 1) // 2
            path[env, pos] = np.where(advance, tip, path[env, pos])
            cursor += advance
        head[env, other] = cursor
        queues[env, side, last] = node
        tail[env, side] = last + enabled
    for slot in range(count + 1):
        node = queues[:, 0, slot]
        pos = (node + 1) // 2
        path[env, pos] = np.where((head[:, 0] <= slot) & (slot < tail[:, 0]), node, path[env, pos])
    return path[:, 1:-1]


def _dp(valid, distance, incoming, outgoing, radius, orient):
    """Shortest valid sequence of oriented tangent pieces; arg stores the predecessor node."""
    nenv, size, _ = valid.shape
    env = np.arange(nenv)
    limit = distance.dtype.type(1e10)
    best = np.full_like(distance, limit)
    arg = np.zeros(valid.shape, dtype=int)
    best[:, 0] = np.where(valid[:, 0], distance[:, 0], limit)
    for mid in range(1, size - 1):
        angle = outgoing[:, None, mid, :] - incoming[:, :, mid, None]
        score = best[:, :, mid, None] + radius[mid] * np.abs(angle) + distance[:, None, mid]
        score = np.where(valid[:, None, mid] & (orient[mid] * angle >= -1e-15) & (score < limit), score, limit)
        best[:, mid] = np.min(score, axis=1)
        arg[:, mid] = np.argmin(score, axis=1)
    prev = np.argmin(best[:, :, -1], axis=1)
    found = best[env, prev, -1] < limit
    end = np.full(nenv, size - 1)
    path = np.zeros((nenv, size // 2), dtype=int)
    for _ in range(size // 2 - 1):
        path[env, (prev + 1) // 2] = prev
        end, prev = prev, arg[env, prev, end]
    return found, path[:, 1:]


def _wrap_chain(points, side, graph):
    """Select the verified funnel, full DAG, restricted DAG, or all touchable circles, in that order."""
    elem, orient, radii = graph.elem, graph.orient, graph.radius
    radius = radii[1:-1:2]
    center = points[:, 1:-1]
    count = radius.size
    poly = points.copy()
    poly[:, 1:-1] += radius[:, None] * _normalize(side - center)
    sweep = _sweep(center[:, :, None], poly[:, None, :-1], poly[:, None, 1:])
    pre = np.pad(np.cumsum(sweep, axis=2), ((0, 0), (0, 0), (1, 0)))
    idx = graph.circle
    local = np.where(pre[:, idx, idx + 2] > pre[:, idx, idx], 2 * idx + 1, 2 * idx + 2)
    local = np.pad(local, ((0, 0), (0, 1)), constant_values=elem.size - 1)
    dist = _norm(center[:, :, None] - center[:, None])
    contained = (dist + radius[:, None] <= radius) & graph.contains_tiebreak
    keep = ((radius >= 1e-15) & (_norm(center - points[:, :1]) >= radius)
            & (_norm(center - points[:, -1:]) >= radius) & ~np.any(contained, axis=2))
    nodes, guide = points[:, elem], poly[:, elem]
    start, end, direction = _tangents(nodes, radii, orient)
    enabled = np.pad(keep, ((0, 0), (1, 1)), constant_values=True)[:, elem]
    valid = enabled[:, :, None] & enabled[:, None] & graph.forward
    between = valid.copy()
    env = np.arange(points.shape[0])
    winding = pre[:, :, elem]

    def check(origin, rad, first, last, guide0, guide1, wind):
        turn = _sweep(origin, guide0, first) + _sweep(origin, first, last) + _sweep(origin, last, guide1)
        return _clear(origin, rad, first, last) & (np.abs(turn - wind) < np.pi)

    def lifted(node, prev, nxt):
        circle = graph.node_circle[node]
        return check(center[env, circle], radius[circle], start[env, prev, nxt], end[env, prev, nxt],
                     guide[env, prev], guide[env, nxt], winding[env, circle, nxt] - winding[env, circle, prev])

    for circle in range(count):
        clear = check(center[:, circle, None, None], radius[circle], start, end, guide[:, :, None], guide[:, None],
                      winding[:, circle, None, :] - winding[:, circle, :, None])
        relevant = keep[:, circle, None, None] & (elem[:, None] != circle + 1) & (elem != circle + 1)
        valid &= clear | ~relevant
        between &= clear | ~(relevant & (elem[:, None] < circle + 1) & (circle + 1 < elem))

    wind = winding[:, graph.node_circle]
    incoming = wind.swapaxes(1, 2) + (_sweep(nodes[:, None], guide[:, :, None], start)
                                      + _sweep(nodes[:, None], start, end))
    outgoing = wind - (_sweep(nodes[:, :, None], start, end) + _sweep(nodes[:, :, None], end, guide[:, None]))

    def pieces(path):
        """Pack sites and active oriented nodes, repeating the end site in unused slots."""
        order = _compact(path)
        packed = np.take_along_axis(path, order, axis=1)
        seq = np.pad(np.where(packed != 0, packed, elem.size - 1), ((0, 0), (1, 1)))
        seq[:, -1] = elem.size - 1
        batch = env[:, None]
        prev, nxt = seq[:, :-1], seq[:, 1:]
        angle = outgoing[batch, prev[:, 1:], nxt[:, 1:]] - incoming[batch, prev[:, :-1], nxt[:, :-1]]
        angle = np.where(packed != 0, angle, 0)
        consistent = (np.all(valid[batch, prev, nxt] | (prev == nxt), axis=1)
                      & np.all(orient[packed] * angle >= -1e-15, axis=1))
        return seq, angle, consistent

    funnel = _funnel(local, keep, lifted)
    consistent = pieces(funnel)[2]
    distance = _norm(end - start)
    found, all_path = _dp(valid, distance, incoming, outgoing, radii, orient)
    partial, inner_path = _dp(between, distance, incoming, outgoing, radii, orient)
    fallback = np.where(keep, local[:, :-1], 0)
    path = np.where(consistent[:, None], funnel, np.where(found[:, None], all_path,
                    np.where(partial[:, None], inner_path, fallback)))
    seq, angle, _ = pieces(path)
    edge = env[:, None], seq[:, :-1], seq[:, 1:]
    return elem[seq], start[edge], end[edge], direction[edge], radii[seq[:, 1:-1]] * np.abs(angle)


def length_moment(m, d, sites, geom, side, bodies, mask, graph):
    """Unroll the planar path in z and project each straight piece onto its endpoint Jacobians."""
    origin = d.geom_xpos[:, geom[:1]]
    frame = d.geom_xmat[:, geom[0]]
    world = np.concatenate((d.site_xpos[:, sites[:1]], d.geom_xpos[:, geom], d.site_xpos[:, sites[1:]]), axis=1)
    points = np.einsum('eki,eij->ekj', world - origin, frame)
    guide = np.einsum('eki,eij->ekj', d.site_xpos[:, side] - origin, frame)
    seq, start, end, direction, arc = _wrap_chain(points[..., :2], guide[..., :2], graph)
    straight = _norm(end - start)
    arc = np.pad(arc, ((0, 0), (1, 0)))
    planar = np.sum(straight + arc, axis=1, keepdims=True)
    slope = np.where(planar > 1e-15, (points[:, -1:, 2] - points[:, :1, 2]) / np.where(planar > 1e-15, planar, 1), 0)
    stretch = np.hypot(1, slope)
    arrival = np.cumsum(arc + straight, axis=1)
    departure = np.pad(arrival[:, :-1], ((0, 0), (1, 0))) + arc

    def unroll(xy, cumulative):
        loc = np.concatenate((xy, (points[:, :1, 2] + slope * cumulative)[..., None]), axis=-1)
        return np.einsum('ekj,eij->eki', loc, frame) + origin

    prev, nxt = seq[:, :-1], seq[:, 1:]
    point0 = np.where((prev == 0)[..., None], world[:, :1], unroll(start, departure))
    point1 = np.where((nxt == bodies.size - 1)[..., None], world[:, -1:], unroll(end, arrival))
    delta = point1 - point0
    distance = _norm(delta)
    tangent = np.concatenate((direction, np.broadcast_to(slope, distance.shape)[..., None]), axis=-1)
    tangent /= stretch[..., None]
    tangent = np.einsum('ekj,eij->eki', tangent, frame)
    vec = np.where((distance < 1e-15)[..., None], tangent, delta / np.where(distance < 1e-15, 1, distance)[..., None])
    env = np.arange(d.nenv)[:, None]

    def jacobian(point, index):
        ordered = np.zeros_like(world)
        ordered[env, index] = point
        jac, _ = _support.jac(m, d, ordered, bodies)
        return jac[env, index]

    diff = jacobian(point1, nxt) - jacobian(point0, prev)
    moment = np.where(mask[prev] ^ mask[nxt], np.einsum('ekvi,eki->ekv', diff, vec), 0)
    return np.sum(np.where(prev != nxt, distance, 0) + arc * stretch, axis=1), np.sum(moment, axis=1)
