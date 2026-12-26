"""Static oriented tangent graph for resident, independently moving cylinder chains."""

from math import pi

import numpy as np

from neuron_sim.primitives.vector_math.kernel import emit_mat_t_vec, emit_mat_vec, emit_site_jac
from neuron_sim.rigid.tendons.tendon_wrap.kernel import _Plane
from neuron_sim.primitives.prim_trig import emit_atan2


class _Work(_Plane):
    def __init__(self, cx):
        super().__init__(cx)
        self.constants = {}

    def const(self, like, value):
        key = like.shape, float(value)
        if key not in self.constants:
            self.constants[key] = self.op('fill', like, float(value))
        return self.constants[key]

    def pack(self, values):
        result = self.own(self.cx.temp(len(values), values[0].shape[1]))
        for row, value in enumerate(values):
            self.cx.issue('copy', result.rows(row, 1), value)
        return result

    def numbers(self, values):
        result = self.own(self.cx.temp(len(values), 1))
        for row, value in enumerate(values):
            target = result.rows(row, 1)
            self.cx.issue('fill', target, target, float(value))
        return result

    def norm(self, vector):
        return self.root(self.dot(vector, vector))

    def sweep(self, center, first, last):
        return self.angle(self.diff(first, center), self.diff(last, center))

    def xy(self, rows):
        tile = self.pack(rows)
        return tile.cols(0), tile.cols(1)

    def le(self, first, last):
        return self.invert(self.gt(first, last))

    def same(self, first, last):
        return self.op('le', self.op('abs', self.sub(first, last)), 0.)

    def pick(self, masks, values):
        result = values[0]
        for mask, value in zip(masks[1:], values[1:], strict=True):
            result = self.choose(mask, value, result)
        return result


def _tangents(work, centers, ends, graph, left, right):
    rad0, rad1 = graph.radius[left], graph.radius[right]
    signed = graph.orient * graph.radius
    opposite = graph.orient[left] * graph.orient[right] < 0
    signed0, signed1 = work.numbers(signed[left]), work.numbers(signed[right])
    delta = work.diff(ends, centers)
    dist = work.norm(delta)
    offset = work.numbers(signed[left] - signed[right])
    good = work.gt(dist, work.const(dist, 1e-15))
    ratio = work.mul(offset, work.inv(work.choose(good, dist, 1.)))
    ratio = work.choose(good, ratio, work.choose(work.op('lt', offset, 0.), work.const(offset, -1), 1.))
    ratio = work.choose(work.op('ge', ratio, 1.), work.const(ratio, 1.), work.floor(ratio, -1.))
    angle = work.add(work.own(emit_atan2(work.cx, delta[1], delta[0])), work.asin(ratio))
    sine, cosine = work.sincos(angle)
    normal = sine, work.op('neg', cosine)
    pinch = work.mul(work.op('ge', work.op('abs', ratio), 1.), work.numbers(opposite))
    inv = work.numbers([1. / total if flag and total > 0 else 1.
                        for total, flag in zip(rad0 + rad1, opposite, strict=True)])
    rad0, rad1 = work.numbers(rad0), work.numbers(rad1)
    common = [work.mul(work.add(work.mul(start, rad1), work.mul(end, rad0)), inv)
              for start, end in zip(centers, ends, strict=True)]

    def contact(point, signed):
        return tuple(work.choose(pinch, mid, work.add(base, work.mul(signed, unit)))
                     for mid, base, unit in zip(common, point, normal, strict=True))
    return contact(centers, signed0), contact(ends, signed1), (cosine, sine)


def _graph(work, points, guides, graph):
    """Emit tangents for every forward edge in parallel; test each against each circle."""
    elem = graph.elem
    edges = list(zip(*np.nonzero(graph.forward), strict=True))
    left, right = np.asarray(edges).T
    first, last = elem[left], elem[right]
    count = len(guides)
    radii = graph.radius[1:-1:2]
    xy = [(point.cols(0), point.cols(1)) for point in points]
    zero = work.const(xy[0][0], 0)
    one = work.const(zero, 1)
    poly = [points[0].cols(0, 2)]
    keep = [one]
    for idx, radius in enumerate(radii):
        center = xy[idx + 1]
        direction = work.unit(work.diff((guides[idx].cols(0), guides[idx].cols(1)), center))
        poly.append(work.stack([work.add(base, work.op('scale', change, float(radius)))
                             for base, change in zip(center, direction, strict=True)]))
        active = work.const(zero, radius >= 1e-15)
        for endpoint in (xy[0], xy[-1]):
            active = work.mul(active, work.op('ge', work.norm(work.diff(center, endpoint)), float(radius)))
        for other in np.flatnonzero(graph.contains_tiebreak[idx]):
            dist = work.op('offset', work.norm(work.diff(center, xy[other + 1])), float(radius))
            active = work.mul(active, work.invert(work.op('le', dist, float(radii[other]))))
        keep.append(active)
    keep.append(one)
    poly.append(points[-1].cols(0, 2))

    def gather(table, indices):
        return work.xy([table[idx] for idx in indices])
    start, end, direction = _tangents(work, gather(points, first), gather(points, last), graph, left, right)
    guide0, guide1 = gather(poly, first), gather(poly, last)
    delta = work.diff(end, start)
    square = work.dot(delta, delta)
    inverse = work.inv(work.choose(work.gt(square, work.const(square, 0.)), square, 1.))
    full = work.mul(work.pack([keep[idx] for idx in first]), work.pack([keep[idx] for idx in last]))
    inner = full
    checks, positive, incoming, outgoing = [], [], [], []
    for idx, radius in enumerate(radii, 1):
        sub = _Work(work.cx)
        center = xy[idx]
        prefix = [zero]
        ring = [(point.cols(0), point.cols(1)) for point in poly]
        for source, dest in zip(ring[:-1], ring[1:], strict=True):
            prefix.append(sub.add(prefix[-1], sub.sweep(center, source, dest)))
        positive.append(work.gt(prefix[idx + 1], prefix[idx - 1]))
        center = gather(points, [idx] * len(edges))
        wind0, wind1 = (sub.pack([prefix[row] for row in ids]) for ids in (first, last))
        entering, crossing, leaving = (sub.sweep(center, source, dest) for source, dest in
                                       ((guide0, start), (start, end), (end, guide1)))
        inc, out = sub.add(wind0, sub.add(entering, crossing)), sub.sub(wind1, sub.add(crossing, leaving))
        incoming.append(inc)
        outgoing.append(out)
        offset = sub.diff(center, start)
        frac = sub.mul(sub.dot(offset, delta), inverse)
        frac = sub.choose(sub.op('le', frac, 1.), sub.floor(frac, 0.), 1.)
        nearest = sub.diff(offset, [sub.mul(frac, step) for step in delta])
        clear = sub.op('ge', sub.dot(nearest, nearest), float(radius * radius))
        turn = sub.sub(sub.add(sub.add(entering, crossing), leaving), sub.sub(wind1, wind0))
        check = sub.mul(clear, sub.op('lt', sub.op('abs', turn), pi))
        checks.append(check)
        for broad in (True, False):
            relevant = ((first != idx) & (last != idx)) if broad else ((first < idx) & (idx < last))
            mask = sub.pack([keep[idx] if flag else zero for flag in relevant])
            value = work.mul(full if broad else inner, sub.either(sub.invert(mask), check))
            if broad:
                full = value
            else:
                inner = value
        sub.finish(inc, out, check)
        for tile in (inc, out, check):
            work.own(tile)
    distance = work.root(square)
    rows = {edge: row for row, edge in enumerate(edges)}
    def view(table, edge):
        return table.rows(rows[edge], 1)
    inc = {edge: view(incoming[elem[edge[1]] - 1], edge) for edge in edges if elem[edge[1]] <= count}
    out = {edge: view(outgoing[elem[edge[0]] - 1], edge) for edge in edges if elem[edge[0]]}
    return (rows, inc, out, [dict(zip(edges, [tile.rows(row, 1) for row in range(len(edges))], strict=True))
                             for tile in (full, inner, distance, *checks)], keep, positive,
            [work.stack(pair) for pair in (start, end, direction)])


def _funnel(work, graph, checks, keep, positive, zero, one):
    """Keep one membership bit per circle; scan the two implicit queues from opposite ends."""
    count = len(positive)
    end = count + 1
    sides = [one, *positive, one]
    def nodes(idx):
        if idx in (0, end):
            return (0 if idx == 0 else len(graph.elem) - 1,)
        return (2 * idx - 1, 2 * idx)
    def lifted(tip, prev, nxt):
        result = zero
        for idx in range(tip):
            values = []
            for src in nodes(idx):
                opts = [checks[tip - 1][src, dst] for dst in nodes(nxt)]
                values.append(opts[0] if len(opts) == 1 else work.choose(sides[nxt], *opts))
            value = values[0] if len(values) == 1 else work.choose(sides[idx], *values)
            result = work.choose(prev[idx], value, result)
        return result
    queued = [zero] * (end + 1)
    path = [zero] * (end + 1)
    apex = [one] + [zero] * end
    for nxt in range(1, end + 1):
        same = [zero] + [work.same(sides[idx], sides[nxt]) for idx in range(1, nxt)]
        pop = keep[nxt]
        for tip in range(nxt - 1, 0, -1):
            own = work.mul(queued[tip], same[tip])
            prev = list(apex[:tip])
            for idx in range(1, tip):
                member = work.mul(queued[idx], same[idx])
                prev = [work.choose(member, one if pos == idx else zero, old) for pos, old in enumerate(prev)]
            remove = work.mul(pop, lifted(tip, prev, nxt))
            queued[tip] = work.mul(queued[tip], work.invert(work.mul(own, remove)))
            pop = work.mul(pop, work.either(work.invert(own), remove))
        advance = pop
        for tip in range(1, nxt):
            other = work.mul(queued[tip], work.invert(same[tip]))
            passed = work.mul(advance, work.invert(lifted(tip, apex, nxt)))
            take = work.mul(other, passed)
            queued[tip] = work.mul(queued[tip], work.invert(take))
            path[tip] = work.either(path[tip], take)
            apex = [work.choose(take, one if pos == tip else zero, old) for pos, old in enumerate(apex)]
            advance = work.mul(advance, work.either(work.invert(other), passed))
        queued[nxt] = keep[nxt]
    return [work.either(path[idx], work.mul(queued[idx], sides[idx])) for idx in range(1, end)]


def _dp(work, graph, valid, distance, inc, out, zero):
    """Minimize length per directed edge, carrying the winning predecessor's path."""
    limit = work.const(zero, 1e10)
    best, paths = {}, {}
    count = len(graph.circle)
    for edge, straight in distance.items():
        mid, nxt = edge
        cost = limit
        path = [zero] * count
        if mid == 0:
            cost = work.choose(valid[edge], straight, limit)
        else:
            for prev in range(mid):
                old = prev, mid
                if old not in best:
                    continue
                angle = work.sub(out[edge], inc[old])
                forward = work.op('ge', work.op('scale', angle, float(graph.orient[mid])), -1e-15)
                arc = work.op('scale', work.op('abs', angle), float(graph.radius[mid]))
                score = work.add(work.add(best[old], arc), straight)
                take = work.mul(work.mul(valid[edge], forward), work.gt(cost, score))
                cost = work.choose(take, score, cost)
                for idx in range(graph.elem[mid] - 1):
                    path[idx] = work.choose(take, paths[old][idx], path[idx])
            path[graph.elem[mid] - 1] = work.const(zero, mid)
        best[edge], paths[edge] = cost, path
    score, result = limit, [zero] * count
    for edge, cost in best.items():
        if edge[1] == len(graph.elem) - 1:
            take = work.gt(score, cost)
            score = work.choose(take, cost, score)
            result = [work.choose(take, new, old) for new, old in zip(paths[edge], result, strict=True)]
    return work.gt(limit, score), result


def _compact(work, path, zero, end):
    """Scatter valid oriented nodes to their exclusive prefix ranks, padding with the end site."""
    packed = [end] * len(path)
    rank = zero
    for node in path:
        active = work.gt(node, zero)
        for idx in range(len(path)):
            take = work.mul(active, work.same(rank, work.const(zero, idx)))
            packed[idx] = work.choose(take, node, packed[idx])
        rank = work.add(rank, active)
    return packed


def _pieces(work, graph, path, inc, out, valid, zero, one):
    end = work.const(zero, len(graph.elem) - 1)
    seq = [zero, *_compact(work, path, zero, end), end]
    matches = {(slot, node): work.same(value, work.const(zero, node))
               for slot, value in enumerate(seq) for node in range(len(graph.elem))
               if slot <= graph.elem[node]}
    enabled = {}
    legal = one
    entry, exit_angle = [zero] * len(path), [zero] * len(path)
    for edge, allowed in valid.items():
        src, dst = edge
        mask = zero
        for slot in range(len(seq) - 1):
            if slot > graph.elem[src] or slot + 1 > graph.elem[dst]:
                continue
            pair = work.mul(matches[slot, src], matches[slot + 1, dst])
            mask = work.either(mask, pair)
        enabled[edge] = mask
        legal = work.mul(legal, work.either(work.invert(mask), allowed))
        if edge in inc:
            idx = graph.elem[dst] - 1
            entry[idx] = work.choose(mask, inc[edge], entry[idx])
        if edge in out:
            idx = graph.elem[src] - 1
            exit_angle[idx] = work.choose(mask, out[edge], exit_angle[idx])
    arcs = [zero]
    for idx, node in enumerate(path):
        angle = work.sub(exit_angle[idx], entry[idx])
        oriented = work.choose(work.same(node, work.const(zero, 2 * idx + 1)), angle, work.op('neg', angle))
        legal = work.mul(legal, work.op('ge', oriented, -1e-15))
        arcs.append(work.op('scale', work.op('abs', angle), float(graph.radius[2 * idx + 1])))
    return legal, enabled, arcs


def emit(cx, model, chain):
    """Accumulate one static chain into the caller's resident tendon length and moment."""
    tendon, divisor, sites, geom, side, bodies, dofs, graph = chain
    work = _Work(cx)
    def field(name, row):
        return cx.fields[name].rows(int(row), 1)
    world = [field('site_xpos', sites[0]), *(field('geom_xpos', idx) for idx in geom), field('site_xpos', sites[1])]
    origin, frame = world[1], field('geom_xmat', geom[0])
    def local(point):
        return work.own(emit_mat_t_vec(cx, frame, work.sub(point, origin)))
    points = [local(point) for point in world]
    guides = [local(field('site_xpos', idx)) for idx in side]
    rows, inc, out, tables, keep, positive, segments = _graph(work, points, guides, graph)
    valid, between, distance, *checks = tables
    zero = work.const(points[0].cols(0), 0)
    one = work.const(zero, 1)
    nodes = [work.choose(sign, work.const(zero, 2 * idx + 1), 2 * idx + 2) for idx, sign in enumerate(positive)]
    touched = _funnel(work, graph, checks, keep, positive, zero, one)
    funnel = [work.choose(mask, node, 0.) for mask, node in zip(touched, nodes, strict=True)]
    consistent = _pieces(work, graph, funnel, inc, out, valid, zero, one)[0]
    path = [work.choose(mask, node, 0.) for mask, node in zip(keep[1:-1], nodes, strict=True)]
    for allowed in (between, valid):
        found, choice = _dp(work, graph, allowed, distance, inc, out, zero)
        path = [work.choose(found, new, old) for new, old in zip(choice, path, strict=True)]
    path = [work.choose(consistent, new, old) for new, old in zip(funnel, path, strict=True)]
    _, active, arcs = _pieces(work, graph, path, inc, out, valid, zero, one)
    depart, planar = [], zero
    for idx, arc in enumerate(arcs):
        planar = work.add(planar, arc)
        depart.append(planar)
        for edge, length in distance.items():
            if graph.elem[edge[0]] == idx:
                planar = work.add(planar, work.choose(active[edge], length, 0.))
    good = work.gt(planar, work.const(zero, 1e-15))
    dz = work.sub(points[-1].cols(2), points[0].cols(2))
    slope = work.choose(good, work.mul(dz, work.inv(work.choose(good, planar, 1.))), 0.)
    stretch = work.root(work.add(one, work.mul(slope, slope)))
    total = zero
    for arc in arcs:
        total = work.add(total, work.mul(arc, stretch))
    target = field('ten_length', tendon)
    scale = float(1. / divisor)

    def unroll(sub, xy, cumulative):
        height = sub.add(points[0].cols(2), sub.mul(slope, cumulative))
        loc = sub.stack((xy.cols(0), xy.cols(1), height))
        return sub.add(sub.own(emit_mat_vec(cx, frame, loc)), origin)

    groups = {}
    for edge in rows:
        groups.setdefault(tuple(graph.elem[node] for node in edge), []).append(edge)
    inverse_stretch = work.inv(stretch)
    for (left, right), edges in groups.items():
        sub = _Work(cx)
        masks = [active[edge] for edge in edges]
        xy_masks = [sub.stack((mask, mask)) for mask in masks]
        start, end, direction = (sub.pick(xy_masks, [tile.rows(rows[edge], 1) for edge in edges]) for tile in segments)
        near = world[0] if left == 0 else unroll(sub, start, depart[left])
        if right == len(bodies) - 1:
            far = world[-1]
        else:
            straight = sub.pick(masks, [distance[edge] for edge in edges])
            far = unroll(sub, end, sub.add(depart[left], straight))
        enabled = active[edges[0]]
        for edge in edges[1:]:
            enabled = sub.either(enabled, active[edge])
        delta = sub.sub(far, near)
        diff = tuple(delta.cols(col) for col in range(3))
        length = sub.norm(diff)
        cx.issue('add', total, total, sub.choose(enabled, length, 0.))
        exclusive = np.flatnonzero(dofs[left] ^ dofs[right])
        if len(exclusive):
            short = sub.op('lt', length, 1e-15)
            inverse = sub.inv(sub.choose(short, one, length))
            tangent = sub.stack(tuple(sub.mul(value, inverse_stretch) for value in
                                      (direction.cols(0), direction.cols(1), slope)))
            tangent = sub.own(emit_mat_vec(cx, frame, tangent))
            unit = tuple(sub.choose(short, tangent.cols(col), sub.mul(diff[col], inverse)) for col in range(3))
            args = model, cx.fields['cdof'], cx.fields['subtree_com']
            jac0 = sub.own(emit_site_jac(cx, *args, near, [bodies[left]]))
            jac1 = sub.own(emit_site_jac(cx, *args, far, [bodies[right]]))
            for dof in map(int, exclusive):
                jac = sub.sub(jac1.rows(dof, 1), jac0.rows(dof, 1))
                dot = sub.dot(unit, tuple(jac.cols(col) for col in range(3)))
                dst = field('ten_J', tendon).cols(dof)
                cx.issue('add', dst, dst, sub.choose(enabled, sub.op('scale', dot, scale), 0.))
        sub.finish()
    cx.issue('add', target, target, work.op('scale', total, scale))
    work.finish()
