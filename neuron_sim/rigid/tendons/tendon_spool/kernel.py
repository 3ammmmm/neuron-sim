"""Hinge-predicted drum winding with optional oriented idler tangents."""

from math import pi, tau

import numpy as np

from neuron_sim.rigid.tendons.tendon_chain import kernel as chain
from neuron_sim.primitives.vector_math.kernel import emit_mat_t_vec, emit_mat_vec, emit_site_jac


def _xy(tile):
    return tile.cols(0), tile.cols(1)


def _round_turns(work, value):
    """Round finite float32 turns away from zero at ties, saturating as a C int.

    Adding 2**23 to a smaller magnitude rounds to unit spacing under RNE.
    Larger float32 magnitudes are already integral.
    """
    magnitude = work.op('abs', value)
    small = work.op('lt', magnitude, 2.**23)
    fraction = work.choose(small, magnitude, 0.)
    nearest = work.op('offset', work.op('offset', fraction, 2.**23), -2.**23)
    tie = work.op('ge', work.sub(fraction, nearest), .5)
    integer = work.choose(small, work.add(nearest, tie), magnitude)
    integer = work.choose(work.op('le', integer, 2.**31), integer, 2.**31)
    return work.choose(work.op('lt', value, 0.), work.op('neg', integer), integer)


def _paid_graph(work, points, guides, graph, drum):
    """Trace from the anchor, but measure the guide polyline from the drum center."""
    edges = list(zip(*np.nonzero(graph.forward), strict=True))
    left, right = np.asarray(edges).T
    first, last = graph.elem[left], graph.elem[right]
    radii = graph.radius[1:-1:2]
    zero = work.const(points[0].cols(0), 0.)
    one = work.const(zero, 1.)
    poly, keep = [drum], [one]
    for idx, radius in enumerate(radii):
        center = _xy(points[idx + 1])
        unit = work.unit(work.diff(_xy(guides[idx]), center))
        poly.append(work.stack([work.add(base, work.op('scale', delta, float(radius)))
                                for base, delta in zip(center, unit, strict=True)]))
        active = work.const(zero, radius >= 1e-15)
        for endpoint in (points[0], points[-1]):
            active = work.mul(active, work.op('ge', work.norm(work.diff(center, _xy(endpoint))), float(radius)))
        for other in np.flatnonzero(graph.contains_tiebreak[idx]):
            dist = work.norm(work.diff(center, _xy(points[other + 1])))
            active = work.mul(active, work.invert(work.op('le', work.op('offset', dist, float(radius)),
                                                        float(radii[other]))))
        keep.append(active)
    keep.append(one)
    poly.append(points[-1])

    def gather(items, indices):
        return work.xy([items[index].cols(0, 2) for index in indices])

    start, end, direction = chain._tangents(work, gather(points, first), gather(points, last), graph, left, right)
    guide0, guide1 = gather(poly, first), gather(poly, last)
    delta = work.diff(end, start)
    square = work.dot(delta, delta)
    inverse = work.inv(work.choose(work.gt(square, work.const(square, 0.)), square, 1.))
    full = work.mul(work.pack([keep[idx] for idx in first]), work.pack([keep[idx] for idx in last]))
    inner = full
    checks, positive, incoming, outgoing = [], [], [], []
    for idx, radius in enumerate(radii, 1):
        prefix = [zero]
        center = _xy(points[idx])
        for source, dest in zip(poly[:-1], poly[1:], strict=True):
            prefix.append(work.add(prefix[-1], work.sweep(center, _xy(source), _xy(dest))))
        positive.append(work.gt(prefix[idx + 1], prefix[idx - 1]))
        center = gather(points, [idx] * len(edges))
        wind0, wind1 = (work.pack([prefix[row] for row in ids]) for ids in (first, last))
        entering, crossing, leaving = (work.sweep(center, source, dest) for source, dest in
                                       ((guide0, start), (start, end), (end, guide1)))
        incoming.append(work.add(wind0, work.add(entering, crossing)))
        outgoing.append(work.sub(wind1, work.add(crossing, leaving)))
        offset = work.diff(center, start)
        frac = work.mul(work.dot(offset, delta), inverse)
        frac = work.choose(work.op('le', frac, 1.), work.floor(frac, 0.), 1.)
        nearest = work.diff(offset, [work.mul(frac, step) for step in delta])
        clear = work.op('ge', work.dot(nearest, nearest), float(radius * radius))
        turn = work.sub(work.add(work.add(entering, crossing), leaving), work.sub(wind1, wind0))
        check = work.mul(clear, work.op('lt', work.op('abs', turn), pi))
        checks.append(check)
        def allowed(relevant, active, check):
            mask = work.pack([active if flag else zero for flag in relevant])
            return work.either(work.invert(mask), check)
        full = work.mul(full, allowed((first != idx) & (last != idx), keep[idx], check))
        inner = work.mul(inner, allowed((first < idx) & (idx < last), keep[idx], check))
    rows = {edge: row for row, edge in enumerate(edges)}
    inc = {edge: incoming[last[row] - 1].rows(row, 1) for edge, row in rows.items() if last[row] <= len(guides)}
    out = {edge: outgoing[first[row] - 1].rows(row, 1) for edge, row in rows.items() if first[row]}
    tables = [{edge: tile.rows(row, 1) for edge, row in rows.items()}
              for tile in (full, inner, work.root(square), *checks)]
    return rows, inc, out, tables, keep, positive, [work.stack(pair) for pair in (start, end, direction)]


def _path(cx, points, guides, graph, drum=None):
    work = chain._Work(cx)
    zero = work.const(points[0].cols(0), 0.)
    one = work.const(zero, 1.)
    if not guides:
        segments = chain._tangents(work, _xy(points[0]), _xy(points[-1]), graph, [0], [1])
        edge = (one, *(work.stack(pair) for pair in segments))
        work.finish(zero, *edge)
        return [zero], {(0, 1): edge}
    if drum is not None:
        result = _paid_graph(work, points, guides, graph, drum)
    else:
        result = chain._graph(work, points, guides, graph)
    rows, inc, out, tables, keep, positive, segments = result
    valid, between, distance, *checks = tables
    nodes = [work.choose(sign, work.const(zero, 2 * idx + 1), 2 * idx + 2) for idx, sign in enumerate(positive)]
    touched = chain._funnel(work, graph, checks, keep, positive, zero, one)
    funnel = [work.choose(mask, node, 0.) for mask, node in zip(touched, nodes, strict=True)]
    consistent = chain._pieces(work, graph, funnel, inc, out, valid, zero, one)[0]
    path = [work.choose(mask, node, 0.) for mask, node in zip(keep[1:-1], nodes, strict=True)]
    for allowed in (between, valid):
        found, choice = chain._dp(work, graph, allowed, distance, inc, out, zero)
        path = [work.choose(found, new, old) for new, old in zip(choice, path, strict=True)]
    path = [work.choose(consistent, new, old) for new, old in zip(funnel, path, strict=True)]
    _, active, arcs = chain._pieces(work, graph, path, inc, out, valid, zero, one)
    groups = {}
    for edge in rows:
        groups.setdefault(tuple(graph.elem[node] for node in edge), []).append(edge)
    edges = {}
    for key, group in groups.items():
        enabled = zero
        for edge in group:
            enabled = work.either(enabled, active[edge])
        masks = [work.stack((active[edge], active[edge])) for edge in group]
        values = [work.pick(masks, [tile.rows(rows[edge], 1) for edge in group]) for tile in segments]
        edges[key] = (enabled, *(work.op('copy', value) for value in values))
    work.finish(*arcs, *(value for edge in edges.values() for value in edge))
    return arcs, edges


def _select(work, mask, first, second):
    return tuple(work.choose(mask if left.shape[1] == 1 else work.stack((mask, mask)), left, right)
                 for left, right in zip(first, second, strict=True))


def emit(cx, model, spool):
    tendon, divisor, sites, geom, side, bodies, dofs, joint, address, initial, graphs, paid_graph = spool
    work = chain._Work(cx)

    def field(name, row):
        return cx.fields[name].rows(int(row), 1)

    world = [field('site_xpos', sites[0]), *(field('geom_xpos', idx) for idx in geom), field('site_xpos', sites[1])]
    origin, frame = world[1], field('geom_xmat', geom[0])

    def local(point):
        return work.own(emit_mat_t_vec(cx, frame, work.sub(point, origin)))

    points = [local(point) for point in world]
    guides = [local(field('site_xpos', idx)) for idx in side]
    anchor, ref = _xy(points[0]), _xy(points[2])
    angle = work.angle(anchor, ref)
    zero = work.const(angle, 0.)
    one = work.const(angle, 1.)
    axis = field('xaxis', joint)
    alignment = work.dot([frame.cols(idx) for idx in (2, 5, 8)], [axis.cols(idx) for idx in range(3)])
    delta = work.op('offset', cx.fields['qpos'].cols(int(address)), -float(model.qpos0[address]))
    predicted = work.op('offset', delta, float(initial))
    predicted = work.choose(work.op('lt', alignment, 0.), predicted, work.op('neg', predicted))
    turns = _round_turns(work, work.op('scale', work.sub(predicted, angle), 1. / tau))
    wind = work.add(angle, work.op('scale', turns, tau))
    positive = work.gt(wind, zero)

    def path(points, graph, drum=None):
        arcs, edges = _path(cx, points, guides, graph, drum)
        for tile in (*arcs, *(value for edge in edges.values() for value in edge)):
            work.own(tile)
        return arcs, edges

    plus, minus = (path(points[1:], graph) for graph in graphs)
    arcs = _select(work, positive, plus[0], minus[0])
    winding = {key: _select(work, positive, values, minus[1][key]) for key, values in plus[1].items()}
    exits = [edge for (src, _), edge in winding.items() if src == 0]
    contact = work.pick([work.stack((edge[0], edge[0])) for edge in exits], [edge[1] for edge in exits])
    radius = float(graphs[0].radius[0])
    square = work.dot(anchor, anchor)
    good = work.op('ge', square, 1e-15)
    safe = work.choose(good, square, 1.)
    inv = work.inv(safe)
    radicand = work.op('offset', square, -radius**2)
    signed = work.op('scale', work.root(work.floor(radicand, 0.)), radius)
    signed = work.choose(positive, signed, work.op('neg', signed))
    entry = []
    for base, perp in zip(anchor, (work.op('neg', anchor[1]), anchor[0]), strict=True):
        outer = work.mul(inv, work.add(work.op('scale', base, radius**2), work.mul(perp, signed)))
        inner = work.mul(base, work.op('scale', work.inv(work.root(safe)), radius))
        entry.append(work.choose(work.gt(radicand, zero), outer, inner))
    drum_angle = work.sub(work.sub(wind, work.angle(anchor, entry)), work.angle(_xy(contact), ref))
    end_square = work.dot(_xy(points[-1]), _xy(points[-1]))
    valid = work.either(work.invert(winding[0, len(points) - 2][0]), work.op('ge', end_square, radius**2))
    good = work.mul(work.mul(good, valid), work.const(zero, radius >= 1e-15))
    wound = work.mul(good, work.gt(work.choose(positive, drum_angle, work.op('neg', drum_angle)), zero))
    paid_arcs, paid_edges = path([points[0], *points[2:]], paid_graph, points[1])
    drum_arc = work.choose(wound, work.op('scale', work.op('abs', drum_angle), radius), 0.)
    arcs = [zero, drum_arc, *_select(work, wound, arcs[1:], paid_arcs[1:])]
    edges = {(0, 1): (wound, points[0].cols(0, 2), work.stack(entry), work.stack((zero, zero)))}
    for (src, dst), edge in winding.items():
        paid = paid_edges[src, dst]
        if src:
            edges[src + 1, dst + 1] = _select(work, wound, edge, paid)
        else:
            edges[1, dst + 1] = (work.mul(wound, edge[0]), *edge[1:])
            edges[0, dst + 1] = (work.mul(work.invert(wound), paid[0]), *paid[1:])
    _accumulate(work, model, world, frame, points, bodies, dofs, arcs, edges, tendon, float(1. / divisor), zero, one)
    work.finish()


def _accumulate(work, model, world, frame, points, bodies, dofs, arcs, edges, tendon, scale, zero, one):
    cx = work.cx
    depart, planar, distances = [], zero, {}
    for idx, arc in enumerate(arcs):
        planar = work.add(planar, arc)
        depart.append(planar)
        for key, (enabled, start, end, _) in edges.items():
            if key[0] == idx:
                straight = work.norm(work.diff(_xy(end), _xy(start)))
                distances[key] = straight
                planar = work.add(planar, work.choose(enabled, straight, 0.))
    good = work.gt(planar, work.const(zero, 1e-15))
    height = work.sub(points[-1].cols(2), points[0].cols(2))
    slope = work.choose(good, work.mul(height, work.inv(work.choose(good, planar, 1.))), 0.)
    stretch = work.root(work.add(one, work.mul(slope, slope)))
    total = work.op('fill', zero, 0.)
    for arc in arcs:
        cx.issue('add', total, total, work.mul(arc, stretch))
    inverse_stretch = work.inv(stretch)

    def endpoint(sub, idx, xy, cumulative):
        if idx in (0, len(world) - 1):
            return world[idx]
        height = sub.add(points[0].cols(2), sub.mul(slope, cumulative))
        local = sub.stack((*_xy(xy), height))
        return sub.add(sub.own(emit_mat_vec(cx, frame, local)), world[1])

    for (src, dst), (enabled, start, end, direction) in edges.items():
        sub = chain._Work(cx)
        first = endpoint(sub, src, start, depart[src])
        last = endpoint(sub, dst, end, sub.add(depart[src], distances[src, dst]))
        delta = sub.sub(last, first)
        vector = tuple(delta.cols(idx) for idx in range(3))
        length = sub.norm(vector)
        cx.issue('add', total, total, sub.choose(enabled, length, 0.))
        exclusive = np.flatnonzero(dofs[src] ^ dofs[dst])
        if len(exclusive):
            tiny = sub.op('lt', length, 1e-15)
            inverse = sub.inv(sub.choose(tiny, one, length))
            tangent = sub.own(emit_mat_vec(cx, frame, sub.stack((*_xy(direction), slope))))
            unit = [sub.choose(tiny, sub.mul(tangent.cols(idx), inverse_stretch), sub.mul(value, inverse))
                    for idx, value in enumerate(vector)]
            args = model, cx.fields['cdof'], cx.fields['subtree_com']
            jac0 = sub.own(emit_site_jac(cx, *args, first, [bodies[src]]))
            jac1 = sub.own(emit_site_jac(cx, *args, last, [bodies[dst]]))
            for dof in map(int, exclusive):
                jac = sub.sub(jac1.rows(dof, 1), jac0.rows(dof, 1))
                dot = sub.dot(unit, [jac.cols(idx) for idx in range(3)])
                target = cx.fields['ten_J'].rows(tendon, 1).cols(dof)
                cx.issue('add', target, target, sub.choose(enabled, sub.op('scale', dot, scale), 0.))
        sub.finish()
    target = cx.fields['ten_length'].rows(tendon, 1)
    cx.issue('add', target, target, work.op('scale', total, scale))
