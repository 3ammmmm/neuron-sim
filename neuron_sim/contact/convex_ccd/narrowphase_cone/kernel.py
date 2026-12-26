"""Resident cone queries. Feature tables use [P,G,xyz,feature] tiles."""

from math import hypot

import nki.language as nl
import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.hfield.narrowphase_hfield_sphere import kernel as terrain
from neuron_sim.contact.hfield.hfield_box_prism import _columns, _gather
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex.kernel import _first_min
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.contact.core.cone_geometry.static import BINDING, dispatch
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import GeomType

execute_ops = terrain.execute_ops
__all__ = ['BINDING', 'emit', 'emit_support', 'execute_ops']


class _Query(_convex._Work):
    def rows(self, *parts):
        result = self.temp(len(parts), parts[0].shape[1], nl.float32)
        for index, part in enumerate(parts):
            self.cx.issue('copy', result.rows(index, 1), part)
        return result

    def vector(self, tile):
        return self.rows(*(tile.cols(index) for index in range(3)))

    def flatten(self, vector):
        return _columns(self, *(vector.rows(index, 1) for index in range(3)))

    def transform(self, rotation, table):
        return self.rows(*(self.dot(self.vector(rotation.cols(3 * row, 3)), table) for row in range(3)))

    def inverse(self, value):
        live = self.op('greater', self.op('abs', value), self.op('fill', value, 0.))
        return self.own(emit_recip_or(self.cx, value, live, 1., steps=2))

    def sqrt(self, value):
        zero = self.op('le', value, 0.)
        safe = self.choose(zero, self.op('fill', value, 1.), value)
        result = self.extra('convex_sqrt', self.temp(*value.shape), safe)
        self.cx.instructions['Vector'] -= 1
        self.cx.instructions['GpSimd'] += 1
        return self.choose(zero, self.op('fill', value, 0.), result)

    def norm(self, vector):
        return self.sqrt(self.dot(vector, vector))

    def planar(self, vector):
        result = self.op('copy', vector)
        self.cx.issue('fill', result.rows(2, 1), result.rows(2, 1), 0.)
        return result

    def pick(self, scores, *fields):
        mask = _first_min(self, scores, self.op('fill', scores, 1.))
        return tuple(self.sum(self.op('mul', table, mask)) for table in fields)


def emit_support(work, cone, direction):
    """One canonical cone support per direction column, including axial ties."""
    op = work.op
    planar = work.planar(direction)
    length = work.norm(planar)
    apex = op('greater', op('scale', direction.rows(2, 1), float(cone.height)),
              op('scale', length, float(cone.radius)))
    factor = work.choose(apex, op('fill', length, 0.), op('scale', work.inverse(length), float(cone.radius)))
    result = op('mul', planar, factor)
    work.cx.issue('offset', result.rows(2, 1), op('scale', apex, float(cone.height)), -float(cone.height) / 2)
    return result


def _point(parent, cone, point, offset):
    work = _Query(parent.cx)
    op = work.op
    radius, height = float(cone.radius), float(cone.height)
    half, slant = height / 2, hypot(height, radius)
    planar = work.planar(point)
    length = work.norm(planar)
    radial = op('mul', planar, work.inverse(length))
    work.cx.issue('add', radial.rows(0, 1), radial.rows(0, 1), op('le', length, 0.))
    work.keep(length, radial)
    axial = point.rows(2, 1)
    top = op('offset', axial, -half)
    bottom = op('offset', axial, half)
    side = op('scale', op('add', op('scale', length, height), op('scale', top, radius)), 1 / slant)
    base = op('neg', bottom)
    flat = op('greater', base, side)
    normal = op('scale', radial, height / slant)
    work.cx.issue('fill', normal.rows(2, 1), normal.rows(2, 1), radius / slant)
    downward = op('fill', normal, 0.)
    work.cx.issue('fill', downward.rows(2, 1), downward.rows(2, 1), -1.)
    normal = work.choose(flat, downward, normal)
    distance = work.choose(flat, base, side)
    work.keep(length, radial, top, bottom, normal, distance)
    apex = op('greater', op('scale', top, height), op('scale', length, radius))
    excess = op('offset', length, -radius)
    rim = op('mul', op('lt', op('neg', excess), 0.), op('greater', op('scale', excess, radius),
                                                         op('scale', bottom, height)))
    delta = op('sub', point, op('mul', radial, work.choose(apex, op('fill', length, 0.), radius)))
    work.cx.issue('copy', delta.rows(2, 1), work.choose(apex, top, bottom))
    corner = op('add', apex, rim)
    work.keep(delta, corner, normal, distance)
    norm = work.norm(delta)
    normal = work.choose(corner, op('mul', delta, work.inverse(norm)), normal)
    distance = work.choose(corner, norm, distance)
    midpoint = op('sub', point, op('mul', normal, op('scale', op('offset', distance, float(offset)), .5)))
    results = op('offset', distance, -float(offset)), midpoint, normal
    work.keep(*results)
    return tuple(parent.own(tile) for tile in results)


def _rim_parameter(work, radius, planar, foot, radial2, bottom, vertical):
    op = work.op
    bias = op('mul', op('add', bottom, op('mul', foot, vertical)), vertical)
    speed2 = op('add', planar, op('mul', vertical, vertical))
    magnitude = op('abs', bias)
    step = op('mul', op('add', magnitude, op('scale', work.sqrt(planar), radius)), work.inverse(speed2))
    for _ in range(5):
        iteration = _Query(work.cx)
        calc = iteration.op
        square = calc('add', radial2, calc('mul', calc('mul', planar, step), step))
        scale = calc('mul', calc('scale', planar, radius), iteration.inverse(iteration.sqrt(square)))
        derivative = calc('sub', speed2, calc('mul', scale, calc('mul', radial2, iteration.inverse(square))))
        safe = iteration.choose(calc('le', derivative, 0.), calc('fill', derivative, 1.), derivative)
        residual = calc('sub', calc('mul', calc('sub', speed2, scale), step), magnitude)
        step = calc('sub', step, calc('mul', residual, iteration.inverse(safe)))
        iteration.keep(step)
        work.own(step)
    return op('add', foot, work.choose(op('le', bias, 0.), step, op('neg', step)))


def _edge_block(work, cone, start, end, offset, valid):
    op = work.op
    delta = op('sub', end, start)
    flat = work.planar(delta)
    planar = work.dot(flat, flat)
    linear = work.dot(start, flat)
    foot = op('mul', op('neg', linear), work.inverse(planar))
    nearest = op('add', work.planar(start), op('mul', foot, flat))
    vertical = delta.rows(2, 1)
    slope = op('scale', vertical, float(cone.radius / cone.height))
    denom = op('mul', planar, op('sub', planar, op('mul', slope, slope)))
    safe = work.choose(op('le', denom, 0.), op('fill', denom, 1.), denom)
    radial2 = work.dot(nearest, nearest)
    side = op('sub', foot, op('mul', slope, work.sqrt(op('mul', radial2, work.inverse(safe)))))
    half = float(cone.height) / 2
    projection = op('sub', op('scale', vertical, half), work.dot(start, delta))
    apex = op('mul', projection, work.inverse(work.dot(delta, delta)))
    bottom = op('offset', start.rows(2, 1), half)
    base = op('mul', op('neg', bottom), work.inverse(vertical))
    rim = _rim_parameter(work, float(cone.radius), planar, foot, radial2, bottom, vertical)
    bisector = float((hypot(cone.height, cone.radius) + cone.radius) / cone.height)
    intercept = op('offset', op('scale', bottom, -bisector), float(cone.radius))
    rate = op('scale', vertical, bisector)
    quadratic = op('sub', planar, op('mul', rate, rate))
    middle = op('add', linear, op('mul', intercept, rate))
    constant = op('sub', work.dot(start, work.planar(start)), op('mul', intercept, intercept))
    root = work.sqrt(op('sub', op('mul', middle, middle), op('mul', quadratic, constant)))
    numerator = op('sub', work.choose(op('le', middle, 0.), root, op('neg', root)), middle)
    first = op('mul', numerator, work.inverse(quadratic))
    second = op('mul', constant, work.inverse(numerator))
    samples = [start, end]
    for param in (side, apex, base, foot, rim, first, second):
        fraction = work.extra('clamp01', work.temp(*param.shape), param)
        samples.append(op('add', start, op('mul', fraction, delta)))
    points = _columns(work, *samples)
    work.keep(points)
    distance, point, normal = _point(work, cone, points, offset)
    work.keep(distance, point, normal)
    if valid is not None:
        distance = work.choose(_columns(work, *([valid] * len(samples))), distance, CONTACT_INACTIVE_DIST)
    return work.pick(distance, distance, point, normal)


def _edges(parent, cone, start, end, offset=0, valid=None):
    best = None
    block = max(1, 24 // parent.cx.G)
    for first in range(0, start.shape[1], block):
        width = min(block, start.shape[1] - first)
        work = _Query(parent.cx)
        records = _edge_block(work, cone, start.cols(first, width), end.cols(first, width), offset,
                              None if valid is None else valid.cols(first, width))
        if best is not None:
            better = work.op('greater', best[0], records[0])
            records = tuple(work.choose(better, new, old) for new, old in zip(records, best, strict=True))
            for tile in best:
                parent.cx.release(tile)
        work.keep(*records)
        best = records
    return tuple(parent.own(tile) for tile in best)


def _faces(work, cone, polygon, normal):
    op = work.op
    inward = op('neg', normal)
    point = emit_support(work, cone, inward)
    gap = work.dot(normal, op('sub', point, polygon[0]))
    inside = op('fill', gap, 1.)
    for index, vertex in enumerate(polygon):
        side = work.cross(op('sub', polygon[(index + 1) % len(polygon)], vertex), normal)
        inside = op('mul', inside, op('le', work.dot(side, op('sub', point, vertex)), 0.))
    midpoint = op('sub', point, op('mul', op('scale', gap, .5), normal))
    return (gap, midpoint, inward), inside


def _hfield(work, model, pair, relative, rotation):
    op, cx = work.op, work.cx
    field = pair.geometry
    local = op('neg', work.own(_math.emit_mat_t_vec(cx, rotation, work.flatten(relative))))
    params = make_contact_params(model)
    slot = pair.slots.start
    extent = float(pair.bound + params.margin[slot] + params.gap[slot])
    lower, upper = op('offset', local, -extent), op('offset', local, extent)
    grid = terrain.emit_subgrid(work, field, terrain._height_blocks(work, field), lower, upper, pair.window)
    active = op('ge', upper.cols(2), -float(field.hfield_size[3]))
    # The subgrid widens a one-line window, so it can pick an edge cell when the cone lies just
    # outside the field in x or y. Drop every cell then, as the reference visits none: strict
    # bounds, because a cone extent that ends exactly on the field edge also has no reference cell.
    # 'greater' takes two tiles only, so upper > -size is written as -upper < size.
    for axis in (0, 1):
        size = float(field.hfield_size[axis])
        active = op('mul', active, op('lt', lower.cols(axis), size))
        active = op('mul', active, op('lt', op('neg', upper.cols(axis)), size))
    prisms = tuple(terrain.emit_prisms(work, grid, pair.window, field.hfield_size[3], lower.cols(2), active))
    polygon = []
    for index in (3, 4, 5):
        vertices = work.rows(*(_columns(work, *(points[index][axis] for points, _ in prisms)) for axis in range(3)))
        polygon.append(op('add', relative, work.transform(rotation, vertices)))
    normal = work.cross(op('sub', polygon[1], polygon[0]), op('sub', polygon[2], polygon[0]))
    inverse = work.own(emit_rsqrt(cx, work.dot(normal, normal)))
    records, inside = _faces(work, pair.cone, polygon, op('mul', normal, inverse))
    live = _columns(work, *(valid for _, valid in prisms))
    distance = work.choose(op('mul', inside, live), records[0], CONTACT_INACTIVE_DIST)
    face = work.pick(distance, distance, *records[1:])
    start = _columns(work, *polygon)
    end = _columns(work, polygon[1], polygon[2], polygon[0])
    edge = _edges(work, pair.cone, start, end, valid=_columns(work, live, live, live))
    better = op('greater', face[0], edge[0])
    return tuple(work.choose(better, left, right) for left, right in zip(edge, face, strict=True))


def _contact(work, model, pair, relative, rotation):
    op = work.op
    cone, kind = pair.cone, pair.kind
    if kind == GeomType.SPHERE:
        return _point(work, cone, relative, model.geom_size[pair.other, 0])
    if kind in (GeomType.PLANE, GeomType.CAPSULE):
        axis = work.rows(*(rotation.cols(col) for col in (2, 5, 8)))
        if kind == GeomType.PLANE:
            inward = op('neg', axis)
            point = emit_support(work, cone, inward)
            gap = work.dot(axis, op('sub', point, relative))
            return gap, op('sub', point, op('mul', axis, op('scale', gap, .5))), inward
        radius, half = model.geom_size[pair.other, :2]
        extent = op('scale', axis, float(half))
        return _edges(work, cone, op('sub', relative, extent), op('add', relative, extent), radius)
    if kind == GeomType.HFIELD:
        return _hfield(work, model, pair, relative, rotation)
    hull = pair.geometry
    vertices = op('add', relative, work.transform(rotation, terrain._constant(work, hull.vert.T)))
    normals = work.transform(rotation, terrain._constant(work, hull.face_normal.T))
    polygon = [_gather(work, vertices, indices) for indices in hull.face.T.tolist()]
    faces, inside = _faces(work, cone, polygon, normals)
    valid, *face = work.pick(op('neg', faces[0]), inside, *faces)
    edges = _edges(work, cone, *(_gather(work, vertices, indices) for indices in hull.edge.T.tolist()))
    return tuple(work.choose(valid, left, right) for left, right in zip(face, edges, strict=True))


def emit(cx, model):
    for pair in dispatch(model)[1]:
        work = _Query(cx)
        geom, other = pair.cone.geom, pair.other
        axis = abs(pair.cone.axis) - 1
        matrix = cx.fields['geom_xmat'].rows(geom, 1)
        basis = work.temp(1, 9)
        for col in range(9):
            source = matrix.cols(3 * (col // 3) + (col % 3 + axis + 1) % 3)
            cx.issue('neg' if pair.cone.axis < 0 and col % 3 else 'copy', basis.cols(col), source)
        center = cx.fields['geom_xpos'].rows(geom, 1)
        delta = work.op('sub', cx.fields['geom_xpos'].rows(other, 1), center)
        relative = work.vector(work.own(_math.emit_mat_t_vec(cx, basis, delta)))
        rotation = work.own(_math.emit_mat_mat(cx, work.own(_math.emit_mat_t(cx, basis)),
                                               cx.fields['geom_xmat'].rows(other, 1)))
        gap, point, normal = _contact(work, model, pair, relative, rotation)
        world = work.op('add', center, work.own(_math.emit_mat_vec(cx, basis, work.flatten(point))))
        direction = work.own(_math.emit_mat_vec(cx, basis, work.flatten(normal)))
        slot = pair.slots.start
        dist, pos, frame = (cx.fields['cand_' + name].rows(slot, pair.slots.stop - slot)
                            for name in ('dist', 'pos', 'frame'))
        for tile, fill in ((dist, CONTACT_INACTIVE_DIST), (pos, 0.), (frame, 0.)):
            cx.issue('fill', tile, tile, fill)
        cx.issue('copy', dist.rows(0, 1), gap)
        live = work.op('lt', gap, CONTACT_INACTIVE_DIST)
        cx.issue('copy_if', pos.rows(0, 1), world, work.expand(live, world.shape))
        basis_out = work.temp(1, 9)
        _frame(cx, work.op('scale', direction, float(pair.sign)), basis_out)
        cx.issue('copy_if', frame.rows(0, 1), basis_out, work.expand(live, basis_out.shape))
        work.keep()


def build(m, G=1):
    """Reuse the assembly wrapper for a candidate-only resident region."""
    from neuron_sim.contact.core.contact_assemble.kernel import _part

    return m.cache((__name__, G), lambda: _part(m.cast(np.float32), G, (ops.own_module(__name__),),
                                                BINDING.reads, BINDING.writes, None))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
