"""Resident convex casts. One live simplex per environment, reused across targets."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.narrowphase.native_capsule_cylinder_pair import _closest, _Geometry, execute_ops
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.contact.convex_ccd.shape_query.static import BINDING, ITERATIONS, resolve

_TOL = 2.**-22


def _components(tile):
    return tuple(tile.cols(axis) for axis in range(3))


class _Cast(_Geometry):
    def diff(self, left, right):
        return tuple(self.op('sub', first, second) for first, second in zip(left, right, strict=True))

    def scale(self, vector, factor):
        return tuple(self.op('scale', val, float(factor)) for val in vector)

    def rotate(self, core, matrix):
        coords = tuple(self.table(values) for values in core.vertices.T)
        return tuple(self.dotv(coords, _components(matrix.cols(3*axis, 3))) for axis in range(3))

    def support(self, vertices, axis):
        width = vertices[0].shape[1]
        if width == 1:
            return vertices
        index = self.index(self.dotv(vertices, axis))
        mask = self.equal(index, self.ramp(width))
        return tuple(self.sum(self.op('mul', mask, coord)) for coord in vertices)

    def assign(self, dest, values, mask):
        for dst, src in zip(dest, values, strict=True):
            self.cx.issue('copy_if', dst, src, mask)

    def plane(self, vertices, radius, offset, velocity, axis):
        op = self.op
        leading = self.support(vertices, self.scale(axis, -1))
        relative = self.diff(offset, self.diff(self.scale(axis, radius), leading))
        gap = self.dotv(relative, axis)
        speed = op('neg', self.dotv(velocity, axis))
        initial = op('le', gap, 0.)
        time = self.choose(initial, self.constant(0.), op('mul', gap, self.inverse(speed)))
        valid = self.choose(initial, self.constant(1.), op('mul', op('lt', op('neg', speed), 0.), op('le', time, 1.)))
        point = self.along(relative, time, velocity)
        return valid, time, self.along(point, self.choose(initial, op('neg', gap), 0.), axis), axis

    def balls(self, offset, velocity, radius, target_radius):
        op = self.op
        speed2 = self.dotv(velocity, velocity)
        inverse = self.inverse(speed2)
        center = op('mul', op('neg', self.dotv(offset, velocity)), inverse)
        closest = self.along(offset, center, velocity)
        square = self.constant(radius * radius)
        chord = op('sub', square, self.dotv(closest, closest))
        initial = op('le', op('sub', self.dotv(offset, offset), square), 0.)
        real = op('ge', chord, 0.)
        span = op('mul', chord, inverse)
        positive = op('greater', span, self.constant(0.))
        radical = self.custom('convex_sqrt', self.temp(1, 1), self.choose(positive, span, 1.), engine='GpSimd')
        root = self.choose(positive, radical, 0.)
        time = self.choose(initial, self.constant(0.), op('sub', center, root))
        valid = op('mul', real, op('greater', speed2, self.constant(0.)))
        valid = op('mul', valid, op('mul', op('ge', time, 0.), op('le', time, 1.)))
        axis = self.unit(self.along(offset, time, velocity))
        return self.choose(initial, self.constant(1.), valid), time, self.scale(axis, target_radius), axis

    def cast(self, first, second, offset, velocity, radius, target_radius):
        cx, op = self.cx, self.op
        original = self.unit(offset)
        direction = tuple(op('copy', val) for val in original)
        normal = tuple(op('copy', val) for val in original)
        time, live, hit = self.constant(0.), self.constant(1.), self.constant(0.)
        simplex = tuple(self.temp(1, 4) for _ in range(3))
        targets = tuple(self.temp(1, 4) for _ in range(3))
        weights = self.temp(1, 4)
        for tile in (*simplex, *targets, weights):
            cx.issue('fill', tile, tile, 0.)
        start = len(cx.ops)
        axis = self.unit(direction)
        target = self.support(second, axis)
        leading = self.support(first, self.scale(axis, -1))
        vertex = self.along(self.diff(offset, self.diff(target, leading)), time, velocity)
        gap = op('offset', self.dotv(vertex, axis), -float(radius))
        closing = op('neg', self.dotv(axis, velocity))
        outside = op('greater', gap, self.constant(_TOL / 2))
        advance = op('mul', live, outside)
        cx.issue('copy_if', live, op('greater', closing, self.constant(0.)), advance)
        remaining = op('offset', op('neg', time), 1.)
        reach = op('offset', op('mul', remaining, closing), _TOL)
        cx.issue('copy_if', live, self.constant(0.), op('mul', outside, op('greater', gap, reach)))
        advancing = op('mul', live, outside)
        inverse = self.own(emit_recip_or(cx, closing, advancing, 0., steps=0,
                                         seed=lambda context, value: context.binary('recip_exact', value)))
        step = op('mul', gap, inverse)
        step = self.choose(op('greater', step, remaining), remaining, step)
        cx.issue('add', time, time, step)
        self.assign(normal, axis, advancing)
        active = op('greater', weights, self.constant(0.))
        vacant = self.index(op('le', active, 0.))
        insert = op('mul', live, self.equal(vacant, self.ramp(4)))
        for tile, value in zip((*simplex, *targets), (*vertex, *target), strict=True):
            cx.issue('copy_if', tile, self.expand(value, (1, 4)), insert)
        for tile, speed in zip(simplex, velocity, strict=True):
            cx.issue('add', tile, tile, self.expand(op('mul', step, speed), (1, 4)))
        bary, projected = _closest(self, simplex, op('add', active, insert))
        cx.issue('copy_if', weights, bary, self.expand(live, (1, 4)))
        self.assign(direction, projected, live)
        close = op('le', self.dotv(direction, direction), float(radius + _TOL)**2)
        cx.issue('copy_if', hit, self.constant(1.), op('mul', live, close))
        cx.issue('copy_if', live, self.constant(0.), hit)
        cx.ops[start:] = [('ccd_loop', None, ITERATIONS, tuple(cx.ops[start:]))]
        if radius:
            normal = self.unit(direction)
        initial = op('le', time, 0.)
        self.assign(normal, original, initial)
        point = tuple(self.sum(op('mul', weights, coord)) for coord in targets)
        self.assign(point, self.support(second, original), initial)
        return hit, time, self.along(point, self.constant(target_radius), normal), normal


def emit(cx, query):
    fields = cx.fields
    for name, fill in zip(BINDING.writes, (0., 2., -1., 0., 0., -1., 0.), strict=True):
        cx.issue('fill', fields[name], fields[name], fill)
    common = _Cast(cx)
    first = common.rotate(query.shape, fields['rotation'])
    velocity = _components(fields['displacement'])
    for identity, target in query.targets:
        work = _Cast(cx)
        op = work.op
        center = _components(fields['geom_xpos'].rows(identity, 1))
        matrix = fields['geom_xmat'].rows(identity, 1)
        offset = work.diff(_components(fields['start']), center)
        if target is None:
            axis = tuple(matrix.cols(idx) for idx in (2, 5, 8))
            result = work.plane(first, query.shape.radius, offset, velocity, axis)
        else:
            radius = query.shape.radius + target.radius
            if len(query.shape.vertices) == len(target.vertices) == 1:
                result = work.balls(offset, velocity, radius, target.radius)
            else:
                result = work.cast(first, work.rotate(target, matrix), offset, velocity, radius, target.radius)
        valid, time, point, normal = result
        initial = op('mul', valid, op('le', time, 0.))
        geom = work.constant(identity)
        cx.issue('copy_if', fields['overlaps'].cols(identity), geom, initial)
        cx.issue('add', fields['count'], fields['count'], initial)
        take = op('mul', valid, op('greater', fields['fraction'], time))
        work.assign((fields['hit'], fields['fraction'], fields['geom']), (valid, time, geom), take)
        work.assign(_components(fields['point']), work.along(center, work.constant(1.), point), take)
        work.assign(_components(fields['normal']), normal, take)
        work.keep()
    cx.issue('copy_if', fields['fraction'], common.constant(-1.), common.op('le', fields['hit'], 0.))
    common.keep()
    return execute_ops


def build_resident(model, G=1):
    from neuron_sim.runtime.resident_plan import Plan, Stage

    inputs = {name: name for name in BINDING.reads}
    outputs = {name: name for name in BINDING.writes}
    stage = Stage(BINDING.segment, build(model, G), inputs, outputs)
    return Plan(inputs, outputs, (stage,), outputs)


def build(query, G=1):
    query = resolve(query)
    cx = _conv.Context(G)
    sizes = ((query.ngeom, 3), (query.ngeom, 9), (1, 3), (1, 9), (1, 3))
    outputs = ((1, 1), (1, 1), (1, 1), (1, 3), (1, 3), (1, query.ngeom), (1, 1))
    names = BINDING.reads + BINDING.writes
    for name, shape in zip(names, sizes + outputs, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, query)
    for name in ('hit', 'geom', 'overlaps', 'count'):
        value = cx.fields[name]
        cx.fields[name] = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', cx.fields[name], value)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = tuple(cx.fields[name].slot for name in BINDING.writes)

    @nki.jit
    def kernel(positions, matrices, start, rotation, displacement):
        slots = [nl.ndarray(shape, types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, tensor in enumerate((positions, matrices, start, rotation, displacement)):
            nisa.dma_copy(dst=slots[idx], src=tensor)
        execute_ops(slots, ops)
        results = []
        for port in ports:
            output = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[port])
            results.append(output)
        return tuple(results)

    cx.instructions['DMA'] += len(names)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(sizes)])
