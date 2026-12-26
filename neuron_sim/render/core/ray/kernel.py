"""World-space nearest hits. P indexes rays in simulation and environments on chip."""

from dataclasses import dataclass, replace
from itertools import batched

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_render import RayOptions, ray_tiles
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.render.core.ray.static import BINDING as BINDING
from neuron_sim.render.core.ray.static import groups
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.types import GeomType


class _RayContext(_conv.Context):
    """Keep exact unit reciprocals when reconstructing surfaces from local roots."""

    def binary(self, op, left, right=None):
        return super().binary('recip_exact' if op == 'recip_lut' else op, left, right)


def _local(work, ids, positions, rotations, point, direction):
    local, vector, _ = _transform(work, ids, positions, rotations, point, direction)
    return local, vector


def _transform(work, ids, positions, rotations, point, direction, *, rebase=None):
    """Rotate into each frame, optionally advancing the world ray before subtraction."""
    local, vector = [work.keep(work.cx.temp(3, len(ids))) for _ in range(2)]
    shift = work.keep(work.cx.temp(1, len(ids))) if rebase is not None else None
    for column, geom in enumerate(ids):
        transform = _ray_prim._Work(work.cx)
        center = positions.rows(geom, 1)
        if rebase is None:
            delta = transform.op('sub', point, center)
        else:
            axes, radii, inverse = rebase
            offset = _world_shift(transform, point, axes, center, float(radii[geom]), inverse)
            work.cx.issue('copy', shift.cols(column), offset)
            delta = transform.keep(work.cx.temp(1, 3))
            for axis, component in enumerate(axes):
                start = transform.at(point.cols(axis), component, offset)
                work.cx.issue('sub', delta.cols(axis), start, center.cols(axis))
        matrix = rotations.rows(geom, 1)
        for src, dst in ((delta, local), (direction, vector)):
            for axis in range(3):
                rotated = transform.dot([src.cols(idx) for idx in range(3)],
                                        [matrix.cols(3*idx + axis) for idx in range(3)])
                work.cx.issue('copy', dst.rows(axis, 1).cols(column), rotated)
        transform.finish()
    return local, vector, shift


def _shift(work, local, vector, radii):
    """Advance already-local raster and shadow rays in place, in their original units."""
    points = [local.rows(axis, 1) for axis in range(3)]
    axes = [vector.rows(axis, 1) for axis in range(3)]
    radius = work.keep(work.cx.temp(1, len(radii)))
    for column, value in enumerate(radii):
        part = radius.cols(column)
        work.cx.issue('fill', part, part, float(value))
    squared = work.dot(axes, axes)
    safe = work.select(work.op('greater', squared, work.op('fill', squared, 0.)), squared, 1.)
    inverse = work.keep(emit_rsqrt(work.cx, safe))
    projection = work.op('mul', work.op('neg', work.dot(points, axes)), inverse)
    pad = work.op('scale', work.op('add', work.op('abs', projection), radius), 2.**-20)
    offset = work.op('mul', work.op('sub', work.op('sub', projection, radius), pad), inverse)
    shift = work.select(work.op('ge', offset, 0.), offset, 0.)
    for point, axis in zip(points, axes, strict=True):
        work.cx.issue('add', point, point, work.op('mul', axis, shift))
    return shift


def _scaled_direction(work, axes):
    """Use exact signed units on axial rays; preserve oblique component ratios."""
    magnitudes = [work.op('abs', axis) for axis in axes]
    zero = work.const(axes[0], 0)
    moving = [work.op('greater', magnitude, zero) for magnitude in magnitudes]
    count = work.op('add', moving[0], work.op('add', moving[1], moving[2]))
    axial = work.all(work.op('ge', count, 1.), work.op('le', count, 1.))
    scale = work.alu('max', magnitudes[0], work.alu('max', magnitudes[1], magnitudes[2]))
    inverse = work.op('recip_exact', work.select(axial, scale, 1.))
    direction = work.keep(work.cx.temp(1, 3))
    for index, (axis, nonzero) in enumerate(zip(axes, moving, strict=True)):
        sign = work.select(work.op('lt', axis, 0.), work.const(axis, -1), 1.)
        component = work.select(work.all(axial, nonzero), sign, axis)
        work.cx.issue('copy', direction.cols(index), component)
    return direction, inverse


def _world_shift(work, point, vector, center, radius, inverse):
    if radius <= 0:
        return work.op('fill', inverse, 0.)
    delta = work.op('sub', center, point)
    projection = work.op('mul', work.dot([delta.cols(axis) for axis in range(3)], vector), inverse)
    pad = work.op('scale', work.op('offset', work.op('abs', projection), radius), 2.**-20)
    offset = work.op('mul', work.op('sub', work.op('offset', projection, -radius), pad), inverse)
    return work.select(work.op('ge', offset, 0.), offset, 0.)


def _xyz_columns(work, tile):
    result = work.keep(work.cx.temp(1, 3))
    for axis in range(3):
        work.cx.issue('copy', result.cols(axis), tile.rows(axis, 1))
    return result


def emit(cx, model, constants):
    positions, rotations, point, direction = (cx.fields[name] for name in BINDING.reads)
    distance, geomid = (cx.fields[name] for name in BINDING.writes)
    cx.issue('fill', distance, distance, -1.)
    cx.issue('fill', geomid, geomid, -1.)
    shared = _ray_extra._Math(cx)
    found = shared.const(distance, 0)
    best = shared.const(distance, 0)
    axes = [direction.cols(axis) for axis in range(3)]
    squared = shared.dot(axes, axes)
    safe = shared.select(shared.op('greater', squared, found), squared, 1.)
    inverse = shared.keep(emit_rsqrt(cx, safe))
    scaled, time_factor = _scaled_direction(shared, axes)
    unit = [scaled.cols(axis) for axis in range(3)]
    for kind, ids, resource in constants:
        work = _ray_extra._Math(cx)
        local, vector, shift = _transform(work, ids, positions, rotations, point, scaled,
                                          rebase=(axes, model.geom_rbound, inverse))
        if kind == GeomType.MESH:
            columns = (_xyz_columns(work, local), _xyz_columns(work, vector))
            hit, value = _ray_mesh.emit_ray_mesh_hit(cx, *columns, resource)
        elif kind == GeomType.HFIELD:
            hit, value = _ray_extra.emit_ray_hfield_hit(cx, local, vector, resource)
        else:
            module = _ray_extra if kind == GeomType.CYLINDER else _ray_prim
            intersect = getattr(module, 'emit_ray_' + kind.name.lower() + '_hit')
            hit, value = intersect(cx, local, vector, model.geom_size[list(ids)])
        work.keep(hit)
        work.keep(value)
        travel = work.select(hit, value, 0.)
        for col, geom in enumerate(ids):
            step = work.op('mul', travel.cols(col), time_factor)
            valid, total = work.candidate(work.op('add', step, shift.cols(col)), hit.cols(col))
            components = [vector.rows(axis, 1).cols(col) for axis in range(3)]
            contact = [work.at(local.rows(axis, 1).cols(col), component, travel.cols(col))
                       for axis, component in enumerate(components)]
            center = work.dot([positions.rows(geom, 1).cols(axis) for axis in range(3)], unit)
            candidate = work.op('add', center, work.dot(contact, components))
            smaller = work.op('greater', best, candidate)
            not_larger = work.op('le', work.op('greater', candidate, best), 0.)
            shorter = work.op('greater', distance, total)
            not_longer = work.op('le', work.op('greater', total, distance), 0.)
            earlier = work.all(not_longer, work.op('ge', geomid, float(geom + 1)))
            tie_preferred = work.all(not_larger, work.alu('max', shorter, earlier))
            choose = work.all(valid, work.select(found, work.alu('max', smaller, tie_preferred), 1.))
            cx.issue('copy_if', best, candidate, choose)
            cx.issue('copy_if', distance, total, choose)
            cx.issue('copy_if', geomid, work.const(distance, geom), choose)
            cx.issue('copy_if', found, valid, choose)
        work.finish()
    shared.finish()


@dataclass
class _RayKernel(_conv.Kernel):
    model: object = None
    options: RayOptions = RayOptions()
    batch_shape: tuple | None = None

    def _packed(self, d):
        for batch in batched(ray_tiles(d.ray_pnt, d.ray_vec), self.G):
            args = tuple(np.zeros(size, np.float32) for size in self.shapes)
            for group, tile in enumerate(batch):
                if self.model.ngeom:
                    args[0][:, group] = d.geom_xpos[tile.env]
                    args[1][:, group] = d.geom_xmat[tile.env].reshape(-1, 9)
                args[2][:, group, 0] = tile.pnt
                args[3][:, group, 0] = tile.vec
            yield batch, args

    def batches(self, d):
        for _, args in self._packed(d):
            yield args

    def simulate(self, d):
        if d.dtype != np.float32:
            raise TypeError('kernel simulation requires float32')
        shape = d.ray_pnt.shape[:2]
        if d.ray_pnt.ndim != 3 or shape[0] != d.nenv or d.ray_pnt.shape != d.ray_vec.shape or d.ray_pnt.shape[2] != 3:
            raise ValueError('expected matching (nenv,nray,3) ray inputs')
        if self.batch_shape != shape:
            return build(self.model, self.G, nenv=shape[0], nray=shape[1], options=self.options).simulate(d)
        dist, geomid = np.empty(shape, np.float32), np.empty(shape, np.int32)
        simulate = nki.simulate(self.function)
        for batch, args in self._packed(d):
            values, indices = simulate(*args)
            for group, tile in enumerate(batch):
                section = slice(tile.start, tile.start + int(tile.valid.sum()))
                dist[tile.env, section] = values[tile.valid, group, 0, 0]
                geomid[tile.env, section] = indices[tile.valid, group, 0, 0]
        return d.replace(ray_dist=dist, ray_geomid=geomid)


def _kernel(m, G, options, width=None):
    cx = _RayContext(G)
    for name, shape in zip((*BINDING.reads, *BINDING.writes),
                           ((max(1, m.ngeom), 3), (max(1, m.ngeom), 9), (1, 3), (1, 3), (1, 1), (1, 1)), strict=True):
        cx.fields[name] = cx.temp(*shape)
    constants = []
    for kind, ids, resource in groups(m, options):
        if kind in (GeomType.MESH, GeomType.HFIELD):
            table = mesh_coef(m, resource) if kind == GeomType.MESH else _ray_extra.build(m, hfield_id=resource)
            constants.extend((kind, (int(geom),), table) for geom in ids)
        else:
            constants.append((kind, tuple(map(int, ids)), None))
    emit(cx, m, constants)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    if width is not None:
        return _resident(cx, shapes, ops, width)
    cx.instructions['DMA'] += 6

    @nki.jit
    def kernel(positions, matrices, points, directions):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=positions.broadcast(0, 128))
        nisa.dma_copy(dst=slots[1], src=matrices.broadcast(0, 128))
        nisa.dma_copy(dst=slots[2], src=points)
        nisa.dma_copy(dst=slots[3], src=directions)
        _ray_extra.execute_ops(slots, ops)
        dist = nl.ndarray(shapes[4], nl.float32, buffer=nl.shared_hbm)
        ids = nl.ndarray(shapes[5], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=dist, src=slots[4])
        nisa.dma_copy(dst=ids, src=slots[5])
        return dist, ids

    inputs = ((1, *shapes[0][1:]), (1, *shapes[1][1:]), *shapes[2:4])
    return _RayKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, inputs,
                      model=m, options=options)


def _resident(cx, shapes, ops, width):
    @nki.jit
    def kernel(positions, matrices, points, directions):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=positions)
        nisa.dma_copy(dst=slots[1], src=matrices)
        dist = nl.ndarray((128, width), nl.float32, buffer=nl.shared_hbm)
        ids = nl.ndarray((128, width), nl.int32, buffer=nl.shared_hbm)

        def trace(column):
            nisa.dma_copy(dst=slots[2], src=points[:, nl.ds(column, 1), :])
            nisa.dma_copy(dst=slots[3], src=directions[:, nl.ds(column, 1), :])
            _ray_extra.execute_ops(slots, ops)
            nisa.dma_copy(dst=dist[:, nl.ds(column, 1)], src=slots[4])
            nisa.dma_copy(dst=ids[:, nl.ds(column, 1)], src=slots[5])

        nl.fori_loop(0, width, trace, unroll=False)
        return dist, ids

    for engine in cx.instructions:
        cx.instructions[engine] *= width
    cx.instructions['DMA'] += 2 + 4 * width
    inputs = (*shapes[:2], (128, width, 3), (128, width, 3))
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, 1, cx.instructions, cx.peak, kernel, inputs)


def build_resident(m, width):
    m = m.cast(np.float32)
    return m.cache((__name__, 'resident', width), lambda: _kernel(m, 1, RayOptions(), width))


def build(m, G=1, *, nenv=None, nray=None, options=None, flg_static=True, bodyexclude=-1, geomgroup=None):
    m = m.cast(np.float32)
    if options is None:
        exclude = int(bodyexclude) if np.ndim(bodyexclude) == 0 else tuple(bodyexclude)
        options = RayOptions(bool(flg_static), exclude, None if geomgroup is None else tuple(geomgroup))
    tile = m.cache((__name__, G, options), lambda: _kernel(m, G, options))
    if nenv is None and nray is None:
        return tile
    if nenv is None or nray is None or nenv < 0 or nray < 0:
        raise ValueError('nenv and nray must both be nonnegative')
    return m.cache((__name__, G, nenv, nray, options), lambda: replace(tile, batch_shape=(nenv, nray)))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
