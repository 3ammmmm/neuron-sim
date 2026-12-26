"""World-space shadow queries, one independent surface/light pair per lane."""

from dataclasses import dataclass
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.render.core.ray import kernel as ray
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.render.core.ray.static import groups
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.types import Binding, GeomType

BINDING = Binding('shadow_visibility', ('geom_xpos', 'geom_xmat', 'pnt', 'light', 'geomid', 'valid', 'positional'),
                  ('visible', 'ray_dist', 'ray_geomid'))


class ShadowVisibility(NamedTuple):
    visible: np.ndarray
    ray_dist: np.ndarray
    ray_geomid: np.ndarray


def _prepare(cx, ngeom):
    work = _ray_extra._Math(cx)
    point, light, owner, valid, positional = (cx.fields[name] for name in BINDING.reads[2:])
    active = work.all(valid, work.op('ge', owner, 0.), work.op('lt', owner, float(ngeom)))
    for source in (point, light):
        exponent = work.op('mask_bits', source, 0x7f800000)
        finite = work.op('le', exponent, float(np.finfo(np.float32).max))
        for axis in range(3):
            active = work.all(active, finite.cols(axis))
    origin = work.keep(cx.temp(1, 3))
    direction = work.keep(cx.temp(1, 3))
    components = []
    for axis in range(3):
        start = work.select(active, point.cols(axis), 0.)
        target = work.select(active, light.cols(axis), 0.)
        cx.issue('copy', origin.cols(axis), start)
        components.append(work.select(positional, work.op('sub', target, start), work.op('neg', target)))
    squared = work.dot(components, components)
    trace = work.all(active, work.op('greater', squared, work.const(squared, 0)))
    safe = work.select(trace, squared, 1.)
    inverse = work.keep(emit_rsqrt(cx, safe, seed=_ray_prim._exact_rsqrt_seed, steps=0))
    length = work.keep(emit_recip(cx, inverse, seed=_ray_prim._exact_seed, steps=0))
    for axis, component in enumerate(components):
        unit = work.select(trace, work.op('mul', component, inverse), float(axis == 0))
        cx.issue('copy', direction.cols(axis), unit)
    cx.issue('copy', cx.fields['visible'], work.select(positional, active, trace))
    work.finish(origin, direction, trace, length)
    return origin, direction, trace, length


def _groups(model):
    for kind, ids, resource in groups(model):
        if kind == GeomType.MESH:
            table = mesh_coef(model, resource)
        elif kind == GeomType.HFIELD:
            table = _ray_extra.build(model, hfield_id=resource)
        else:
            yield kind, tuple(map(int, ids)), None
            continue
        for geom in ids:
            yield kind, (int(geom),), table


def _intersect(work, model, kind, ids, table, point, direction):
    cx = work.cx
    local, vector = ray._local(work, ids, cx.fields['geom_xpos'], cx.fields['geom_xmat'], point, direction)
    if kind != GeomType.PLANE:
        shift = ray._shift(work, local, vector, model.geom_rbound[list(ids)])
    if kind == GeomType.MESH:
        result = _ray_mesh.emit_ray_mesh_hit(cx, ray._xyz_columns(work, local), ray._xyz_columns(work, vector), table)
    elif kind == GeomType.HFIELD:
        result = _ray_extra.emit_ray_hfield_hit(cx, local, vector, table)
    else:
        module = _ray_extra if kind == GeomType.CYLINDER else _ray_prim
        intersect = getattr(module, 'emit_ray_' + kind.name.lower() + '_hit')
        result = intersect(cx, local, vector, model.geom_size[list(ids)])
    hit, distance = map(work.keep, result)
    if kind == GeomType.PLANE:
        return hit, distance
    return work.candidate(work.op('add', distance, shift), hit)


def emit(cx, model, constants):
    point, direction, trace, length = _prepare(cx, model.ngeom)
    visible, nearest, blocker = (cx.fields[name] for name in BINDING.writes)
    owner = cx.fields['geomid']
    cx.issue('fill', nearest, nearest, -1.)
    cx.issue('fill', blocker, blocker, -1.)
    for kind, ids, table in constants:
        group = _ray_extra._Math(cx)
        hits, distances = _intersect(group, model, kind, ids, table, point, direction)
        for column, geom in enumerate(ids):
            work = _ray_extra._Math(cx)
            candidate = distances.cols(column)
            other = work.alu('max', work.op('lt', owner, float(geom)), work.op('ge', owner, float(geom + 1)))
            before = work.select(cx.fields['positional'], work.op('greater', length, candidate), 1.)
            positive = work.op('greater', candidate, work.const(candidate, 0))
            eligible = work.all(trace, hits.cols(column), other, positive, before)
            closer = work.op('greater', nearest, candidate)
            no_farther = work.op('le', work.op('greater', candidate, nearest), 0.)
            preferred = work.all(no_farther, work.op('ge', blocker, float(geom + 1)))
            better = work.alu('max', closer, preferred)
            choose = work.all(eligible, work.select(visible, work.const(candidate, 1), better))
            cx.issue('copy_if', nearest, candidate, choose)
            cx.issue('copy_if', blocker, work.const(candidate, geom), choose)
            cx.issue('copy_if', visible, work.const(candidate, 0), choose)
            work.finish()
        group.finish()
    for tile in (point, direction, trace, length):
        cx.release(tile)


def _inputs(data, pnt, geomid, valid, light_xpos, light_xdir):
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    positional = light_xpos is not None
    if positional == (light_xdir is not None):
        raise ValueError('supply exactly one of light_xpos and light_xdir')
    points = np.asarray(pnt, np.float32)
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError('pnt must have shape (nenv, nsample, 3)')
    shape = (data.nenv, points.shape[1])
    light = np.asarray(light_xpos if positional else light_xdir, np.float32)
    if light.ndim not in (1, 2, 3) or light.shape[-1] != 3:
        raise ValueError('light must have shape (3,), (nenv, 3) or (nenv, nsample, 3)')
    if light.ndim == 2:
        light = light[:, None, :]
    return (np.broadcast_to(points, (*shape, 3)), np.broadcast_to(light, (*shape, 3)),
            np.broadcast_to(geomid, shape), np.broadcast_to(np.asarray(valid, bool), shape),
            np.broadcast_to(positional, shape))


@dataclass
class _ShadowKernel(_conv.Kernel):
    def _packed(self, data, inputs):
        width = 128 * self.G
        count = inputs[0].shape[1] * data.nenv
        for start in range(0, count, width):
            indices = np.arange(start, start + width)
            indices[indices >= count] = 0
            sample, env = divmod(indices, data.nenv)
            poses = (data.geom_xpos, data.geom_xmat)
            args = [field[env].reshape(shape) if field.size else np.zeros(shape, np.float32)
                    for field, shape in zip(poses, self.shapes[:2], strict=True)]
            args.extend(np.ascontiguousarray(field[env, sample], dtype).reshape(shape)
                        for field, shape, dtype in zip(inputs, self.shapes[2:], self.dtypes[2:], strict=True))
            yield tuple(args)

    def batches(self, data, pnt, geomid, valid, *, light_xpos=None, light_xdir=None):
        return self._packed(data, _inputs(data, pnt, geomid, valid, light_xpos, light_xdir))

    def simulate(self, data, pnt, geomid, valid, *, light_xpos=None, light_xdir=None):
        inputs = _inputs(data, pnt, geomid, valid, light_xpos, light_xdir)
        shape = inputs[0].shape[:2]
        result = ShadowVisibility(*(np.empty(shape, dtype) for dtype in (bool, np.float32, np.int32)))
        for batch, args in enumerate(self._packed(data, inputs)):
            start = batch * 128 * self.G
            for dst, src in zip(result, self.simulate_batch(*args), strict=True):
                size = min(dst.size - start, src.size)
                dst.T.flat[start:start + size] = src.ravel()[:size]
        return result


def _kernel(model, group):
    cx = _conv.Context(group)
    count = max(1, model.ngeom)
    sizes = ((count, 3), (count, 9), (1, 3), (1, 3), *((1, 1),) * 6)
    for name, size in zip((*BINDING.reads, *BINDING.writes), sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    emit(cx, model, _groups(model))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sizes)

    @nki.jit
    def kernel(positions, matrices, points, lights, owners, valid, positional):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((positions, matrices, points, lights, owners, valid, positional)):
            nisa.dma_copy(dst=slots[index], src=source)
        _ray_extra.execute_ops(slots, ops)
        visible = nl.ndarray(shapes[7], nl.int32, buffer=nl.shared_hbm)
        distance = nl.ndarray(shapes[8], nl.float32, buffer=nl.shared_hbm)
        blocker = nl.ndarray(shapes[9], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=visible, src=slots[7])
        nisa.dma_copy(dst=distance, src=slots[8])
        nisa.dma_copy(dst=blocker, src=slots[9])
        return visible, distance, blocker

    return _ShadowKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                         kernel, shapes[:7], (np.float32,) * 4 + (np.int32,) * 3)


def build(m, G=1):
    model = m.cast(np.float32)
    return model.cache((__name__, G), lambda: _kernel(model, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak


def shadow_visibility(m, d, pnt, geomid, valid, *, light_xpos=None, light_xdir=None):
    return build(m).simulate(d, pnt, geomid, valid, light_xpos=light_xpos, light_xdir=light_xdir)
