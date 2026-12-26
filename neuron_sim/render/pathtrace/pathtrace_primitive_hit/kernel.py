# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray.py, src/engine/engine_ray.c (MuJoCo 4.1.0).
# Changes: NKI emission over 128-lane ray tiles of one environment each, G environments per launch; a
#   bounding-sphere test first; a ray length limit; the outward normal at the hit and plane coordinates; ties go
#   to the smaller geom id.
"""Nearest hit of batched world rays with the visible analytic primitives, as an NKI kernel.

Same inputs, rules and result as the reference role (see its docstring). Devices: "simulator" runs every launch
in the NKI simulator; "trainium" launches the same kernel on a NeuronCore, one standalone launch per batch through
``Kernel.simulate_batch``.

Layout. One SBUF partition (lane) holds one ray; a launch holds ``G`` tiles of 128 lanes and every tile holds
rays of one environment. The poses of the scene's visible primitives (``geom_xpos`` rows and ``geom_xmat`` rows
of 9) are copied into each tile's group on the host and broadcast to its 128 lanes by DMA. Geom sizes and
bounding radii are compile-time constants. Per geom type, in chunks of up to 32 geoms, the rays are moved into
every geom frame (one column per geom); the primitive hit emitters, the bounding-sphere test, the
``0 <= t < t_max`` acceptance and the outward normal run on all columns of the chunk at once; then each column is
merged into the best hit with the smaller-geom-id tie rule.

Host work: input checks, packing, padding lanes (``t_max = 0``, so they never hit) and the copy of the lanes
back into ``(nenv, nray)`` arrays. Float32 only. The scene's primitive count is bounded by SBUF: the build raises
``conv.CapacityError`` naming the count when it does not fit.
"""

from dataclasses import dataclass
from itertools import batched

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.render.pathtrace.pathtrace_math.kernel import PathWork, emit_normalize, execute_ops
from neuron_sim.render.pathtrace.pathtrace_primitive_hit.reference import _HUGE, _PAD, _checked
from neuron_sim.render.pathtrace.pathtrace_primitive_hit.static import BINDING, PrimitiveHit
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS
from neuron_sim.runtime import conv
from neuron_sim.runtime.layout_render import ray_tiles
from neuron_sim.types import GeomType

# Largest number of 128-lane tiles per launch chosen by the entry.
_LARGEST_G = 8
# Most geom columns emitted together, so the work tiles do not grow with the scene.
_CHUNK = 32
# Field shapes (rows, width) of the inputs after the geom rows, and of the outputs.
_RAY_SHAPES = ((1, 3), (1, 3), (1, 1))
_OUT_SHAPES = ((1, 1), (1, 1), (1, 3), (1, 2))


class _Context(conv.Context):
    """Keep exact reciprocals when hit points are rebuilt from local roots (as the first-hit ray kernel does)."""

    def binary(self, op, left, right=None):
        return super().binary('recip_exact' if op == 'recip_lut' else op, left, right)


def _columns(work, values):
    """A kept ``(1, len(values))`` tile holding one compile-time constant per column."""
    tile = work.keep(work.cx.temp(1, len(values)))
    for column, value in enumerate(values):
        part = tile.cols(column)
        work.cx.issue('fill', part, part, float(value))
    return tile


def _inverse(values):
    """Float32 ``1 / values`` where positive, the reference's huge stand-in elsewhere."""
    values = np.asarray(values, np.float32)
    safe = np.where(values > 0, values, np.float32(1))
    return np.where(values > 0, np.float32(1) / safe, np.float32(_HUGE))


def _local(work, rows, positions, rotations, point, direction):
    """Rays in the frames of the geoms at ``rows`` of the pose fields: ``(3, n)`` origin and direction tiles."""
    cx = work.cx
    local, vector = (work.keep(cx.temp(3, len(rows))) for _ in range(2))
    for column, row in enumerate(rows):
        step = PathWork(cx)
        delta = step.op('sub', point, positions.rows(row, 1))
        matrix = rotations.rows(row, 1)
        for source, target in ((delta, local), (direction, vector)):
            for axis in range(3):
                rotated = step.dot([source.cols(index) for index in range(3)],
                                   [matrix.cols(3 * index + axis) for index in range(3)])
                cx.issue('copy', target.rows(axis, 1).cols(column), rotated)
        step.finish()
    return local, vector


def _bounded(work, point, direction, rbound):
    """Level 1, as the reference: 1 where the ray line passes within the padded radius of the local origin."""
    radius = _columns(work, rbound)
    unit = emit_normalize(work, direction)
    reach = work.op('neg', work.dot(point, unit))
    closest = [work.at(part, axis, reach) for part, axis in zip(point, unit, strict=True)]
    distance2 = work.dot(closest, closest)
    padded = work.op('add', radius, work.op('scale', work.op('add', work.op('abs', reach), radius), _PAD))
    inside = work.op('le', work.op('sub', distance2, work.op('mul', padded, padded)), 0.)
    ahead = work.op('ge', work.op('add', reach, padded), 0.)
    passes = work.op('mul', inside, ahead)
    if np.any(np.asarray(rbound) <= 0):
        passes = work.maximum(passes, _columns(work, np.asarray(rbound) <= 0))
    return passes


def _sign(work, value):
    """+1 where ``value >= 0``, else -1."""
    return work.op('offset', work.op('scale', work.op('ge', value, 0.), 2.), -1.)


def _normal(work, kind, q, size):
    """Local outward normals (3-tuple of ``(1, n)`` tiles) at hit points ``q``; None for planes (always +z)."""
    if kind == GeomType.PLANE:
        return None
    if kind == GeomType.SPHERE:
        return emit_normalize(work, q)
    if kind == GeomType.ELLIPSOID:
        weights = [_columns(work, _inverse(size[:, axis] * size[:, axis])) for axis in range(3)]
        return emit_normalize(work, tuple(work.op('mul', part, weight) for part, weight in zip(q, weights,
                                                                                                 strict=True)))
    if kind == GeomType.CAPSULE:
        half = _columns(work, size[:, 1])
        middle = work.maximum(work.minimum(q[2], half), work.op('neg', half))
        return emit_normalize(work, (q[0], q[1], work.op('sub', q[2], middle)))
    if kind == GeomType.CYLINDER:
        radius, half = _columns(work, size[:, 0]), _columns(work, size[:, 1])
        radial = work.sqrt(work.op('add', work.op('mul', q[0], q[0]), work.op('mul', q[1], q[1])))
        cap = work.op('greater', work.op('sub', work.op('abs', q[2]), half), work.op('sub', radial, radius))
        side = emit_normalize(work, (q[0], q[1], work.const(q[2], 0.)))
        wall = work.op('lt', cap, 0.5)
        return (work.select(wall, side[0], 0.), work.select(wall, side[1], 0.),
                work.select(cap, _sign(work, q[2]), 0.))
    if kind == GeomType.BOX:
        scaled = [work.op('mul', work.op('abs', q[axis]), _columns(work, _inverse(size[:, axis])))
                  for axis in range(3)]
        first = work.op('mul', work.alu('gte', scaled[0], scaled[1]), work.alu('gte', scaled[0], scaled[2]))
        later = work.op('lt', first, 0.5)
        middle = work.alu('gte', scaled[1], scaled[2])
        chosen = (first, work.op('mul', later, middle), work.op('mul', later, work.op('lt', middle, 0.5)))
        return tuple(work.op('mul', pick, _sign(work, part)) for pick, part in zip(chosen, q, strict=True))
    raise NotImplementedError(f'pathtrace_primitive_hit: geom type {kind}')


def _merge(cx, fields, geom, matrix, distance, accepted, normal, plane):
    """Merge one geom column into the best hit: nearer wins, equal distance goes to the smaller geom id.

    ``normal`` is the column's local normal (3-tuple of ``(1, 1)`` views) or None for a plane; ``plane`` is the
    column's local ``(x, y)`` hit coordinates for a plane, else None.
    """
    best, best_id, best_normal, best_uv = (fields[name] for name in BINDING.writes)
    step = PathWork(cx)
    nearer = step.op('greater', best, distance)
    farther = step.op('greater', distance, best)
    equal = step.op('mul', step.op('le', nearer, 0.), step.op('le', farther, 0.))
    earlier = step.op('ge', best_id, float(geom + 1))
    choose = step.op('mul', accepted, step.maximum(nearer, step.op('mul', equal, earlier)))
    cx.issue('copy_if', best, distance, choose)
    cx.issue('copy_if', best_id, step.const(choose, geom), choose)
    for axis in range(3):
        if normal is None:
            world = matrix.cols(3 * axis + 2)
        else:
            world = step.dot([matrix.cols(3 * axis + index) for index in range(3)], list(normal))
        cx.issue('copy_if', best_normal.cols(axis), world, choose)
    zero = step.const(choose, 0.) if plane is None else None
    for axis in range(2):
        cx.issue('copy_if', best_uv.cols(axis), zero if plane is None else plane[axis], choose)
    step.finish()


def _emit_group(cx, scene, kind, ids, rows):
    """Hits of every lane's ray with the geoms ``ids`` of type ``kind``, whose poses sit at ``rows``."""
    positions, rotations, point, direction, limit = (cx.fields[name] for name in BINDING.reads)
    work = PathWork(cx)
    index = np.asarray(ids, dtype=np.int64)
    size = np.asarray(scene.geom_size, np.float32)[index]
    local, vector = _local(work, rows, positions, rotations, point, direction)
    module = _ray_extra if kind == GeomType.CYLINDER else _ray_prim
    hit, value = getattr(module, f'emit_ray_{kind.name.lower()}_hit')(cx, local, vector, size)
    work.keep(hit)
    work.keep(value)
    p = tuple(local.rows(axis, 1) for axis in range(3))
    v = tuple(vector.rows(axis, 1) for axis in range(3))
    bound = work.keep(cx.temp(1, len(ids)))
    for column in range(len(ids)):
        cx.issue('copy', bound.cols(column), limit)
    accepted = work.op('mul', hit, work.op('greater', bound, value))
    accepted = work.op('mul', accepted, work.op('ge', value, 0.))
    if kind != GeomType.PLANE:
        rbound = np.asarray(scene.model.geom_rbound, np.float32)[index]
        accepted = work.op('mul', accepted, _bounded(work, p, v, rbound))
    travel = work.select(accepted, value, 0.)
    q = tuple(work.at(part, axis, travel) for part, axis in zip(p, v, strict=True))
    normal = _normal(work, kind, q, size)
    for column, (geom, row) in enumerate(zip(ids, rows, strict=True)):
        _merge(cx, cx.fields, int(geom), rotations.rows(row, 1), value.cols(column), accepted.cols(column),
               None if normal is None else tuple(part.cols(column) for part in normal),
               (q[0].cols(column), q[1].cols(column)) if kind == GeomType.PLANE else None)
    work.finish()


def emit(cx, scene):
    """Emit the nearest-primitive-hit ops of ``scene`` into ``cx``.

    Expects ``cx.fields`` to hold the ``BINDING`` reads: ``geom_xpos (P, 3)`` and ``geom_xmat (P, 9)`` with one
    row per visible primitive in ``scene.primitives`` order (P at least 1), ``ray_pnt (1, 3)``, ``ray_vec (1, 3)``,
    ``t_max (1, 1)``; and the writes ``t (1, 1)``, ``geomid (1, 1)`` (float, the id), ``normal (1, 3)``,
    ``uv (1, 2)``. Misses keep ``t = MISS``, ``geomid = -1`` and zeros.
    """
    best, best_id, best_normal, best_uv = (cx.fields[name] for name in BINDING.writes)
    cx.issue('fill', best, best, MISS)
    cx.issue('fill', best_id, best_id, -1.)
    cx.issue('fill', best_normal, best_normal, 0.)
    cx.issue('fill', best_uv, best_uv, 0.)
    start = 0
    for kind, ids in scene.primitives:
        ids = tuple(int(geom) for geom in ids)
        for first in range(0, len(ids), _CHUNK):
            chunk = ids[first:first + _CHUNK]
            _emit_group(cx, scene, GeomType(kind), chunk, tuple(range(start + first, start + first + len(chunk))))
        start += len(ids)


@dataclass
class _PrimitiveKernel(conv.Kernel):
    """The built kernel and its packing: ``rows`` are the geom ids of the pose rows, in field order."""

    rows: tuple = ()

    def _packed(self, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max):
        """Yield ``(tiles, args)`` per launch: up to ``G`` 128-lane tiles of one environment each."""
        rows = np.asarray(self.rows, dtype=np.int64)
        for batch in batched(ray_tiles(ray_pnt, ray_vec), self.G):
            args = tuple(np.zeros(shape, np.float32) for shape in self.shapes)
            for group, tile in enumerate(batch):
                if rows.size:
                    args[0][0, group] = geom_xpos[tile.env, rows]
                    args[1][0, group] = geom_xmat[tile.env, rows].reshape(-1, 9)
                count = int(tile.valid.sum())
                args[2][:, group, 0] = tile.pnt
                args[3][:, group, 0] = tile.vec
                args[4][:count, group, 0, 0] = t_max[tile.env, tile.start:tile.start + count]
            yield batch, args

    def batches(self, d):
        """Launch arguments for ``d`` with ``geom_xpos``, ``geom_xmat``, ``ray_pnt``, ``ray_vec``, ``t_max``."""
        for _, args in self._packed(d.geom_xpos, d.geom_xmat, d.ray_pnt, d.ray_vec, d.t_max):
            yield args


def _build(scene, G):
    rows = tuple(int(geom) for _, ids in scene.primitives for geom in ids)
    count = max(1, len(rows))
    cx = _Context(G)
    shapes = ((count, 3), (count, 9), *_RAY_SHAPES, *_OUT_SHAPES)
    try:
        for name, shape in zip((*BINDING.reads, *BINDING.writes), shapes, strict=True):
            cx.fields[name] = cx.temp(*shape)
        emit(cx, scene)
    except conv.CapacityError as error:
        raise conv.CapacityError(f'pathtrace_primitive_hit: {len(rows)} primitive geoms do not fit in SBUF '
                                 f'with G={G}: {error}') from error
    slots, ops = tuple(cx.shapes), tuple(cx.ops)
    reads = tuple(cx.fields[name].slot for name in BINDING.reads)
    writes = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(reads) + len(writes)

    @nki.jit
    def primitive_kernel(geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max):
        sbuf = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in slots]
        nisa.dma_copy(dst=sbuf[reads[0]], src=geom_xpos.broadcast(0, 128))
        nisa.dma_copy(dst=sbuf[reads[1]], src=geom_xmat.broadcast(0, 128))
        nisa.dma_copy(dst=sbuf[reads[2]], src=ray_pnt)
        nisa.dma_copy(dst=sbuf[reads[3]], src=ray_vec)
        nisa.dma_copy(dst=sbuf[reads[4]], src=t_max)
        execute_ops(sbuf, ops)
        t = nl.ndarray(slots[writes[0]], nl.float32, buffer=nl.shared_hbm)
        geomid = nl.ndarray(slots[writes[1]], nl.float32, buffer=nl.shared_hbm)
        normal = nl.ndarray(slots[writes[2]], nl.float32, buffer=nl.shared_hbm)
        uv = nl.ndarray(slots[writes[3]], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=t, src=sbuf[writes[0]])
        nisa.dma_copy(dst=geomid, src=sbuf[writes[1]])
        nisa.dma_copy(dst=normal, src=sbuf[writes[2]])
        nisa.dma_copy(dst=uv, src=sbuf[writes[3]])
        return t, geomid, normal, uv

    inputs = ((1, *slots[reads[0]][1:]), (1, *slots[reads[1]][1:]), *(slots[index] for index in reads[2:]))
    return _PrimitiveKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            primitive_kernel, inputs, rows=rows)


def build(scene, G=1):
    """Build the kernel of ``scene`` for ``G`` tiles of 128 rays per launch; cached on the scene's model.

    Raises ``conv.CapacityError`` naming the primitive count when the poses and work tiles do not fit in SBUF.
    """
    if type(G) is not int or G < 1:
        raise ValueError('pathtrace_primitive_hit: G must be a positive integer')
    return scene.model.cache((__name__, scene.key, G), lambda: _build(scene, G))


def _fitting(scene, tiles):
    """The kernel for the smallest power-of-two ``G`` that holds ``tiles`` (at most ``_LARGEST_G``), halved
    until it fits in SBUF."""
    G = 1
    while G < tiles and G < _LARGEST_G:
        G *= 2
    while True:
        try:
            return build(scene, G)
        except conv.CapacityError:
            if G == 1:
                raise
            G //= 2


def primitive_hit(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Nearest primitive hit of every ray, computed by the kernel; same arguments and result as the reference.

    Every input array must be float32 (``TypeError`` otherwise); ``valid`` is bool. Invalid lanes get
    ``t_max = 0`` and a zero ray, so the kernel never accepts a hit there. Rays are packed per environment into
    128-lane tiles, ``G`` tiles per launch, and each launch runs through ``Kernel.simulate_batch`` (the NKI
    simulator, or a NeuronCore inside a "trainium" executor scope).
    """
    _, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = _checked(
        scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    for name, value in (('geom_xpos', geom_xpos), ('geom_xmat', geom_xmat), ('ray_pnt', ray_pnt),
                        ('ray_vec', ray_vec), ('t_max', t_max)):
        if value.dtype != np.float32:
            raise TypeError(f'pathtrace_primitive_hit: the kernel takes float32 {name}, got {value.dtype}')
    nenv, nray = valid.shape
    t = np.full((nenv, nray), MISS, dtype=np.float32)
    geomid = np.full((nenv, nray), -1, dtype=np.int32)
    normal = np.zeros((nenv, nray, 3), dtype=np.float32)
    uv = np.zeros((nenv, nray, 2), dtype=np.float32)
    if not scene.primitives or not valid.any():
        return PrimitiveHit(t, geomid, normal, uv)
    lanes = valid[..., None]
    ray_pnt = np.where(lanes, ray_pnt, np.float32(0))
    ray_vec = np.where(lanes, ray_vec, np.float32(0))
    t_max = np.where(valid, t_max, np.float32(0)).astype(np.float32)
    kernel = _fitting(scene, nenv * -(-nray // 128))
    for batch, args in kernel._packed(geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max):
        outputs = kernel.simulate_batch(*args)
        hit_t, hit_id, hit_normal, hit_uv = (np.asarray(value, np.float32).reshape(128, kernel.G, -1)
                                             for value in outputs)
        for group, tile in enumerate(batch):
            count = int(tile.valid.sum())
            section = (tile.env, slice(tile.start, tile.start + count))
            t[section] = hit_t[:count, group, 0]
            geomid[section] = np.rint(hit_id[:count, group, 0]).astype(np.int32)
            normal[section] = hit_normal[:count, group]
            uv[section] = hit_uv[:count, group]
    found = valid & (geomid >= 0)
    t = np.where(found, t, np.float32(MISS)).astype(np.float32)
    geomid = np.where(found, geomid, -1).astype(np.int32)
    return PrimitiveHit(t, geomid, np.where(found[..., None], normal, np.float32(0)),
                        np.where(found[..., None], uv, np.float32(0)))
