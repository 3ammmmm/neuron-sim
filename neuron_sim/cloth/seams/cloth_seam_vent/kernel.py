"""Resident seam geometry, donor-limited exchange and pressure feedback."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, Tile, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.cloth.loads.cloth_pressure.kernel import bind
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.cloth.seams.cloth_seam_vent.static import BINDING


def _shells(model, faces, sides):
    if len({frozenset(face) for face in faces.tolist()}) != len(faces):
        raise ValueError('duplicate physical face')
    shells = []
    for chamber in range(int(sides.max()) + 1):
        indices = np.flatnonzero((sides == chamber).any(axis=1))
        reverse = sides[indices, 1] == chamber
        shell = faces[indices]
        shell[reverse] = shell[reverse, ::-1]
        anchors = bind(shell, model.nvertex).anchors
        if len(anchors) != 1:
            raise ValueError('expected one closed shell per chamber')
        shells.append((indices.tolist(), reverse.tolist(), anchors[0]))
    return shells


def _geometry(cx, points, finite, active, faces, shells):
    intact = cx.binary('copy', active)
    corners = []
    for indices in faces.T.tolist():
        corners.append(gather_static(cx, points, indices))
        cx.issue('mul', intact, intact, gather_static(cx, finite, indices))
    origin, first, second = corners
    cross = emit_cross(cx, cx.binary('sub', first, origin), cx.binary('sub', second, origin))
    magnitude = cx.temp(len(faces), 1)
    cx.issue('sum_cols', magnitude, cx.binary('abs', cross))
    nonzero = cx.binary('greater', magnitude, cx.binary('fill', magnitude, 0.))
    cx.issue('mul', intact, intact, nonzero)
    volume = cx.temp(len(shells), 1)
    closed = cx.binary('fill', volume, 1.)
    cx.issue('fill', volume, volume, 0.)
    for chamber, (indices, reverse, anchor) in enumerate(shells):
        offsets = gather_static(cx, origin, indices)
        base = gather_static(cx, points, [anchor] * len(indices))
        cx.issue('sub', offsets, offsets, base)
        normals = gather_static(cx, cross, indices)
        terms = emit_dot3(cx, offsets, normals)
        total, mask = volume.rows(chamber, 1), closed.rows(chamber, 1)
        for row, face in enumerate(indices):
            cx.issue('mul', mask, mask, intact.rows(face, 1))
            cx.issue('sub' if reverse[row] else 'add', total, total, terms.rows(row, 1))
        for tile in (offsets, base, normals, terms):
            cx.release(tile)
    cx.issue('scale', volume, volume, 1 / 6)
    return cx.select(closed, volume, 0.), cx.binary('scale', cross, 0.5)


def _strips(cx, points, finite, edges, coordinate, width, damage, permeability):
    usable = cx.binary('fill', damage, 1.)
    lips = []
    for side in range(2):
        ends = []
        for corner in range(2):
            indices = edges[:, side, corner].tolist()
            cx.issue('mul', usable, usable, gather_static(cx, finite, indices))
            endpoint = gather_static(cx, points, indices)
            weights = coordinate[:, side] if corner else 1 - coordinate[:, side]
            for index, weight in enumerate(weights.tolist()):
                row = endpoint.rows(index, 1)
                cx.issue('scale', row, row, weight)
            ends.append(endpoint)
        lips.append(cx.binary('add', *ends))
    delta = cx.binary('sub', lips[1], lips[0])
    square = cx.select(usable, emit_dot3(cx, delta, delta), 0.)
    positive = cx.binary('greater', square, cx.binary('fill', square, 0.))
    inverse = emit_rsqrt(cx, cx.select(positive, square, 1.))
    gap = cx.binary('mul', square, inverse)
    area = cx.select(cx.binary('ge', damage, 1.), gap, 0.)
    for index, value in enumerate(width.tolist()):
        row = area.rows(index, 1)
        cx.issue('scale', row, row, value)
    return gap, area, cx.binary('mul', area, permeability)


def _with_exterior(cx, values, exterior):
    count = values.shape[0]
    result = cx.temp(count + 1, 1)
    cx.issue('copy', result.rows(0, count), values)
    cx.issue('copy', result.rows(count, 1), exterior)
    return result


def _inverse(cx, value, mask):
    return emit_recip_or(cx, value, mask, 0., seed=lambda ctx, src: ctx.binary('recip_exact', src), steps=0)


def _indices(pairs, count):
    return [[count if index == -1 else index for index in column] for column in pairs.T.tolist()]


def _exchange(cx, gas, valid, initial, exterior, step, conductance, openings):
    count = gas.shape[0]
    start, end = _indices(openings, count)
    one = cx.binary('fill', exterior, 1.)
    pressure = _with_exterior(cx, initial, exterior)
    enabled = _with_exterior(cx, valid, one)
    drive = cx.binary('sub', gather_static(cx, pressure, start), gather_static(cx, pressure, end))
    mask = cx.binary('mul', gather_static(cx, enabled, start), gather_static(cx, enabled, end))
    demand = cx.binary('mul_rows', conductance, step)
    cx.issue('mul', demand, demand, drive)
    demand = cx.select(mask, demand, 0.)
    forward = cx.binary('ge', demand, 0.)
    zero = cx.binary('fill', demand, 0.)
    outgoing = cx.binary('fill', gas, 0.)
    incoming = cx.binary('fill', gas, 0.)
    losses = cx.binary('fill', exterior, 0.)
    intake = cx.binary('fill', exterior, 0.)

    def accumulate(values, target, receiving):
        positive = cx.select(forward, values, 0.)
        negative = cx.select(forward, zero, values)
        for index, (left, right) in enumerate(zip(start, end, strict=True)):
            if receiving:
                left, right = right, left
            for chamber, amount, op in ((left, positive, 'add'), (right, negative, 'sub')):
                if chamber != count:
                    row = target.rows(chamber, 1)
                    cx.issue(op, row, row, amount.rows(index, 1))
        cx.release(positive)
        cx.release(negative)

    accumulate(demand, outgoing, False)
    limited = cx.binary('greater', outgoing, gas)
    ratio = cx.binary('mul', gas, _inverse(cx, outgoing, limited))
    scales = _with_exterior(cx, cx.select(limited, ratio, 1.), one)
    donor = cx.select(forward, gather_static(cx, scales, start), gather_static(cx, scales, end))
    transfer = cx.binary('mul', demand, donor)
    accumulate(transfer, incoming, True)
    for index, (left, right) in enumerate(zip(start, end, strict=True)):
        if count in (left, right):
            total = losses if right == count else intake
            cx.issue('add', total, total, transfer.rows(index, 1))
    spent = cx.select(limited, gas, outgoing)
    updated = cx.binary('add', cx.binary('sub', gas, spent), incoming)
    running = cx.binary('greater', step, cx.binary('fill', step, 0.))
    flux = cx.binary('mul_rows', transfer, _inverse(cx, step, running))
    return cx.binary('sub', losses, intake), flux, transfer, updated


def emit(cx, model, faces, sides, shells, edges, openings, **fields):
    """Borrow resident inputs and return nonempty physical outputs in binding order."""
    borrowed = set(range(len(cx.shapes))) - cx.free

    def retain(*tiles):
        keep = borrowed | {tile.slot for tile in tiles}
        for slot in set(range(len(cx.shapes))) - cx.free - keep:
            rows, width = cx.shapes[slot][2:]
            cx.release(Tile(slot, 0, rows, 0, width))

    position, gas, exterior = fields['position'], fields['gas'], fields['external_pressure']
    exponent = cx.binary('mask_bits', position, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    finite = cx.temp(model.nvertex, 1)
    cx.issue('min_cols', finite, exponent)
    points = cx.binary('fill', position, 0.)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), position.cols(axis), finite)
    volume, area = _geometry(cx, points, finite, fields['active'], faces, shells)
    retain(volume, area, points, finite)
    valid = cx.binary('greater', volume, cx.binary('fill', gas, 0.))
    bits = cx.temp(len(shells), 1, nl.int32)
    cx.issue('copy', bits, valid)
    inverse = _inverse(cx, volume, valid)
    initial = cx.binary('mul', gas, inverse)
    strips = flows = ()
    if len(edges):
        coordinate = np.broadcast_to(np.asarray(model.coordinate, np.float32), edges.shape[:2])
        width = np.broadcast_to(np.asarray(model.width, np.float32), (len(edges),))
        if not ((coordinate >= 0) & (coordinate <= 1)).all() or not (np.isfinite(width) & (width >= 0)).all():
            raise ValueError('invalid material coordinates or strip widths')
        strips = _strips(cx, points, finite, edges, coordinate, width, fields['damage'], fields['permeability'])
        retain(volume, area, valid, bits, inverse, initial, *strips)
        loss, flux, transfer, updated = _exchange(cx, gas, valid, initial, exterior, fields['dt'], strips[2], openings)
        flows = flux, transfer
    else:
        loss, updated = cx.binary('fill', exterior, 0.), cx.binary('copy', gas)
    outputs = (*strips, loss, volume, bits, initial, *flows, updated)
    retain(area, valid, inverse, *outputs)
    pressure = cx.binary('mul', updated, inverse)
    boundary = _with_exterior(cx, cx.select(valid, pressure, gather_static(cx, exterior, [0] * len(shells))), exterior)
    minus, plus = _indices(sides, len(shells))
    jump = cx.binary('sub', gather_static(cx, boundary, minus), gather_static(cx, boundary, plus))
    for axis in range(3):
        cx.issue('mul', area.cols(axis), area.cols(axis), jump)
    share = cx.binary('scale', area, 1 / 3)
    nodes = cx.binary('fill', position, 0.)
    for index, face in enumerate(faces.tolist()):
        for vertex in face:
            row = nodes.rows(vertex, 1)
            cx.issue('add', row, row, share.rows(index, 1))
    retain(*outputs, pressure, area, nodes)
    return (*outputs, pressure, area, nodes)


def build(m, G=1):
    """Specialize the signed shell and stitch maps, never the current frame."""
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    faces, sides, edges, openings = map(np.asarray, (model.faces, model.sides, model.edges, model.openings))
    if faces.ndim != 2 or faces.shape[1:] != (3,) or faces.dtype.kind not in 'iu' or not len(faces):
        raise ValueError('expected nonempty integer triangles')
    if edges.ndim != 3 or edges.shape[1:] != (2, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs')
    if ((edges < 0) | (edges >= model.nvertex)).any():
        raise IndexError('stitch vertex out of bounds')
    for pairs, size in ((sides, len(faces)), (openings, len(edges))):
        if (pairs.shape != (size, 2) or pairs.dtype.kind != 'i' or (pairs < -1).any()
                or (pairs[:, 0] == pairs[:, 1]).any()):
            raise ValueError('expected distinct signed chamber pairs')
    shells = _shells(model, faces, sides)
    if (openings >= len(shells)).any():
        raise ValueError('unknown chamber')
    cx = Context(group)
    sizes = ((model.nvertex, 3), (len(shells), 1), (len(edges), 1), (len(edges), 1),
             (int(bool(len(edges))), 1), (1, 1), (len(faces), 1))
    inputs = {name: cx.temp(*shape, nl.int32 if name == 'active' else nl.float32)
              for name, shape in zip(BINDING.reads, sizes, strict=True) if shape[0]}
    results = emit(cx, model, faces, sides, shells, edges, openings, **inputs)
    outputs = tuple(tile.slot for tile in results)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    ninputs = len(inputs)
    cx.instructions['DMA'] = ninputs + len(outputs)

    @nki.jit
    def kernel(position, gas, third, fourth, fifth=None, sixth=None, seventh=None):
        args = (position, gas, third, fourth, fifth, sixth, seventh)
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(ninputs):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
        execute_ops(slots, ops)
        result = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            result.append(out)
        return tuple(result)

    empty = () if len(edges) else ('gap', 'area', 'conductance', 'flux', 'transfer')
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes, kernel,
                  shapes[:ninputs], (np.float32,) * (ninputs - 1) + (np.int32,), tuple(inputs),
                  tuple(name for name in BINDING.writes if name not in empty))
