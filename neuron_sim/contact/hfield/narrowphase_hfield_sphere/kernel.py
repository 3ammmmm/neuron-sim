"""Window-local height-field prisms. P and G always index independent environments."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.contact.convex_ccd.narrowphase_sphere_convex import kernel as convex
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.hfield import hfield_pair_broadphase
from neuron_sim.contact.hfield.hfield_sphere_pair.kernel import _FACES
from neuron_sim.contact.hfield.narrowphase_hfield_sphere.static import BINDING, tables
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _frame
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout


# Widest float32 moving operand (and PSUM result) one matrix-engine product accepts on NeuronCore-v3.
_MOVING_COLUMNS = 512


@dataclass(kw_only=True)
class HFieldKernel(_conv.Kernel):
    """Count all declared wrapper slots separately from the live tile peak."""

    sbuf_slot_bytes: int


def _constant(work, value):
    tile = work.temp(*value.shape)
    work.cx.ops.append(('hull_constant', tile.ref(), np.ascontiguousarray(value, np.float32), None))
    work.cx.instructions['DMA'] += 1
    return tile


def _axis(work, lower, upper, half, length, cells):
    op = work.op

    def scaled(value):
        fraction = op('scale', op('offset', value, half), .5 / half)
        return op('scale', fraction, float(length - 1))

    def rounded(value):
        integer = work.temp(1, 1, nl.int32)
        work.cx.issue('copy', integer, value)
        return op('copy', integer)

    low, high = scaled(lower), scaled(upper)
    first, last = rounded(low), rounded(high)
    first = op('sub', first, op('greater', first, low))
    last = op('add', last, op('greater', high, last))
    limit = float(length - 1)
    first = work.choose(op('ge', first, 0.), first, 0.)
    last = work.choose(op('le', last, limit), last, limit)
    line = op('le', op('abs', op('sub', first, last)), 0.)
    first = op('sub', first, op('mul', line, op('ge', first, 1.)))
    last = op('add', last, op('mul', line, op('lt', last, limit)))
    indices = _constant(work, np.arange(length, dtype=np.float32)[None, :])
    masks, coords, valid = [], [], []
    for offset in range(cells + 1):
        index = op('offset', first, float(offset))
        masks.append(op('le', op('abs', op('sub', indices, index)), 0.))
        coords.append(op('offset', op('scale', index, 2 * half / limit), -half))
        valid.append(op('greater', last, index))
    return masks, coords, valid


def _height_blocks(work, field):
    data = field.hfield_data
    blocks = []
    for start in range(0, len(data), 128):
        block = np.array(data[start:start + 128], dtype=np.float32, order='C', copy=True)
        tile = work.temp(1, block.shape[1])
        work.cx.ops.append(('selector', tile.ref(), block, None))
        work.cx.instructions['DMA'] += 1
        blocks.append((start, len(block), tile))
    return blocks


def emit_subgrid(work, field, blocks, lower, upper, window):
    """Return x/y coordinates, cell masks and scaled corner heights owned by work."""
    cx, op = work.cx, work.op
    rows, cols = field.hfield_data.shape
    size = tuple(map(float, field.hfield_size))
    horizontal, xx, xvalid = _axis(work, lower.cols(0), upper.cols(0), size[0], cols, window[1])
    vertical, yy, yvalid = _axis(work, lower.cols(1), upper.cols(1), size[1], rows, window[0])
    heights = []
    scratch = cx.temp(1, 128)
    chunks = len(range(0, cols, _MOVING_COLUMNS))
    for mask in vertical:
        line = cx.temp(1, cols)
        for start, length, weights in blocks:
            cx.ops.append(('height_row', line.ref(), mask.cols(start, length).ref(), (weights.slot, scratch.slot)))
            # One transpose and one copy per lane, then one matmul and one copy or add per column chunk.
            cx.instructions['Tensor'] += (1 + chunks) * cx.G
            cx.instructions['Vector'] += (1 + chunks) * cx.G
        corners = []
        for column in horizontal:
            product = cx.binary('mul', line, column)
            corners.append(op('scale', work.sum(product), size[2]))
            cx.release(product)
        heights.append(corners)
        cx.release(line)
    cx.release(scratch)
    return xx, yy, xvalid, yvalid, heights


def emit_prisms(work, subgrid, window, base, lower_z, active, release=False):
    """Yield six xyz triples and a validity mask in cell-major, triangle-minor order.

    By default every mask stays owned by work. With release=True each cell's scratch, the yielded masks
    included, is released when the caller asks for the next cell, so the caller must copy what it keeps
    before advancing; the scratch then stays bounded on any window.
    """
    xx, yy, xvalid, yvalid, heights = subgrid
    bottom = work.op('fill', active, -float(base))
    for row in range(window[0]):
        for col in range(window[1]):
            scratch = _convex._Work(work.cx) if release else work
            op = scratch.op
            cell = op('mul', active, op('mul', xvalid[col], yvalid[row]))
            for tri in range(2):
                corners = ((row + 1 - tri, col), (row, col + tri), (row + 1, col + 1))
                floor = [(xx[right], yy[up], bottom) for up, right in corners]
                roof = [(xx[right], yy[up], heights[up][right]) for up, right in corners]
                above = [op('greater', lower_z, point[2]) for point in roof]
                outside = op('mul', op('mul', above[0], above[1]), above[2])
                yield floor + roof, op('mul', cell, op('lt', outside, 1.))
            if release:
                scratch.keep()


def _features(work, vertices):
    op = work.op

    def pack(indices):
        return tuple(work.own(_math._join(work.cx, *(vertices[index][axis] for index in indices)))
                     for axis in range(3))

    def difference(left, right):
        return [op('sub', first, second) for first, second in zip(left, right, strict=True)]

    def cross(left, right):
        return [op('sub', op('mul', left[first], right[second]), op('mul', left[second], right[first]))
                for first, second in ((1, 2), (2, 0), (0, 1))]

    faces = [face + face[-1:] * (4 - len(face)) for face in _FACES]
    polygon = [pack(indices) for indices in zip(*faces, strict=True)]
    normal = cross(difference(polygon[1], polygon[0]), difference(polygon[-1], polygon[0]))
    inverse = work.own(emit_rsqrt(work.cx, convex._dot(work, normal, normal)))
    unit = [op('mul', axis, inverse) for axis in normal]
    sides = [(point, cross(difference(polygon[(index + 1) % 4], point), unit))
             for index, point in enumerate(polygon)]
    edges = dict.fromkeys(tuple(sorted((point, face[index - 1]))) for face in _FACES
                          for index, point in enumerate(face))
    first, second = zip(*edges, strict=True)
    starts = pack(first)
    return unit, polygon[0], sides, starts, difference(pack(second), starts)


def _contacts(cx, vertices, valid, pose, radius, margin, slots):
    work = _convex._Work(cx)
    count = len(slots)
    features = _features(work, vertices)
    masks = [_constant(work, np.ones((count, width), np.float32)) for width in (5, 9)]
    gap, point, inward = convex.emit_sphere_convex(cx, pose[0], radius, *pose[1:], *features, *masks)
    work.keep()
    frame = work.temp(count, 9)
    _frame(cx, work.op('neg', inward), frame)
    hit = work.op('mul', valid, work.op('greater', margin, gap))
    for name, source, fill in (('dist', gap, CONTACT_INACTIVE_DIST), ('pos', point, 0.), ('frame', frame, 0.)):
        _conv.scatter_static(cx, cx.fields['cand_' + name], slots, work.choose(hit, source, fill))
    for tile in (gap, point, inward):
        cx.release(tile)
    work.keep()


def _batch(cx, model, entries, hits):
    batch = _convex._Work(cx)
    count = sum(width for _, (_, width), _ in entries)
    vertices = [[batch.temp(count, 1) for axis in range(3)] for vertex in range(6)]
    valid = batch.temp(count, 1)
    pose = [batch.temp(count, width) for width in (3, 3, 9)]
    slots, radii, margins = [], [], []
    assets = {}
    for pair, (start, width), (hill, sphere, field, radius, margin, window) in entries:
        work = _convex._Work(cx)
        op = work.op
        asset = model.geom_dataid[hill]
        if asset not in assets:
            assets[asset] = _height_blocks(batch, field)
        pos = cx.fields['geom_xpos']
        center, origin = pos.rows(int(sphere), 1), pos.rows(int(hill), 1)
        matrix = cx.fields['geom_xmat'].rows(int(hill), 1)
        for dest, source in zip(pose, (center, origin, matrix), strict=True):
            work.extra('expand', dest.rows(len(slots), width), source)
        local = work.own(_math.emit_mat_t_vec(cx, matrix, op('sub', center, origin)))
        lower = op('offset', op('offset', local, -float(radius)), -float(margin))
        upper = op('offset', op('offset', local, float(radius)), float(margin))
        active = op('copy', hits.rows(pair, 1))
        size = field.hfield_size
        for axis in range(3):
            active = op('mul', active, op('le', lower.cols(axis), float(size[axis])))
            active = op('mul', active, op('ge', upper.cols(axis), -float(size[3 if axis == 2 else axis])))
        grid = emit_subgrid(work, field, assets[asset], lower, upper, window)
        prisms = emit_prisms(work, grid, window, size[3], lower.cols(2), active)
        for offset, (points, mask) in enumerate(prisms):
            index = len(slots)
            cx.issue('copy', valid.rows(index, 1), mask)
            for target, point in zip(vertices, points, strict=True):
                for dest, source in zip(target, point, strict=True):
                    cx.issue('copy', dest.rows(index, 1), source)
            slots.append(start + offset)
            radii.append(radius)
            margins.append(margin)
        work.keep()
    _contacts(cx, vertices, valid, pose, _constant(batch, np.array(radii)[:, None]),
              _constant(batch, np.array(margins)[:, None]), slots)
    batch.keep()


def emit(cx, model):
    """Write only family candidate intervals; leave incoming pair eligibility intact."""
    table = tables(model)
    if table is None:
        return
    family, intervals, rows = table
    work = _convex._Work(cx)
    constants = tuple(_constant(work, value) for value in hfield_pair_broadphase.coefficients(model))
    hits = work.temp(make_contact_layout(model).npair, 1)
    fields = cx.fields
    cx.fields = dict(fields, pair_hit=hits)
    try:
        hfield_pair_broadphase.emit(cx, model, constants)
    finally:
        cx.fields = fields
    work.keep(hits)
    entries, count = [], 0
    for pair, (interval, row) in enumerate(zip(intervals, rows, strict=True), family.pairs.start):
        width = interval[1]
        if width > 50:
            raise _conv.CapacityError(f'hfield_sphere pair {pair}: {width} slots exceeds mjMAXCONPAIR=50')
        if entries and (count + width) * cx.G > 32:
            _batch(cx, model, entries, hits)
            entries, count = [], 0
        entries.append((pair, interval, row))
        count += width
    _batch(cx, model, entries, hits)
    work.keep()


def execute_ops(slots, ops):
    for instruction in ops:
        kind, dest, source, args = instruction
        if kind == 'height_row':
            target = slots[dest[0]]
            start, end = source[3], source[4]
            length = end - start
            cols = target.shape[3]
            for group in range(target.shape[1]):
                trans = nl.ndarray((length, 128), nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=trans, data=slots[source[0]][:, group, 0, start:end])
                stationary = slots[args[1]][:length, group, 0, :]
                nisa.tensor_copy(dst=stationary, src=trans, engine=nisa.vector_engine)
                # The matrix engine takes at most _MOVING_COLUMNS float32 moving columns, so wide rows go in chunks.
                for first in range(0, cols, _MOVING_COLUMNS):
                    last = min(first + _MOVING_COLUMNS, cols)
                    result = nl.ndarray((128, last - first), nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=result, stationary=stationary, moving=slots[args[0]][:length, 0, 0, first:last],
                                   accumulate=False)
                    row = target[:, group, 0, first:last]
                    if start == 0:
                        nisa.tensor_copy(dst=row, src=result, engine=nisa.vector_engine)
                    else:
                        nisa.tensor_tensor(dst=row, data1=result, data2=row, op=nl.add, engine=nisa.vector_engine)
        else:
            hfield_pair_broadphase.execute_ops(slots, (instruction,), convex.execute_ops)


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_contact_layout(model)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                ncon=(1, 1), flags=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))))
    family_table = tables(model)
    writes = tuple(name for name in BINDING.writes if all(dims[name]))
    reads = BINDING.reads if family_table is not None else writes
    for name in dict.fromkeys((*reads, *writes)):
        cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in compact._INT else nl.float32)
    if family_table is not None:
        emit(cx, model)
        pair_slice = family_table[0].pairs
        eligible = cx.fields['pair_hit'].rows(pair_slice.start, pair_slice.stop - pair_slice.start)
        cx.issue('fill', eligible, eligible, 1)
        compact.emit_compact(cx, layout, make_contact_params(model))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), convex._broadcast_copies(cx)
    count = len(reads)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None, ninth=None,
               tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None, fifteenth=None,
               sixteenth=None, seventeenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return HFieldKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak, kernel,
                        shapes[:count], tuple(np.int32 if key in compact._INT else np.float32 for key in reads),
                        input_names=reads, output_names=writes, sbuf_slot_bytes=cx.slot_bytes)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
