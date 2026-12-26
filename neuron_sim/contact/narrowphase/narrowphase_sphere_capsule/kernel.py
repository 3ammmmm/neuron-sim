"""Sphere–capsule candidates and standalone fixed-slot contact assembly."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _column, _frame, _unit
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _standalone_sbuf
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule.static import BINDING, tables


def _pair(cx, sphere, capsule, slot, sizes):
    positions, matrices = cx.fields['geom_xpos'], cx.fields['geom_xmat']
    center, origin = positions.rows(sphere, 1), positions.rows(capsule, 1)
    axis = _column(cx, matrices.rows(capsule, 1), 2)
    delta = cx.binary('sub', center, origin)
    offset = _math.emit_dot3(cx, delta, axis)
    cx.release(delta)
    half = float(sizes[capsule, 1])
    for comparison, bound in (('ge', half), ('lt', -half)):
        outside = cx.binary(comparison, offset, bound)
        limit = cx.binary('fill', offset, bound)
        cx.issue('copy_if', offset, limit, outside)
        _math._release(cx, outside, limit)
    nearest = _math.emit_scale_add(cx, origin, offset, axis)
    direction = cx.binary('sub', nearest, center)
    _math._release(cx, nearest, offset)

    squared = _math.emit_dot3(cx, direction, direction)
    zero = cx.binary('lt', squared, 2.**-149)
    one = cx.binary('fill', squared, 1.)
    safe = cx.select(zero, one, squared)
    inv_length = emit_rsqrt(cx, safe)
    length = cx.binary('mul', squared, inv_length)
    _math._release(cx, squared, zero, safe, inv_length)
    tiny = cx.binary('lt', length, 1e-15)
    denominator = cx.select(tiny, one, length)
    inverse = emit_recip(cx, denominator)
    normal = _math._scale(cx, inverse, direction)
    _math._release(cx, one, denominator, inverse, direction)
    sphere_axis = _column(cx, matrices.rows(sphere, 1), 2)
    cross = _math.emit_cross(cx, sphere_axis, axis)
    fallback = _unit(cx, cross)
    for col in range(3):
        cx.issue('copy_if', normal.cols(col), fallback.cols(col), tiny)
    _math._release(cx, tiny, sphere_axis, axis, cross, fallback)

    radius = float(sizes[sphere, 0])
    dist = cx.fields['cand_dist'].rows(slot, 1)
    cx.issue('offset', dist, length, -radius)
    cx.issue('offset', dist, dist, -float(sizes[capsule, 0]))
    shift = cx.binary('scale', dist, 0.5)
    cx.issue('offset', shift, shift, radius)
    midpoint = _math.emit_scale_add(cx, center, shift, normal)
    frame = _frame(cx, normal)
    cx.issue('copy', cx.fields['cand_pos'].rows(slot, 1), midpoint)
    cx.issue('copy', cx.fields['cand_frame'].rows(slot, 1), frame)
    _math._release(cx, length, normal, shift, midpoint, frame)


def emit(cx, model, constants=None):
    model = model.cast(np.float32)
    table = tables(model)
    if table is not None:
        family, (spheres, capsules) = table
        for slot, (sphere, capsule) in enumerate(zip(spheres, capsules, strict=True), family.slots.start):
            _pair(cx, int(sphere), int(capsule), slot, model.geom_size)


def _broadcast_copies(ops):
    """Lower a scalar copy followed by contiguous prefix doublings as one broadcast."""
    index = 0
    while index < len(ops):
        op, dest, src, other = ops[index]
        index += 1
        width = dest[4] - dest[3]
        if op == 'copy' and width == 1 and dest[0] != src[0]:
            while index < len(ops):
                next_op, target, origin, _ = ops[index]
                count = target[4] - target[3]
                if (next_op != 'copy' or target[:3] != dest[:3] or target[3] != dest[3] + width
                        or origin != (*dest[:4], dest[3] + count) or count > width):
                    break
                width += count
                index += 1
            if width > 1:
                yield 'broadcast_copy', (*dest[:4], dest[3] + width), src, width
                continue
        yield op, dest, src, other


def _execute(slots, ops):
    for instruction in ops:
        op, dest, src, width = instruction
        if op == 'broadcast_copy':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, src).broadcast(3, width),
                             engine=nisa.vector_engine)
        else:
            _contact_compact.execute_ops(slots, (instruction,))


def _build(model, group, resident):
    cx = _conv.Context(resident)
    layout = make_contact_layout(model)
    shapes = {'contact_' + key: (layout.ncon_max, width) for key, width in _contact_compact._WIDTH.items()}
    shapes.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                  cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                  flags=(1, 1), ncon=(1, 1), overflow_count=(1, getattr(model, 'noverflow', flags.counter_count())))
    writes = tuple(key for key in BINDING.writes if all(shapes[key]))
    table = tables(model)
    inputs = BINDING.reads if table is not None else writes
    for key in dict.fromkeys((*inputs, *writes)):
        cx.fields[key] = cx.temp(*shapes[key], nl.int32 if key in _contact_compact._INT else nl.float32)
    if table is not None:
        emit(cx, model)
        pairs = table[0].pairs
        eligible = cx.fields['pair_hit'].rows(pairs.start, pairs.stop - pairs.start)
        cx.issue('fill', eligible, eligible, 1.)
        _contact_compact.emit_compact(cx, layout, make_contact_params(model.cast(np.float32)))
    sizes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(_broadcast_copies(cx.ops))
    cx.instructions['Vector'] -= len(cx.ops) - len(ops)
    destinations = tuple(cx.fields[key].slot for key in writes)
    count = len(inputs)
    blocks = group // resident
    cx.instructions['DMA'] += count + len(writes)
    physical = tuple((128, group, *shape[2:]) for shape in sizes)

    @nki.jit
    def sphere_capsule(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None,
                       ninth=None, tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None,
                       fifteenth=None, sixteenth=None, seventeenth=None):
        fields = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh,
                  twelfth, thirteenth, fourteenth, fifteenth, sixteenth, seventeenth)
        tiles = [nl.ndarray(sizes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(sizes))]
        results = [nl.ndarray(physical[index], dtypes[index], buffer=nl.shared_hbm) for index in destinations]
        for block in range(blocks):
            start = block * resident
            for index in range(count):
                nisa.dma_copy(dst=tiles[index], src=fields[index][:, start:start + resident, :, :])
            _execute(tiles, ops)
            for output, index in enumerate(destinations):
                nisa.dma_copy(dst=results[output][:, start:start + resident, :, :], src=tiles[index])
        return tuple(results)

    instructions = {key: value * blocks for key, value in cx.instructions.items()}
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, instructions, _standalone_sbuf(cx),
                        sphere_capsule, physical[:count], tuple(np.int32 if key in _contact_compact._INT
                                                           else np.float32 for key in inputs), inputs, writes)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')

    def create():
        resident = G
        while True:
            try:
                return _build(m, G, resident)
            except _conv.CapacityError:
                if resident == 1:
                    raise
                resident = resident // 2 if resident % 2 == 0 else 1

    return m.cache((__name__, G), create)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
