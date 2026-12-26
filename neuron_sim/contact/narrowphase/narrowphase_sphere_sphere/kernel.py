"""Sphere candidates and standalone fixed-slot contact assembly."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _standalone_sbuf
from neuron_sim.contact.narrowphase.narrowphase_sphere_capsule.kernel import _broadcast_copies, _execute
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere.static import BINDING, tables


def _axis(cx, rotation):
    return _math._join(cx, *(rotation.cols(col) for col in (2, 5, 8)))


def execute_ops(tiles, ops):
    for instruction in ops:
        op, dest, source, _ = instruction
        if op == 'sphere_sqrt':
            nisa.activation(dst=_conv._view(tiles, dest), data=_conv._view(tiles, source),
                            op=nl.sqrt, engine=nisa.engine.gpsimd)
        else:
            _execute(tiles, (instruction,))


def _center_line(cx, delta):
    """Round the norm before subtracting radii: near tangency a single ULP can change contact."""
    squared = _math.emit_dot3(cx, delta, delta)
    length = cx.temp(*squared.shape)
    cx.ops.append(('sphere_sqrt', length.ref(), squared.ref(), None))
    cx.instructions['GpSimd'] += 1
    cx.release(squared)
    coincident = cx.binary('lt', length, 1e-15)
    usable = cx.binary('ge', length, 1e-15)
    safe = cx.select(usable, length, 1.)
    cx.release(usable)
    inverse = cx.binary('recip_exact', safe)
    cx.release(safe)
    normal = _math._scale(cx, inverse, delta)
    cx.release(inverse)
    return normal, length, coincident


def _frame(cx, normal, frame):
    direction, length = emit_normalize3(cx, normal)
    cx.release(length)
    magnitude = cx.binary('abs', direction.cols(1))
    use_y = cx.binary('lt', magnitude, .5)
    cx.release(magnitude)
    alignment = cx.select(use_y, direction.cols(1), direction.cols(2))
    projected = _math._scale(cx, alignment, direction)
    cx.release(alignment)
    cx.issue('neg', projected, projected)
    cx.issue('add', projected.cols(1), projected.cols(1), use_y)
    use_z = cx.binary('lt', use_y, 1)
    cx.issue('add', projected.cols(2), projected.cols(2), use_z)
    _math._release(cx, use_y, use_z)
    tangent, length = emit_normalize3(cx, projected)
    _math._release(cx, length, projected)
    third = _math.emit_cross(cx, direction, tangent)
    for row, vector in enumerate((direction, tangent, third)):
        cx.issue('copy', frame.cols(3 * row, 3), vector)
        cx.release(vector)


def emit(cx, model):
    """Write only this family's candidate rows in the caller's resident fields."""
    table = tables(model)
    if table is None:
        return
    family, (first, second) = table
    fields = cx.fields
    for slot, (geom1, geom2) in enumerate(zip(first, second, strict=True), family.slots.start):
        geom1, geom2 = int(geom1), int(geom2)
        pos1, pos2 = (fields['geom_xpos'].rows(index, 1) for index in (geom1, geom2))
        delta = cx.binary('sub', pos2, pos1)
        normal, length, coincident = _center_line(cx, delta)
        cx.release(delta)
        axis1, axis2 = (_axis(cx, fields['geom_xmat'].rows(index, 1)) for index in (geom1, geom2))
        cross = _math.emit_cross(cx, axis1, axis2)
        _math._release(cx, axis1, axis2)
        fallback, cross_length = emit_normalize3(cx, cross)
        _math._release(cx, cross_length, cross)
        for col in range(3):
            cx.issue('copy_if', normal.cols(col), fallback.cols(col), coincident)
        _math._release(cx, fallback, coincident)
        radius1, radius2 = (float(model.geom_size[index, 0]) for index in (geom1, geom2))
        dist = fields['cand_dist'].rows(slot, 1)
        cx.issue('offset', dist, length, -radius1)
        cx.issue('offset', dist, dist, -radius2)
        cx.release(length)
        offset = cx.binary('scale', dist, .5)
        cx.issue('offset', offset, offset, radius1)
        shift = _math._scale(cx, offset, normal)
        pos = fields['cand_pos'].rows(slot, 1)
        cx.issue('add', pos, pos1, shift)
        _math._release(cx, offset, shift)
        _frame(cx, normal, fields['cand_frame'].rows(slot, 1))
        cx.release(normal)


def _build(m, G):
    model = m.cast(np.float32)
    layout = make_contact_layout(model)
    cx = _conv.Context(G)
    shapes = {'contact_' + name: (layout.ncon_max, width) for name, width in _contact_compact._WIDTH.items()}
    shapes.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                  cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                  flags=(1, 1), ncon=(1, 1), overflow_count=(1, getattr(model, 'noverflow', flags.counter_count())))
    outputs = tuple(name for name in BINDING.writes if all(shapes[name]))
    table = tables(model)
    inputs = BINDING.reads if table is not None else outputs
    for name in dict.fromkeys((*inputs, *outputs)):
        cx.fields[name] = cx.temp(*shapes[name], nl.int32 if name in _contact_compact._INT else nl.float32)
    if table is not None:
        emit(cx, model)
        pairs = table[0].pairs
        for pair in range(pairs.start, pairs.stop):
            hit = cx.fields['pair_hit'].rows(pair, 1)
            cx.issue('fill', hit, hit, 1)
        _contact_compact.emit_compact(cx, layout, make_contact_params(model))
    sizes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(_broadcast_copies(cx.ops))
    cx.instructions['Vector'] -= len(cx.ops) - len(ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    count = len(inputs)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def sphere_kernel(a0, a1, a2, a3=None, a4=None, a5=None, a6=None, a7=None, a8=None, a9=None,
                      a10=None, a11=None, a12=None, a13=None, a14=None, a15=None, a16=None):
        args = (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16)
        tiles = [nl.ndarray(sizes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(sizes))]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        execute_ops(tiles, ops)
        results = []
        for index in destinations:
            out = nl.ndarray(sizes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, _standalone_sbuf(cx),
                        sphere_kernel, sizes[:count], tuple(np.int32 if name in _contact_compact._INT else np.float32
                                                           for name in inputs), inputs, outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
