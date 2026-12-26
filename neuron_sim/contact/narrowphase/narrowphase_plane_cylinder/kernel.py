"""Plane–cylinder manifold generation on resident candidate tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _standalone_sbuf
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.static import BINDING, tables


def _unit(cx, vector):
    unit, length = emit_normalize3(cx, vector)
    cx.release(length)
    return unit


def _column(cx, matrix, index):
    return _math._join(cx, *(matrix.cols(row * 3 + index) for row in range(3)))


def _frame(cx, normal):
    unit = _unit(cx, normal)
    magnitude = cx.binary('abs', unit.cols(1))
    along_y = cx.binary('lt', magnitude, 0.5)
    basis = cx.temp(1, 3)
    cx.issue('fill', basis.cols(0), unit.cols(0), 0.)
    cx.issue('copy', basis.cols(1), along_y)
    cx.issue('ge', basis.cols(2), magnitude, 0.5)
    component = cx.select(along_y, unit.cols(1), unit.cols(2))
    parallel = _math._scale(cx, component, unit)
    cx.issue('sub', basis, basis, parallel)
    tangent = _unit(cx, basis)
    third = _math.emit_cross(cx, unit, tangent)
    frame = _math._join(cx, unit, tangent, third)
    _math._release(cx, unit, magnitude, along_y, basis, component, parallel, tangent, third)
    return frame


def _masked_write(cx, dest, value, valid, default):
    cx.issue('fill', dest, dest, default)
    for col in range(dest.shape[1]):
        cx.issue('copy_if', dest.cols(col), value.cols(col), valid)


def _pair(cx, plane, cylinder, radius, half, margin, inactive, first):
    positions, matrices = cx.fields['geom_xpos'], cx.fields['geom_xmat']
    center = positions.rows(cylinder, 1)
    normal = _column(cx, matrices.rows(plane, 1), 2)
    rotation = matrices.rows(cylinder, 1)
    axis = _column(cx, rotation, 2)
    projection = _math.emit_dot3(cx, normal, axis)
    sign = cx.binary('le', projection, 0.)
    cx.issue('scale', sign, sign, 2.)
    cx.issue('offset', sign, sign, -1.)
    near_axis = _math._scale(cx, sign, axis)
    delta = cx.binary('sub', center, positions.rows(plane, 1))
    height = _math.emit_dot3(cx, delta, normal)
    perpendicular = _math.emit_cross(cx, near_axis, normal)
    inward = _math.emit_cross(cx, near_axis, perpendicular)
    squared = _math.emit_dot3(cx, inward, inward)
    radial = _unit(cx, inward)
    cx.issue('lt', squared, squared, 1e-12)
    for col in range(3):
        cx.issue('copy_if', radial.cols(col), rotation.cols(3 * col), squared)
    cx.issue('scale', radial, radial, radius)
    cx.issue('scale', near_axis, near_axis, half)
    _math._release(cx, axis, sign, perpendicular, delta, inward, squared)

    radial_depth = _math.emit_dot3(cx, radial, normal)
    cx.issue('abs', projection, projection)
    cx.issue('scale', projection, projection, -half)
    near = cx.binary('add', height, projection)
    far = cx.binary('sub', height, projection)
    edge = cx.binary('add', near, radial_depth)
    cx.issue('add', far, far, radial_depth)
    side_depth = cx.binary('scale', radial_depth, -0.5)
    cx.issue('add', side_depth, near, side_depth)
    cross = _math.emit_cross(cx, radial, near_axis)
    side = _unit(cx, cross)
    cx.issue('scale', side, side, radius * (3**0.5 / 2))
    half_radial = cx.binary('scale', radial, 0.5)
    frame = _frame(cx, normal)
    gate = cx.binary('le', edge, margin)
    _math._release(cx, cross, near, height, projection, radial_depth)
    for ordinal, depth in enumerate((edge, far, side_depth, side_depth)):
        if ordinal < 2:
            point = cx.binary('add', center, radial)
            cx.issue('add' if ordinal == 0 else 'sub', point, point, near_axis)
        else:
            point = cx.binary('add' if ordinal == 2 else 'sub', center, side)
            cx.issue('add', point, point, near_axis)
            cx.issue('sub', point, point, half_radial)
        half_depth = cx.binary('scale', depth, -0.5)
        position = _math.emit_scale_add(cx, point, half_depth, normal)
        valid = cx.binary('le', depth, margin)
        cx.issue('mul', valid, valid, gate)
        for name, value, default in (('dist', depth, inactive), ('pos', position, 0.), ('frame', frame, 0.)):
            _masked_write(cx, cx.fields['cand_' + name].rows(first + ordinal, 1), value, valid, default)
        _math._release(cx, point, half_depth, position, valid)
    _math._release(cx, normal, radial, near_axis, edge, far, side_depth, side, half_radial, frame, gate)


def emit(cx, model, constants=None):
    family = tables(model.cast(np.float32))
    if family is None:
        return
    slots, planes, cylinders, sizes, margins, includes = family
    for index, (plane, cylinder) in enumerate(zip(planes, cylinders, strict=True)):
        _pair(cx, int(plane), int(cylinder), float(sizes[index, 0]), float(sizes[index, 1]),
              float(margins[index]), max(float(includes[index]), CONTACT_INACTIVE_DIST), slots.start + 4 * index)


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_contact_layout(model)
    shapes = {'contact_' + name: (layout.ncon_max, width) for name, width in _contact_compact._WIDTH.items()}
    counters = getattr(model, 'noverflow', max(1, flags.counter_count()))
    shapes.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(layout.ncand, 1),
                  cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9), pair_hit=(layout.npair, 1),
                  flags=(1, 1), ncon=(1, 1), overflow_count=(1, counters))
    writes = tuple(name for name in BINDING.writes if shapes[name][0])
    active = tables(model) is not None
    inputs = BINDING.reads if active else (*writes[-3:], *writes[:-3])
    for name in dict.fromkeys((*inputs, *writes)):
        cx.fields[name] = cx.temp(*shapes[name], nl.int32 if name in _contact_compact._INT else nl.float32)
    if active:
        emit(cx, model)
        _contact_compact.emit_compact(cx, layout, make_contact_params(model.cast(np.float32)))
    sizes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in writes)
    count = len(inputs)
    cx.instructions['DMA'] += count + len(writes)

    def execute(fields):
        tiles = [nl.ndarray(sizes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(sizes))]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=fields[index])
        _contact_compact.execute_ops(tiles, ops)
        results = []
        for index in destinations:
            out = nl.ndarray(sizes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            results.append(out)
        return tuple(results)

    if active:
        @nki.jit
        def plane_cylinder(xpos, xmat, dist, pos, frame, hit, bits, overflow):
            return execute((xpos, xmat, dist, pos, frame, hit, bits, overflow))
    else:
        @nki.jit
        def plane_cylinder(ncon, bits, overflow, raw_dist=None, raw_pos=None, raw_frame=None, dist=None,
                           pos=None, frame=None, cand=None, geom=None, dim=None, margin=None, friction=None,
                           solref=None, solreffriction=None, solimp=None):
            return execute((ncon, bits, overflow, raw_dist, raw_pos, raw_frame, dist, pos, frame, cand, geom,
                            dim, margin, friction, solref, solreffriction, solimp))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, _standalone_sbuf(cx),
                        plane_cylinder, sizes[:count], tuple(np.int32 if name in _contact_compact._INT
                                                            else np.float32 for name in inputs), inputs, writes)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
