"""Fuse the sphere–ellipsoid dispatch and uncompacted candidate writes."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase import sphere_ellipsoid_route as route
from neuron_sim.contact.narrowphase import sphere_ellipsoid_legacy as legacy
from neuron_sim.contact.narrowphase import sphere_ellipsoid_record_store as store
from neuron_sim.contact.narrowphase import sphere_ellipsoid_shallow as shallow
from neuron_sim.contact.narrowphase import sphere_ellipsoid_native_deep as deep
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_sphere_ellipsoid.static import BINDING
from neuron_sim.types import DisableBit

OPERATOR = Operator(
    name="sphere_ellipsoid_candidates",
    summary="Sphere-ellipsoid contact candidates written uncompacted for the native or legacy query.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def _constants(cx, values):
    tile = cx.temp(*values.shape)
    for row, entries in enumerate(values):
        for column, value in enumerate(entries):
            dst = tile.rows(row, 1).cols(column)
            cx.issue('fill', dst, dst, float(value))
    return tile


def _native(cx, model, pairs, margins, xpos, xmat, records):
    spheres, ellipsoids = pairs.T
    radius = _constants(cx, model.geom_size[spheres, :1])
    axes = _constants(cx, model.geom_size[ellipsoids])
    centers = _conv.gather_static(cx, xpos, spheres)
    origins = _conv.gather_static(cx, xpos, ellipsoids)
    rotations = _conv.gather_static(cx, xmat, ellipsoids)
    margin = _constants(cx, margins[:, None])
    opt = model.opt
    covered, *external = shallow.emit(cx, radius, axes, centers, origins, rotations, opt, margin)
    # Lanes the shallow query does not cover take the EPA record, as in the reference: a center inside the
    # ellipsoid, or one within ccd_tolerance outside its surface (the full-radius sphere still overlaps it).
    needs_epa = cx.temp(len(pairs), 1)
    cx.issue('copy', needs_epa, covered)
    cx.issue('scale', needs_epa, needs_epa, -1.)
    cx.issue('offset', needs_epa, needs_epa, 1.)
    _math._release(cx, margin, covered)
    geometry = centers, radius, origins, rotations, axes
    for index, ellipsoid in enumerate(ellipsoids):
        pose = tuple(tile.rows(index, 1) for tile in geometry)
        flag = needs_epa.rows(index, 1)
        internal = deep.emit(cx, *pose, ccd_iterations=int(opt.ccd_iterations), ccd_tolerance=float(opt.ccd_tolerance),
                             interior=flag)
        outside = _math._join(cx, *(tile.rows(index, 1) for tile in external))
        inside = _math._join(cx, *internal)
        selected = route.emit(cx, model, ellipsoid, pose[0], pose[2], pose[3], outside, inside, None, deep=flag)
        for target, start in zip(records, (0, 1, 2, 5), strict=True):
            cx.issue('copy', target.rows(index, 1), selected.cols(start, target.shape[1]))
        _math._release(cx, *internal, outside, inside, selected)
    _math._release(cx, *external, *geometry, needs_epa)


def _legacy(cx, model, pairs, margins, xpos, xmat, records):
    opt = model.opt
    for index, pair in enumerate(pairs):
        poses = tuple(_conv.gather_static(cx, tile, pair) for tile in (xpos, xmat))
        sizes = tuple(tuple(map(float, size)) for size in model.geom_size[pair])
        result = legacy.emit(cx, *poses, sizes, float(opt.ccd_tolerance), int(opt.ccd_iterations),
                             margin=float(margins[index]))
        for target, source in zip(records, result, strict=True):
            cx.issue('copy', target.rows(index, 1), source)
        _math._release(cx, *poses, *result)


def emit(cx, model):
    """Borrow BINDING fields; replace only this family's hit and geometry rows."""
    model = model.cast(np.float32)
    layout = make_contact_layout(model)
    family = next((entry for entry in layout.families if entry.name == 'sphere_ellipsoid'), None)
    if family is None:
        return
    pairs = layout.pair_geom[family.pairs]
    params = make_contact_params(model)
    margins = params.margin[family.slots] + params.gap[family.slots]
    records = (cx.temp(len(pairs), 1, nl.int32), *(cx.temp(len(pairs), width) for width in (1, 3, 9)))
    query = _legacy if model.opt.disableflags & DisableBit.NATIVECCD else _native
    query(cx, model, pairs, margins, cx.fields['geom_xpos'], cx.fields['geom_xmat'], records)
    candidates = tuple(cx.fields[name] for name in BINDING.writes)
    present = cx.temp(len(pairs), 1, nl.int32)
    cx.issue('fill', present, present, 1.)
    store.emit(cx, family, params.includemargin, candidates, present, *records)
    _math._release(cx, present, *records)


def _build(model, group):
    layout = make_contact_layout(model)
    cx = _conv.Context(group)
    ports = ((model.ngeom, 3), (model.ngeom, 9), (layout.npair, 1, nl.int32),
             (layout.ncand, 1), (layout.ncand, 3), (layout.ncand, 9))
    for name, shape in zip(BINDING.reads, ports, strict=True):
        cx.fields[name] = cx.temp(*shape)
    emit(cx, model)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    use_legacy = bool(model.opt.disableflags & DisableBit.NATIVECCD)

    @nki.jit
    def kernel(xpos, xmat, hit, distance, position, frame):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((xpos, xmat, hit, distance, position, frame)):
            nisa.dma_copy(dst=tiles[index], src=field)
        if use_legacy:
            legacy.execute_ops(tiles, ops)
        else:
            deep.execute_ops(tiles, ops)
        result = []
        for index in outputs:
            field = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=tiles[index])
            result.append(field)
        return tuple(result)

    cx.instructions['DMA'] += len(ports) + len(outputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(ports)], types[:len(ports)])


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))
