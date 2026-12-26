# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: dispatch batched pairs.
"""Model-specialized NKI entries for the seven candidate families."""

from dataclasses import replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import flags
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase import (
    capsule_cylinder_candidate_order as _capsule_cylinder_candidate_order,
    capsule_cylinder_legacy_pair as _capsule_cylinder_legacy_pair,
    capsule_ellipsoid_frame as _capsule_ellipsoid_frame,
    capsule_ellipsoid_record_store as _capsule_ellipsoid_record_store,
    ellipsoid_cylinder_candidate_write as _ellipsoid_cylinder_candidate_write,
    ellipsoid_ellipsoid_pair as _ellipsoid_ellipsoid_pair,
    ellipsoid_pair_candidate_write as _ellipsoid_pair_candidate_write,
    legacy_cylinder_pair as _legacy_cylinder_pair,
    native_cap_slots as _native_cap_slots,
    sphere_ellipsoid_candidates,
)
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.narrowphase.ellipsoid_cylinder_pair import kernel as _ellipsoid_cylinder_pair
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.narrowphase.native_cylinder_pair import kernel as _native_cylinder_pair
from neuron_sim.contact.narrowphase.narrowphase_sphere_cylinder import kernel as narrowphase_sphere_cylinder
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _masked_write
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _standalone_sbuf
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_cylinder.static import tables
from neuron_sim.contact.narrowphase.narrowphase_sdf.static import CAND
from neuron_sim.types import DisableBit, EnableBit

OPERATOR = Operator(
    name="seven_family_dispatch",
    summary="Candidate emitter and standalone kernel for each of the seven ellipsoid and cylinder pair families.",
    reference=(),
    kernel=("build", "BINDINGS", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_SPHERES = {'sphere_cylinder': narrowphase_sphere_cylinder, 'sphere_ellipsoid': sphere_ellipsoid_candidates}
_ELLIPSOIDS = {'capsule_ellipsoid': _capsule_ellipsoid_frame, 'ellipsoid_ellipsoid': _ellipsoid_ellipsoid_pair,
               'ellipsoid_cylinder': _ellipsoid_cylinder_pair}
_CYLINDERS = {'capsule_cylinder': (_capsule_cylinder_candidate_order, _capsule_cylinder_legacy_pair),
              'cylinder_cylinder': (_native_cylinder_pair, _legacy_cylinder_pair)}
BINDINGS = {name: ops.locate('narrowphase_' + name, 'static').BINDING
            for name in (*_SPHERES, *_ELLIPSOIDS, *_CYLINDERS)}


def _ellipsoid(cx, model, family, index, pair, options, margin=0.):
    inputs = []
    for geom in pair:
        size = cx.temp(1, 3)
        for axis, value in enumerate(model.geom_size[geom]):
            column = size.cols(axis)
            cx.issue('fill', column, column, float(value))
        inputs.extend((cx.fields['geom_xpos'].rows(int(geom), 1), cx.fields['geom_xmat'].rows(int(geom), 1), size))
    if family.name == 'capsule_ellipsoid':
        options = dict(options, margin=margin)
    record = _ELLIPSOIDS[family.name].emit(cx, *inputs, **options)
    if family.name == 'ellipsoid_ellipsoid':
        _ellipsoid_pair_candidate_write.emit(cx, family, index, record)
    elif family.name == 'capsule_ellipsoid':
        _capsule_ellipsoid_record_store.emit(cx, model, pair, record)
    else:
        slot = family.slots.start + index
        _ellipsoid_cylinder_candidate_write.emit(cx, slice(slot, slot + 1), *record)
    _math._release(cx, *record, *inputs[2::3])


def _cylinder(cx, model, query, pair, interval, margin, include, options):
    poses = tuple(_conv.gather_static(cx, cx.fields[name], pair) for name in ('geom_xpos', 'geom_xmat'))
    sizes = tuple(tuple(map(float, size[:2])) for size in model.geom_size[pair])
    candidates = tuple(cx.fields[name] for name in CAND)
    multi = not model.opt.disableflags & DisableBit.MULTICCD
    if query is _native_cylinder_pair:
        primary, *contour = query.emit(cx, *poses, sizes, margin=margin, multiccd=multi, **options)
        threshold = cx.temp(1, 1)
        cx.issue('fill', threshold, threshold, margin)
        _native_cap_slots.emit(cx, *candidates, interval, primary, *contour, threshold, includemargin=include)
        _math._release(cx, *primary, *contour, threshold)
    else:
        if query is _capsule_cylinder_candidate_order:
            valid, *fields = query.emit(cx, *poses, sizes, margin=margin, multiccd=multi, **options)
        else:
            valid, *fields = query.emit(cx, *poses, sizes, options['ccd_tolerance'], options['ccd_iterations'],
                                        margin=margin, multiccd=multi)
        start, width = interval
        rows = valid.shape[0] if multi else 1
        for table, field, fill in zip(candidates, fields, (max(CONTACT_INACTIVE_DIST, include), 0., 0.), strict=True):
            _masked_write(cx, table.rows(start, rows), field.rows(0, rows), valid.rows(0, rows), fill)
            if rows < width:
                tail = table.rows(start + rows, width - rows)
                cx.issue('fill', tail, tail, fill)
        _math._release(cx, valid, *fields)
    _math._release(cx, *poses)


def emit(cx, model, family):
    """Emit candidates only. Return the lowerer for this family's device loops."""
    model = model.cast(np.float32)
    layout = make_contact_layout(model)
    if family not in BINDINGS:
        raise ValueError(f'unknown candidate family: {family}')
    group = next((entry for entry in layout.families if entry.name == family), None)
    if group is None:
        return _conv.execute_ops
    opt = model.opt
    legacy = bool(opt.disableflags & DisableBit.NATIVECCD)
    if family in _SPHERES:
        _SPHERES[family].emit(cx, model)
        if family == 'sphere_cylinder':
            return _conv.execute_ops
        return (sphere_ellipsoid_candidates.legacy if legacy else sphere_ellipsoid_candidates.deep).execute_ops
    if family == 'capsule_cylinder' and opt.enableflags & EnableBit.SPECULATIVE:
        raise NotImplementedError('capsule_cylinder: speculative collision detection')
    if family == 'ellipsoid_cylinder':
        tables(model)
    params = make_contact_params(model)
    if family == 'ellipsoid_ellipsoid' and (np.any(params.margin[group.slots]) or np.any(params.gap[group.slots])):
        raise NotImplementedError('ellipsoid_ellipsoid requires zero margin and gap')
    pairs = layout.pair_geom[group.pairs]
    width = (group.slots.stop - group.slots.start) // len(pairs)
    options = dict(ccd_iterations=int(opt.ccd_iterations), ccd_tolerance=float(opt.ccd_tolerance))
    query = _ELLIPSOIDS[family] if family in _ELLIPSOIDS else _CYLINDERS[family][legacy]
    for index, pair in enumerate(pairs):
        start = group.slots.start + index * width
        margin = float(params.margin[start] + params.gap[start])
        if family in _ELLIPSOIDS:
            if margin and family != 'capsule_ellipsoid':
                raise NotImplementedError(f'{family} requires zero margin and gap')
            _ellipsoid(cx, model, group, index, pair, options, margin)
        else:
            _cylinder(cx, model, query, pair, (start, width), margin, float(params.includemargin[start]), options)
    return query.execute_ops


def _build(model, family, group):
    layout = make_contact_layout(model)
    binding = BINDINGS[family]
    cx = _conv.Context(group)
    shapes = dict(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), pair_hit=(layout.npair, 1),
                  cand_dist=(layout.ncand, 1), cand_pos=(layout.ncand, 3), cand_frame=(layout.ncand, 9),
                  flags=(1, 1), overflow_count=(1, getattr(model, 'noverflow', flags.counter_count())), ncon=(1, 1))
    shapes.update({'contact_' + key: (layout.ncon_max, width) for key, width in _contact_compact._WIDTH.items()})
    for name in dict.fromkeys((*binding.reads, *binding.writes)):
        cx.fields[name] = cx.temp(*shapes[name], nl.int32 if name in _contact_compact._INT else nl.float32)
    lower = emit(cx, model, family)
    split = len(cx.ops)
    if family == 'capsule_cylinder':
        _contact_compact.emit_compact(cx, layout, make_contact_params(model))
    queries, pack = tuple(cx.ops[:split]), tuple(cx.ops[split:])
    sizes, types = tuple(cx.shapes), tuple(cx.dtypes)
    count = len(binding.reads)
    outputs = tuple(cx.fields[name].slot for name in binding.writes)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(xpos, xmat, third, fourth, fifth, sixth=None, seventh=None, eighth=None):
        inputs = (xpos, xmat, third, fourth, fifth, sixth, seventh, eighth)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(sizes)]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        lower(tiles, queries)
        _contact_compact.execute_ops(tiles, pack)
        result = []
        for index in outputs:
            field = nl.ndarray(sizes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=tiles[index])
            result.append(field)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _contact_compact._INT else np.float32 for name in binding.reads)
    return _conv.Kernel(binding.segment, binding.reads, binding.writes, group, cx.instructions, _standalone_sbuf(cx),
                        kernel, sizes[:count], dtypes)


class _PreserveKernel(_conv.Kernel):
    def simulate(self, data):
        return _conv.Kernel.simulate(replace(self, writes=self.output_names), data)


def _preserve(model, binding, group):
    """No eligible pairs: leave even the standalone compacted contacts untouched."""
    layout = make_contact_layout(model)
    cx = _conv.Context(group)
    names = CAND if layout.ncand else ('geom_xpos',)
    for width in ((1, 3, 9) if layout.ncand else (3,)):
        cx.temp(layout.ncand or model.ngeom, width)
    sizes = tuple(cx.shapes)
    count = len(sizes)
    cx.instructions['DMA'] = count * 2

    @nki.jit
    def preserve(first, second=None, third=None):
        fields = (first, second, third)
        outputs = []
        for index in range(count):
            tile = nl.ndarray(sizes[index], nl.float32, buffer=nl.sbuf)
            out = nl.ndarray(sizes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=fields[index])
            nisa.dma_copy(dst=out, src=tile)
            outputs.append(out)
        return tuple(outputs)

    return _PreserveKernel(binding.segment, binding.reads, binding.writes, group, cx.instructions, cx.peak,
                           preserve, sizes, input_names=names, output_names=names)


def build(m, G=1, *, family=None):
    """Build one independent segment; mixed models must identify the target family."""
    present = [entry.name for entry in make_contact_layout(m).families if entry.name in BINDINGS]
    if family is None and len(present) == 1:
        family = present[0]
    if family not in BINDINGS:
        raise ValueError(f'expected one of {present}, got {family!r}')
    if family not in present:
        return m.cache((__name__, family, G), lambda: _preserve(m, BINDINGS[family], G))
    if family == 'sphere_cylinder':
        return _SPHERES[family].build(m, G)
    return m.cache((__name__, family, G), lambda: _build(m.cast(np.float32), family, G))
