"""Resident convex assembly with source-aware validity; contact_geom keeps the model (piece) geom ids."""

from functools import partial

import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.contact.core.contact_assemble import kernel as assembly
from neuron_sim.contact.core.nonconvex_mesh.static import BINDING, SEAM, contact_table


def _emit_compact(cx, model):
    layout = make_contact_layout(model)
    params, sources, comparisons = contact_table(model)
    valid = cx.temp(layout.ncand, 1, nl.float32)
    for index, (left, right) in enumerate(sources):
        target = valid.rows(index, 1)
        if left == right:
            cx.issue('fill', target, target, 0.)
        else:
            cx.issue('lt', target, cx.fields['cand_dist'].rows(index, 1), float(params.includemargin[index]))
    same, norm, close = (cx.temp(1, 1) for _ in range(3))
    delta = cx.temp(1, 3)
    for (first, pair), (second, _) in comparisons:
        cx.issue('fill', same, same, 0.)
        cx.issue('copy_if', same, valid.rows(first, 1), cx.fields['pair_hit'].rows(pair, 1))
        for field, width in (('cand_pos', 3), ('cand_frame', 3), ('cand_dist', 1)):
            values = cx.fields[field].cols(0, width)
            diff = delta.cols(0, width)
            cx.issue('sub', diff, values.rows(first, 1), values.rows(second, 1))
            cx.issue('abs', diff, diff)
            if width == 3:
                cx.issue('sum_cols', norm, diff)
            cx.issue('lt', close, norm if width == 3 else diff, SEAM)
            cx.issue('mul', same, same, close)
        cx.issue('lt', close, same, 1.)
        target = valid.rows(second, 1)
        cx.issue('mul', target, target, close)
    for tile in (same, norm, close, delta):
        cx.release(tile)
    compact.emit_compact(cx, layout, params, validity=((range(layout.ncand), valid),))
    cx.release(valid)


class _SourceCompact:
    BINDING = compact.BINDING
    emit = staticmethod(_emit_compact)
    execute_ops = staticmethod(compact.execute_ops)


class NonconvexPlan(assembly.Assembly):
    segment = BINDING.segment


def _stages(model):
    return (*assembly._stages(model)[:-1], _SourceCompact)


def emit(cx, model):
    if make_contact_layout(model).ncand:
        assembly._emit(cx, model, _stages(model))


execute_ops = assembly.execute_ops


def _build(model, group):
    steps = ()
    if make_contact_layout(model).ncand:
        steps = (assembly._part(model, group, _stages(model), BINDING.reads, BINDING.writes, None),)
    return NonconvexPlan(partial(assembly._run, steps, group), steps, group)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
