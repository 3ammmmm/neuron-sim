"""Fixed tendon-equality rows. Lower resident emitters with execute_ops."""

import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.constraint.core.constraint_equality_connect.kernel import family_kernel
from neuron_sim.constraint.core.constraint_equality_tendon.static import BINDING, tables


def _scale_columns(cx, dst, src, scalar):
    cx.ops.append(('scale_columns', dst.ref(), src.ref(), scalar.ref()))
    cx.instructions['Vector'] += 1


def execute_ops(slots, ops):
    for op, dst, src, rhs in ops:
        if op == 'scale_columns':
            data = conv._view(slots, src)
            factor = conv._view(slots, rhs).broadcast(3, data.shape[3])
            nisa.tensor_tensor(dst=conv._view(slots, dst), data1=data, data2=factor,
                               op=nl.multiply, engine=nisa.vector_engine)
        else:
            conv.execute_ops(slots, ((op, dst, src, rhs),))


def _horner(cx, delta, coefficients):
    acc = cx.binary('scale', delta, float(coefficients[-1]))
    for value in reversed(coefficients[1:-1]):
        cx.issue('offset', acc, acc, float(value))
        cx.issue('mul', acc, acc, delta)
    cx.issue('offset', acc, acc, float(coefficients[0]))
    return acc


def emit(cx, model, constants=None, *, row_origin=0):
    table = tables(model)
    if table is None:
        return
    rows, ids, first, second, paired, weights, nonempty = table
    lengths = cx.fields['ten_length']
    for index, eqid in enumerate(ids):
        row = rows.start + index - row_origin

        def dest(name, index=row):
            return cx.fields[name].rows(index, 1)

        tendon = int(first[index])
        constant, linear, quadratic, cubic, quartic = model.eq_data[eqid, :5]
        pos = cx.binary('offset', lengths.rows(tendon, 1), -float(model.tendon_length0[tendon]))
        cx.issue('offset', pos, pos, -float(constant))
        if model.nv:
            jac = dest('efc_J')
            jac1 = cx.fields['ten_J'].rows(tendon, 1)
        if paired[index]:
            other = int(second[index])
            delta = cx.binary('offset', lengths.rows(other, 1), -float(model.tendon_length0[other]))
            poly = _horner(cx, delta, (linear, quadratic, cubic, quartic))
            cx.issue('mul', poly, poly, delta)
            cx.issue('sub', pos, pos, poly)
            cx.release(poly)
            if model.nv:
                deriv = _horner(cx, delta, (linear, 2 * quadratic, 3 * cubic, 4 * quartic))
                _scale_columns(cx, jac, cx.fields['ten_J'].rows(other, 1), deriv)
                cx.issue('sub', jac, jac1, jac)
                cx.release(deriv)
            cx.release(delta)
        elif model.nv:
            cx.issue('copy', jac, jac1)

        mask = cx.binary('copy', cx.fields['eq_active'].rows(int(eqid), 1))
        if nonempty is None and model.nv:
            zeros = cx.binary('abs', jac)
            cx.issue('le', zeros, zeros, 0.)
            empty = cx.temp(1, 1)
            cx.issue('min_cols', empty, zeros)
            cx.issue('le', empty, empty, 0.)
            cx.issue('mul', mask, mask, empty)
            cx.release(empty)
            cx.release(zeros)
        elif nonempty is None or not nonempty[index]:
            cx.issue('fill', mask, mask, 0.)
        if model.nv:
            _scale_columns(cx, jac, jac, mask)
        cx.issue('mul', dest('efc_pos'), pos, mask)
        cx.issue('copy', dest('efc_pos_imp'), dest('efc_pos'))
        cx.issue('copy', dest('efc_active'), mask)
        for name in ('efc_margin', 'efc_frictionloss'):
            cx.issue('fill', dest(name), dest(name), 0.)
        for name, values in (('efc_invweight', (weights[index],)), ('efc_solref', model.eq_solref[eqid]),
                             ('efc_solimp', model.eq_solimp[eqid])):
            for col, value in enumerate(values):
                cx.issue('scale', dest(name).cols(col), mask, float(value))
        cx.release(pos)
        cx.release(mask)


def _build(model, group):
    cx = conv.Context(group)
    table = tables(model)
    if table is None:
        return family_kernel(model, BINDING, cx, (), 0, 0, execute_ops)
    rows = table[0]
    count = rows.stop - rows.start
    sizes = {'ten_length': (model.ntendon, 1), 'ten_J': (model.ntendon, model.nv), 'eq_active': (model.neq, 1)}
    sources = tuple(name for name in BINDING.reads[:3] if sizes[name][1])
    for name in sources:
        cx.fields[name] = cx.temp(*sizes[name], dtype=nl.int32 if name == 'eq_active' else nl.float32)
    widths = {'efc_J': model.nv, 'efc_solref': 2, 'efc_solimp': 5}
    for name in BINDING.writes:
        width = widths.get(name, 1)
        if width:
            cx.fields[name] = cx.temp(count, width, dtype=nl.int32 if name == 'efc_active' else nl.float32)
    emit(cx, model, row_origin=rows.start)
    return family_kernel(model, BINDING, cx, sources, rows.start, count, execute_ops, compact=False)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
