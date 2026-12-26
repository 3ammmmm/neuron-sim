"""Static joint equality rows; the partition axis indexes environments."""

import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.constraint.core.constraint_equality_connect.kernel import _FamilyKernel as _FamilyKernel
from neuron_sim.constraint.core.constraint_equality_connect.kernel import family_kernel
from neuron_sim.constraint.core.constraint_equality_joint.static import BINDING as BINDING
from neuron_sim.constraint.core.constraint_equality_joint.static import joint_rows


def _horner(cx, delta, coefficients):
    result = cx.temp(1, 1)
    cx.issue("copy", result, coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        cx.issue("mul", result, result, delta)
        cx.issue("add", result, result, coefficient)
    return result


def emit(cx, model, constants):
    """Emit into family-local output views (caller owns all field slots)."""
    table = joint_rows(model.cast(np.float32))
    if table is None:
        return
    fields = cx.fields
    for name in ("efc_J", "efc_margin", "efc_frictionloss"):
        cx.issue("fill", fields[name], fields[name], 0.)
    pairs = {int(row): index for index, row in enumerate(table.paired)}
    for row in range(len(table.eq_id)):
        active = fields["efc_active"].rows(row, 1)
        cx.issue("ge", active, fields["eq_active"].rows(int(table.eq_id[row]), 1), 1)
        mask = cx.temp(1, 1)
        cx.issue("copy", mask, active)
        pos = fields["efc_pos"].rows(row, 1)
        cx.issue("offset", pos, fields["qpos"].rows(int(table.qpos1[row]), 1), -float(table.ref1[row]))
        cx.issue("offset", pos, pos, -float(table.offset[row]))
        jac = fields["efc_J"].rows(row, 1)
        cx.issue("copy", jac.cols(int(table.dof1[row])), mask)
        if row in pairs:
            pair = pairs[row]
            delta = cx.temp(1, 1)
            cx.issue("offset", delta, fields["qpos"].rows(int(table.qpos2[pair]), 1), -float(table.ref2[pair]))
            coef = constants.rows(pair, 1)
            poly = _horner(cx, delta, [coef.cols(col) for col in range(4)])
            cx.issue("mul", poly, poly, delta)
            cx.issue("sub", pos, pos, poly)
            cx.release(poly)
            deriv = _horner(cx, delta, [coef.cols(col) for col in (0, 4, 5, 6)])
            target = jac.cols(int(table.dof2[pair]))
            cx.issue("mul", deriv, deriv, mask)
            cx.issue("sub", target, target, deriv)
            cx.release(deriv)
            cx.release(delta)
        cx.issue("mul", pos, pos, mask)
        cx.issue("copy", fields["efc_pos_imp"].rows(row, 1), pos)
        cx.issue("scale", fields["efc_invweight"].rows(row, 1), mask, float(table.invweight[row]))
        for name, values in (("efc_solref", table.solref), ("efc_solimp", table.solimp)):
            for col, value in enumerate(values[row]):
                cx.issue("scale", fields[name].rows(row, 1).cols(col), mask, float(value))
        cx.release(mask)


def _build(model, group):
    cx = conv.Context(group)
    table = joint_rows(model.cast(np.float32))
    if table is None:
        return family_kernel(model, BINDING, cx, (), 0, 0, conv.execute_ops)

    for name, count, dtype in (("qpos", model.nq, nl.float32), ("eq_active", model.neq, nl.int32)):
        cx.fields[name] = cx.temp(count, 1, dtype)
    widths = {"efc_J": model.nv, "efc_solref": 2, "efc_solimp": 5}
    for name in BINDING.writes:
        dtype = nl.int32 if name == "efc_active" else nl.float32
        cx.fields[name] = cx.temp(len(table.eq_id), widths.get(name, 1), dtype)
    pairs = len(table.paired)
    coeff = cx.temp(pairs, 7) if pairs else None
    values = None
    if pairs:
        values = np.concatenate((table.coef.T, table.coef[1:].T * np.array([2, 3, 4], np.float32)), axis=1)
        values = np.broadcast_to(values, cx.shapes[coeff.slot]).copy()
    emit(cx, model, coeff)
    return family_kernel(model, BINDING, cx, BINDING.reads, table.rows.start, len(table.eq_id),
                         conv.execute_ops, coeff, values)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    try:
        return m.cache((__name__, G), lambda: _build(m, G))
    except conv.CapacityError as error:
        raise conv.CapacityError(f"{BINDING.segment}: nq={m.nq}, nv={m.nv}, neq={m.neq}, G={G}: {error}") from error


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
