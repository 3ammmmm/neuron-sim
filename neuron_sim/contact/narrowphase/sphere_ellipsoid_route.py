"""Inline the route used by the reference _queries of narrowphase_sphere_ellipsoid."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math.kernel import emit_dot3, emit_mat_t_vec
from neuron_sim.types import DisableBit

OPERATOR = Operator(
    name="sphere_ellipsoid_route",
    summary="Select the shallow, deep or non-native record of a sphere against an ellipsoid.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, model, ellipsoid, sphere_pos, ellipsoid_pos, ellipsoid_mat, shallow, epa, libccd, deep=None):
    """Borrow resident geometry and equal-width records; return one owned record tile.

    ``deep`` is an optional borrowed float 0/1 tile, one row per pair, that names the lanes taking the
    ``epa`` record. The reference sends a center strictly inside the ellipsoid to EPA, and also a center
    that the shallow query finds within ``ccd_tolerance`` of the surface; the candidate emitter passes that
    mask (the complement of the shallow query's ``applicable`` output). By default only centers strictly
    inside take the ``epa`` record.
    """
    if model.opt.disableflags & DisableBit.NATIVECCD:
        return cx.binary('copy', libccd)

    if deep is not None:
        if deep.shape != (shallow.shape[0], 1):
            raise ValueError('expected one deep flag per pair row')
        result = cx.binary('copy', shallow)
        for column in range(result.shape[1]):
            cx.issue('copy_if', result.cols(column), epa.cols(column), deep)
        return result

    delta = cx.binary('sub', sphere_pos, ellipsoid_pos)
    local = emit_mat_t_vec(cx, ellipsoid_mat, delta)
    cx.release(delta)
    for axis, size in enumerate(model.geom_size[ellipsoid].astype(np.float32)):
        column = local.cols(axis)
        cx.issue('scale', column, column, float(np.float32(1) / size))
    squared_norm = emit_dot3(cx, local, local)
    cx.release(local)
    inside = cx.binary('lt', squared_norm, 1.)
    cx.release(squared_norm)

    result = cx.binary('copy', shallow)
    for column in range(result.shape[1]):
        cx.issue('copy_if', result.cols(column), epa.cols(column), inside)
    cx.release(inside)
    return result
