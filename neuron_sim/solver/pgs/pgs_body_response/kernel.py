"""World-space PGS contact assembly on the standalone rigid-body ports."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

BINDING = Binding('pgs_body_response', ('body_id', 'frame', 'arm', 'active', 'cvel', 'inv_mass', 'inv_inertia'),
                  ('efc_J', 'efc_vel', 'matrix'))


def _endpoint(cx, frame, arm, slots):
    lever = _conv.gather_static(cx, arm, slots)
    torque = _math.emit_cross(cx, lever, frame)
    cx.release(lever)
    rows = cx.temp(len(slots), 6)
    cx.issue('copy', rows.cols(0, 3), torque)
    cx.issue('copy', rows.cols(3, 3), frame)
    cx.release(torque)
    return rows


def _jacobian(cx, body_id, frame, arm, active, nbody):
    slots = tuple(row // 3 for row in range(frame.shape[0]))
    ends = [_endpoint(cx, frame, arm.cols(side * 3, 3), slots) for side in range(2)]
    jac = cx.temp(len(slots), 6 * nbody)
    mask = cx.temp(len(slots), 6)
    for body in range(nbody):
        match = cx.binary('ge', body_id, body)
        upper = cx.binary('lt', body_id, body + 1)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        contributions = []
        for side, rows in enumerate(ends):
            valid = cx.select(active, match.cols(side), 0.)
            predicate = _conv.gather_static(cx, valid, slots)
            cx.release(valid)
            for col in range(6):
                cx.issue('copy', mask.cols(col), predicate)
            cx.release(predicate)
            contributions.append(cx.select(mask, rows, 0.))
        cx.release(match)
        cx.issue('sub', jac.cols(body * 6, 6), contributions[1], contributions[0])
        for contribution in contributions:
            cx.release(contribution)
    cx.release(mask)
    for rows in ends:
        cx.release(rows)
    return jac


def emit(cx, body_id, frame, arm, active, cvel, inv_mass, inv_inertia):
    """Borrow inputs; return owned [R,6B], [R,1], [R,R] tiles, R=3C."""
    nrow, nbody = frame.shape[0], inv_mass.shape[0]
    jac = _jacobian(cx, body_id, frame, arm, active, nbody)
    products = cx.binary('mul_rows', jac, cvel)
    velocity = cx.temp(nrow, 1)
    cx.issue('sum_cols', velocity, products)
    cx.release(products)
    delta = cx.temp(*jac.shape)
    for body in range(nbody):
        index = (body,) * nrow
        inertia = _conv.gather_static(cx, inv_inertia, index)
        offset = 6 * body
        angular = _math.emit_mat_vec(cx, inertia, jac.cols(offset, 3))
        cx.release(inertia)
        cx.issue('copy', delta.cols(offset, 3), angular)
        cx.release(angular)
        for col in range(offset + 3, offset + 6):
            cx.issue('mul_rows', delta.cols(col), jac.cols(col), inv_mass.rows(body, 1))
    matrix = cx.temp(nrow, nrow)
    products = cx.temp(*jac.shape)
    for col in range(nrow):
        cx.issue('mul_rows', products, jac, delta.rows(col, 1))
        cx.issue('sum_cols', matrix.cols(col), products)
    cx.release(products)
    cx.release(delta)
    return jac, velocity, matrix


def build(m=None, G=1, *, ncon=None, nbody=None):
    """Specialize contact capacity and body count, never the runtime pairs."""
    if m is not None:
        if ncon is None:
            ncon = make_contact_layout(m).ncon_max
        if nbody is None:
            nbody = m.nbody
        return m.cache((__name__, G, ncon, nbody), lambda: build(G=G, ncon=ncon, nbody=nbody))
    if not isinstance(ncon, int) or ncon < 0 or not isinstance(nbody, int) or nbody < 1:
        raise ValueError('expected nonnegative ncon and positive nbody')
    cx = _conv.Context(G)
    interface = BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions
    if not ncon:
        @nki.jit
        def empty():
            return ()

        return _conv.Kernel(*interface, cx.peak, empty, (), input_names=(), output_names=())

    inputs = (cx.temp(ncon, 2, nl.int32), cx.temp(3 * ncon, 3), cx.temp(ncon, 6), cx.temp(ncon, 1, nl.int32),
              cx.temp(1, 6 * nbody), cx.temp(nbody, 1), cx.temp(nbody, 9))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(body_id, frame, arm, active, cvel, inv_mass, inv_inertia):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((body_id, frame, arm, active, cvel, inv_mass, inv_inertia)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            target = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            results.append(target)
        return tuple(results)

    physical = (np.int32, np.float32, np.float32, np.int32, np.float32, np.float32, np.float32)
    return _conv.Kernel(*interface, cx.peak, kernel, shapes[:len(inputs)], physical)
