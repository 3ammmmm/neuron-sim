"""Replay an adopted point for one elliptic contact, without repeating the search."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.linesearch.trial_row_residual import kernel as _trial_row_residual
from neuron_sim.solver.newton import newton_committed_gradient as _newton_committed_gradient
from neuron_sim.solver.newton import newton_cone_curvature as _newton_cone_curvature
from neuron_sim.solver.newton import newton_mass_cone as _newton_mass_cone
from neuron_sim.solver.newton.newton_commit_point import kernel as _newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_cone_next_direction",
    summary="Next Newton direction for one elliptic contact from an adopted point record.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_cone_next_direction',
                  ('source_index', 'alpha', 'qacc_records', 'efc_force_records', 'M', 'qfrc_smooth',
                   'Jaref', 'Jv', 'efc_active', 'efc_D', 'fri', 'efc_J'), ('direction',))


def emit(cx, model, index, alpha, records, mass, smooth, jar, rate, active, diagonal, friction, jac):
    """Borrow chronological (qacc, efc_force) pairs aligned with alpha, including the start.

    index identifies the adopted record per lane for both gradient and cone curvature.
    The returned direction owns the gradient work tile; all inputs stay caller-owned.
    """
    if alpha.shape != (len(records), 1):
        raise ValueError('step and point records must be aligned')
    ma, constraint, grad = _newton_committed_gradient.emit(cx, model, index, records, mass, smooth, jac)
    cx.release(ma)
    cx.release(constraint)
    step = cx.binary('copy', alpha.rows(0, 1))
    for row in range(1, len(records)):
        reached = cx.binary('ge', index, row)
        cx.issue('copy_if', step, alpha.rows(row, 1), reached)
        cx.release(reached)
    residual = _trial_row_residual.emit(cx, jar, rate, step, active)
    cx.release(step)
    hessian = _newton_mass_cone.emit(cx, model, mass, active, diagonal, residual, friction, jac)
    cx.release(residual)
    direction = _newton_direction.emit(cx, hessian, grad)
    cx.release(hessian)
    return direction


def execute_ops(slots, ops):
    for op in ops:
        if op[0] == 'newton_commit':
            _newton_commit_point.execute_ops(slots, (op,))
        elif op[0] in ('cone_norm', 'limit_outer'):
            _newton_cone_curvature.execute_ops(slots, (op,))
        else:
            _matvec.execute_ops(slots, (op,), _chol.execute_ops)


def build(m, G=1, *, dim=3, record_count=None):
    count = max(2, m.opt.ls_iterations) if record_count is None else record_count
    if count < 1:
        raise ValueError('expected at least one point record')
    return m.cache((__name__, G, dim, count), lambda: _build(m, G, dim, count))


def _build(model, group, dim, count):
    cx = _conv.Context(group)
    nv = model.nv
    fields = (cx.temp(1, 1, nl.int32), cx.temp(count, 1), cx.temp(count * nv, 1), cx.temp(count * dim, 1),
              cx.temp(model.nC, 1), cx.temp(nv, 1), cx.temp(dim, 1), cx.temp(dim, 1), cx.temp(dim, 1, nl.int32),
              cx.temp(dim, 1), cx.temp(dim, 1), cx.temp(dim, nv))
    records = [(fields[2].rows(row * nv, nv), fields[3].rows(row * dim, dim)) for row in range(count)]
    output = emit(cx, model, *fields[:2], records, *fields[4:]).slot
    shapes, types, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak

    @nki.jit
    def kernel(index, alpha, accs, forces, mass, smooth, jar, rate, active, diagonal, friction, jac):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, types[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, value in enumerate((index, alpha, accs, forces, mass, smooth, jar, rate, active, diagonal,
                                     friction, jac)):
            nisa.dma_copy(dst=slots[num], src=value)
        execute_ops(slots, ops)
        result = nl.ndarray(shapes[output][:3], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output].reshape(shapes[output][:3]))
        return result

    ports = len(fields)
    cx.instructions['DMA'] += ports + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, peak,
                        kernel, shapes[:ports], types[:ports])
