"""One resident Newton iteration, excluding warm start and the outer loop.

Only the lower triangle is accumulated: n(n+1)/2 rather than n² dot
products, saving (n-1)/(2n), or 48.15% at n=27. Independent matrices
use the vector engine by default.

Two build options change how the dense parts are emitted; both are off
by default and leave the default op stream unchanged:

- dense_inertia builds a dense M and a dense lower M once per solve, so
  M @ v is one row product and the Hessian starts from one copy.
- matrix_engine_hessian (implies dense_inertia) computes J^T D J on the
  matrix engine when hessian_matrix_engine.applies(model), else the
  Hessian stays on the vector engine.

With an option on, results agree with the default within the solver
tolerances; only the summation order changes.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import layout_constraint
from neuron_sim.runtime.flags import bit
from neuron_sim.solver.core import dense_mass as _dense_mass
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.linesearch.solver_linesearch import kernel as ls
from neuron_sim.solver.newton import hessian_matrix_engine as _te
from neuron_sim.types import Binding, SolverType

OPERATOR = Operator(
    name="solve_newton_iter",
    summary="One resident Newton iteration without the warm start and the outer loop.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit_prepare", "emit_hessian", "emit_newton_iter"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_FIXED = ('M', 'efc_J', 'efc_D', 'efc_active', 'efc_frictionloss', 'qacc_smooth', 'qfrc_smooth')
_STATE = ('qacc', 'qfrc_constraint', 'Jaref', 'efc_force', 'Ma', 'grad', 'Mgrad', 'search', 'gauss', 'cost',
          'prev_cost', 'solver_niter', 'active', 'fri', 'dm', 'u', 'h', 'not_spd', 'improvement', 'alpha',
          'done', 'flags')
_INT = ('efc_active', 'active', 'solver_niter', 'flags', 'done', 'not_spd')
BINDING = Binding('_solve_newton_iter', _FIXED + _STATE, _STATE)


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op in _te.OPS:
            _te.execute_ops(slots, ((op, dest, left, right),))
        elif op in ('broadcast_mul', 'block_sub', 'rhs_sum', 'nonpositive'):
            _chol.execute_ops(slots, ((op, dest, left, right),))
        elif op == 'commit':
            dst = _conv._view(slots, dest)
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(2, dst.shape[2]).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left), predicate=mask)
        elif op == 'increment':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op0=nl.add,
                               operand0=1, engine=nisa.engine.gpsimd)
        else:
            ls.execute_ops(slots, ((op, dest, left, right),))


def _add_cones(cx, model, blocks, column, weighted):
    jac_pitch = cx.shapes[column.slot][-1]
    block_pitch = cx.shapes[blocks.slot][-1]
    for start, count, address, _, width in _solver._groups(model):
        products = cx.temp(count, width)
        total = cx.temp(count, 1)
        vector = column.rows(address, count * width)
        jac = _chol._pattern(cx, vector, count, width, width * jac_pitch, jac_pitch)
        for axis in range(width):
            cells = blocks.rows(start, count).cols(6 * axis, width)
            _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, products, count, width, width, 1),
                          _chol._pattern(cx, cells, count, width, block_pitch, 1), jac)
            cx.issue('sum_cols', total, products)
            target = weighted.rows(address + axis, (count - 1) * width + 1)
            _solver._issue(cx, 'stride_copy', target, total, (width, 1))
        cx.release(products)
        cx.release(total)


def emit_prepare(cx, model, fields, *, dense_inertia=False, matrix_engine_hessian=False):
    """Tiles a Newton solve builds once when an option asks for them; {} when none does.

    Borrows fields['M'], fields['efc_J'] and fields['factor_mass'] when present.
    Returns caller-owned tiles keyed by dense_mass.FULL and dense_mass.LOWER (either
    option), plus hessian_matrix_engine.JACOBIAN and hessian_matrix_engine.MASK when
    matrix_engine_hessian is set and the model allows it. Merge the result into the
    fields given to emit_hessian, emit_newton_iter and the line search, and release
    every tile after the solve.
    """
    prepared = {}
    if dense_inertia or matrix_engine_hessian:
        prepared.update(_dense_mass.emit_dense_mass(cx, model, fields['M'], fields.get('factor_mass')))
    if matrix_engine_hessian and _te.applies(model):
        prepared.update(_te.emit_prepare(cx, model, fields['efc_J']))
    return prepared


def emit_hessian(cx, model, fields):
    """Return a writable lower triangle with zero upper entries, borrowing fields.

    With hessian_matrix_engine.JACOBIAN in fields, J^T D J runs on the matrix
    engine. Otherwise it is accumulated on the vector engine; the inertia part is
    one copy of fields['mass_lower'] when present, else the CSR rows of fields['M'].
    Both forms return the same contract: lower triangle, zero upper entries.
    """
    jac = fields['efc_J']
    rows, size = jac.shape
    if rows and _te.JACOBIAN in fields:
        return _te.emit_hessian(cx, model, fields)
    matrix = cx.temp(size, size)
    if _dense_mass.LOWER in fields:
        cx.issue('copy', matrix, fields[_dense_mass.LOWER])
    else:
        cx.issue('fill', matrix, matrix, 0.)
        for row in range(size):
            base = int(model.M_rowadr[row])
            columns = model.M_colind[base:base + int(model.M_rownnz[row])]
            for offset, first, length in _conv._runs(columns):
                _matvec._issue(cx, 'mv_transpose', matrix.rows(row, 1).cols(first, length),
                               fields['M'].rows(base + offset, length))
    if not rows:
        return matrix
    weight = cx.select(fields['active'], fields['efc_D'], 0.)
    elliptic = bool(len(cone_rows(model).slots))
    for index in range(size):
        column = jac.cols(index)
        weighted = cx.binary('mul', column, weight)
        if elliptic:
            extra = cx.temp(rows, 1)
            cx.issue('fill', extra, extra, 0.)
            _add_cones(cx, model, fields['h'], column, extra)
            cx.issue('add', weighted, weighted, extra)
            cx.release(extra)
        tail = size - index
        product = _matvec.emit_jtf(cx, jac.cols(index, tail), weighted)
        target = matrix.rows(index, tail).cols(index)
        cx.issue('add', target, target, product)
        cx.release(product)
        cx.release(weighted)
    cx.release(weight)
    return matrix


def _stop(cx, model, fields, result, rejected):
    arena = ls._Arena(cx)
    diag = arena.own(_conv.gather_static(cx, fields['M'], mass_indices(model)[2])).total()
    scale = diag.op('ge', 1e-15).where(diag, 1e-15).inv()
    grad, mgrad, delta = (ls._Tile(arena, result[key]) for key in ('grad', 'Mgrad', 'improvement'))
    tolerance = float(model.opt.tolerance)
    improvement = scale * delta
    small = ls._not(improvement.op('le', 0.)) * improvement.op('lt', tolerance)
    norm = scale * (grad * grad).total().sqrt()
    decrement = scale * 0.5 * (grad * mgrad).total()
    done = ls._or(ls._or(ls._Tile(arena, rejected), small),
                  ls._or(norm.op('lt', tolerance), decrement.op('lt', tolerance)))
    arena.trim(0, (done,))
    return done.tile


def emit_newton_iter(cx, model, fields):
    """Update the resident state in place. Fixed input tiles are read-only."""
    # Environments already done commit nothing this iteration, so their search is left out.
    running = cx.binary('le', fields['done'], 0.)
    result = ls.emit_linesearch(cx, model, fields, running=running, marks=True)
    result.update(_solver.emit_update_constraint(cx, model, {**fields, **result}, result['Jaref'], result['Ma'],
                                                fields['fri']))
    matrix = emit_hessian(cx, model, {**fields, **result})
    inverse, failed = _chol.emit_factor(cx, matrix)
    grad = cx.binary('sub', result['Ma'], fields['qfrc_smooth'])
    cx.issue('sub', grad, grad, result['qfrc_constraint'])
    mgrad = cx.binary('copy', grad)
    _chol.emit_solve(cx, matrix, inverse, mgrad)
    cx.release(matrix)
    cx.release(inverse)
    result.update(grad=grad, Mgrad=mgrad, search=cx.binary('neg', mgrad), prev_cost=cx.binary('copy', fields['cost']))
    rejected = cx.binary('abs', result['alpha'])
    cx.issue('le', rejected, rejected, 0.)
    count = cx.temp(1, 1, nl.int32)
    cx.ops.append(('increment', count.ref(), fields['solver_niter'].ref(), None))
    cx.instructions['GpSimd'] += 1
    if model.opt.tolerance:
        if model.opt.iterations != 1:
            cx.issue('copy_if', count, fields['solver_niter'], rejected)
        stop = _stop(cx, model, fields, result, rejected)
        result['done'] = cx.temp(1, 1, nl.int32)
        cx.issue('copy', result['done'], stop)
        cx.release(stop)
    cx.release(rejected)
    result['solver_niter'] = count
    result['not_spd'] = cx.temp(1, 1, nl.int32)
    cx.issue('copy', result['not_spd'], failed)
    cx.issue('copy_if', result['not_spd'], fields['not_spd'], fields['not_spd'])
    cx.release(failed)
    flags = cx.temp(1, 1, nl.int32)
    cx.issue('or_mask', flags, fields['flags'], 1 << bit('SOLVER_NOT_SPD'))
    set_bit = cx.binary('mul', running, result['not_spd'])
    cx.issue('copy_if', fields['flags'], flags, set_bit)
    cx.release(flags)
    cx.release(set_bit)
    for key, tile in result.items():
        if all(tile.shape):
            _solver._issue(cx, 'commit', fields[key], tile, running.ref())
        cx.release(tile)
    cx.release(running)
    return {key: fields[key] for key in _STATE}


def build(model, G=1, *, hessian_only=False, dense_inertia=False, matrix_engine_hessian=False):
    """Build one Newton iteration (or only its Hessian, as output 'H') for G environments per partition.

    dense_inertia builds dense inertia tiles once per launch. matrix_engine_hessian
    implies it and moves J^T D J to the matrix engine when the model allows it. Both
    are off by default; the returned kernel's dense_inertia and matrix_engine_hessian
    attributes say what was emitted.
    """
    if model.opt.solver != SolverType.NEWTON:
        raise NotImplementedError('requires Newton solver')
    if type(dense_inertia) is not bool:
        raise TypeError('dense_inertia takes a boolean')
    if type(matrix_engine_hessian) is not bool:
        raise TypeError('matrix_engine_hessian takes a boolean')
    dense_inertia = dense_inertia or matrix_engine_hessian
    key = (__name__, G, hessian_only)
    if dense_inertia or matrix_engine_hessian:
        key += (dense_inertia, matrix_engine_hessian)
    working = layout_constraint.sbuf_bytes(model, G)
    try:
        if working > _conv.CAPACITY:
            raise _conv.CapacityError('working set exceeds capacity')
        return model.cache(key, lambda: _build(model, G, hessian_only, dense_inertia, matrix_engine_hessian))
    except _conv.CapacityError as exc:
        rows = layout_constraint.make_constraint_layout(model).nefc_max
        raise _conv.CapacityError(f'nv={model.nv}, nefc_max={rows}, G={G}, W={working}, available={_conv.CAPACITY}: '
                                  f'{exc}; use max_contact_points to reduce contact slots') from exc


def _build(model, group, hessian_only, dense_inertia=False, matrix_engine_hessian=False):
    cx = _conv.Context(group)
    rows, size = layout_constraint.make_constraint_layout(model).nefc_max, model.nv
    cones = len(cone_rows(model).slots)
    shapes = dict(M=(len(model.M_colind), 1), efc_J=(rows, size), fri=(cones, 6), u=(cones, 6), dm=(cones, 1),
                  h=(cones, 36) if cones else (1, 1))
    shapes.update(dict.fromkeys(('efc_D', 'efc_active', 'efc_frictionloss', 'Jaref', 'efc_force', 'active'), (rows, 1)))
    shapes.update(dict.fromkeys(('qacc_smooth', 'qfrc_smooth', 'qacc', 'qfrc_constraint', 'Ma', 'grad', 'Mgrad',
                                 'search'), (size, 1)))
    reads = ('M', 'efc_J', 'efc_D', 'active', 'h') if hessian_only else BINDING.reads
    fields = {key: cx.temp(*shapes.get(key, (1, 1)), nl.int32 if key in _INT else nl.float32) for key in reads}
    prepared = emit_prepare(cx, model, fields, dense_inertia=dense_inertia,
                            matrix_engine_hessian=matrix_engine_hessian)
    solver_fields = {**fields, **prepared}
    if hessian_only:
        outputs = {'H': emit_hessian(cx, model, solver_fields)}
    else:
        outputs = emit_newton_iter(cx, model, solver_fields)
    for tile in prepared.values():
        cx.release(tile)
    sources = tuple(key for key in fields if all(fields[key].shape))
    targets = tuple(key for key in outputs if all(outputs[key].shape))
    indices = tuple(fields[key].slot for key in sources)
    dests = tuple(outputs[key].slot for key in targets)
    sizes, types, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), _te.sbuf_bound(cx)
    cx.instructions['DMA'] += len(indices) + len(dests)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None,
               arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None, arg17=None,
               arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None, arg24=None, arg25=None,
               arg26=None, arg27=None, arg28=None):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14,
                arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25, arg26, arg27, arg28)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(sizes)]
        for pos, index in enumerate(indices):
            nisa.dma_copy(dst=slots[index], src=args[pos])
        execute_ops(slots, ops)
        results = []
        for index in dests:
            out = nl.ndarray(sizes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    result = _conv.Kernel(BINDING.segment, reads, tuple(outputs), group, cx.instructions, peak, kernel,
                          tuple(sizes[index] for index in indices),
                          tuple(np.int32 if key in _INT else np.float32 for key in sources), sources, targets)
    result.dense_inertia = _dense_mass.LOWER in prepared
    result.matrix_engine_hessian = _te.JACOBIAN in prepared
    return result
