"""Resident post-solve friction sweeps, with independent stopping per environment."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.primitives import prim_recip, prim_rsqrt
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.rigid.core.solve_m import kernel as solve_m
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.core import solver_final_constraint_force as _solver_final_constraint_force
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.linesearch.solver_linesearch import kernel as ls
from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
from neuron_sim.solver.noslip.noslip_step.static import BINDING, friction_blocks


def _lower(slots, stream):
    for item in stream:
        if item[0] == 'sweep':
            _repeat(slots, item[1], item[2])
        elif item[0] == 'compact_add_int32':
            _contact_compact.execute_ops(slots, (item,))
        else:
            _solve_newton_iter.execute_ops(slots, (item,))


def _repeat(slots, count, body):
    def step(index):
        _lower(slots, body)

    nl.fori_loop(0, count, step, unroll=False)


def _roll(cx, start, before, count):
    if count > 1:
        cx.ops[start:] = [('sweep', count, tuple(cx.ops[start:]))]
        for engine, value in before.items():
            cx.instructions[engine] += (count - 1) * (cx.instructions[engine] - value)


def _positive(value):
    return value.op('ge', 1e-15).where(value, 1e-15)


def _reciprocal(value):
    inverse = prim_recip.emit_recip(value.arena.cx, value.tile,
                                    seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)
    return value.arena.own(inverse)


def _clip(value, bound):
    upper = (value > bound).where(bound, value)
    return (-bound > upper).where(-bound, upper)


def _pyramid(block, local, old):
    mid = old.total() * .5
    first, second = block.part(0, 1), block.part(1, 1)
    curvature = first.col(0) + second.col(1) - first.col(1) - second.col(0)
    linear = mid * (first.col(0) - second.col(1)) + local.part(0, 1) - local.part(1, 1)
    offset = _clip(curvature.op('ge', 1e-15).where(-linear * _positive(curvature).inv(), 0.), mid)
    pair = old.arena.pack((mid + offset, mid - offset))
    return old.arena.own(_matvec.emit_transpose(old.arena.cx, pair.tile))


def _elliptic(block, local, mu, normal):
    arena = block.arena
    cx = arena.cx
    size = mu.tile.shape[0]
    scaled = block * mu * arena.own(_matvec.emit_transpose(cx, mu.tile))
    rhs = -local * mu
    radius = normal * normal
    loaded = normal.op('ge', 1e-15)
    moving = loaded.op('copy')
    multiplier = normal.op('fill', 0.)
    start, before = len(cx.ops), cx.instructions.copy()
    lower = scaled.op('copy')
    for index in range(size):
        diag = lower.tile.rows(index, 1).cols(index)
        cx.issue('add', diag, diag, multiplier.tile)
    inverse, failed = map(arena.own, _chol.emit_factor(cx, lower.tile))
    good = loaded * failed.op('le', 0.)
    determinant = normal.op('fill', 1.)
    for index in range(size):
        diag = lower.part(index, 1).col(index)
        pivot = diag * diag
        if size <= 3:
            determinant = determinant * pivot
        else:
            good = good * pivot.op('ge', 1e-10)
    if size <= 3:
        good = good * determinant.op('ge', 1e-10)
    trial = good.where(rhs, 0.)
    _chol.emit_solve(cx, lower.tile, inverse.tile, trial.tile)
    trial = good.where(trial, 0.)
    direction = trial.op('copy')
    _chol.emit_solve(cx, lower.tile, inverse.tile, direction.tile)
    norm = (trial * trial).total()
    excess = norm - radius
    slope = (trial * direction).total() * 2.
    delta = excess * slope.op('le', 0.).where(slope.op('fill', 1.), slope).inv()
    advance = moving * good * excess.op('ge', 1e-10) * delta.op('ge', 1e-10)
    cx.issue('copy', moving.tile, advance.tile)
    cx.issue('add', multiplier.tile, multiplier.tile, advance.where(delta, 0.).tile)
    _roll(cx, start, before, 20)
    relative_norm2 = _positive(norm) * _reciprocal(loaded.where(radius, 1.))
    scale = prim_rsqrt.emit_rsqrt(cx, relative_norm2.tile,
                                  seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0)
    return trial * mu * (multiplier > normal.op('fill', 0.)).where(arena.own(scale), 1.)


def _correct(fields, force, active, matrix, bias, running, rows, normal, slot):
    arena = force.arena
    cx = arena.cx
    begin, size = int(rows.start), int(rows.stop - rows.start)
    old = force.part(begin, size)
    valid = running * active.part(begin, size).total().op('ge', size)
    stripe = matrix.part(begin, size)
    block = ls._Tile(arena, stripe.tile.cols(begin, size))
    residual = bias.part(begin, size) + arena.own(_matvec.emit_jv(cx, stripe.tile, force.tile))
    if slot is None:
        diagonal = _positive(block)
        step = residual * _reciprocal(diagonal)
        trial = _clip(old - step, fields['efc_frictionloss'].part(begin, 1))
        delta = trial - old
        change = delta * (delta * .5 * diagonal + residual)
    else:
        local = residual - arena.own(_matvec.emit_jv(cx, block.tile, old.tile))
        if normal is None:
            trial = _pyramid(block, local, old)
        else:
            normal = int(normal)
            valid = valid * active.part(normal, 1)
            friction = fields['contact_friction'].tile.rows(slot, 1).cols(0, size)
            mu = valid.where(arena.own(_matvec.emit_transpose(cx, friction)), 0.)
            trial = _elliptic(block, local, mu, force.part(normal, 1))
        delta = trial - old
        change = (delta * (arena.own(_matvec.emit_jv(cx, block.tile, delta.tile)) * .5 + residual)).total()
        valid = valid * change.op('le', 1e-10)
    _solver._issue(cx, 'commit', old.tile, trial.tile, valid.tile.ref())
    return valid.where(change, 0.)


def emit(cx, model, constants=()):
    """Update the four bound state tiles in place; all other fields are borrowed."""
    rounds = int(model.opt.noslip_iterations)
    if rounds < 0:
        raise ValueError('noslip_iterations must be nonnegative')
    rows = cx.fields['efc_force'].shape[0]
    if not rounds or not rows:
        return
    cx.model = model
    arena = ls._Arena(cx)
    fields = {name: ls._Tile(arena, tile) for name, tile in cx.fields.items()}
    active = fields['efc_active'].op('copy')
    present = active.total().op('ge', 1.)
    running = present.op('copy')
    force = active.where(fields['efc_force'], 0.)
    jac = active.where(fields['efc_J'], 0.)
    smooth = fields['qacc_smooth']
    factors = cx.fields['qLD'], cx.fields['qLDiagInv']
    blocks = tuple(friction_blocks(model))
    if blocks:
        bias = arena.own(_matvec.emit_jv(cx, jac.tile, smooth.tile)) - active.where(fields['efc_aref'], 0.)
        matrix = arena.temp(rows, rows)
        transpose = _matvec.emit_transpose(cx, jac.tile)
        for index in range(rows):
            response = transpose.cols(index)
            solve_m.emit_solve(cx, *factors, response, response)
            column = _matvec.emit_jv(cx, jac.tile, response)
            cx.issue('copy', matrix.tile.cols(index), column)
            cx.release(column)
        cx.release(transpose)
    trace = arena.own(_conv.gather_static(cx, fields['M'].tile, mass_indices(model)[2])).total()
    scale = _positive(trace).inv()
    weight = fields['efc_D']
    denominator = (active * (weight > weight.op('fill', 0.))).where(weight, 1.)
    improvement = (force * force * denominator.inv()).total() * .5
    start, before = len(cx.ops), cx.instructions.copy()
    mark = len(arena.temps)
    for block in blocks:
        change = _correct(fields, force, active, matrix, bias, running, *block)
        cx.issue('sub', improvement.tile, improvement.tile, change.tile)
        arena.trim(mark)
    counter = cx.fields['solver_niter']
    count = cx.temp(1, 1, nl.int32)
    cx.issue('copy', count, running.tile)
    cx.ops.append(('compact_add_int32', counter.ref(), counter.ref(), count.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(count)
    proceed = (improvement * scale).op('ge', float(model.opt.noslip_tolerance))
    cx.issue('mul', running.tile, running.tile, proceed.tile)
    cx.issue('fill', improvement.tile, improvement.tile, 0.)
    _roll(cx, start, before, rounds)
    generalized = arena.own(_solver_final_constraint_force.emit(cx, force.tile, cx.fields['efc_active'], jac.tile))
    acceleration = arena.temp(model.nv, 1)
    solve_m.emit_solve(cx, *factors, generalized.tile, acceleration.tile)
    for name, value in (('efc_force', force), ('qfrc_constraint', generalized), ('qacc', smooth + acceleration)):
        _solver._issue(cx, 'commit', cx.fields[name], value.tile, present.tile.ref())
    arena.trim(0)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    rows = make_constraint_layout(model).nefc_max
    contacts = make_contact_layout(model).ncon_max
    sizes = ((model.nC, 1), (model.nC, 1), (model.nv, 1), (model.nv, 1), (rows, model.nv),
             (rows, 1), (rows, 1), (rows, 1), (rows, 1), (contacts, 5), (rows, 1), (model.nv, 1),
             (model.nv, 1), (1, 1))
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        dtype = nl.int32 if name in ('efc_active', 'solver_niter') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    emit(cx, model)
    inputs = tuple(name for name in BINDING.reads if all(cx.fields[name].shape))
    outputs = tuple(name for name in BINDING.writes if all(cx.fields[name].shape))
    sources = tuple(cx.fields[name].slot for name in inputs)
    targets = tuple(cx.fields[name].slot for name in outputs)
    shapes, types, stream = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for position, index in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=args[position])
        _lower(slots, stream)
        results = []
        for index in targets:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    dtypes = tuple(np.int32 if types[index] == nl.int32 else np.float32 for index in sources)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes, kernel,
                        tuple(shapes[index] for index in sources), dtypes, inputs, outputs)
