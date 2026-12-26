"""Fixed-round PGS on the standalone joint/contact array ports."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pgs_joint_contact',
                  ('cvel', 'inv_mass', 'inv_inertia', 'efc_J', 'bias', 'active', 'friction', 'impulse'),
                  ('impulse', 'response', 'valid', 'cvel'))


class Family(NamedTuple):
    impulse: np.ndarray
    response: np.ndarray
    valid: np.ndarray


class JointContact(NamedTuple):
    equality: Family
    limit: Family
    contact: Family
    cvel: np.ndarray


def _broadcast(cx, op, dest, source, column):
    cx.ops.append((op, dest.ref(), source.ref(), column.ref()))
    cx.instructions['Vector'] += 1


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('scale_row', 'mask_row'):
            target = _conv._view(slots, dest)
            source = _conv._view(slots, left)
            column = _conv._view(slots, right).broadcast(3, target.shape[3])
            if op == 'scale_row':
                nisa.tensor_tensor(dst=target, data1=source, data2=column, op=nl.multiply, engine=nisa.vector_engine)
            else:
                nisa.tensor_copy_predicated(dst=target, src=source, predicate=column.view(nl.uint32))
        else:
            _conv.execute_ops(slots, (instruction,))


def _repeat(slots, ops, count):
    def sweep(index):
        _execute(slots, ops)
    nl.fori_loop(0, count, sweep, unroll=False)


def execute_ops(slots, ops):
    for instruction in ops:
        if instruction[0] == 'sweeps':
            _repeat(slots, instruction[1], instruction[2])
        else:
            _execute(slots, (instruction,))


def _dot(cx, left, right):
    product = cx.binary('mul', left, right)
    total = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', total, product)
    cx.release(product)
    return total


def _directions(cx, jac, mass, inertia):
    delta = cx.temp(*jac.shape)
    for body in range(mass.shape[0]):
        offset = 6 * body
        for axis in range(3):
            angular = delta.cols(offset + axis)
            cx.issue('mul_rows', angular, jac.cols(offset), inertia.rows(body, 1).cols(3 * axis))
            for component in (1, 2):
                coeff = inertia.rows(body, 1).cols(3 * axis + component)
                term = cx.binary('mul_rows', jac.cols(offset + component), coeff)
                cx.issue('add', angular, angular, term)
                cx.release(term)
            linear = offset + axis + 3
            cx.issue('mul_rows', delta.cols(linear), jac.cols(linear), mass.rows(body, 1))
    return delta


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, cvel, inv_mass, inv_inertia, efc_J, bias, active, friction, impulse, neq, nlimit, ncontact, iterations):
    """Borrow resident inputs. Return row impulses, final residuals, validity and shared velocity."""
    start = neq + nlimit
    rows = start + 3 * ncontact
    jac = cx.binary('fill', efc_J, 0.)
    _broadcast(cx, 'mask_row', jac, efc_J, active)
    raw_delta = _directions(cx, jac, inv_mass, inv_inertia)
    diagonal = _dot(cx, jac, raw_delta)
    zero = cx.binary('fill', diagonal, 0.)
    live = cx.temp(*diagonal.shape, nl.int32)
    cx.issue('greater', live, diagonal, zero)
    cx.release(zero)
    for row in range(start, rows, 3):
        normal = live.rows(row, 1)
        for axis in (1, 2):
            cx.issue('mul', normal, normal, live.rows(row + axis, 1))
        for axis in (1, 2):
            cx.issue('copy', live.rows(row + axis, 1), normal)
    cx.issue('fill', jac, jac, 0.)
    _broadcast(cx, 'mask_row', jac, efc_J, live)
    delta = cx.binary('fill', raw_delta, 0.)
    _broadcast(cx, 'mask_row', delta, raw_delta, live)
    cx.release(raw_delta)
    force = cx.select(live, impulse, 0.)
    target = cx.select(live, bias, 0.)
    velocity = cx.binary('fill', cvel, 0.)
    change = cx.temp(*cvel.shape)
    for row in range(rows):
        _broadcast(cx, 'scale_row', change, delta.rows(row, 1), force.rows(row, 1))
        cx.issue('add', velocity, velocity, change)
    cx.issue('add', velocity, velocity, cvel)
    if iterations and rows:
        inverse = emit_recip_or(cx, diagonal, live, 0., seed=_vector_recip, steps=0)
    cx.release(diagonal)

    def trial(row):
        value = _dot(cx, jac.rows(row, 1), velocity)
        cx.issue('add', value, value, target.rows(row, 1))
        cx.issue('mul', value, value, inverse.rows(row, 1))
        cx.issue('sub', value, force.rows(row, 1), value)
        return value

    def commit(row, updated, width):
        for axis in range(width):
            old = force.rows(row + axis, 1)
            new = updated.cols(axis)
            diff = cx.binary('sub', new, old)
            cx.issue('copy', old, new)
            step = change if axis == 0 else cx.temp(*change.shape)
            _broadcast(cx, 'scale_row', step, delta.rows(row + axis, 1), diff)
            cx.release(diff)
            if axis:
                cx.issue('add', change, change, step)
                cx.release(step)
        cx.issue('add', velocity, velocity, change)
        cx.release(updated)

    if iterations and rows:
        begin = len(cx.ops)
        for row in (*range(start), *range(start, rows, 3)):
            value = trial(row)
            if row >= neq:
                negative = cx.binary('lt', value, 0.)
                zero = cx.binary('fill', value, 0.)
                cx.issue('copy_if', value, zero, negative)
                cx.release(zero)
                cx.release(negative)
            commit(row, value, 1)
            if row >= start:
                pair = cx.temp(1, 2)
                for axis in range(2):
                    value = trial(row + axis + 1)
                    cx.issue('copy', pair.cols(axis), value)
                    cx.release(value)
                coeff = friction.rows((row - start) // 3, 1)
                projected = friction_disk_projection.emit(cx, force.rows(row, 1), coeff, pair, live.rows(row, 1))
                cx.release(pair)
                commit(row + 1, projected, 2)
        if iterations > 1:
            cx.ops[begin:] = [('sweeps', tuple(cx.ops[begin:]), iterations)]
        cx.release(inverse)
    cx.release(change)
    cx.release(delta)
    magnitude = cx.binary('abs', inv_inertia)
    total = cx.temp(*inv_mass.shape)
    cx.issue('sum_cols', total, magnitude)
    cx.release(magnitude)
    cx.issue('add', total, total, inv_mass)
    fixed = cx.binary('le', total, 0.)
    cx.release(total)
    for body in range(inv_mass.shape[0]):
        _broadcast(cx, 'mask_row', velocity.cols(6 * body, 6), cvel.cols(6 * body, 6), fixed.rows(body, 1))
    cx.release(fixed)
    products = cx.binary('mul_rows', jac, velocity)
    cx.release(jac)
    residual = cx.temp(*target.shape)
    cx.issue('sum_cols', residual, products)
    cx.release(products)
    cx.issue('add', residual, residual, target)
    cx.release(target)
    return force, residual, live, velocity


def build(m=None, G=1, *, nbody, neq, nlimit, ncontact, iterations):
    sizes = (nbody, neq, nlimit, ncontact, iterations)
    if not nbody or any(type(size) is not int or size < 0 for size in sizes):
        raise ValueError('expected positive nbody and nonnegative integer counts and iterations')
    if m is not None:
        return m.cache((__name__, G, sizes), lambda: build(G=G, nbody=nbody, neq=neq, nlimit=nlimit,
                                                          ncontact=ncontact, iterations=iterations))
    rows = max(1, neq + nlimit + 3 * ncontact)
    cx = _conv.Context(G)
    inputs = (cx.temp(1, 6 * nbody), cx.temp(nbody, 1), cx.temp(nbody, 9), cx.temp(rows, 6 * nbody),
              cx.temp(rows, 1), cx.temp(rows, 1, nl.int32), cx.temp(max(1, ncontact), 1), cx.temp(rows, 1))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, neq, nlimit, ncontact, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(cvel, inv_mass, inv_inertia, efc_J, bias, active, friction, impulse):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((cvel, inv_mass, inv_inertia, efc_J, bias, active, friction, impulse)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            results.append(dest)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.float32,) * 5 + (np.int32, np.float32, np.float32))


def _prepare(cvel, inv_mass, inv_inertia, efc_J, bias, eq_active, limit_active, contact_active, friction,
             iterations, impulse=None):
    nenv, nbody, _ = cvel.shape
    kernel = build(nbody=nbody, neq=eq_active.shape[1], nlimit=limit_active.shape[1],
                   ncontact=contact_active.shape[1], iterations=iterations)
    active = np.concatenate((eq_active, limit_active, contact_active.repeat(3, axis=1)), axis=1)
    if not active.shape[1]:
        active = np.zeros((nenv, 1), bool)
        efc_J = np.zeros((nenv, 1, 6 * nbody), np.float32)
        bias = np.zeros((nenv, 1), np.float32)
        impulse = None
    if not friction.shape[1]:
        friction = np.zeros((nenv, 1), np.float32)
    data = SimpleNamespace(nenv=nenv, cvel=cvel, inv_mass=inv_mass, inv_inertia=inv_inertia, efc_J=efc_J,
                           bias=bias, active=active, friction=friction,
                           impulse=np.zeros_like(bias) if impulse is None else impulse)
    if any(getattr(data, name).dtype != np.float32 for name in kernel.reads if name != 'active'):
        raise TypeError('kernel simulation requires float32')
    return kernel, data


def _unpack(batches, nenv, nbody, neq, nlimit, ncontact):
    start = neq + nlimit
    rows = max(1, start + 3 * ncontact)
    widths = (rows, rows, rows, 6 * nbody)
    force, response, live, velocity = (np.concatenate(parts).reshape(-1, width)[:nenv]
                                       for parts, width in zip(zip(*batches, strict=True), widths, strict=True))
    contacts = slice(start, start + 3 * ncontact)
    shape = (nenv, ncontact, 3)
    live = live.astype(bool)
    return JointContact(Family(force[:, :neq], response[:, :neq], live[:, :neq]),
                        Family(force[:, neq:start], response[:, neq:start], live[:, neq:start]),
                        Family(force[:, contacts].reshape(shape), response[:, contacts].reshape(shape),
                               live[:, contacts][:, ::3]),
                        velocity.reshape(nenv, nbody, 6))


def pgs_joint_contact(cvel, inv_mass, inv_inertia, efc_J, bias, eq_active, limit_active,
                      contact_active, friction, iterations, impulse=None):
    """Simulate the reference array interface, with environment padding only at launch."""
    kernel, data = _prepare(cvel, inv_mass, inv_inertia, efc_J, bias, eq_active, limit_active,
                            contact_active, friction, iterations, impulse)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return _unpack(batches, data.nenv, cvel.shape[1], eq_active.shape[1], limit_active.shape[1],
                   contact_active.shape[1])
