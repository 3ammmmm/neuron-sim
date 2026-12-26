"""Resident rigid-contact PGS with independent current and previous slot tables."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.pgs.pgs_body_response import kernel as pgs_body_response
from neuron_sim.solver.pgs.pgs_contact_sweep import kernel as pgs_contact_sweep
from neuron_sim.solver.pgs.pgs_warmstart import kernel as pgs_warmstart
from neuron_sim.solver.pgs.pgs_angular_friction.kernel import _project, _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pgs_rigid_step',
                  ('cvel', 'inv_mass', 'inv_inertia', 'body_id', 'arm', 'frame', 'contact_id', 'valid', 'friction',
                   'old_id', 'old_valid', 'old_frame', 'old_impulse'),
                  ('source', 'impulse', 'cvel', 'history_id', 'history_valid', 'history_frame', 'history_impulse',
                   'round_impulse', 'round_cvel'))


class _RigidKernel(_conv.Kernel):
    def batches(self, data):
        ports = SimpleNamespace(nenv=data.nenv, **{name: getattr(data, name) for name in self.input_names})
        for name in ('contact_id', 'old_id'):
            if name in self.input_names:
                ids = np.ascontiguousarray(getattr(data, name), dtype=np.int64)
                setattr(ports, name, ids.view(np.int32).reshape(*ids.shape, 2))
        yield from super().batches(ports)

    def unpack(self, outputs):
        fields = dict(zip(self.output_names, outputs, strict=True))
        if 'history_id' in fields:
            fields['history_id'] = np.ascontiguousarray(fields['history_id']).view(np.int64)
        return fields

    def simulate(self, data):
        if data.dtype != np.float32:
            raise TypeError('kernel simulation requires float32 Data')
        batches = [self.unpack(self.simulate_batch(*args)) for args in self.batches(data)]
        updates = {}
        for name in self.output_names:
            host = getattr(data, name)
            values = np.concatenate([batch[name] for batch in batches]) if batches else host
            updates[name] = values.reshape(-1, *host.shape[1:])[:data.nenv].astype(host.dtype, copy=False)
        return data.replace(**updates)


def execute_ops(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'scale_row':
            data = _conv._view(slots, left)
            factor = _conv._view(slots, right).broadcast(3, data.shape[3])
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=data, data2=factor,
                               op=nl.multiply, engine=nisa.vector_engine)
        else:
            pgs_warmstart.execute_ops(slots, (instruction,))


def _add_scaled(cx, dest, row, weight):
    product = cx.temp(*row.shape)
    cx.ops.append(('scale_row', product.ref(), row.ref(), weight.ref()))
    cx.instructions['Vector'] += 1
    cx.issue('add', dest, dest, product)
    cx.release(product)


def _weighted(cx, rows, weights):
    result = cx.temp(1, rows.shape[1])
    cx.issue('fill', result, result, 0.)
    for index in range(rows.shape[0]):
        _add_scaled(cx, result, rows.rows(index, 1), weights.rows(index // 3, 1).cols(index % 3))
    return result


def _dot(cx, left, right):
    products = cx.binary('mul_rows' if right.shape[0] == 1 else 'mul', left, right)
    result = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', result, products)
    cx.release(products)
    return result


def _angular_rows(cx, jac, inertia):
    axes = cx.binary('fill', jac, 0.)
    response = cx.binary('fill', jac, 0.)
    for body in range(inertia.shape[0]):
        offset = 6 * body
        direction = axes.cols(offset, 3)
        cx.issue('copy', direction, jac.cols(offset + 3, 3))
        tensor = _conv.gather_static(cx, inertia, (body,) * jac.shape[0])
        delta = _math.emit_mat_vec(cx, tensor, direction)
        cx.issue('copy', response.cols(offset, 3), delta)
        cx.release(delta)
        cx.release(tensor)
    diagonal = _dot(cx, axes, response)
    zero = cx.binary('fill', diagonal, 0.)
    active = cx.binary('greater', diagonal, zero)
    inverse = emit_recip_or(cx, diagonal, active, 0., seed=_vector_recip, steps=0)
    cx.release(zero)
    cx.release(diagonal)
    return axes, response, active, inverse


def _bounds(cx, point, friction, active):
    bounds = cx.temp(*point.shape)
    for axis in range(3):
        cx.issue('mul', bounds.cols(axis), point.cols(0), friction.cols(axis + 1))
    for row in range(active.shape[0]):
        entry = bounds.rows(row // 3, 1).cols(row % 3)
        safe = cx.select(active.rows(row, 1), entry, 0.)
        cx.issue('copy', entry, safe)
        cx.release(safe)
    return bounds


def _seed(cx, history, ids, live, frame, friction, active):
    old_id, valid, old_frame, impulse = history
    if old_id is None:
        source = cx.temp(*live.shape, nl.int32)
        cx.issue('fill', source, source, -1)
        point = cx.temp(live.shape[0], 3)
        cx.issue('fill', point, point, 0.)
        return source, point, cx.binary('copy', point)
    source, point = pgs_warmstart.emit(cx, old_id, valid, old_frame, impulse.cols(0, 3),
                                       ids, live, frame, friction.cols(0))
    world = _math.emit_mat_t_vec(cx, old_frame, impulse.cols(3, 3))
    selected = cx.temp(*point.shape)
    cx.issue('fill', selected, selected, 0.)
    for index in range(old_id.shape[0]):
        match = cx.binary('ge', source, index)
        upper = cx.binary('le', source, index)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        values = _conv.gather_static(cx, world, (index,) * point.shape[0])
        for axis in range(3):
            cx.issue('copy_if', selected.cols(axis), values.cols(axis), match)
        cx.release(values)
        cx.release(match)
    cx.release(world)
    torque = _math.emit_mat_vec(cx, frame, selected)
    cx.release(selected)
    bounds = _bounds(cx, point, friction, active)
    zero = cx.binary('fill', torque, 0.)
    cx.release(_project(cx, torque, zero, bounds))
    cx.release(zero)
    cx.release(bounds)
    return source, point, torque


def _scan_points(cx, matrix, free, jac, spin, point, friction, live):
    count = point.shape[0]
    shift = _dot(cx, jac, spin)
    cx.issue('add', shift, shift, free)
    bias = cx.temp(1, 3 * count)
    force = cx.temp(1, 3 * count)
    mu = cx.temp(1, count)
    for row in range(3 * count):
        cx.issue('copy', bias.cols(row), shift.rows(row, 1))
    cx.release(shift)
    for slot in range(count):
        cx.issue('copy', force.cols(3 * slot, 3), point.rows(slot, 1))
        cx.issue('copy', mu.cols(slot), friction.rows(slot, 1).cols(0))
    solved, residual, mask, snapshot = pgs_contact_sweep.emit(cx, matrix, bias, mu, force, live, 1)
    for slot in range(count):
        cx.issue('copy', point.rows(slot, 1), solved.cols(3 * slot, 3))
    for tile in (bias, force, mu, solved, residual, mask, snapshot):
        cx.release(tile)


def _commit(cx, cvel, mass, inertia, spin, wrench):
    velocity = cx.binary('copy', cvel)
    for body in range(mass.shape[0]):
        offset = 6 * body
        angular = _math.emit_mat_vec(cx, inertia.rows(body, 1), wrench.cols(offset, 3))
        cx.issue('add', angular, angular, spin.cols(offset, 3))
        dest = velocity.cols(offset, 3)
        cx.issue('add', dest, dest, angular)
        cx.release(angular)
        for col in range(offset + 3, offset + 6):
            delta = cx.binary('mul', mass.rows(body, 1), wrench.cols(col))
            cx.issue('add', velocity.cols(col), velocity.cols(col), delta)
            cx.release(delta)
    return velocity


def _fixed_mask(cx, mass, inertia):
    magnitude = cx.binary('abs', inertia)
    total = cx.temp(*mass.shape)
    cx.issue('sum_cols', total, magnitude)
    cx.release(magnitude)
    weight = cx.binary('abs', mass)
    cx.issue('add', total, total, weight)
    cx.release(weight)
    fixed = cx.binary('le', total, 0.)
    cx.release(total)
    mask = cx.temp(1, 6 * mass.shape[0])
    for col in range(mask.shape[1]):
        cx.issue('copy', mask.cols(col), fixed.rows(col // 6, 1))
    cx.release(fixed)
    return mask


def _scan_torque(cx, velocity, axes, response, inverse, torque, bounds):
    for row in range(axes.shape[0]):
        speed = _dot(cx, axes.rows(row, 1), velocity)
        cx.issue('mul', speed, speed, inverse.rows(row, 1))
        slot, axis = divmod(row, 3)
        delta = _project(cx, torque.rows(slot, 1).cols(axis), speed, bounds.rows(slot, 1).cols(axis))
        cx.release(speed)
        _add_scaled(cx, velocity, response.rows(row, 1), delta)
        cx.release(delta)


def emit(cx, cvel, inv_mass, inv_inertia, body_id, arm, frame, contact_id, valid, friction,
         old_id, old_valid, old_frame, old_impulse, iterations):
    """Borrow resident fields, returning owned exit, cache and nonempty snapshot tiles."""
    count = valid.shape[0]
    directions = cx.temp(3 * count, 3)
    flags = cx.temp(1, count, nl.int32)
    for slot in range(count):
        cx.issue('copy', flags.cols(slot), valid.rows(slot, 1))
        for axis in range(3):
            cx.issue('copy', directions.rows(3 * slot + axis, 1), frame.rows(slot, 1).cols(3 * axis, 3))
    jac, free, matrix = pgs_body_response.emit(cx, body_id, directions, arm, valid, cvel, inv_mass, inv_inertia)
    cx.release(directions)
    participating, mask, diagonal = pgs_contact_sweep._participation(cx, matrix, flags)
    for tile in (flags, mask, diagonal):
        cx.release(tile)
    live = cx.temp(count, 1, nl.int32)
    for slot in range(count):
        cx.issue('copy', live.rows(slot, 1), participating.cols(slot))
    cache_id = cx.temp(count, 2, nl.int32)
    cache_frame = cx.temp(count, 9)
    for dest, src in ((cache_id, contact_id), (cache_frame, frame)):
        cx.issue('fill', dest, dest, 0)
        for col in range(dest.shape[1]):
            cx.issue('copy_if', dest.cols(col), src.cols(col), live)
    axes, response, active, inverse = _angular_rows(cx, jac, inv_inertia)
    history = old_id, old_valid, old_frame, old_impulse
    source, point, torque = _seed(cx, history, contact_id, live, cache_frame, friction, active)
    fixed = _fixed_mask(cx, inv_mass, inv_inertia)
    impulse = cx.temp(count, 6)
    snapshots = (cx.temp(iterations * count, 6), cx.temp(iterations, cvel.shape[1])) if iterations else ()
    for step in range(max(iterations, 1)):
        spin = _weighted(cx, response, torque)
        if iterations:
            _scan_points(cx, matrix, free, jac, spin, point, friction, participating)
        wrench = _weighted(cx, jac, point)
        velocity = _commit(cx, cvel, inv_mass, inv_inertia, spin, wrench)
        cx.release(spin)
        cx.release(wrench)
        if iterations:
            bounds = _bounds(cx, point, friction, active)
            _scan_torque(cx, velocity, axes, response, inverse, torque, bounds)
            cx.release(bounds)
        cx.issue('copy_if', velocity, cvel, fixed)
        cx.issue('copy', impulse.cols(0, 3), point)
        cx.issue('copy', impulse.cols(3, 3), torque)
        if iterations:
            cx.issue('copy', snapshots[0].rows(step * count, count), impulse)
            cx.issue('copy', snapshots[1].rows(step, 1), velocity)
            if step + 1 < iterations:
                cx.release(velocity)
    for tile in (jac, free, matrix, participating, axes, response, active, inverse, point, torque, fixed):
        cx.release(tile)
    return source, impulse, velocity, cache_id, live, cache_frame, cx.binary('copy', impulse), *snapshots


def build(m=None, G=1, *, nbody=None, ncon=None, nold=None, iterations=1):
    if m is not None:
        nbody = m.nbody if nbody is None else nbody
        ncon = make_contact_layout(m).ncon_max if ncon is None else ncon
        return m.cache((__name__, G, nbody, ncon, nold, iterations),
                       lambda: build(G=G, nbody=nbody, ncon=ncon, nold=nold, iterations=iterations))
    nold = ncon if nold is None else nold
    if any(type(size) is not int or size < 0 for size in (nbody, ncon, nold, iterations)) or not nbody:
        raise ValueError('expected positive body count and nonnegative capacities and iterations')
    cx = _conv.Context(G)
    widths = ((1, 6 * nbody), (nbody, 1), (nbody, 9), (ncon, 2), (ncon, 6), (ncon, 9), (ncon, 2),
              (ncon, 1), (ncon, 4), (nold, 2), (nold, 1), (nold, 9), (nold, 6))
    names = BINDING.reads[:1 if not ncon else 9 if not nold else len(widths)]
    types = tuple(np.int32 if name in ('body_id', 'valid', 'contact_id', 'old_id', 'old_valid') else np.float32
                  for name in names)
    inputs = [cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
              for shape, dtype in zip(widths[:len(names)], types, strict=True)]
    if ncon:
        if not nold:
            inputs.extend((None,) * 4)
        results = emit(cx, *inputs, iterations)
        writes = BINDING.writes[:len(results)]
    else:
        results = [cx.binary('copy', inputs[0])]
        writes = ('cvel',)
        if iterations:
            results.append(_conv.gather_static(cx, inputs[0], (0,) * iterations))
            writes += ('round_cvel',)
    outputs = tuple(tile.slot for tile in results)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(names) + len(outputs)

    def launch(ports):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, port in enumerate(ports):
            nisa.dma_copy(dst=slots[index], src=port)
        execute_ops(slots, ops)
        targets = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            targets.append(target)
        return tuple(targets)

    if not ncon:
        @nki.jit
        def kernel(cvel):
            return launch((cvel,))
    elif not nold:
        @nki.jit
        def kernel(cvel, mass, inertia, bodies, arm, frame, ids, valid, friction):
            return launch((cvel, mass, inertia, bodies, arm, frame, ids, valid, friction))
    else:
        @nki.jit
        def kernel(cvel, mass, inertia, bodies, arm, frame, ids, valid, friction,
                   old_id, old_valid, old_frame, old_impulse):
            return launch((cvel, mass, inertia, bodies, arm, frame, ids, valid, friction,
                           old_id, old_valid, old_frame, old_impulse))

    return _RigidKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], types, names, writes)
