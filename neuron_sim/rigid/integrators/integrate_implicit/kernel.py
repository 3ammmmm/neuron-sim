"""Implicitfast on resident environment tiles; all schedules depend only on the model."""

import math

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as spatial
from neuron_sim.rigid.core.factor_m.kernel import emit_factor
from neuron_sim.rigid.integrators.integrate_euler.kernel import EulerContext, emit_advance, execute_blocks
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.rigid.core.solve_m.kernel import emit_solve
from neuron_sim.rigid.core.factor_m.static import diagonal_addresses
from neuron_sim.rigid.integrators.integrate_implicit.static import BINDING, implicit_muscles, implicit_tables
from neuron_sim.types import BiasType, DisableBit, DynType, GainType, IntegratorType


def _entry(tile, index):
    return tile.rows(int(index), 1)


def _clip(cx, value, bounds):
    for op, bound in zip(('lt', 'ge'), bounds, strict=True):
        mask = cx.binary(op, value, float(bound))
        limit = cx.binary('fill', value, float(bound))
        cx.issue('copy_if', value, limit, mask)
        cx.release(mask)
        cx.release(limit)


def _actuator_weight(cx, model, record, bias, gain):
    actuator, outputs, joint, tendon = record
    fields = cx.fields
    weight = cx.temp(1, 1)
    cx.issue('fill', weight, weight, bias)
    if gain:
        if model.actuator_dyntype[actuator] == DynType.NONE:
            address = model.actuator_ctrladr[actuator]
            value = cx.binary('copy', _entry(fields['ctrl'], address))
            if not model.opt.disableflags & DisableBit.CLAMPCTRL and model.actuator_ctrllimited[address]:
                _clip(cx, value, model.actuator_ctrlrange[address])
        else:
            address = model.actuator_actadr[actuator] + model.actuator_actnum[actuator] - 1
            value = cx.binary('copy', _entry(fields['act'], address))
            if model.actuator_actearly[actuator]:
                step = float(model.opt.timestep)
                if model.actuator_dyntype[actuator] == DynType.FILTEREXACT:
                    tau = max(float(model.actuator_dynprm[actuator, 0]), 1e-15)
                    step = tau * (1 - math.exp(-step / tau))
                delta = cx.binary('scale', _entry(fields['act_dot'], address), step)
                cx.issue('add', value, value, delta)
                cx.release(delta)
                if model.actuator_actlimited[actuator]:
                    _clip(cx, value, model.actuator_actrange[actuator])
        cx.issue('scale', value, value, gain)
        cx.issue('add', weight, weight, value)
        cx.release(value)
    limits = []
    if model.actuator_forcelimited[actuator]:
        limits.append((_entry(fields['actuator_force'], outputs[0]), *model.actuator_forcerange[actuator]))
    if joint >= 0:
        limits.append((_entry(fields['qfrc_actuator'], model.jnt_dofadr[joint]), *model.jnt_actfrcrange[joint]))
    if tendon is not None:
        target, owners = tendon
        total = cx.binary('fill', weight, 0.)
        for output in owners:
            cx.issue('add', total, total, _entry(fields['actuator_force'], output))
        lower, upper = model.tendon_actfrcrange[target]
        # Device data is float32: the relative tolerance of the proportional scaling is 1e-5, not 1e-10.
        limits.append((total, lower + 1e-5 * abs(lower), upper - 1e-5 * abs(upper)))
    for force, lower, upper in limits:
        for op, bound in [('le', lower), ('ge', upper)]:
            outside = cx.binary(op, force, float(bound))
            zero = cx.binary('fill', weight, 0.)
            cx.issue('copy_if', weight, zero, outside)
            cx.release(outside)
            cx.release(zero)
    if tendon is not None:
        cx.release(total)
    return weight


def _coordinates(model, blocks):
    """M order, followed only by the extra D entries needed by local solves."""
    columns = list(model.M_colind)
    spans = [(row, int(model.M_rowadr[row]), int(model.M_rownnz[row])) for row in range(model.nv)]
    lookup = {int(address): index for index, address in enumerate(model.mapD2M)}
    for block in blocks:
        _, dofs, _, _, _, addresses, rows, cols = block
        for local_row, row in enumerate(dofs):
            start = len(columns)
            for address, col in zip(addresses[rows == local_row], cols[rows == local_row], strict=True):
                if int(address) not in lookup:
                    lookup[int(address)] = len(columns)
                    columns.append(int(dofs[col]))
            if len(columns) != start:
                spans.append((row, start, len(columns) - start))
    return columns, spans, lookup


def _outer(cx, coordinates, deriv, jacobian, weight):
    vector = cx.temp(jacobian.shape[1], 1)
    for index in range(jacobian.shape[1]):
        cx.issue('copy', _entry(vector, index), jacobian.cols(index))
    columns = conv.gather_static(cx, vector, coordinates[0])
    for row, address, count in coordinates[1]:
        jac = _entry(vector, row)
        weighted = (cx.binary('scale', jac, weight) if isinstance(weight, float)
                    else cx.binary('mul', jac, weight))
        target = deriv.rows(address, count)
        term = cx.binary('mul_rows', columns.rows(address, count), weighted)
        cx.issue('add', target, target, term)
        cx.release(term)
        cx.release(weighted)
    cx.release(columns)
    cx.release(vector)


def _derivative(cx, model, actuators, coordinates, muscles=()):
    deriv = cx.temp(len(coordinates[0]), 1)
    cx.issue('fill', deriv, deriv, 0.)
    for record in actuators:
        actuator, outputs = record[:2]
        gain = (float(model.actuator_gainprm[actuator, 2])
                if model.actuator_gaintype[actuator] == GainType.AFFINE else 0.)
        bias = (float(model.actuator_biasprm[actuator, 2])
                if model.actuator_biastype[actuator] == BiasType.AFFINE else 0.)
        if gain or bias:
            weight = _actuator_weight(cx, model, record, bias, gain)
            for output in outputs:
                jac = _entry(cx.fields['actuator_moment'], output)
                _outer(cx, coordinates, deriv, jac, weight)
            cx.release(weight)
    if muscles:
        from neuron_sim.actuation.core.implicit_muscle_velocity.kernel import _effective

        weight = cx.temp(1, 1)
        for record in muscles:
            _effective(cx, model, record, weight)
            jac = _entry(cx.fields['actuator_moment'], record[1])
            _outer(cx, coordinates, deriv, jac, weight)
        cx.release(weight)
    if not model.opt.disableflags & DisableBit.DAMPER:
        for address, damping in zip(diagonal_addresses(model), model.dof_damping, strict=True):
            if damping:
                dest = _entry(deriv, address)
                cx.issue('offset', dest, dest, -float(damping))
        for tendon, damping in enumerate(model.tendon_damping):
            if damping:
                _outer(cx, coordinates, deriv, _entry(cx.fields['ten_J'], tendon), -float(damping))
    return deriv


def _cross_matrix(cx, vector):
    result = cx.temp(1, 9)
    cx.issue('fill', result, result, 0.)
    for axis in range(3):
        first, second = (axis + 1) % 3, (axis + 2) % 3
        cx.issue('copy', result.cols(second * 3 + first), vector.cols(axis))
        cx.issue('neg', result.cols(first * 3 + second), vector.cols(axis))
    return result


def _bias(cx, body, dofs):
    rotation = _entry(cx.fields['xmat'], body)
    composite = _entry(cx.fields['crb'], body)
    inertia = spatial._join(cx, *(composite.cols(col) for col in (0, 3, 4, 3, 1, 5, 4, 5, 2)))
    mass = cx.binary('neg', composite.cols(9))
    offset = cx.binary('sub', _entry(cx.fields['subtree_com'], body), _entry(cx.fields['xpos'], body))
    spin = spatial._join(cx, *(_entry(cx.fields['qvel'], dof) for dof in dofs[3:]))
    omega = spatial.emit_mat_vec(cx, rotation, spin)
    momentum = spatial.emit_mat_vec(cx, inertia, omega)
    cross = spatial.emit_cross(cx, omega, offset)
    spin_matrix, arm_matrix = _cross_matrix(cx, omega), _cross_matrix(cx, offset)
    kernel = spatial.emit_mat_mat(cx, spin_matrix, arm_matrix)
    skew = _cross_matrix(cx, cross)
    cx.issue('add', kernel, skew, kernel)
    linear = spatial.emit_mat_mat(cx, kernel, rotation)
    upper = spatial._scale(cx, mass, linear)
    lever = spatial.emit_mat_mat(cx, arm_matrix, kernel)
    torque = spatial._scale(cx, mass, lever)
    gyro = spatial.emit_mat_mat(cx, spin_matrix, inertia)
    cx.issue('add', torque, torque, gyro)
    skew_momentum = _cross_matrix(cx, momentum)
    cx.issue('sub', torque, torque, skew_momentum)
    local = spatial._matrix_product(cx, rotation, torque, 3, True)
    lower = spatial.emit_mat_mat(cx, local, rotation)
    spatial._release(cx, inertia, mass, offset, spin, omega, momentum, cross,
                     spin_matrix, arm_matrix, kernel, skew, linear, lever, torque, gyro, skew_momentum, local)
    return upper, lower


def emit_lu6(cx, rows):
    """Eliminate an augmented [A | b] in SBUF; return x and a per-environment predicate."""
    ones = cx.binary('fill', rows[0], 1.)
    valid = cx.binary('fill', _entry(ones, 0), 1.)
    inverses = []
    for col, current in enumerate(rows):
        best = cx.binary('abs', _entry(current, col))
        winners = []
        for candidate in rows[col + 1:]:
            magnitude = cx.binary('abs', _entry(candidate, col))
            better = cx.binary('greater', magnitude, best)
            cx.issue('copy_if', best, magnitude, better)
            winners.append((candidate, better))
            cx.release(magnitude)
        available = cx.binary('fill', valid, 1.)
        for candidate, better in reversed(winners):
            take = cx.binary('mul', available, better)
            cx.issue('sub', available, available, take)
            mask = cx.binary('mul_rows', ones, take)
            saved = cx.binary('copy', current)
            cx.issue('copy_if', current, candidate, mask)
            cx.issue('copy_if', candidate, saved, mask)
            spatial._release(cx, take, mask, saved, better)
        ok = cx.binary('ge', best, 1e-15)
        cx.issue('mul', valid, valid, ok)
        safe = cx.select(ok, _entry(current, col), 1.)
        inverse = emit_recip(cx, safe)
        inverses.append(inverse)
        spatial._release(cx, available, best, ok, safe)
        for following in rows[col + 1:]:
            multiplier = cx.binary('mul', _entry(following, col), inverse)
            tail = following.rows(col + 1, 6 - col)
            delta = cx.binary('mul_rows', current.rows(col + 1, 6 - col), multiplier)
            cx.issue('sub', tail, tail, delta)
            spatial._release(cx, multiplier, delta)
    solution = cx.temp(6, 1)
    for row in reversed(range(6)):
        rhs = _entry(rows[row], 6)
        for col in range(row + 1, 6):
            term = cx.binary('mul', _entry(rows[row], col), _entry(solution, col))
            cx.issue('sub', rhs, rhs, term)
            cx.release(term)
        cx.issue('mul', _entry(solution, row), rhs, inverses[row])
    spatial._release(cx, ones, *inverses)
    return solution, valid


def _local(cx, model, block, scaled, lookup, rhs, acceleration):
    body, dofs, addresses, row_ids, col_ids = block[:5]
    rows = [cx.temp(7, 1) for _ in dofs]
    for index, row in enumerate(rows):
        cx.issue('fill', row, row, 0.)
        cx.issue('copy', _entry(row, 6), _entry(rhs, dofs[index]))
    for address, row, col in zip(addresses, row_ids, col_ids, strict=True):
        value = _entry(cx.fields['M'], address)
        cx.issue('copy', _entry(rows[row], col), value)
        if row != col:
            cx.issue('copy', _entry(rows[col], row), value)
    for address, row, col in zip(*block[5:], strict=True):
        dest = _entry(rows[row], col)
        cx.issue('sub', dest, dest, _entry(scaled, lookup[int(address)]))
    upper, lower = _bias(cx, body, dofs)
    for index, row in enumerate(rows):
        block_row = upper if index < 3 else lower
        for col in range(3):
            delta = cx.binary('scale', block_row.cols(3 * (index % 3) + col), float(model.opt.timestep))
            dest = _entry(row, col + 3)
            cx.issue('add', dest, dest, delta)
            cx.release(delta)
    spatial._release(cx, upper, lower)
    solution, valid = emit_lu6(cx, rows)
    for row, dof in enumerate(dofs):
        cx.issue('copy_if', _entry(acceleration, dof), _entry(solution, row), valid)
    spatial._release(cx, *rows, solution, valid)


def emit(cx, model, constants=()):
    if model.opt.integrator != IntegratorType.IMPLICITFAST:
        raise NotImplementedError('integrate_implicit: requires IMPLICITFAST')
    cx.model = model
    _, _, actuators, blocks = implicit_tables(model)
    if not model.nv:
        emit_advance(cx, None, cx.fields.get('act_dot'))
        return
    coordinates = _coordinates(model, blocks)
    scaled = _derivative(cx, model, actuators, coordinates, implicit_muscles(model))
    cx.issue('scale', scaled, scaled, float(model.opt.timestep))
    mass = cx.fields['M']
    matrix = cx.binary('sub', mass, scaled.rows(0, model.nC))
    if not blocks:
        cx.release(scaled)
    for block in blocks:
        for _, start, length in conv._runs(block[2]):
            cx.issue('copy', matrix.rows(start, length), mass.rows(start, length))
    factors, inverse = cx.temp(model.nC, 1), cx.temp(model.nv, 1)
    emit_factor(cx, model, matrix, factors, inverse)
    cx.release(matrix)
    rhs = cx.binary('add', cx.fields['qfrc_smooth'], cx.fields['qfrc_constraint'])
    acceleration = cx.temp(model.nv, 1)
    emit_solve(cx, factors, inverse, rhs, acceleration)
    spatial._release(cx, factors, inverse)
    for block in blocks:
        _local(cx, model, block, scaled, coordinates[2], rhs, acceleration)
    if blocks:
        cx.release(scaled)
    cx.release(rhs)
    emit_advance(cx, acceleration, cx.fields.get('act_dot'))
    cx.release(acceleration)


def _build(model, group):
    cx = EulerContext(group)
    sizes = ((model.nq,), (model.nv,), (model.nv,), (model.na,), (model.na,), (), (model.nC,),
             (model.nv,), (model.nv,), (model.nu,), (model.nout, model.nv), (model.nout,), (model.nv,),
             (model.ntendon, model.nv), (model.nbody, 10), (model.nbody, 3), (model.nbody, 3), (model.nbody, 3, 3))
    muscle_size = model.nout if implicit_muscles(model) else 0
    sizes += ((muscle_size,), (muscle_size,))
    for name, tail in zip(BINDING.reads, sizes, strict=True):
        if all(tail):
            cx.fields[name] = cx.temp(tail[0] if tail else 1, math.prod(tail[1:]))
    inputs = tuple(cx.fields)
    if model.nv:
        cx.fields['qacc_warmstart'] = cx.temp(model.nv, 1)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    emit(cx, model)
    shapes, blocks = tuple(cx.shapes), cx.blocks()
    destinations = tuple(cx.fields[name].slot for name in outputs)
    input_shapes = tuple((128, group, *tail) for tail in sizes if all(tail))
    output_shapes = tuple(shapes[index][:2 if name == 'time' else 3]
                          for index, name in zip(destinations, outputs, strict=True))
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def implicit_kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None,
                        eighth=None, ninth=None, tenth=None, eleventh=None, twelfth=None, thirteenth=None,
                        fourteenth=None, fifteenth=None, sixteenth=None, seventeenth=None, eighteenth=None,
                        nineteenth=None, twentieth=None):
        fields = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh,
                  twelfth, thirteenth, fourteenth, fifteenth, sixteenth, seventeenth, eighteenth,
                  nineteenth, twentieth)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=fields[index].reshape(shapes[index]))
        execute_blocks(slots, blocks)
        results = []
        for index, source in enumerate(destinations):
            result = nl.ndarray(output_shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[source].reshape(output_shapes[index]))
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                       implicit_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
