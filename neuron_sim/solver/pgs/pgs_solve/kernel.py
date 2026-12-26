"""Resident fixed-round PGS scans and generalized impulse commit."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history
from neuron_sim.solver.pgs.pgs_rigid_step import kernel as pgs_rigid_step
from neuron_sim.solver.pgs import pgs_step_entry
from neuron_sim.rigid.core.solve_m import kernel as solve_m
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.solver.core.iterative_step_state import _records_declared
from neuron_sim.solver.pgs.pgs_solve.static import BINDING, HISTORY, STATE
from neuron_sim.types import ConstraintType, DisableBit, JointType


def _solve(cx, rhs):
    solve_m.emit_solve(cx, cx.fields['qLD'], cx.fields['qLDiagInv'], rhs, rhs)


def _inverse(cx):
    nv = cx.model.nv
    inverse = cx.temp(nv, nv)
    basis = cx.temp(nv, 1)
    for col in range(nv):
        cx.issue('fill', basis, basis, 0.)
        unit = basis.rows(col, 1)
        cx.issue('fill', unit, unit, 1.)
        _solve(cx, basis)
        cx.issue('copy', inverse.cols(col), basis)
    cx.release(basis)
    return inverse


def _mixed(cx, constraints, rows, dt, delta, impulse, warm):
    """Run the mixed-row scan; return its five history tiles and the row impulses (rows, 1), or None."""
    fields, model = cx.fields, cx.model
    if not model.nv:
        history = [cx.temp(rows, 1, nl.int32 if name != 'pgs_impulse' else nl.float32) for name in HISTORY[:5]]
        for tile in history:
            cx.issue('fill', tile, tile, 0)
        return history, None
    jac, aref, loss, kind, owner, active = (fields[name].rows(0, rows) for name in
        ('efc_J', 'efc_aref', 'efc_frictionloss', 'efc_type', 'efc_id', 'efc_active'))
    direction = cx.temp(rows, 1, nl.int32)
    for row in range(rows):
        family, obj = constraints.efc_type[row], constraints.efc_id[row]
        component = int(row - constraints.starts[family, obj])
        if family in (ConstraintType.LIMIT_JOINT, ConstraintType.LIMIT_TENDON):
            ball = family == ConstraintType.LIMIT_JOINT and model.jnt_type[obj] == JointType.BALL
            component = -1 if component or ball else 1
        dest = direction.rows(row, 1)
        cx.issue('fill', dest, dest, component)
    free = cx.binary('copy', fields['qvel'])
    for axis in range(model.nv):
        cx.issue('add', free.cols(axis), free.cols(axis), delta.rows(axis, 1))
    speed = cx.temp(rows, 1)
    pgs_mixed_history._dot(cx, jac, fields['qvel'], speed)
    target = cx.binary('mul_rows', aref, dt)
    cx.issue('add', target, target, speed)
    cx.release(speed)
    inverse = _inverse(cx)
    inputs = [free, inverse, jac, target, kind, owner, direction, active, loss, dt]
    if warm:
        inputs.extend(fields[name] for name in HISTORY[:5])
        previous = fields['pgs_timestep']
        zero = cx.binary('fill', previous, 0.)
        positive = cx.binary('greater', previous, zero)
        inputs.append(cx.select(positive, previous, dt))
        cx.release(zero)
        cx.release(positive)
    result = pgs_mixed_history.emit(cx, inputs, model.opt.iterations)
    for tile in (free, inverse, target, direction, *result[:5], result[6]):
        if tile is not None:
            cx.release(tile)
    if warm:
        cx.release(inputs[-1])
    clean = cx.temp(1, model.nv)
    for row in range(rows):
        weight = result[5].rows(row, 1)
        cx.issue('fill', clean, clean, 0.)
        for axis in range(model.nv):
            cx.issue('copy_if', clean.cols(axis), jac.rows(row, 1).cols(axis), result[10].rows(row, 1))
        pgs_rigid_step._add_scaled(cx, impulse, clean, weight)
    cx.release(clean)
    return result[7:12], result[5]


def _project(cx, contacts, result, impulse):
    bodies, arm, frame = contacts[:3]
    point = _math.emit_mat_t_vec(cx, frame, result[1].cols(0, 3))
    torque = _math.emit_mat_t_vec(cx, frame, result[1].cols(3, 3))
    model, fields = cx.model, cx.fields
    force = cx.temp(model.nbody, 3)
    moment = cx.temp(model.nbody, 3)
    for side, op in enumerate(('sub', 'add')):
        lever = _math.emit_cross(cx, arm.cols(3 * side, 3), point)
        cx.issue('add', lever, lever, torque)
        for dest, src in ((force, point), (moment, lever)):
            cx.issue('fill', dest, dest, 0.)
            for body in range(1, model.nbody):
                mask = pgs_step_entry._match(cx, bodies.cols(side), body)
                for slot in range(bodies.shape[0]):
                    pgs_rigid_step._add_scaled(cx, dest.rows(body, 1), src.rows(slot, 1), mask.rows(slot, 1))
                cx.release(mask)
        generalized = _math.emit_apply_ft(cx, model, fields['cdof'], fields['subtree_com'], force, moment,
                                          fields['xipos'], range(model.nbody))
        for axis in range(model.nv):
            cx.issue(op, impulse.cols(axis), impulse.cols(axis), generalized.rows(axis, 1))
        cx.release(generalized)
        cx.release(lever)


def _rigid(cx, constraints, count, delta, impulse, warm):
    model, fields = cx.model, cx.fields
    velocity, mass, inertia = pgs_step_entry._bodies(cx, model, fields, count)
    if model.nv:
        directions = _math._point_directions(cx, model, fields['cdof'], fields['subtree_com'],
                                             fields['xipos'], range(model.nbody))
        change = cx.binary('fill', velocity, 0.)
        for body, dof, linear, angular in directions:
            for offset, axis in ((0, angular), (3, linear)):
                pgs_rigid_step._add_scaled(cx, change.cols(6 * body + offset, 3), axis, delta.rows(dof, 1))
        cx.issue('add', velocity, velocity, change)
        cx.release(change)
    contacts = pgs_step_entry._contacts(cx, model, constraints, fields)
    previous = (None,) * 4
    if warm:
        ids = cx.temp(count, 2, nl.int32)
        cx.issue('fill', ids, ids, 0)
        cx.issue('copy', ids.cols(0), fields['pgs_contact_id'])
        previous = (ids, *(fields[name] for name in HISTORY[7:]))
    result = pgs_rigid_step.emit(cx, velocity, mass, inertia, *contacts, *previous, model.opt.iterations)
    if model.nv:
        _project(cx, contacts, result, impulse)
    saved = cx.temp(count, 1, nl.int32)
    cx.issue('copy', saved, result[3].cols(0))
    # the impulse of each contact in its own frame (normal, two tangents, spin, two rolling) and the live slots
    return (saved, *result[4:7]), result[1], contacts[4]


def _row_forces(cx, model, constraints, rows, mixed, valid, contact, inverse_dt):
    """efc_force (nefc, 1) of the step, as ``pgs_solve.reference.run`` fills it: impulse / dt.

    The mixed rows take the scan's row impulses where the history keeps them valid; the contact rows take the
    rigid contact step's impulses in the row encoding of the model's cone (``pgs_step_entry._contact_rows``).
    Every other row is zero.
    """
    efc = cx.temp(constraints.nefc_max, 1)
    cx.issue('fill', efc, efc, 0.)
    if rows and mixed is not None:
        force = cx.binary('mul_rows', mixed, inverse_dt)
        cx.issue('copy_if', efc.rows(0, rows), force, valid)
        cx.release(force)
    if contact:
        impulse, live = contact
        pgs_step_entry._contact_rows(cx, model, efc, impulse, live, cx.fields['contact_friction'], inverse_dt)
    return efc


def emit(cx, model, constraints):
    cx.model = model
    rows = constraints.ne + constraints.nf + constraints.nl
    count = len(constraints.contact_efc_address)
    warm = not model.opt.disableflags & DisableBit.WARMSTART
    dt = cx.temp(1, 1)
    cx.issue('fill', dt, dt, float(model.opt.timestep))
    outputs = {'pgs_timestep': dt}
    if not rows and not count:
        if model.nv:
            smooth = cx.fields['qacc_smooth']
            outputs.update(qacc=smooth, qfrc_constraint=cx.binary('fill', smooth, 0.))
        return outputs
    delta = impulse = None
    if model.nv:
        delta = cx.binary('mul_rows', cx.fields['qacc_smooth'], dt)
        impulse = cx.temp(1, model.nv)
        cx.issue('fill', impulse, impulse, 0.)
    mixed = contact = None
    if rows:
        history, mixed = _mixed(cx, constraints, rows, dt, delta, impulse, warm)
        outputs.update(zip(HISTORY[:5], history, strict=True))
    if count:
        history, *contact = _rigid(cx, constraints, count, delta, impulse, warm)
        outputs.update(zip(HISTORY[6:], history, strict=True))
    inverse_dt = emit_recip(cx, dt, seed=_vector_recip, steps=0)
    if constraints.nefc_max:
        outputs['efc_force'] = _row_forces(cx, model, constraints, rows, mixed, outputs.get('pgs_valid'), contact,
                                           inverse_dt)
    if model.nv:
        force = cx.temp(model.nv, 1)
        for axis in range(model.nv):
            cx.issue('mul', force.rows(axis, 1), impulse.cols(axis), inverse_dt)
        acceleration = cx.binary('copy', force)
        _solve(cx, acceleration)
        cx.issue('add', acceleration, acceleration, cx.fields['qacc_smooth'])
        outputs.update(qacc=acceleration, qfrc_constraint=force)
    return outputs


def _build(model, group):
    model = model.cast(np.float32)
    if not np.isfinite(model.opt.timestep) or model.opt.timestep <= 0:
        raise ValueError('expected positive finite PGS timestep')
    constraints = make_constraint_layout(model)
    rows = constraints.ne + constraints.nf + constraints.nl
    contacts = len(constraints.contact_efc_address)
    cx = _conv.Context(group)
    specs = layout.table(model)
    specs.update((field.name, field) for field in STATE)
    records = _records_declared(model)
    for name in BINDING.reads:
        if not rows and not contacts and name != 'qacc_smooth':
            continue
        if name == 'cinert' and not (records and contacts):
            continue
        if name in HISTORY and model.opt.disableflags & DisableBit.WARMSTART:
            continue
        if not rows and name in ('qvel', 'pgs_timestep', 'efc_J', 'efc_type', 'efc_id', 'efc_aref', 'efc_frictionloss'):
            continue
        if not contacts and name in ('cdof', 'cvel', 'ximat', 'subtree_com', 'xipos'):
            continue
        spec = specs[name]
        shape = layout.field_shapes(spec, model)[0] or (1,)
        if not prod(shape):
            continue
        tail = (1, model.nv) if name == 'qvel' else (shape[0], prod(shape[1:]))
        cx.fields[name] = cx.temp(*tail, nl.float32 if spec.kind == 'real' else nl.int32)
    names = tuple(cx.fields)
    outputs = emit(cx, model, constraints)
    writes = tuple(name for name in BINDING.writes if name in outputs)
    indices = tuple(outputs[name].slot for name in writes)
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    ops = tuple(('scale_row' if op == 'scale_vector' else op, *args) for op, *args in cx.ops)
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(names)])
    cx.instructions['DMA'] = len(names) + len(writes)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
               arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None,
               arg24=None, arg25=None, arg26=None, arg27=None, arg28=None, arg29=None, arg30=None, arg31=None):
        ports = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                 arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25, arg26,
                 arg27, arg28, arg29, arg30, arg31)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(types)):
            nisa.dma_copy(dst=slots[index], src=ports[index])
        pgs_rigid_step.execute_ops(slots, ops)
        results = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(names)], types, names, writes)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))
