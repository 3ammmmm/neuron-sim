"""Resident TGS from assembled free velocities. The exit already owns integration.

Refresh derived fields from the committed Data before each invocation. By default
loads are already in the entry velocity (as in tgs_integrated_solve with ``free=None``); with ``free=True``
the entry adds the frame's smooth kick, timestep * qacc_smooth, as a step runs it. load_steps selects substeps that
additionally consume the resident world COM wrench, not included in that velocity: with ``free=True`` the kick
then leaves out the part of xfrc_applied (timestep * M^-1 J^T xfrc_applied, which qacc_smooth holds), so the
wrench enters the frame only at the load substeps and is not counted twice.
"""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.solver.tgs.tgs_contact_joint import kernel as mixed
from neuron_sim.solver.tgs.tgs_integrated_solve import kernel as integrated
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.rigid.integrators.integrate_euler.static import integration_tables
from neuron_sim.rigid.core.solve_m.kernel import emit_solve
from neuron_sim.solver.core.iterative_step_state import _inverse, _records_declared
from neuron_sim.solver.pgs import pgs_step_entry
from neuron_sim.solver.tgs.tgs_integrated_solve.static import BINDING, joint_groups
from neuron_sim.types import ConeType, ConstraintType

OPERATOR = Operator(
    name="tgs_resident_plan",
    summary="Build the resident TGS plan that solves from assembled free velocities and commits integrated Data.",
    reference=(),
    kernel=("build", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)


# Entry outputs from per-environment body records that only the commit reads: mass, world inertia about the
# centre of mass and the centre of mass in the body frame.
_RECORDS = ('record_mass', 'record_inertia', 'record_ipos')


def _leaf(model, name, inputs, emit, auxiliary):
    cx = _conv.Context(1)
    cx.model = model
    for port in inputs:
        spec = auxiliary.get(port) or resident._spec(model, port)
        rows = spec.shape[0] if spec.shape else 1
        cx.fields[port] = cx.temp(rows, prod(spec.shape[1:]), nl.int32 if spec.dtype == np.int32 else nl.float32)
    outputs = emit(cx, SimpleNamespace(**cx.fields))
    for port, tile in outputs.items():
        if port not in resident._fields(model):
            auxiliary[port] = resident.Tensor(tile.shape, np.int32 if cx.dtypes[tile.slot] == nl.int32 else np.float32)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs.values())
    count = len(inputs)
    cx.instructions['DMA'] = count + len(targets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None,
               arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None, arg17=None,
               arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None, arg24=None, arg25=None,
               arg26=None, arg27=None, arg28=None, arg29=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14,
                arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25, arg26, arg27, arg28,
                arg29)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _convex.execute_ops(slots, ops)
        results = []
        for index in targets:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:count])
    return _conv.Kernel(name, tuple(inputs), tuple(outputs), 1, cx.instructions, cx.peak, kernel,
                        shapes[:count], dtypes, tuple(inputs), tuple(outputs))


def _applied_acceleration(cx, model, data):
    """M^-1 J^T xfrc_applied (nv, 1): the part of qacc_smooth that the world COM wrench xfrc_applied gives, the
    map of the acceleration segment (``rigid.core.acceleration``): the wrench at ``xipos`` through the body
    Jacobians, then the factored mass matrix ``qLD``, ``qLDiagInv``."""
    force = cx.temp(model.nv, 1)
    cx.issue('fill', force, force, 0.)
    for body, dof, linear, angular in _math._point_directions(cx, model, data.cdof, data.subtree_com, data.xipos,
                                                              range(model.nbody)):
        for direction, start in ((linear, 0), (angular, 3)):
            term = _math.emit_dot3(cx, direction, data.xfrc_applied.rows(body, 1).cols(start, 3))
            target = force.rows(dof, 1)
            cx.issue('add', target, target, term)
            cx.release(term)
    acceleration = cx.temp(model.nv, 1)
    emit_solve(cx, data.qLD, data.qLDiagInv, force, acceleration)
    cx.release(force)
    return acceleration


def _entry(cx, data, layout, limits, free=False, loads=False):
    model = cx.model
    work = mixed._Work(cx)
    records = {}
    if hasattr(data, 'cinert'):
        # per-environment body records: mass and inertia from cinert, the centre of mass in the body frame
        mass, world, record_mass, record_inertia = pgs_step_entry._record_bodies(cx, model, data.cinert)
        records = dict(record_mass=record_mass, record_inertia=record_inertia,
                       record_ipos=_math.emit_mat_t_vec(cx, data.xmat, work.sub(data.xipos, data.xpos)))
    else:
        moving = model.body_treeid >= 0
        mass = integrated._constant(cx, _inverse(model.body_mass, moving)[:, None])
        inertia = _inverse(model.body_inertia, moving[:, None])
        scaled = work.mul(data.ximat, integrated._constant(cx, inertia[:, [0, 1, 2] * 3]))
        world = _math.emit_mat_mat(cx, scaled, _math.emit_mat_t(cx, data.ximat))
    offset = work.sub(data.xipos, _conv.gather_static(cx, data.subtree_com, model.body_rootid))
    angular = data.cvel.cols(0, 3)
    linear = work.add(data.cvel.cols(3, 3), work.cross(angular, offset))
    if free:
        # the free velocity: the smooth kick of the frame through the body Jacobians at the COM. With load steps
        # the load substeps apply xfrc_applied, so the kick takes qacc_smooth without its xfrc_applied part.
        smooth = data.qacc_smooth
        if loads:
            applied = _applied_acceleration(cx, model, data)
            smooth = work.sub(smooth, applied)
            cx.release(applied)
        kick = integrated._free_kick(cx, model, data.cdof, data.subtree_com, data.xipos, smooth)
        linear, angular = work.add(linear, kick[0]), work.add(angular, kick[1])
        _math._release(cx, *kick)
    result = dict(inv_mass=mass, inv_inertia=world, motion=work.join(linear, angular),
                  displacement=work.op('fill', data.xipos, 0.), **records)
    if len(limits):
        joint = layout.efc_id[limits]
        child = model.jnt_bodyid[joint]
        parent = model.body_parentid[child]
        basis = _conv.gather_static(cx, data.xmat, parent)
        delta = work.sub(_conv.gather_static(cx, data.xipos, child), _conv.gather_static(cx, data.xipos, parent))
        local = _math.emit_mat_t_vec(cx, basis, delta)
        side = integrated._constant(cx, np.array([[1 if row == layout.starts[ConstraintType.LIMIT_JOINT, obj]
                                                  else -1] for row, obj in zip(limits, joint, strict=True)]))
        distance = _conv.gather_static(cx, work.sub(data.efc_margin, data.efc_pos), limits)
        result.update(joint_body=integrated._constant(cx, np.stack((parent, child), axis=1)),
                      local_anchor=work.join(local, work.op('fill', local, 0.)),
                      local_axis=_math.emit_mat_t_vec(cx, basis, _conv.gather_static(cx, data.xaxis, joint)),
                      side=side, target=work.mul(side, distance),
                      joint_valid=_conv.gather_static(cx, data.efc_active, limits))
    addresses = layout.contact_efc_address
    if len(addresses):
        valid = work.temp(len(addresses), 1)
        cx.issue('fill', valid, valid, 0.)
        assigned = np.flatnonzero(addresses >= 0)
        if len(assigned):
            _conv.scatter_static(cx, valid, assigned, _conv.gather_static(cx, data.efc_active, addresses[assigned]))
        bodies, anchors = [], []
        for end in range(2):
            geom = data.contact_geom.cols(end)
            body = work.op('fill', valid, 0.)
            for index, owner in enumerate(model.geom_bodyid):
                mask = work.mul(work.op('ge', geom, index), work.op('lt', geom, index + 1))
                body = work.choose(mask, work.op('fill', valid, float(owner)), body)
            bodies.append(work.choose(valid, body, 0.))
            anchor = work.op('fill', data.contact_pos, 0.)
            for index in range(model.nbody):
                mask = work.mul(work.op('ge', body, index), work.op('lt', body, index + 1))
                arm = work.sub(data.contact_pos, data.xipos.rows(index, 1))
                basis = work.expand(data.xmat.rows(index, 1), (len(addresses), 9))
                anchor = work.choose(mask, _math.emit_mat_t_vec(cx, basis, arm), anchor)
            anchors.append(work.choose(valid, anchor, 0.))
        sliding = work.mul(valid, work.op('ge', data.contact_dim, 2))
        result.update(pair_ids=work.join(*bodies), anchor=work.join(*anchors), valid=valid,
                      gap0=work.choose(valid, work.sub(data.contact_dist, data.contact_includemargin), 0.),
                      friction=work.choose(sliding, data.contact_friction.cols(0), 0.),
                      closed=work.op('fill', valid, 0.))
    for name in ('pair_ids', 'valid', 'joint_body', 'joint_valid', 'side'):
        if name in result:
            integer = cx.temp(*result[name].shape, nl.int32)
            cx.issue('copy', integer, result[name])
            result[name] = integer
    return result


def _substep(cx, fields, duration, iterations, restitution, threshold):
    work = mixed._Work(cx)
    work.zero = work.temp(1, 1)
    cx.issue('fill', work.zero, work.zero, 0.)
    dt = work.op('fill', work.zero, duration)
    inverse = emit_recip(cx, dt)
    result = {}
    velocity = work.op('copy', fields.motion)
    if hasattr(fields, 'xfrc_applied'):
        wrench = fields.xfrc_applied
        kick = work.join(work.mul(fields.inv_mass, wrench.cols(0, 3)),
                         work.rotate(fields.inv_inertia, wrench.cols(3, 3)))
        increment = work.mul(dt, kick)
        velocity = work.add(velocity, increment)
        result['free_motion'] = work.add(fields.free_motion, increment)
    matrix = _math.emit_quat_to_mat(cx, fields.xquat)
    contacts, joints = [], []
    if hasattr(fields, 'valid'):
        count = fields.valid.shape[0]
        result.update(initial_arm=cx.temp(count, 6), closed=cx.temp(count, 1), arms=cx.temp(count, 6),
                      normal_gap=cx.temp(count, 1), contact_load=cx.temp(count, 3))
        for slot in range(count):
            row = SimpleNamespace(**{key: getattr(fields, key).rows(slot, 1) for key in ('anchor', 'gap0', 'friction')},
                                  frame=fields.contact_frame.rows(slot, 1),
                                  restitution=work.op('fill', dt, restitution),
                                  threshold=work.op('fill', dt, threshold))
            contact = mixed._Contact(work, fields, fields.pair_ids.rows(slot, 1), fields.valid.rows(slot, 1), velocity)
            initial = fields.initial_arm.rows(slot, 1) if hasattr(fields, 'initial_arm') else None
            initial, closed = contact.prepare(row, fields.displacement, matrix, dt, inverse, initial,
                                              fields.closed.rows(slot, 1))
            for key, tile in (('initial_arm', initial), ('closed', closed), ('arms', contact.arms),
                              ('normal_gap', contact.gap)):
                cx.issue('copy', result[key].rows(slot, 1), tile)
            contacts.append(contact)
    if hasattr(fields, 'joint_valid'):
        count = fields.joint_valid.shape[0]
        result.update(joint_points=cx.temp(count, 6), joint_load=cx.temp(count, 1))
        for slot in range(count):
            row = SimpleNamespace(**{key: getattr(fields, key).rows(slot, 1)
                                     for key in ('local_anchor', 'local_axis', 'target', 'side')},
                                  beta=work.op('fill', dt, 1.), max_impulse=work.op('fill', dt, float('inf')))
            joint = mixed._Joint(work, fields, fields.joint_body.rows(slot, 1),
                                 fields.joint_valid.rows(slot, 1), velocity)
            joint.prepare(row, fields.xipos, matrix, inverse)
            cx.issue('copy', result['joint_points'].rows(slot, 1), joint.anchor)
            joints.append(joint)
    for _ in range(iterations):
        for constraint in (*joints, *contacts):
            constraint.sweep()
    for slot, contact in enumerate(contacts):
        cx.issue('copy', result['contact_load'].rows(slot, 1), work.join(contact.load, contact.shear))
    for slot, joint in enumerate(joints):
        cx.issue('copy', result['joint_load'].rows(slot, 1), joint.impulse)
    # the impulses summed over the substeps so far, for the row forces the commit writes
    for load, total in (('contact_load', 'contact_total'), ('joint_load', 'joint_total')):
        if load in result:
            result[total] = (work.add(getattr(fields, total), result[load]) if hasattr(fields, total)
                             else work.op('copy', result[load]))
    displacement = work.add(fields.displacement, work.mul(dt, velocity.cols(0, 3)))
    axis, speed = emit_normalize3(cx, velocity.cols(3, 3))
    turn = _math.emit_axis_angle_to_quat(cx, axis, work.mul(speed, dt))
    rotated = _math.emit_quat_mul(cx, turn, fields.xquat)
    quat = work.choose(work.positive(speed), _math._normalize_quat(cx, rotated), fields.xquat)
    result.update(motion=velocity, displacement=displacement,
                  xipos=work.add(fields.origin_com, displacement), xquat=quat)
    return result


def _exit(cx, fields, rounds, nefc):
    model = cx.model
    step = float(np.float32(model.opt.timestep))
    spin, linear = fields.motion.cols(3, 3), fields.motion.cols(0, 3)
    fields.xpos = fields.origin_com
    fields.linear, fields.angular = fields.free_motion.cols(0, 3), fields.free_motion.cols(3, 3)
    qpos, qvel = integrated._generalized(cx, fields.xipos, fields.xquat, spin, linear,
                                         getattr(fields, 'record_ipos', None))
    duration = cx.binary('fill', fields.time, step)
    inverse = emit_recip(cx, duration, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    qacc = cx.binary('mul_rows', cx.binary('sub', qvel, fields.qvel), inverse)
    force = cx.binary('mul_rows', integrated._impulse(cx, fields, spin, linear), inverse)
    outputs = dict(qpos=qpos, qvel=qvel, time=cx.binary('offset', fields.time, step), qacc=qacc,
                   qacc_warmstart=cx.binary('copy', qacc), qfrc_constraint=force, solver_niter=cx.temp(1, 1, nl.int32))
    cx.issue('fill', outputs['solver_niter'], fields.time, rounds)
    if nefc:
        outputs['efc_force'] = integrated._row_forces(
            cx, model, nefc, inverse, getattr(fields, 'contact_total', None), getattr(fields, 'valid', None),
            getattr(fields, 'contact_friction', None), getattr(fields, 'joint_total', None))
    if model.na:
        outputs['act'] = cx.fields['act'] = cx.binary('copy', fields.act)
        integrate_euler._advance_activation(cx, fields.act_dot, integration_tables(model)[1], step)
    return outputs


def build(model, G=1, *, substeps=1, iterations=1, load_steps=(), restitution=0., threshold=0., free=False):
    """Return a resident Plan. load_steps contains distinct zero-based kick indices. ``free=True`` reads
    ``qacc_smooth`` and starts from the free velocity (see tgs_integrated_solve.kernel.build); with load_steps
    as well it also reads ``xfrc_applied``, ``qLD`` and ``qLDiagInv`` and leaves the xfrc_applied part out of
    the kick, since the load substeps apply that wrench (module notes)."""
    if G != 1 or any(type(count) is not int or count < 1 for count in (substeps, iterations)):
        raise ValueError('resident TGS requires G=1 and positive integer counts')
    if type(free) is not bool:
        raise ValueError('expected free True or False')
    load_steps = tuple(load_steps)
    if len(set(load_steps)) != len(load_steps) or any(type(index) is not int or not 0 <= index < substeps
                                                      for index in load_steps):
        raise ValueError('invalid load steps')
    model = model.cast(np.dtype(np.float32))
    duration = float(np.float32(model.opt.timestep) / np.float32(substeps))
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a positive finite substep')
    joint_groups(model)
    layout = make_constraint_layout(model)
    limits = np.flatnonzero(layout.efc_type == ConstraintType.LIMIT_JOINT)
    if not model.nv or any(kind < ConstraintType.CONTACT_FRICTIONLESS and kind != ConstraintType.LIMIT_JOINT
                           for kind in layout.efc_type):
        raise NotImplementedError('resident TGS requires moving bodies with only contacts and slide limits')
    inputs, values, auxiliary, workspace, stages = {}, {}, {}, {}, []
    state = {'origin_com': 'xipos'}
    auxiliary['origin_com'] = resident._spec(model, 'xipos')

    def append(name, kernel, index=None):
        reads = {port: state.get(port, port) for port in kernel.input_names}
        writes = {port: f'{name}_{port}' for port in kernel.output_names}
        for source in reads.values():
            if source not in values:
                inputs[source] = source
        for port, target in writes.items():
            values[target] = auxiliary.get(port, port)
            if index is not None and port != 'free_motion':
                workspace[target] = f'{port}_{index % 2}'
        extra = {port: auxiliary[port] for port in (reads.keys() | writes.keys()) & auxiliary.keys()}
        stages.append(resident.Stage(name, kernel, reads, writes, auxiliary=extra))
        state.update(writes)
        return writes

    records = _records_declared(model)
    entry = ['cvel', 'xipos', 'subtree_com', 'ximat']
    if len(limits) or len(layout.contact_efc_address) or records:
        entry.append('xmat')
    if len(limits) or len(layout.contact_efc_address):
        entry.append('efc_active')
    if len(limits):
        entry.extend(('xaxis', 'efc_margin', 'efc_pos'))
    if len(layout.contact_efc_address):
        entry.extend(('contact_geom', 'contact_pos', 'contact_dist', 'contact_includemargin',
                      'contact_dim', 'contact_friction'))
    if records:
        entry.extend(('cinert', 'xpos'))
    loads = free and bool(load_steps)
    if free:
        entry.extend(('cdof', 'qacc_smooth'))
    if loads:
        entry.extend(('xfrc_applied', 'qLD', 'qLDiagInv'))
    append('entry', _leaf(model, 'tgs_entry', entry,
                          lambda cx, data: _entry(cx, data, layout, limits, free, loads), auxiliary))
    state['free_motion'] = state['motion']
    auxiliary['free_motion'] = auxiliary['motion']
    ports = [port for port in stages[0].outputs if port not in _RECORDS]
    ports.extend(('origin_com', 'xquat'))
    if len(limits):
        ports.append('xipos')
    if len(layout.contact_efc_address):
        ports.append('contact_frame')
    kernels = {}
    for index in range(substeps):
        reads = [*ports]
        if index and len(layout.contact_efc_address):
            reads.extend(('initial_arm', 'contact_total'))
        if index and len(limits):
            reads.append('joint_total')
        if index in load_steps:
            reads.extend(('xfrc_applied', 'free_motion'))
        elif not len(limits) and not len(layout.contact_efc_address):
            reads.remove('inv_mass')
            reads.remove('inv_inertia')
        if tuple(reads) not in kernels:
            kernels[tuple(reads)] = _leaf(model, 'tgs_substep', reads, lambda cx, data: _substep(
                cx, data, duration, iterations, float(restitution), float(threshold)), auxiliary)
        append(f'step_{index}', kernels[tuple(reads)], index)
    exit_ports = ['origin_com', 'free_motion', 'xipos', 'xquat', 'motion', 'qvel', 'cdof',
                  'subtree_com', 'ximat', 'time']
    if model.na:
        exit_ports.extend(('act', 'act_dot'))
    if layout.nefc_max and len(layout.contact_efc_address):
        exit_ports.extend(('contact_total', 'valid'))
        if model.opt.cone == ConeType.PYRAMIDAL:
            exit_ports.append('contact_friction')
    if layout.nefc_max and len(limits):
        exit_ports.append('joint_total')
    if records:
        exit_ports.extend(_RECORDS)
    commits = append('commit', _leaf(model, BINDING.segment, exit_ports, lambda cx, data: _exit(
        cx, data, substeps * iterations, layout.nefc_max), auxiliary))
    return resident.Plan(inputs, values, tuple(stages), commits, workspace)


def bind(model, data, **options):
    return resident.bind(model, data, build(model, **options))
