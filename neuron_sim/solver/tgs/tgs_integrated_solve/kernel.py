"""Fused joint/contact substeps and a single generalized Data commit."""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.solver.tgs import tgs_step_entry
from neuron_sim.solver.tgs.tgs_contact_joint import kernel as mixed
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.rigid.integrators.integrate_euler.static import integration_tables
from neuron_sim.solver.core.iterative_step_state import IterativeStepState, _records_declared
from neuron_sim.solver.pgs import pgs_step_entry
from neuron_sim.solver.tgs.tgs_integrated_solve.static import BINDING, joint_groups
from neuron_sim.types import ConeType, ConstraintType


@dataclass
class IntegratedKernel(_conv.Kernel):
    model: object = None
    substeps: int = 1
    iterations: int = 1

    def prepare(self, data, *, restitution=0, threshold=0):
        if data.dtype != np.float32:
            raise TypeError('TGS requires float32 Data')
        state = IterativeStepState(self.model, data)
        frame = mixed.pack(**state.temporal(self.substeps, self.iterations, joints=True,
                                           restitution=restitution, threshold=threshold))
        found = state.records()
        records = {} if found is None else dict(
            record_mass=found[0][..., None], record_inertia=found[1].reshape(data.nenv, -1, 9), record_ipos=found[2])
        for name in self.input_names[len(mixed.BINDING.reads):]:
            if name in _RECORDS:
                if name not in records:
                    raise ValueError('the TGS kernel was built for per-environment body records, which the model '
                                     'no longer declares')
                setattr(frame, name, np.ascontiguousarray(records[name], np.float32))
                continue
            value = getattr(data, name)
            if value.ndim > 1 and not value.shape[1]:
                value = np.zeros((data.nenv, 6 if name == 'cdof' else 1), np.float32)
            setattr(frame, name, value)
        return frame

    def run(self, data, launch, **options):
        frame = self.prepare(data, **options)
        batches = [launch(self, *args) for args in self.batches(frame)]
        result = {name: getattr(data, name).copy() for name in self.writes if not getattr(data, name).size}
        if batches:
            for name, values in zip(self.output_names, zip(*batches, strict=True), strict=True):
                tail = getattr(data, name).shape[1:]
                result[name] = np.concatenate(values).reshape(-1, *tail)[:data.nenv]
        return data.replace(**result)

    def simulate(self, data, **options):
        return self.run(data, _conv.Kernel.simulate_batch, **options)


# Kernel inputs that the host prepares from the per-environment body records (IterativeStepState.records):
# mass, inertia about the centre of mass in world axes (row by row) and centre of mass in the body frame.
_RECORDS = {'record_mass': 1, 'record_inertia': 9, 'record_ipos': 3}


def _constant(cx, values):
    tile = cx.temp(*values.shape)
    for row, components in enumerate(values):
        for col, value in enumerate(components):
            target = tile.rows(row, 1).cols(col)
            cx.issue('fill', target, target, float(value))
    return tile


def _scatter(cx, dst, addresses, values):
    for col in range(values.shape[1]):
        _conv.scatter_static(cx, dst, addresses + col, values.cols(col))


def _generalized(cx, position, quat, spin, linear, ipos=None):
    """qpos and qvel from the exit body motion; ``ipos`` (nbody, 3) is the record centre of mass in the body
    frame, or None for the model's ``body_ipos``."""
    model = cx.model
    arm = _math.emit_rotate(cx, _constant(cx, model.body_ipos) if ipos is None else ipos, quat)
    origin = cx.binary('sub', position, arm)
    velocity = cx.binary('sub', linear, _math.emit_cross(cx, spin, arm))
    qpos, qvel = cx.temp(model.nq, 1), cx.temp(model.nv, 1)
    free, slide = joint_groups(model)
    _, body, address, dof = free
    if len(body):
        basis = _conv.gather_static(cx, quat, body)
        angular = _math.emit_rotate(cx, _conv.gather_static(cx, spin, body), _math.emit_quat_inv(cx, basis))
        _scatter(cx, qpos, address, _conv.gather_static(cx, origin, body))
        _scatter(cx, qpos, address + 3, basis)
        _scatter(cx, qvel, dof, _conv.gather_static(cx, velocity, body))
        _scatter(cx, qvel, dof + 3, angular)
    joint, child, address, dof = slide
    if len(child):
        parent = model.body_parentid[child]
        basis = _conv.gather_static(cx, quat, parent)
        local = _math.emit_rotate(cx, _constant(cx, model.jnt_axis[joint]), _constant(cx, model.body_quat[child]))
        axis = _math.emit_rotate(cx, local, basis)

        def relative(tile):
            return cx.binary('sub', _conv.gather_static(cx, tile, child), _conv.gather_static(cx, tile, parent))

        offset = relative(origin)
        travel = cx.binary('sub', offset, _math.emit_rotate(cx, _constant(cx, model.body_pos[child]), basis))
        transport = _math.emit_cross(cx, _conv.gather_static(cx, spin, parent), offset)
        rate = cx.binary('sub', relative(velocity), transport)
        coordinate = cx.binary('add', _constant(cx, model.qpos0[address, None]), _math.emit_dot3(cx, axis, travel))
        _conv.scatter_static(cx, qpos, address, coordinate)
        _conv.scatter_static(cx, qvel, dof, _math.emit_dot3(cx, axis, rate))
    return qpos, qvel


def _free_twist(cx, model, cdof, qacc_smooth, xipos, subtree_com):
    """COM twists ``(linear, angular)``, each (nbody, 3), of the free velocity ``timestep * qacc_smooth``.

    This is the smooth kick of ``reference.solve(free=...)``: the generalized increment through the body
    Jacobians at the centres of mass. The increment of a body's ``cvel`` is the sum of ``cdof * free`` over
    the dofs that move it (``body_dof_mask``); its linear part is then moved from the subtree centre of
    mass of the body's root to ``xipos``, as ``IterativeStepState`` moves ``cvel``.
    """
    free = cx.binary('scale', qacc_smooth, float(np.float32(model.opt.timestep)))
    scaled = _math._scale(cx, free, cdof)
    twist = cx.temp(model.nbody, 6)
    cx.issue('fill', twist, twist, 0.)
    mask = body_dof_mask(model)
    for body in range(model.nbody):
        target = twist.rows(body, 1)
        for dof in np.flatnonzero(mask[body]):
            cx.issue('add', target, target, scaled.rows(int(dof), 1))
    root = _conv.gather_static(cx, subtree_com, model.body_rootid)
    offset = cx.binary('sub', xipos, root)
    angular = cx.binary('copy', twist.cols(0, 3))
    turn = _math.emit_cross(cx, angular, offset)
    linear = cx.binary('add', twist.cols(3, 3), turn)
    _math._release(cx, free, scaled, twist, root, offset, turn)
    return linear, angular


def _impulse(cx, fields, spin, linear):
    """Generalized impulse of the frame; with ``record_mass`` and ``record_inertia`` fields (per-environment body
    records) the bodies take those, otherwise the model's mass and inertia."""
    model = cx.model
    bodies = np.flatnonzero(model.body_treeid >= 0)
    delta = _conv.gather_static(cx, cx.binary('sub', linear, fields.linear), bodies)
    angular = _conv.gather_static(cx, cx.binary('sub', spin, fields.angular), bodies)
    if hasattr(fields, 'record_mass'):
        force = _math._scale(cx, _conv.gather_static(cx, fields.record_mass, bodies), delta)
        torque = _math.emit_mat_vec(cx, _conv.gather_static(cx, fields.record_inertia, bodies), angular)
        return _math.emit_apply_ft(cx, model, fields.cdof, fields.subtree_com, force, torque,
                                   _conv.gather_static(cx, fields.xpos, bodies), bodies)
    basis = _conv.gather_static(cx, fields.ximat, bodies)
    force = _math._scale(cx, _constant(cx, model.body_mass[bodies, None]), delta)
    local = _math.emit_mat_t_vec(cx, basis, angular)
    torque = _math.emit_mat_vec(cx, basis, cx.binary('mul', local, _constant(cx, model.body_inertia[bodies])))
    return _math.emit_apply_ft(cx, model, fields.cdof, fields.subtree_com, force, torque,
                               _conv.gather_static(cx, fields.xpos, bodies), bodies)


def _limits(model):
    return int(np.count_nonzero(make_constraint_layout(model).efc_type == ConstraintType.LIMIT_JOINT))


def _total(cx, tile, substeps):
    """Sum a per-substep trace tile (rows, substeps * width) over its substeps: (rows, width)."""
    width = tile.shape[1] // substeps
    total = cx.binary('copy', tile.cols(0, width))
    for step in range(1, substeps):
        cx.issue('add', total, total, tile.cols(step * width, width))
    return total


def _row_forces(cx, model, nefc, inverse_dt, contact=None, valid=None, friction=None, joint=None):
    """efc_force (nefc, 1) of a TGS frame, as ``tgs_integrated_solve.reference.solve`` fills it.

    contact (ncontact, 3) holds the contact impulses summed over the substeps (normal and two sliding),
    valid (ncontact, 1) the live slots and friction the raw ``contact_friction`` (needed by a pyramidal cone);
    joint (nlimit, 1) holds the slide-limit impulses summed over the substeps. Both are divided by the step
    (``inverse_dt``) and written in the row encoding of the assembled rows; spin, rolling and every other row
    stay zero.
    """
    efc = cx.temp(nefc, 1)
    cx.issue('fill', efc, efc, 0.)
    if contact is not None:
        pgs_step_entry._contact_rows(cx, model, efc, contact, valid, friction, inverse_dt)
    if joint is not None:
        pgs_step_entry._limit_rows(cx, model, efc, joint, inverse_dt)
    return efc


def emit(cx, fields, substeps, iterations, nefc):
    model = cx.model
    step = float(np.float32(model.opt.timestep))
    duration = float(np.float32(step) / np.float32(substeps))
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a positive finite substep')
    if hasattr(fields, 'qacc_smooth'):
        # the sweeps start from the free velocity: the entry twists plus the smooth kick of the frame
        for name, kick in zip(('linear', 'angular'), _free_twist(cx, model, fields.cdof, fields.qacc_smooth,
                                                                   fields.xpos, fields.subtree_com), strict=True):
            cx.issue('add', getattr(fields, name), getattr(fields, name), kick)
            cx.release(kick)
    start, end, position, quat, motion, *trace = tgs_step_entry.emit(cx, fields, duration, substeps, iterations, True)
    trace = mixed.ContactJointTrace(*trace)
    inverse = emit_recip(cx, fields.timestep, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)
    outputs = {'time': cx.binary('offset', fields.time, step), 'solver_niter': cx.temp(1, 1, nl.int32)}
    cx.issue('fill', outputs['solver_niter'], fields.time, substeps * iterations)
    if nefc:
        contacts = len(make_constraint_layout(model).contact_efc_address)
        contact = _total(cx, trace.contact_impulse, substeps) if contacts else None
        joint = _total(cx, trace.joint_impulse, substeps) if fields.joint_valid.shape[0] and _limits(model) else None
        outputs['efc_force'] = _row_forces(cx, model, nefc, inverse, contact, fields.valid if contacts else None,
                                          getattr(fields, 'contact_friction', None), joint)
        _math._release(cx, *(tile for tile in (contact, joint) if tile is not None))
    _math._release(cx, start, end, *trace)
    if model.na:
        outputs['act'] = cx.fields['act'] = cx.binary('copy', fields.act)
        integrate_euler._advance_activation(cx, fields.act_dot, integration_tables(model)[1], step)
    if model.nv:
        spin, linear = motion.cols(0, 3), motion.cols(3, 3)
        outputs['qpos'], outputs['qvel'] = _generalized(cx, position, quat, spin, linear,
                                                        getattr(fields, 'record_ipos', None))
        change = cx.binary('sub', outputs['qvel'], fields.qvel)
        outputs['qacc'] = cx.binary('mul_rows', change, inverse)
        outputs['qacc_warmstart'] = cx.binary('copy', outputs['qacc'])
        outputs['qfrc_constraint'] = cx.binary('mul_rows', _impulse(cx, fields, spin, linear), inverse)
    return outputs


def build(m, G=1, *, substeps=1, iterations=1, free_velocity=False):
    """Build the frame for G environments per partition.

    By default the entry velocities already hold the free velocity (the boundary of ``reference.solve``
    with ``free=None``). ``free_velocity=True`` is the form of a simulation step, which reaches this
    segment right after the smooth acceleration: the kernel also reads ``qacc_smooth`` and starts the
    sweeps from the entry twists plus the kick ``timestep * qacc_smooth`` through the COM Jacobians, as
    ``reference.solve(free=timestep * qacc_smooth)`` does.
    """
    if any(type(count) is not int or count < 1 for count in (substeps, iterations)):
        raise ValueError('expected positive integer substeps and iterations')
    if type(free_velocity) is not bool:
        raise TypeError('free_velocity takes a boolean')
    model = m.cast(np.dtype(np.float32))
    if not free_velocity:
        return model.cache((__name__, G, substeps, iterations), lambda: _build(model, G, substeps, iterations))
    return model.cache((__name__, G, substeps, iterations, 'free'),
                       lambda: _build(model, G, substeps, iterations, free_velocity=True))


def _build(model, groups, substeps, iterations, free_velocity=False):
    joint_groups(model)
    layout = make_constraint_layout(model)
    limits = layout.efc_type == ConstraintType.LIMIT_JOINT
    if any(kind < ConstraintType.CONTACT_FRICTIONLESS and kind != ConstraintType.LIMIT_JOINT
           for kind in layout.efc_type):
        raise NotImplementedError('TGS supports only contacts and slide limits')
    cx = _conv.Context(groups)
    cx.model = model
    inputs = {}
    contacts = len(layout.contact_efc_address)
    tables = [(model.nbody, mixed._BODY), (contacts, mixed._CONTACT),
              (int(limits.sum()), mixed._JOINT), (1, {'timestep': 1, 'time': 1}),
              (model.nv, {'qvel': 1, 'cdof': 6}), (model.nbody, {'subtree_com': 3, 'ximat': 9}),
              (model.na, {'act': 1, 'act_dot': 1})]
    if free_velocity and model.nv:
        tables.append((model.nv, {'qacc_smooth': 1}))
    if contacts and layout.nefc_max and model.opt.cone == ConeType.PYRAMIDAL:
        tables.append((contacts, {'contact_friction': 5}))
    if _records_declared(model):
        tables.append((model.nbody, _RECORDS))
    for rows, widths in tables:
        for name, width in widths.items():
            inputs[name] = cx.temp(max(rows, 1), width, nl.int32 if name in mixed._INTEGER else nl.float32)
    outputs = emit(cx, SimpleNamespace(**inputs), substeps, iterations, layout.nefc_max)
    names = tuple(name for name in BINDING.writes if name in outputs)
    ports = tuple(outputs[name].slot for name in names)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(ports)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    count = len(inputs)

    @nki.jit
    def kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction, valid,
               restitution, threshold, joint_body, local_anchor, local_axis, target, side, joint_valid, beta,
               max_impulse, timestep, time, qvel, cdof, subtree_com, ximat, act, act_dot, extra0=None, extra1=None,
               extra2=None, extra3=None, extra4=None):
        # extra0 .. extra4: the optional inputs in the order of ``inputs`` (qacc_smooth, contact_friction,
        # the three body records), those the build has
        args = (xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction, valid,
                restitution, threshold, joint_body, local_anchor, local_axis, target, side, joint_valid, beta,
                max_impulse, timestep, time, qvel, cdof, subtree_com, ximat, act, act_dot, extra0, extra1, extra2,
                extra3, extra4)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _convex.execute_ops(slots, ops)
        results = []
        for port in ports:
            output = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[port])
            results.append(output)
        return tuple(results)

    dtypes = tuple(np.int32 if name in mixed._INTEGER else np.float32 for name in inputs)
    reads = (*BINDING.reads, 'qacc_smooth') if free_velocity else BINDING.reads
    return IntegratedKernel(BINDING.segment, reads, BINDING.writes, groups, cx.instructions, cx.peak,
                            kernel, shapes[:len(inputs)], dtypes, tuple(inputs), names, model, substeps, iterations)
