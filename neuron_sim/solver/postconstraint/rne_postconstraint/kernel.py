"""Post-solve body accelerations and COM-frame wrenches on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.postconstraint import (
    post_tendon_path_force as _post_tendon_path_force,
    post_user_wrench as _post_user_wrench,
)
from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan
from neuron_sim.solver.postconstraint.postconstraint_velocity_term import kernel as _postconstraint_velocity_term
from neuron_sim.rigid.core.passive import kernel as passive
from neuron_sim.rigid.core.rne import kernel as rne
from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench import kernel as packed_contact
from neuron_sim.solver.postconstraint import postconstraint_equality_force as equality
from neuron_sim.solver.postconstraint.rne_postconstraint.static import BINDING
from neuron_sim.types import ConeType, DisableBit, EnableBit, ObjType, TendonType, TrnType


def _decode(cx, addresses, dim, pyramid, friction):
    local = cx.temp(len(addresses), 6)
    cx.issue('fill', local, local, 0.)
    rows = cx.fields['efc_force']
    if pyramid and dim > 1:
        normal = local.cols(0)
        for axis in range(dim - 1):
            plus = conv.gather_static(cx, rows, addresses + 2 * axis)
            minus = conv.gather_static(cx, rows, addresses + 2 * axis + 1)
            cx.issue('add', normal, normal, plus)
            cx.issue('add', normal, normal, minus)
            cx.issue('sub', plus, plus, minus)
            cx.issue('mul', local.cols(axis + 1), plus, friction.cols(axis))
            cx.release(plus)
            cx.release(minus)
    else:
        for axis in range(dim):
            component = conv.gather_static(cx, rows, addresses + axis)
            cx.issue('copy', local.cols(axis), component)
            cx.release(component)
    return local


def _contacts(cx, model, layout):
    fields = cx.fields
    contact = make_contact_layout(model)
    if contact.ncand != contact.ncon_max:
        return packed_contact.emit(cx, model, *(fields[name] for name in packed_contact.BINDING.reads))
    pair_ids = np.empty(contact.ncand, np.int32)
    for entries in contact.candidates.values():
        for pair, start, width in entries:
            pair_ids[start:start + width] = pair
    result = cx.temp(model.nbody, 6)
    cx.issue('fill', result, result, 0.)
    for dim, candidates in contact.uncapped_candidates.items():
        start = int(np.searchsorted(contact.contact_dim, dim))
        count = len(candidates)
        addresses = layout.contact_efc_address[start:start + count]
        geoms = contact.pair_geom[pair_ids[candidates]]
        geoms = np.asarray([sorted(pair) for pair in geoms])
        bodies = model.geom_bodyid[geoms]
        local = _decode(cx, addresses, int(dim), model.opt.cone == ConeType.PYRAMIDAL,
                        fields['contact_friction'].rows(start, count))
        cx.issue('sub', local.cols(0), local.cols(0), fields['contact_adhesion'].rows(start, count))
        frame = fields['contact_frame'].rows(start, count)
        force = _math.emit_mat_t_vec(cx, frame, local.cols(0, 3))
        torque = _math.emit_mat_t_vec(cx, frame, local.cols(3, 3))
        cx.release(local)
        valid = conv.gather_static(cx, fields['efc_active'], addresses)
        ids = fields['contact_geom'].rows(start, count)
        for index in (fields['contact_cand'].rows(start, count), ids.cols(0), ids.cols(1)):
            present = cx.binary('ge', index, 0)
            cx.issue('mul', valid, valid, present)
            cx.release(present)
        reversed_pair = cx.binary('greater', ids.cols(0), ids.cols(1))
        wrenches = {}
        for side in range(2):
            targets = bodies[:, side]
            if not any(targets):
                continue
            arm = conv.gather_static(cx, fields['subtree_com'], model.body_rootid[targets])
            cx.issue('sub', arm, fields['contact_pos'].rows(start, count), arm)
            moment = _math.emit_cross(cx, arm, force)
            cx.release(arm)
            cx.issue('add', moment, moment, torque)
            wrench = cx.temp(count, 6)
            cx.issue('fill', wrench, wrench, 0.)
            for axis in range(3):
                cx.issue('copy_if', wrench.cols(axis), moment.cols(axis), valid)
                cx.issue('copy_if', wrench.cols(axis + 3), force.cols(axis), valid)
            cx.release(moment)
            opposite = cx.binary('neg', wrench)
            for axis in range(6):
                cx.issue('copy_if', wrench.cols(axis), opposite.cols(axis), reversed_pair)
            cx.release(opposite)
            wrenches[side] = wrench
        for slot, pair in enumerate(bodies):
            for side, body in enumerate(pair):
                if body:
                    target = result.rows(int(body), 1)
                    cx.issue('add' if side else 'sub', target, target, wrenches[side].rows(slot, 1))
        _math._release(cx, valid, force, torque, reversed_pair, *wrenches.values())
    return result


def _equalities(cx, model, layout, rows):
    fields = cx.fields
    result = cx.temp(model.nbody, 6)
    cx.issue('fill', result, result, 0.)
    for family in layout.families:
        if family.name not in ('equality_connect', 'equality_weld'):
            continue
        weld = family.name == 'equality_weld'
        for row in range(family.rows.start, family.rows.stop, 6 if weld else 3):
            index = layout.efc_id[row]
            params = model.eq_data[index]
            objects = [model.eq_obj1id[index], model.eq_obj2id[index]]
            if model.eq_objtype[index] == ObjType.SITE:
                bodies = model.site_bodyid[objects]
                anchors = model.site_pos[objects]
                rotations = model.site_quat[objects]
            else:
                bodies = objects
                anchors = (params[3:6], params[:3]) if weld else (params[:3], params[3:6])
                rotations = (params[6:10], None)
            force = equality._row_vector(cx, rows, row)
            if weld:
                frames = [fields['xquat'].rows(int(body), 1) for body in bodies]
                angular = equality._row_vector(cx, rows, row + 3)
                torque = equality._weld_torque(cx, angular, frames, rotations, params[10])
                cx.release(angular)
            for body, anchor, op in zip(bodies, anchors, ('add', 'sub'), strict=True):
                if not body:
                    continue
                local = equality._constant(cx, anchor)
                arm = _math.emit_mat_vec(cx, fields['xmat'].rows(int(body), 1), local)
                cx.release(local)
                cx.issue('add', arm, arm, fields['xpos'].rows(int(body), 1))
                cx.issue('sub', arm, arm, fields['subtree_com'].rows(int(model.body_rootid[body]), 1))
                moment = _math.emit_cross(cx, arm, force)
                cx.release(arm)
                if weld:
                    cx.issue('add', moment, moment, torque)
                target = result.rows(int(body), 1)
                cx.issue(op, target.cols(0, 3), target.cols(0, 3), moment)
                cx.issue(op, target.cols(3, 3), target.cols(3, 3), force)
                cx.release(moment)
            cx.release(force)
            if weld:
                cx.release(torque)
    return result


def _polynomial(cx, value, coefficients):
    result = cx.binary('fill', value, float(coefficients[0]))
    if any(coefficients[1:]):
        power = cx.binary('copy', value)
        for degree, coefficient in enumerate(coefficients[1:]):
            if degree:
                cx.issue('mul', power, power, value)
            if coefficient:
                term = cx.binary('scale', power, float(coefficient))
                cx.issue('add', result, result, term)
                cx.release(term)
        cx.release(power)
    return result


def _tendon_rows(cx, model, layout, rows, total):
    for family in layout.families:
        if family.name not in ('equality_tendon', 'friction_tendon', 'limit_tendon'):
            continue
        for row in range(family.rows.start, family.rows.stop):
            index = layout.efc_id[row]
            force = rows.rows(row, 1)
            if family.name == 'equality_tendon':
                first, second = model.eq_obj1id[index], model.eq_obj2id[index]
                if second >= 0:
                    length = cx.fields['ten_length'].rows(int(second), 1)
                    delta = cx.binary('offset', length, -float(model.tendon_length0[second]))
                    coefficients = [degree * model.eq_data[index, degree] for degree in range(1, 5)]
                    derivative = _polynomial(cx, delta, coefficients)
                    cx.issue('mul', derivative, derivative, force)
                    target = total.rows(int(second), 1)
                    cx.issue('sub', target, target, derivative)
                    _math._release(cx, derivative, delta)
                index = first
            target = total.rows(int(index), 1)
            upper = family.name == 'limit_tendon' and (row - family.rows.start) % 2
            cx.issue('sub' if upper else 'add', target, target, force)


def _armature(cx, model, tendon, target):
    _, indices, starts, ends, divisors = tendon_bias.tables(model)
    derivative = cx.temp(model.nv, 1)
    cx.issue('fill', derivative, derivative, 0.)
    for pair in np.flatnonzero(indices == tendon):
        moment = tendon_bias._pair(cx, model, int(starts[pair]), int(ends[pair]))
        cx.issue('scale', moment, moment, 1. / float(divisors[pair]))
        cx.issue('add', derivative, derivative, moment)
        cx.release(moment)
    cx.issue('mul', derivative, derivative, cx.fields['qvel'])
    acceleration = cx.binary('fill', target, 0.)
    jac = cx.fields['ten_J'].rows(tendon, 1)
    for dof in range(model.nv):
        term = cx.binary('mul', jac.cols(dof), cx.fields['qacc'].rows(dof, 1))
        cx.issue('add', acceleration, acceleration, term)
        cx.release(term)
    for dof in range(model.nv):
        cx.issue('add', acceleration, acceleration, derivative.rows(dof, 1))
    cx.issue('scale', acceleration, acceleration, float(model.tendon_armature[tendon]))
    cx.issue('sub', target, target, acceleration)
    _math._release(cx, acceleration, derivative)


def _tendons(cx, model, layout, rows):
    fields = cx.fields
    total = cx.temp(model.ntendon, 1)
    cx.issue('fill', total, total, 0.)
    _tendon_rows(cx, model, layout, rows, total)
    for tendon, kind in enumerate(model.tendon_type):
        if kind != TendonType.SPATIAL:
            continue
        target = total.rows(tendon, 1)
        damping = [model.tendon_damping[tendon], *model.tendon_dampingpoly[tendon]]
        for actuator in np.flatnonzero(model.actuator_trntype == TrnType.TENDON):
            if model.actuator_trnid[actuator, 0] != tendon:
                continue
            out = int(model.actuator_outadr[actuator])
            gear = model.actuator_gear[out, 0]
            drive = cx.binary('scale', fields['actuator_force'].rows(out, 1), float(gear))
            cx.issue('add', target, target, drive)
            cx.release(drive)
            coefficients = [model.actuator_damping[actuator], *model.actuator_dampingpoly[actuator]]
            for degree, coefficient in enumerate(coefficients):
                damping[degree] += coefficient * (gear * gear)
        length = fields['ten_length'].rows(tendon, 1)
        velocity = fields['ten_velocity'].rows(tendon, 1)
        lower, upper = model.tendon_lengthspring[tendon]
        over = cx.binary('offset', length, -float(upper))
        under = cx.binary('offset', length, -float(lower))
        high = cx.binary('ge', length, float(upper))
        low = cx.binary('lt', length, float(lower))
        stretch = cx.select(high, over, 0.)
        cx.issue('copy_if', stretch, under, low)
        _math._release(cx, over, under, low)
        stiffness = [model.tendon_stiffness[tendon], *model.tendon_stiffnesspoly[tendon]]
        spring = _polynomial(cx, stretch, [0.] if model.opt.disableflags & DisableBit.SPRING else stiffness)
        cx.issue('mul', spring, spring, stretch)
        magnitude = cx.binary('mask_bits', velocity, 0x7fffffff)
        damper = _polynomial(cx, magnitude, [0.] if model.opt.disableflags & DisableBit.DAMPER else damping)
        cx.issue('mul', damper, damper, velocity)
        if lower == 0 and upper > 0:
            zero = cx.binary('fill', spring, 0.)
            positive = cx.binary('greater', spring, zero)
            cx.issue('mul', high, high, positive)
            pull = cx.select(high, spring, 0.)
            correction = passive._cable(cx, pull, damper, high)
            cx.issue('sub', spring, pull, correction)
            _math._release(cx, zero, positive, pull, correction)
        else:
            cx.issue('add', spring, spring, damper)
        cx.issue('sub', target, target, spring)
        _math._release(cx, high, stretch, magnitude, damper, spring)
        if model.tendon_armature[tendon] and model.nv:
            _armature(cx, model, tendon, target)
    result = _post_tendon_path_force.emit(cx, model, fields['ten_wrapadr'], fields['ten_wrapnum'],
                                          fields['wrap_obj'], fields['wrap_xpos'], total, fields['subtree_com'])
    cx.release(total)
    return result


def _acceleration(cx, model):
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError('rne: enableflags SLEEP (awake-body filtering)')
    fields = cx.fields
    if model.nv:
        result = _postconstraint_velocity_term.emit(cx, model, fields['cdof_dot'], fields['qvel'])
        acceleration = _postconstraint_velocity_term.emit(cx, model, fields['cdof'], fields['qacc'])
        cx.issue('add', result, result, acceleration)
        cx.release(acceleration)
    else:
        result = cx.temp(model.nbody, 6)
        cx.issue('fill', result, result, 0.)
    if not model.opt.disableflags & DisableBit.GRAVITY:
        for axis, gravity in enumerate(model.opt.gravity):
            if gravity != 0:
                component = result.rows(0, 1).cols(3 + axis)
                cx.issue('fill', component, component, -float(gravity))
    levels = conv.for_levels_down(model)
    next(levels)
    for level in levels:
        parents = conv.gather_static(cx, result, model.body_parentid[level])
        conv.scatter_add_static(cx, result, level, parents)
        cx.release(parents)
    return result


def emit(cx, model, constants):
    fields = cx.fields
    layout = make_constraint_layout(model)
    external = fields['cfrc_ext']
    user = _post_user_wrench.emit(cx, model, fields['xfrc_applied'], fields['xipos'], fields['subtree_com'])
    cx.issue('copy', external, user)
    cx.release(user)
    if layout.nc:
        contact = _contacts(cx, model, layout)
        cx.issue('add', external, external, contact)
        cx.release(contact)
    spatial = TendonType.SPATIAL in model.tendon_type
    rows = None
    if layout.ne or (spatial and layout.nefc_max):
        rows = cx.select(fields['efc_active'], fields['efc_force'], 0.)
    if layout.ne:
        load = _equalities(cx, model, layout, rows)
        cx.issue('add', external, external, load)
        cx.release(load)
    if spatial:
        load = _tendons(cx, model, layout, rows)
        cx.issue('add', external, external, load)
        cx.release(load)
    if rows is not None:
        cx.release(rows)
    acceleration = _acceleration(cx, model)
    cx.issue('copy', fields['cacc'], acceleration)
    force = rne.emit_cfrc(cx, acceleration)
    cx.release(acceleration)
    cx.issue('sub', force, force, external)
    internal = _postconstraint_force_scan.emit(cx, model, force)
    cx.issue('copy', fields['cfrc_int'], internal)
    _math._release(cx, force, internal)


def _build(model, group):
    cx = conv.Context(group)
    layout = make_constraint_layout(model)
    bodies, dofs, slots = model.nbody, model.nv, len(layout.contact_efc_address)
    sizes = dict(cdof=(dofs, 6), cdof_dot=(dofs, 6), qvel=(dofs, 1), qacc=(dofs, 1),
                 cinert=(bodies, 10), cvel=(bodies, 6), xfrc_applied=(bodies, 6), xipos=(bodies, 3),
                 subtree_com=(bodies, 3))
    if layout.ne:
        sizes.update(xpos=(bodies, 3), xmat=(bodies, 9), xquat=(bodies, 4))
    if TendonType.SPATIAL in model.tendon_type:
        tendons, points = model.ntendon, 2 * model.nwrap
        sizes.update(ten_length=(tendons, 1), ten_velocity=(tendons, 1), ten_wrapadr=(tendons, 1),
                     ten_wrapnum=(tendons, 1), wrap_obj=(points, 1), wrap_xpos=(points, 3))
        if TrnType.TENDON in model.actuator_trntype:
            sizes['actuator_force'] = (model.nout, 1)
        if any(model.tendon_armature) and dofs:
            sizes.update(ten_J=(tendons, dofs), site_xpos=(model.nsite, 3))
    if layout.ne or layout.nc or 'ten_length' in sizes:
        sizes.update(efc_active=(layout.nefc_max, 1), efc_force=(layout.nefc_max, 1))
    if layout.nc:
        sizes.update(contact_cand=(slots, 1), contact_geom=(slots, 2), contact_pos=(slots, 3),
                     contact_frame=(slots, 9), contact_friction=(slots, 5), contact_adhesion=(slots, 1))
    inputs = tuple(name for name in BINDING.reads if name in sizes and sizes[name][0])
    integer = {'contact_cand', 'contact_geom', 'efc_active', 'ten_wrapadr', 'ten_wrapnum', 'wrap_obj'}
    for name in inputs:
        cx.fields[name] = cx.temp(*sizes[name], nl.int32 if name in integer else nl.float32)
    for name in BINDING.writes:
        cx.fields[name] = cx.temp(bodies, 6)
    emit(cx, model, {})
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(targets)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None,
               arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None,
               arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None,
               arg24=None, arg25=None, arg26=None, arg27=None, arg28=None):
        sources = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12,
                   arg13, arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24,
                   arg25, arg26, arg27, arg28)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        conv.execute_ops(tiles, ops)
        outputs = []
        for index in targets:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            outputs.append(result)
        return tuple(outputs)

    types = tuple(np.int32 if name in integer else np.float32 for name in inputs)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(inputs)], types, input_names=inputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
