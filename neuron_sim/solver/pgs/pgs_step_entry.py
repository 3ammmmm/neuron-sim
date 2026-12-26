"""Two independent PGS exits from one assembled, pre-warm-start frame."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.pgs.pgs_mixed_history import kernel as pgs_mixed_history
from neuron_sim.solver.pgs.pgs_rigid_step import kernel as pgs_rigid_step
from neuron_sim.solver.core.iterative_step_state import PGSHistory
from neuron_sim.types import Binding, ConeType, ConstraintType, JointType

OPERATOR = Operator(
    name="pgs_step_entry",
    summary="Two independent projected Gauss-Seidel exits from one assembled, pre-warm-start frame.",
    reference=(),
    kernel=("build", "BINDING", "MixedHistory", "ContactHistory", "MixedStep", "RigidStep", "Frame", "Exit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('pgs_step_entry', (
    'qvel', 'inv_mass', 'efc_type', 'efc_id', 'efc_active', 'efc_J', 'efc_aref', 'efc_frictionloss',
    'cvel', 'xipos', 'subtree_com', 'ximat', 'contact_cand', 'contact_geom', 'contact_dim',
    'contact_frame', 'contact_pos', 'contact_friction', 'order', 'history'), ('mixed', 'rigid'))

MixedHistory = namedtuple('MixedHistory', 'efc_type efc_id direction valid impulse timestep')
ContactHistory = namedtuple('ContactHistory', 'contact_id valid frame impulse')
MixedStep = namedtuple('MixedStep', 'source seed_impulse seed_qvel round_impulse round_qvel impulse qvel history')
RigidStep = namedtuple('RigidStep', 'source impulse cvel history round_impulse round_cvel')


@dataclass(frozen=True)
class Frame:
    """Borrow validated Data, generalized inverse mass and optional mixed permutation.

    Supply fresh pre-warm-start velocities, not the previous Exit. Only the
    history crosses frames; use PGSHistory.reset on recycled environments.
    """

    data: object
    inv_mass: np.ndarray
    history: PGSHistory | None = None
    order: np.ndarray | None = None

    @property
    def dtype(self):
        return self.data.dtype


@dataclass(frozen=True)
class Exit:
    mixed: MixedStep
    rigid: RigidStep

    @property
    def history(self):
        return PGSHistory(self.mixed.history, self.rigid.history)


def _match(cx, keys, index):
    mask = cx.binary('ge', keys, index)
    upper = cx.binary('lt', keys, index + 1)
    cx.issue('mul', mask, mask, upper)
    cx.release(upper)
    return mask


def _leaf(cx, fields, outputs, module):
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = tuple(fields)
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(names)])
    writes = module.BINDING.writes
    physical = tuple((name, tile.slot) for name, tile in zip(writes, outputs, strict=True) if tile is not None)
    indices = tuple(index for name, index in physical)
    execute = pgs_mixed_history._execute if module is pgs_mixed_history else pgs_rigid_step.execute_ops
    cx.instructions['DMA'] = len(names) + len(indices)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None,
               eighth=None, ninth=None, tenth=None, eleventh=None, twelfth=None, thirteenth=None,
               fourteenth=None, fifteenth=None, sixteenth=None):
        ports = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh,
                 twelfth, thirteenth, fourteenth, fifteenth, sixteenth)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(types)):
            nisa.dma_copy(dst=slots[index], src=ports[index])
        execute(slots, ops)
        results = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel('pgs_step_entry_' + module.BINDING.segment, names, writes, cx.G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(names)], types, names, tuple(name for name, _ in physical))


def _mixed(model, layout, group, rows, old):
    cx = _conv.Context(group)
    nv, total = model.nv, layout.nefc_max
    fields = {'qvel': cx.temp(1, nv)} if nv else {'cvel': cx.temp(model.nbody, 6)}
    if rows:
        fields.update(inv_mass=cx.temp(nv, nv), efc_J=cx.temp(total, nv), efc_aref=cx.temp(total, 1),
                      efc_frictionloss=cx.temp(total, 1), efc_type=cx.temp(total, 1, nl.int32),
                      efc_id=cx.temp(total, 1, nl.int32), efc_active=cx.temp(total, 1, nl.int32),
                      order=cx.temp(rows, 1, nl.int32))
        if old:
            for index, name in enumerate(pgs_mixed_history.BINDING.reads[10:]):
                fields[name] = cx.temp(1 if index == 5 else old, 1, nl.int32 if index < 4 else nl.float32)
    dt = cx.temp(1, 1)
    cx.issue('fill', dt, dt, float(model.opt.timestep))
    if not nv:
        return _leaf(cx, fields, (None,) * 12 + (dt,), pgs_mixed_history)
    inputs = [fields['qvel'], dt]
    if rows:
        selected = {}
        for name in ('efc_J', 'efc_aref', 'efc_frictionloss', 'efc_type', 'efc_id', 'efc_active'):
            src = fields[name]
            dest = cx.temp(rows, src.shape[1], cx.dtypes[src.slot])
            cx.issue('fill', dest, dest, 0)
            selected[name] = dest
        side = cx.temp(rows, 1, nl.int32)
        cx.issue('fill', side, side, 0)
        value = cx.temp(rows, 1, nl.int32)
        for row in range(rows):
            kind, obj = layout.efc_type[row], layout.efc_id[row]
            component = int(row - layout.starts[kind, obj])
            if kind in (ConstraintType.LIMIT_JOINT, ConstraintType.LIMIT_TENDON):
                ball = kind == ConstraintType.LIMIT_JOINT and model.jnt_type[obj] == JointType.BALL
                component = -1 if component or ball else 1
            take = _match(cx, fields['order'], row)
            cx.issue('fill', value, value, component)
            cx.issue('copy_if', side, value, take)
            for name, dest in selected.items():
                broadcast = cx.temp(*dest.shape, cx.dtypes[dest.slot])
                for index in range(rows):
                    cx.issue('copy', broadcast.rows(index, 1), fields[name].rows(row, 1))
                for axis in range(dest.shape[1]):
                    cx.issue('copy_if', dest.cols(axis), broadcast.cols(axis), take)
                cx.release(broadcast)
            cx.release(take)
        cx.release(value)
        jac = selected['efc_J']
        target = selected['efc_aref']
        speed = cx.temp(rows, 1)
        pgs_mixed_history._dot(cx, jac, fields['qvel'], speed)
        cx.issue('mul_rows', target, target, dt)
        cx.issue('add', target, target, speed)
        cx.release(speed)
        inputs = [fields['qvel'], fields['inv_mass'], jac, target, selected['efc_type'], selected['efc_id'],
                  side, selected['efc_active'], selected['efc_frictionloss'], dt]
        if old:
            inputs.extend(fields[name] for name in pgs_mixed_history.BINDING.reads[10:])
    results = pgs_mixed_history.emit(cx, inputs, model.opt.iterations)
    return _leaf(cx, fields, results, pgs_mixed_history)


def _exact(cx, tile):
    return cx.binary('recip_exact', tile)


def _recip_or(cx, value, mask):
    """1 / value where mask is set, 0 elsewhere, with the exact vector reciprocal."""
    return emit_recip_or(cx, value, mask, 0., seed=_exact, steps=0)


def _static_mask(cx, values):
    """A (len(values), 1) tile holding 1.0 where ``values`` is true and 0.0 elsewhere."""
    mask = cx.temp(len(values), 1)
    for row, value in enumerate(values):
        cell = mask.rows(row, 1)
        cx.issue('fill', cell, cell, 1. if value else 0.)
    return mask


def _record_bodies(cx, model, cinert):
    """Mass and inertia of every body from ``cinert``, for per-environment body records.

    The centre-of-mass pass of ``ns.rigid.Options(body_override=...)`` and ``ns.randomize.Options`` writes
    ``cinert`` from the records: six inertia entries about the subtree centre (xx, yy, zz, xy, xz, yz), mass
    times the offset from that centre and the mass, world axes. As ``IterativeStepState._bodies`` does on the
    host, this returns ``(inverse mass (nbody, 1), inverse world inertia (nbody, 9), mass (nbody, 1), world
    inertia about the centre of mass (nbody, 9))``, the 3x3 tensors row by row. Bodies that do not move,
    massless bodies and inertias whose determinant is not positive get zero inverses (the host inverts
    over the positive principal moments, which is the same for every positive definite inertia).
    """
    count = model.nbody
    mass = cx.binary('copy', cinert.cols(9))
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    live = _static_mask(cx, model.body_treeid >= 0)
    cx.issue('mul', live, live, positive)
    inverse_mass = _recip_or(cx, mass, live)
    scale = _recip_or(cx, mass, positive)
    cx.release(positive)
    moment = cinert.cols(6, 3)
    square = cx.binary('mul', moment, moment)
    length = cx.temp(count, 1)
    cx.issue('sum_cols', length, square)
    world = cx.temp(count, 9)
    for axis in range(3):
        shift = cx.binary('sub', length, square.cols(axis))
        cx.issue('mul', shift, shift, scale)
        cx.issue('sub', world.cols(4 * axis), cinert.cols(axis), shift)
        cx.release(shift)
    for column, (row, col) in enumerate(((0, 1), (0, 2), (1, 2)), 3):
        shift = cx.binary('mul', moment.cols(row), moment.cols(col))
        cx.issue('mul', shift, shift, scale)
        cx.issue('add', world.cols(3 * row + col), cinert.cols(column), shift)
        cx.issue('copy', world.cols(3 * col + row), world.cols(3 * row + col))
        cx.release(shift)
    for tile in (scale, length, square):
        cx.release(tile)

    def entry(row, col):
        return world.cols(3 * row + col)

    def minor(first, second, third, fourth):
        product = cx.binary('mul', entry(*first), entry(*second))
        other = cx.binary('mul', entry(*third), entry(*fourth))
        cx.issue('sub', product, product, other)
        cx.release(other)
        return product

    cofactor = {(0, 0): minor((1, 1), (2, 2), (1, 2), (1, 2)), (1, 1): minor((0, 0), (2, 2), (0, 2), (0, 2)),
                (2, 2): minor((0, 0), (1, 1), (0, 1), (0, 1)), (0, 1): minor((0, 2), (1, 2), (0, 1), (2, 2)),
                (0, 2): minor((0, 1), (1, 2), (1, 1), (0, 2)), (1, 2): minor((0, 1), (0, 2), (0, 0), (1, 2))}
    determinant = cx.binary('mul', entry(0, 0), cofactor[0, 0])
    for col in (1, 2):
        term = cx.binary('mul', entry(0, col), cofactor[0, col])
        cx.issue('add', determinant, determinant, term)
        cx.release(term)
    invertible = cx.binary('greater', determinant, zero)
    cx.issue('mul', invertible, invertible, live)
    reciprocal = _recip_or(cx, determinant, invertible)
    inverse = cx.temp(count, 9)
    for (row, col), value in cofactor.items():
        cx.issue('mul', inverse.cols(3 * row + col), value, reciprocal)
        cx.issue('copy', inverse.cols(3 * col + row), inverse.cols(3 * row + col))
        cx.release(value)
    for tile in (determinant, invertible, reciprocal, live, zero):
        cx.release(tile)
    return inverse_mass, inverse, mass, world


def _contact_rows(cx, model, efc, impulse, valid, friction, inverse_dt):
    """Write contact impulses / dt into the contact rows of ``efc`` (nefc, 1), as ``IterativeStepState.efc_force``.

    impulse (ncontact, k) holds each slot's impulse in its contact frame (normal, two tangents, spin, two
    rolling; k <= 6, missing components are zero), valid (ncontact, 1) the live slots, friction the raw
    ``contact_friction`` (ncontact, 5) and inverse_dt a (1, 1) tile. An elliptic or frictionless row takes the
    component directly; a pyramidal cone splits each (normal, tangent) pair over the two edges of that direction,
    (share +/- tangent / friction) / 2 with the normal share |t_k| / mu_k + (normal - sum_j |t_j| / mu_j) / (dim - 1).
    Rows of slots that are not live are left as they are.
    """
    layout = make_constraint_layout(model)
    dims = make_contact_layout(model).contact_dim
    pyramidal = model.opt.cone == ConeType.PYRAMIDAL
    width = impulse.shape[1]
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    for slot, address in enumerate(layout.contact_efc_address):
        if address < 0:
            continue
        address, dim = int(address), int(dims[slot])
        live = valid.rows(slot, 1)
        components = [cx.binary('mul', impulse.rows(slot, 1).cols(k), inverse_dt) for k in range(min(dim, width))]
        if dim == 1 or not pyramidal:
            for k, value in enumerate(components):
                cx.issue('copy_if', efc.rows(address + k, 1), value, live)
        else:
            # tangent / friction of each direction, and the slack of the normal force beyond their magnitudes
            tangents, magnitudes = [], []
            slack = cx.binary('copy', components[0])
            for k in range(dim - 1):
                if k + 1 >= len(components):
                    tangents.append(None)
                    magnitudes.append(None)
                    continue
                coefficient = friction.rows(slot, 1).cols(k)
                enabled = cx.binary('greater', coefficient, zero)
                reciprocal = _recip_or(cx, coefficient, enabled)
                tangent = cx.binary('mul', components[k + 1], reciprocal)
                cx.release(enabled)
                cx.release(reciprocal)
                magnitude = cx.binary('abs', tangent)
                cx.issue('sub', slack, slack, magnitude)
                tangents.append(tangent)
                magnitudes.append(magnitude)
            cx.issue('scale', slack, slack, 1. / (dim - 1))
            for k in range(dim - 1):
                tangent, magnitude = tangents[k], magnitudes[k]
                share = cx.binary('copy', slack) if magnitude is None else cx.binary('add', magnitude, slack)
                for side, op in enumerate(('add', 'sub')):
                    edge = cx.binary('copy', share) if tangent is None else cx.binary(op, share, tangent)
                    cx.issue('scale', edge, edge, .5)
                    cx.issue('copy_if', efc.rows(address + 2 * k + side, 1), edge, live)
                    cx.release(edge)
                cx.release(share)
                if tangent is not None:
                    cx.release(tangent)
                    cx.release(magnitude)
            cx.release(slack)
        for value in components:
            cx.release(value)
    cx.release(zero)


def _limit_rows(cx, model, efc, impulse, inverse_dt):
    """Write slide-limit impulses / dt into the joint-limit rows of ``efc``: + at a lower limit, - at an upper one.

    impulse (nlimit, 1) holds the signed impulse along the joint axis of each joint-limit row, in row order.
    """
    layout = make_constraint_layout(model)
    for index, row in enumerate(np.flatnonzero(layout.efc_type == ConstraintType.LIMIT_JOINT)):
        lower = row == layout.starts[ConstraintType.LIMIT_JOINT, layout.efc_id[row]]
        value = cx.binary('mul', impulse.rows(index, 1), inverse_dt)
        cx.issue('scale', efc.rows(int(row), 1), value, 1. if lower else -1.)
        cx.release(value)


def _bodies(cx, model, fields, contacts):
    """Body twists at the centre of mass, inverse masses and inverse world inertias of every body.

    With a ``cinert`` field (per-environment body records) the masses and inertias come from it
    (:func:`_record_bodies`); otherwise they are the model's.
    """
    count = model.nbody
    roots = _conv.gather_static(cx, fields['subtree_com'], model.body_rootid)
    shift = cx.binary('sub', fields['xipos'], roots)
    cx.release(roots)
    raw = fields['cvel']
    offset = _math.emit_cross(cx, raw.cols(0, 3), shift)
    cx.release(shift)
    cx.issue('add', offset, offset, raw.cols(3, 3))
    velocity = cx.temp(1, 6 * count)
    for body in range(count):
        cx.issue('copy', velocity.cols(6 * body, 3), raw.rows(body, 1).cols(0, 3))
        cx.issue('copy', velocity.cols(6 * body + 3, 3), offset.rows(body, 1))
    cx.release(offset)
    if not contacts:
        return velocity, None, None
    if 'cinert' in fields:
        inverse_mass, inverse_inertia, mass, world = _record_bodies(cx, model, fields['cinert'])
        cx.release(mass)
        cx.release(world)
        return velocity, inverse_mass, inverse_inertia
    mass = cx.temp(count, 1)
    inertia = cx.temp(count, 9)
    rotation = fields['ximat']
    diagonal = cx.temp(count, 3)
    for body in range(count):
        moving = model.body_treeid[body] >= 0
        for axis, scalar in enumerate((model.body_mass[body], *model.body_inertia[body])):
            dest = mass if not axis else diagonal.cols(axis - 1)
            cell = dest.rows(body, 1)
            cx.issue('fill', cell, cell, 1. / float(scalar) if moving and scalar > 0 else 0.)
    for row in range(3):
        weighted = cx.binary('mul', rotation.cols(3 * row, 3), diagonal)
        for col in range(3):
            terms = cx.binary('mul', weighted, rotation.cols(3 * col, 3))
            cx.issue('sum_cols', inertia.cols(3 * row + col), terms)
            cx.release(terms)
        cx.release(weighted)
    cx.release(diagonal)
    return velocity, mass, inertia


def _contacts(cx, model, layout, fields):
    count = len(layout.contact_efc_address)
    valid = cx.temp(count, 1, nl.int32)
    cx.issue('fill', valid, valid, 0)
    for slot, address in enumerate(layout.contact_efc_address):
        if address >= 0:
            cx.issue('copy', valid.rows(slot, 1), fields['efc_active'].rows(int(address), 1))
    ids = cx.temp(count, 2, nl.int32)
    cx.issue('fill', ids, ids, 0)
    cx.issue('copy_if', ids.cols(0), fields['contact_cand'], valid)
    bodies = cx.temp(count, 2, nl.int32)
    cx.issue('fill', bodies, bodies, 0)
    arm = cx.temp(count, 6)
    cx.issue('fill', arm, arm, 0.)
    body_id = cx.temp(count, 1, nl.int32)
    for side in range(2):
        for geom, body in enumerate(model.geom_bodyid):
            take = _match(cx, fields['contact_geom'].cols(side), geom)
            live = cx.select(valid, take, 0.)
            cx.release(take)
            cx.issue('fill', body_id, body_id, int(body))
            cx.issue('copy_if', bodies.cols(side), body_id, live)
            center = _conv.gather_static(cx, fields['xipos'], (int(body),) * count)
            delta = cx.binary('sub', fields['contact_pos'], center)
            cx.release(center)
            for axis in range(3):
                cx.issue('copy_if', arm.cols(3 * side + axis), delta.cols(axis), live)
            cx.release(delta)
            cx.release(live)
    cx.release(body_id)
    frame = cx.binary('fill', fields['contact_frame'], 0.)
    for axis in range(9):
        cx.issue('copy_if', frame.cols(axis), fields['contact_frame'].cols(axis), valid)
    friction = cx.temp(count, 4)
    cx.issue('fill', friction, friction, 0.)
    for axis, component in enumerate((0, 2, 3, 4)):
        enabled = cx.binary('ge', fields['contact_dim'], component + 2)
        live = cx.select(valid, enabled, 0.)
        cx.issue('copy_if', friction.cols(axis), fields['contact_friction'].cols(component), live)
        cx.release(enabled)
        cx.release(live)
    return bodies, arm, frame, ids, valid, friction


def _rigid(model, layout, group, count, old):
    cx = _conv.Context(group)
    bodies = model.nbody
    fields = dict(cvel=cx.temp(bodies, 6), xipos=cx.temp(bodies, 3), subtree_com=cx.temp(bodies, 3))
    if count:
        fields.update(ximat=cx.temp(bodies, 9), contact_geom=cx.temp(count, 2, nl.int32),
                      contact_dim=cx.temp(count, 1, nl.int32), contact_cand=cx.temp(count, 1, nl.int32),
                      contact_pos=cx.temp(count, 3), contact_frame=cx.temp(count, 9),
                      contact_friction=cx.temp(count, 5))
        if layout.nefc_max:
            fields['efc_active'] = cx.temp(layout.nefc_max, 1, nl.int32)
        if old:
            fields.update(old_id=cx.temp(old, 2, nl.int32), old_valid=cx.temp(old, 1, nl.int32),
                          old_frame=cx.temp(old, 9), old_impulse=cx.temp(old, 6))
    velocity, mass, inertia = _bodies(cx, model, fields, count)
    rounds = model.opt.iterations
    if count:
        previous = [fields.get(name) for name in pgs_rigid_step.BINDING.reads[9:]]
        results = pgs_rigid_step.emit(cx, velocity, mass, inertia, *_contacts(cx, model, layout, fields),
                                      *previous, rounds)
        if not rounds:
            results += (None, None)
    else:
        trace = _conv.gather_static(cx, velocity, (0,) * rounds) if rounds else None
        results = (None, None, velocity, None, None, None, None, None, trace)
    return _leaf(cx, fields, results, pgs_rigid_step)


def _run(leaf, frame, launch, extra, shapes, integers):
    data = frame.data
    ports = {name: extra[name] if name in extra else getattr(data, name) for name in leaf.reads}
    batches = [launch(leaf, *args) for args in leaf.batches(SimpleNamespace(nenv=data.nenv, **ports))]
    physical = dict(zip(leaf.output_names, zip(*batches, strict=True), strict=True)) if batches else {}
    for index, (name, shape) in enumerate(zip(leaf.writes, shapes, strict=True)):
        dtype = integers.get(index, np.float32)
        if name not in physical:
            if data.nenv and 0 not in shape:
                raise ValueError(f'missing PGS output {name}')
            yield np.empty((data.nenv, *shape), dtype)
            continue
        values = np.concatenate(physical[name])[:data.nenv]
        if name == 'history_id' and dtype == np.int64:
            values = values.view(np.int64)
        yield values.reshape(data.nenv, *shape).astype(dtype, copy=False)


def build(m, G=1):
    """Dispatch with run_segment(model, Frame(data, inv_mass, history, order), 'pgs_step_entry')."""
    model = m.cast(np.float32)
    layout = make_constraint_layout(m)
    rows = layout.ne + layout.nf + layout.nl
    count = len(layout.contact_efc_address)
    nv, bodies, rounds = model.nv, model.nbody, model.opt.iterations

    def run(frame, launch):
        data = frame.data
        if (data.dtype != np.float32 or frame.inv_mass.dtype != data.dtype
                or frame.inv_mass.shape != (data.nenv, nv, nv)):
            raise ValueError('expected float32 Data and matching generalized inverse mass')
        order = frame.order
        if order is None:
            order = np.broadcast_to(np.arange(rows, dtype=np.int32), (data.nenv, rows))
        elif (order.shape != (data.nenv, rows) or not np.issubdtype(order.dtype, np.integer)
              or any(set(indices) != set(range(rows)) for indices in order)):
            raise ValueError('expected a mixed row permutation per environment')
        history = frame.history if frame.history is not None else PGSHistory()
        mixed = history.previous('mixed', data)
        rigid = history.previous('rigid', data)
        old_rows = mixed.valid.shape[1] if mixed is not None else 0
        old_count = rigid.valid.shape[1] if rigid is not None else 0
        extra = dict(inv_mass=frame.inv_mass, order=order)
        if old_rows:
            extra.update(zip(pgs_mixed_history.BINDING.reads[10:], mixed, strict=True))
        leaf = m.cache((__name__, G, 'mixed', old_rows), lambda: _mixed(model, layout, G, rows, old_rows))
        shapes = ((rows,), (rows,), (nv,), (rounds, rows), (rounds, nv), (rows,), (nv,), *[(rows,)] * 5, ())
        values = list(_run(leaf, frame, launch, extra, shapes,
                           {0: np.int64, 7: np.int32, 8: np.int32, 9: np.int32, 10: np.bool_}))
        mixed_exit = MixedStep(*values[:7], MixedHistory(*values[7:]))
        extra = {}
        if old_count:
            extra.update(zip(pgs_rigid_step.BINDING.reads[9:], rigid, strict=True))
            extra['old_id'] = np.ascontiguousarray(rigid.contact_id, dtype=np.int64).view(np.int32)
        leaf = m.cache((__name__, G, 'rigid', old_count), lambda: _rigid(model, layout, G, count, old_count))
        shapes = ((count,), (count, 6), (bodies, 6), (count,), (count,), (count, 3, 3), (count, 6),
                  (rounds, count, 6), (rounds, bodies, 6))
        values = list(_run(leaf, frame, launch, extra, shapes, {0: np.int64, 3: np.int64, 4: np.bool_}))
        return Exit(mixed_exit, RigidStep(*values[:3], ContactHistory(*values[3:7]), *values[7:]))

    return _conv.LocalPlan(run)
