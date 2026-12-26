# Copyright 2023 DeepMind Technologies Limited
# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
"""Static row layout adapted from MJX constraint.py; limit sides from MuJoCo 4.1.0 engine_core_constraint.c."""

from dataclasses import dataclass
from functools import partial
from operator import index
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime import layout_contact
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import ConeType, DisableBit, EqType, JointType
from neuron_sim.types import ConstraintType as CT

FLAG_BITS = {'SOLVER_NOT_CONVERGED': 16, 'SOLVER_NOT_SPD': 17}
COUNTERS = ['solver_not_converged']


@dataclass(frozen=True)
class Family:
    name: str
    rows: slice


@dataclass(frozen=True)
class ConstraintLayout:
    families: tuple[Family, ...]
    efc_type: np.ndarray
    efc_id: np.ndarray
    contact_efc_address: np.ndarray
    starts: MappingProxyType
    ne: int
    nf: int
    nl: int
    nc: int

    @property
    def nefc_max(self):
        return len(self.efc_type)


def _readonly(values):
    return np.frombuffer(np.asarray(values, dtype=np.int32).tobytes(), dtype=np.int32)


def check_supported(m):
    if m.nflex:
        raise NotImplementedError('flex constraints')
    for kind in np.unique(m.eq_type):
        if kind not in (EqType.CONNECT, EqType.WELD, EqType.JOINT, EqType.TENDON):
            raise NotImplementedError(f'equality {EqType(kind).name}')


def _build(m):
    check_supported(m)
    groups, types, ids, starts = [], [], [], {}
    disabled = m.opt.disableflags

    def add(bit, kind, objects, widths, name=None):
        if disabled & (DisableBit.CONSTRAINT | bit):
            return
        first = len(ids)
        for obj, width in zip(objects, widths, strict=True):
            starts[kind, obj] = len(ids)
            ids.extend([obj] * width)
        if len(ids) > first:
            types.extend([kind] * (len(ids) - first))
            groups.append(Family(name or kind.name.lower(), slice(first, len(ids))))

    for eq, width in ((EqType.CONNECT, 3), (EqType.WELD, 6), (EqType.JOINT, 1), (EqType.TENDON, 1)):
        objects = np.flatnonzero(m.eq_type == eq)
        add(DisableBit.EQUALITY, CT.EQUALITY, objects, [width] * len(objects), 'equality_' + eq.name.lower())
    ne = len(ids)
    for kind, losses in ((CT.FRICTION_DOF, m.dof_frictionloss), (CT.FRICTION_TENDON, m.tendon_frictionloss)):
        objects = np.flatnonzero(losses > 0)
        add(DisableBit.FRICTIONLOSS, kind, objects, [1] * len(objects))
    nf = len(ids) - ne
    joints = np.flatnonzero(m.jnt_limited)
    add(DisableBit.LIMIT, CT.LIMIT_JOINT, joints, np.where(m.jnt_type[joints] == JointType.BALL, 1, 2))
    tendons = np.flatnonzero(m.tendon_limited)
    add(DisableBit.LIMIT, CT.LIMIT_TENDON, tendons, [2] * len(tendons))
    nl = len(ids) - ne - nf
    dims = layout_contact.make_contact_layout(m).contact_dim
    addresses = np.full(len(dims), -1, dtype=np.int32)
    pyramidal = m.opt.cone == ConeType.PYRAMIDAL
    for kind, slots in ((CT.CONTACT_FRICTIONLESS, np.flatnonzero(dims == 1)),
                        (CT.CONTACT_PYRAMIDAL if pyramidal else CT.CONTACT_ELLIPTIC, np.flatnonzero(dims > 1))):
        widths = np.where(dims[slots] == 1, 1, 2 * (dims[slots] - 1) if pyramidal else dims[slots])
        add(DisableBit.CONTACT, kind, slots, widths)
        if not disabled & (DisableBit.CONSTRAINT | DisableBit.CONTACT):
            addresses[slots] = [starts[kind, slot] for slot in slots]
    return ConstraintLayout(tuple(groups), _readonly(types), _readonly(ids), _readonly(addresses),
                            MappingProxyType(starts), ne, nf, nl, len(ids) - ne - nf - nl)


def make_constraint_layout(m):
    return m.cache(('constraint', 'layout'), lambda: _build(m))


def families(m):
    return tuple(family.name for family in make_constraint_layout(m).families)


def _sparse(mjm):
    return mjm.opt.jacobian == 1 or (mjm.opt.jacobian == 2 and mjm.nv >= 60)


def _destinations(mjm, source, m, info):
    """Map assembled C rows; use the limit state when a segment has scrubbed the signed unit Jacobian."""
    dest = np.empty(source.nefc, dtype=np.intp)
    types, ids = source.efc_type, source.efc_id
    contacts = types >= CT.CONTACT_FRICTIONLESS
    if np.any(contacts):
        rows = np.flatnonzero(contacts)
        contact = ids[rows]
        slots = layout_contact.slot_of_contact(mjm, source, m)[contact]
        kept = slots >= 0
        dest[rows] = -1
        dest[rows[kept]] = (info.contact_efc_address[slots[kept]] + rows[kept]
                            - source.contact.efc_address[contact[kept]])
    previous, offset = None, 0
    for row in np.flatnonzero(~contacts):
        kind, obj = key = (types[row], ids[row])
        offset = offset + 1 if key == previous else 0
        previous = key
        side = offset
        if kind == CT.LIMIT_JOINT and m.jnt_type[obj] != JointType.BALL:
            column = source.efc_J_rowadr[row] if _sparse(mjm) else row * m.nv + m.jnt_dofadr[obj]
            direction = source.efc_J[column]
            if abs(direction) == 1:
                side = int(direction < 0)
            elif not offset:
                lower = source.qpos[mjm.jnt_qposadr[obj]] - mjm.jnt_range[obj, 0]
                side = int(lower >= mjm.jnt_margin[obj])
        elif kind == CT.LIMIT_TENDON and not offset:
            lower = source.ten_length[obj] - mjm.tendon_range[obj, 0]
            side = int(lower >= mjm.tendon_margin[obj])
        dest[row] = info.starts[key] + side
    return dest


def _read(name, tail, mjm, source, m):
    info = make_constraint_layout(m)
    if name in ('efc_type', 'efc_id'):
        return getattr(info, name)
    shape = (info.nefc_max, *(m.nv if axis == 'nv' else axis for axis in tail))
    result = np.zeros(shape, dtype=bool if name == 'efc_active' else float)
    values = getattr(source, name, None)
    if not source.nefc or (values is None and name != 'efc_active'):
        return result
    dest = _destinations(mjm, source, m, info)
    rows = np.flatnonzero(dest >= 0)
    if name == 'efc_active':
        result[dest[rows]] = True
    elif name == 'efc_J' and _sparse(mjm):
        for row in rows:
            start = source.efc_J_rowadr[row]
            span = slice(start, start + source.efc_J_rownnz[row])
            result[dest[row], source.efc_J_colind[span]] = values[span]
    else:
        if name == 'efc_J':
            values = values[:source.nefc * m.nv]
        result[dest[rows]] = values.reshape(source.nefc, *shape[1:])[rows]
    return result


def _rows(m):
    return make_constraint_layout(m).nefc_max


def _field(name, tail=(), kind='real'):
    return FieldSpec(name, (_rows, *tail), kind, 'constraint', partial(_read, name, tail),
                     tile_tail=(lambda m: _rows(m) * m.nv,) if name == 'efc_J' else None)


FIELDS = (
    _field('efc_type', kind='int'), _field('efc_id', kind='int'), _field('efc_active', kind='bool'),
    _field('efc_J', ('nv',)), *(_field('efc_' + name) for name in
                                'pos margin frictionloss pos_imp invweight D aref force'.split()),
    _field('efc_solref', (2,)), _field('efc_solimp', (5,)),
    FieldSpec('solver_niter', (), 'int', 'solver', lambda mjm, source, m: source.solver_niter[0]),
)


def sbuf_bytes(m, G=1):
    if isinstance(G, (bool, np.bool_)) or index(G) < 1:
        raise ValueError('G must be a positive integer')
    rows = _rows(m)
    return int(G) * (4 * rows * m.nv + 88 * rows + 16 * m.nv**2 + 40 * m.nv)


def check_capacity(m, G=1, usable=212984):
    required = sbuf_bytes(m, G)
    if required > usable:
        raise ValueError(f'nefc_max={_rows(m)}, nv={m.nv}, G={G}: {required} bytes/partition exceeds '
                         f'{usable} available; reduce max_contact_points')
    return required
